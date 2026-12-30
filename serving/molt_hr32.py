# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# conv_ssm_forward_hr is adapted from vLLM 0.32.0 (vllm/model_executor/layers/mamba/mamba_mixer2.py) and
# modified: the dense recurrent state is replaced by MambaMolt's low-rank factors. See THIRD_PARTY.md.
"""vLLM 0.32 integration for Mamba-2 layers, per-head ranks.

env: MOLT_HR=<allocation JSON>#<key>, MOLT_GROUP, MOLT_OVERLAP
"""

import os
import re
import torch
import molt_vllm32 as MV  # uniform patch first (shape / forward), then overridden here
from molt_vllm32 import MU, MM, _STAT, stats  # noqa: F401
from hr_vllm import load_ranks
from hr_store import SX
from hr_dec import HRTables, HRGroupDecoder, hr_handoff, hr_dense

SPEC = os.environ["MOLT_HR"]
RANKS = load_ranks(SPEC)
RTMAX = max(sum(r) for r in RANKS)
assert MV.GROUP > 0, "head-wise ranks need MOLT_GROUP >= 1"
_TAB = None
_HDEC = None
_ORD = {}


def _hr_shape(
    cls, tp_world_size, intermediate_size, n_groups, num_heads, head_dim, state_size, conv_kernel, num_spec=0
):
    assert num_spec == 0
    conv, temporal = MV._orig_shape(
        cls,
        tp_world_size=tp_world_size,
        intermediate_size=intermediate_size,
        n_groups=n_groups,
        num_heads=num_heads,
        head_dim=head_dim,
        state_size=state_size,
        conv_kernel=conv_kernel,
        num_spec=num_spec,
    )
    H, P, N = temporal
    assert H == len(RANKS[0]), f"alloc has {len(RANKS[0])} heads, model {H}"
    return conv, (RTMAX * (P + N + SX),)


MU.MambaStateShapeCalculator.mamba2_state_shape = classmethod(_hr_shape)


def _ordinal(self):
    global _TAB, _HDEC
    if self.prefix not in _ORD:
        layers = [
            l for l in MM.get_forward_context().no_compile_layers.values() if isinstance(l, MM.MambaMixer2)
        ]
        layers.sort(key=lambda l: int(re.search(r"layers\.(\d+)\.", l.prefix).group(1)))
        assert len(layers) == len(RANKS), f"alloc has {len(RANKS)} layers, model {len(layers)} Mamba layers"
        for o, l in enumerate(layers):
            _ORD[l.prefix] = o
        if _TAB is None:
            l0 = layers[0]
            _TAB = HRTables(RANKS, H=l0.num_heads // l0.tp_size, P=l0.head_dim, N=l0.ssm_state_size)
            _HDEC = HRGroupDecoder(
                _TAB, MV.MAXSEQS, G=MV.GROUP, overlap=MV.OVERLAP, NG=l0.n_groups // l0.tp_size
            )
            print(
                f"[MOLT-HR] {SPEC} | {len(layers)} layers | slot {RTMAX} rank-rows | G<={MV.GROUP} overlap={MV.OVERLAP}",
                flush=True,
            )
    return _ORD[self.prefix]


def conv_ssm_forward_hr(self, projected_states, output):
    hidden_states_B_C, dt = torch.split(
        projected_states[..., self.tped_intermediate_size :], [self.tped_conv_size, self.tped_dt_size], dim=-1
    )
    attn_metadata_raw = MM.get_forward_context().attn_metadata
    attn_metadata = attn_metadata_raw.get(self.prefix) if attn_metadata_raw is not None else None
    if attn_metadata is None:
        self._warmup_ssd_kernels(projected_states)
        hidden_states_B_C = (hidden_states_B_C.transpose(0, 1).clone().transpose(0, 1)).contiguous()
        hidden_states, _B, _C = self.split_hidden_states_B_C_fn(hidden_states_B_C)
        return hidden_states
    assert not self.use_replayssm and self.num_spec == 0
    assert getattr(attn_metadata, "checkpoint_chunk_idx", None) is None
    conv_state = self.kv_cache[0] if MM.is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
    ssm_state = self.kv_cache[1]
    assert ssm_state.dtype == torch.float16, "MambaMolt needs mamba_ssm_cache_dtype='float16'"
    H = self.num_heads // self.tp_size
    o = _ordinal(self)
    num_prefills, num_prefill_tokens = attn_metadata.num_prefills, attn_metadata.num_prefill_tokens
    num_decodes, num_decode_tokens = attn_metadata.num_decodes, attn_metadata.num_decode_tokens
    num_actual_tokens = num_prefill_tokens + num_decode_tokens
    hidden_states_B_C_d, hidden_states_B_C_p = torch.split(
        hidden_states_B_C[:num_actual_tokens], [num_decode_tokens, num_prefill_tokens], dim=0
    )
    dt_d, dt_p = torch.split(dt[:num_actual_tokens], [num_decode_tokens, num_prefill_tokens], dim=0)
    out_d, out_p = torch.split(output[:num_actual_tokens], [num_decode_tokens, num_prefill_tokens], dim=0)
    if num_prefills > 0:
        idx_p = attn_metadata.state_indices_tensor_p
        has_init = attn_metadata.has_initial_states_p
        x = hidden_states_B_C_p.transpose(0, 1)
        hidden_states_B_C_p = MM.causal_conv1d_fn(
            x,
            self.conv_weights,
            self.conv1d.bias,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=has_init,
            cache_indices=idx_p,
            metadata=attn_metadata,
            query_start_loc=attn_metadata.query_start_loc_p,
        ).transpose(0, 1)[:num_prefill_tokens]
        hidden_states_p, B_p, C_p = self.split_hidden_states_B_C_fn(hidden_states_B_C_p)
        initial_states = None
        if has_init is not None and attn_metadata.prep_initial_states:
            _STAT["continue_prefill"] += 1
            dense = hr_dense(_TAB, ssm_state, idx_p.long(), o)
            initial_states = torch.where(has_init[:, None, None, None], dense, 0)
        final_states = MM.mamba_chunk_scan_combined_varlen(
            hidden_states_p.view(num_prefill_tokens, H, self.head_dim),
            dt_p,
            self.A,
            B_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
            C_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
            chunk_size=attn_metadata.chunk_size,
            D=self.D,
            z=None,
            dt_bias=self.dt_bias,
            seq_idx=attn_metadata.seq_idx_p,
            cu_seqlens=attn_metadata.query_start_loc_p,
            cu_chunk_seqlens=attn_metadata.cu_chunk_seqlen_p,
            last_chunk_indices=attn_metadata.last_chunk_indices_p,
            initial_states=initial_states,
            return_intermediate_states=False,
            dt_softplus=True,
            dt_limit=(0.0, float("inf")),
            out=out_p.view(num_prefill_tokens, -1, self.head_dim),
            state_dtype=torch.float32,
        )
        hr_handoff(_TAB, MV.topk_svd, final_states, idx_p.long(), ssm_state, o)
        _STAT["handoff"] += idx_p.numel()
    if num_decodes > 0:
        idx_d = attn_metadata.state_indices_tensor_d
        hidden_states_B_C_d = MM.causal_conv1d_update(
            hidden_states_B_C_d,
            conv_state,
            self.conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=idx_d,
            num_accepted_tokens=attn_metadata.num_accepted_tokens,
            query_start_loc=attn_metadata.query_start_loc_d,
            max_query_len=idx_d.size(-1),
        )
        hidden_states_d, B_d, C_d = self.split_hidden_states_B_C_fn(hidden_states_B_C_d)
        idx1 = idx_d if idx_d.dim() == 1 else idx_d[:, 0]
        if idx1.dtype != torch.int32 or idx1.stride(0) != 1:
            idx1 = idx1.to(torch.int32).contiguous()
        _HDEC.layer(
            o,
            ssm_state,
            idx1,
            hidden_states_d,
            dt_d,
            self.dt_bias,
            self.A,
            self.D,
            B_d,
            C_d,
            out_d.reshape(num_decode_tokens, -1),
        )
        _STAT["decode_calls"] += 1


MM.MambaMixer2.conv_ssm_forward = conv_ssm_forward_hr
print(
    f"[MOLT-HR] patched vLLM MambaMixer2 for head-wise ranks: {SPEC} | slot {RTMAX} rank-rows "
    f"(dense-equivalent avg rank {sum(map(sum, RANKS)) / len(RANKS) / len(RANKS[0]):.2f})",
    flush=True,
)
