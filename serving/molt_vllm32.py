# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# conv_ssm_forward_molt is adapted from vLLM 0.32.0 (vllm/model_executor/layers/mamba/mamba_mixer2.py) and
# modified: the dense recurrent state is replaced by MambaMolt's low-rank factors. See THIRD_PARTY.md.
"""vLLM 0.32 integration for Mamba-2 layers, uniform rank."""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser(
    os.environ.get("MOLT_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
)
for p in (HERE, SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

from vllm.model_executor.layers.mamba import mamba_utils as MU
from vllm.model_executor.layers.mamba import mamba_mixer2 as MM

from molt_kernels import MoltDecoder
from molt_group import MoltGroupDecoder

HANDOFF = os.environ.get("MOLT_HANDOFF", "2")
if HANDOFF == "2":
    from fast_handoff2 import topk_svd  # fp32 Triton MGS kernel + fp32 eigh
else:
    from fast_handoff import topk_svd  # v1: fp64 CholQR2 + fp64 eigh
if HANDOFF == "0":  # exact SVD (slow, reference for accuracy checks only)

    def topk_svd(X, k, **kw):
        Uf, Sf, Vh = torch.linalg.svd(X.float(), full_matrices=False)
        return (
            Uf[..., :k].transpose(-1, -2).contiguous(),
            Sf[..., :k].contiguous(),
            Vh[..., :k, :].contiguous(),
        )


_DUMP = os.environ.get("MOLT_DUMP", "")

K = int(os.environ.get("MOLT_RANK", "8"))
GROUP_ENV = os.environ.get("MOLT_GROUP", "0")
assert 1 <= K <= 15 and (K == 8 or GROUP_ENV != "0"), "rank != 8 needs MOLT_GROUP>0"
_STAT = {"handoff": 0, "decode_calls": 0, "continue_prefill": 0}

# 1. state shape
_orig_shape = MU.MambaStateShapeCalculator.mamba2_state_shape.__func__


def _molt_shape(
    cls, tp_world_size, intermediate_size, n_groups, num_heads, head_dim, state_size, conv_kernel, num_spec=0
):
    assert num_spec == 0, "MambaMolt: speculative decode not supported"
    conv, temporal = _orig_shape(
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
    return conv, (H * K * (P + N + 1),)


MU.MambaStateShapeCalculator.mamba2_state_shape = classmethod(_molt_shape)


def _views(ssm_state, H, P, N):
    assert (
        ssm_state.dtype == torch.float16
    ), f"MambaMolt needs mamba_ssm_cache_dtype='float16' (got {ssm_state.dtype})"
    u, v = H * K * P, H * K * N
    U = ssm_state[:, :u].unflatten(1, (H, K, P))
    V = ssm_state[:, u : u + v].unflatten(1, (H, K, N))
    S = ssm_state[:, u + v :].unflatten(1, (H, K))
    return U, S, V


def _handoff(final_states, idx, U_all, S_all, V_all):
    U, S, V = topk_svd(final_states, K, oversample=16 - K)
    U_all[idx] = U.to(torch.float16)
    S_all[idx] = S.to(torch.float16)
    V_all[idx] = V.to(torch.float16)
    _STAT["handoff"] += idx.numel()


MAXSEQS = int(os.environ.get("MOLT_MAX_SEQS", "256"))
GROUP = int(os.environ.get("MOLT_GROUP", "0"))  # 0 = per-layer truncation, else layers per group (6)
OVERLAP = os.environ.get("MOLT_OVERLAP", "0") == "1"  # group truncation on a side stream
_DEC = MoltDecoder(MAXSEQS) if GROUP == 0 else None
_GDEC = None
_ORD = {}


def _ordinal(self):
    """Index of this Mamba layer; the first call builds the decoder"""
    global _GDEC
    if self.prefix not in _ORD:
        layers = [
            l for l in MM.get_forward_context().no_compile_layers.values() if isinstance(l, MM.MambaMixer2)
        ]
        layers.sort(key=lambda l: int(re.search(r"layers\.(\d+)\.", l.prefix).group(1)))
        for o, l in enumerate(layers):
            _ORD[l.prefix] = o
        if _GDEC is None:
            l0 = layers[0]  # _P80_
            _GDEC = MoltGroupDecoder(
                MAXSEQS,
                len(layers),
                G=GROUP,
                overlap=OVERLAP,
                k=K,
                H=l0.num_heads // l0.tp_size,
                P=l0.head_dim,
                N=l0.ssm_state_size,
                NG=l0.n_groups // l0.tp_size,
            )
            print(
                f"[MOLT32] group truncation: {len(layers)} Mamba layers, G<={GROUP} (adaptive, MTARGET="
                f"{_GDEC.mtarget}), overlap={OVERLAP}",
                flush=True,
            )
    return _ORD[self.prefix]


# 2. conv_ssm_forward (reduced copy of 0.32)
def conv_ssm_forward_molt(self, projected_states, output):
    hidden_states_B_C, dt = torch.split(
        projected_states[..., self.tped_intermediate_size :], [self.tped_conv_size, self.tped_dt_size], dim=-1
    )
    forward_context = MM.get_forward_context()
    attn_metadata_raw = forward_context.attn_metadata
    attn_metadata = attn_metadata_raw.get(self.prefix) if attn_metadata_raw is not None else None

    if attn_metadata is None:  # vLLM profile run
        self._warmup_ssd_kernels(projected_states)
        hidden_states_B_C = (hidden_states_B_C.transpose(0, 1).clone().transpose(0, 1)).contiguous()
        hidden_states, _B, _C = self.split_hidden_states_B_C_fn(hidden_states_B_C)
        return hidden_states

    assert not self.use_replayssm and self.num_spec == 0, "MambaMolt: ReplaySSM / spec decode not supported"
    assert (
        attn_metadata.checkpoint_chunk_idx is None
    ), "MambaMolt: Mamba prefix-cache checkpoints not supported"
    conv_state = self.kv_cache[0] if MM.is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
    ssm_state = self.kv_cache[1]
    H = self.num_heads // self.tp_size
    U_all, S_all, V_all = _views(ssm_state, H, self.head_dim, self.ssm_state_size)

    num_prefills = attn_metadata.num_prefills
    num_prefill_tokens = attn_metadata.num_prefill_tokens
    num_decodes = attn_metadata.num_decodes
    num_decode_tokens = attn_metadata.num_decode_tokens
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
            # continued (chunked) prefill: rebuild the dense state from the stored factors
            _STAT["continue_prefill"] += 1
            ii = idx_p.long()
            dense = torch.einsum(
                "bhkp,bhk,bhkn->bhpn", U_all[ii].float(), S_all[ii].float(), V_all[ii].float()
            )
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
        if _DUMP and final_states.shape[0] == 8:  # the 8-question prefill -> real states for offline checks
            os.makedirs(_DUMP, exist_ok=True)
            torch.save(
                final_states.detach().float().cpu(),
                os.path.join(_DUMP, self.prefix.replace(".", "_") + ".pt"),
            )
        _handoff(final_states, idx_p.long(), U_all, S_all, V_all)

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
        idx1 = idx_d if idx_d.dim() == 1 else idx_d[:, 0]  # padded rows -> NULL_BLOCK_ID (0)
        if idx1.dtype != torch.int32 or idx1.stride(0) != 1:
            idx1 = idx1.to(torch.int32).contiguous()
        if GROUP == 0:
            _DEC(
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
        else:
            o = _ordinal(self)  # builds _GDEC on first call
            _GDEC.layer(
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


MM.MambaMixer2.conv_ssm_forward = conv_ssm_forward_molt


def stats():
    return dict(_STAT)


print(
    f"[MOLT32] patched vLLM 0.32 MambaMixer2: rank {K}, "
    f"{'per-layer truncation' if GROUP == 0 else f'group truncation G={GROUP} overlap={OVERLAP}'}, "
    f"direct slot kernels, handoff v{HANDOFF}, src={SRC}",
    flush=True,
)
