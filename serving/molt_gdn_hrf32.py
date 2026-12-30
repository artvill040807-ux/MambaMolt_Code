# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# _forward_core_hr is adapted from vLLM 0.32.0 (vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py) and
# modified: the dense recurrent state is replaced by MambaMolt's low-rank factors. See THIRD_PARTY.md.
"""molt_gdn_hr32.py with FP32 Sigma and stochastic rounding, without RWT (stab, store, hrc and parallel rows of Table 4).

The stabilization switches must be on.
"""

import os
import torch
import molt_gdn32 as MG  # uniform GDN patch first (imports, flags), then overridden here
from molt_gdn32 import MU, QG, _STAT, stats  # noqa: F401
from hr_vllm import load_ranks
from hr_store import SX
from hr_dec import HRTables, hr_handoff, hr_dense
import hr_gdnpf  # HR_SWEEPS for every HRGroupDecoder
from hr_gdn import HRGdnDecoder
import re

SPEC = os.environ["MOLT_HR"]
RANKS = load_ranks(SPEC)
RTMAX = max(sum(r) for r in RANKS)
_TAB = None
_HDEC = None
_ORD = {}


def _hr_shape(
    cls, tp_world_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel_size, num_spec=0
):
    assert num_spec == 0, "MambaMolt: speculative decode / MTP not supported"
    conv, temporal = MG._orig_shape(
        cls, tp_world_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel_size, num_spec
    )
    HV, V, Kd = temporal
    assert HV == len(RANKS[0]), f"alloc has {len(RANKS[0])} heads, model {HV}"
    return conv, (RTMAX * (V + Kd + SX),)


MU.MambaStateShapeCalculator.gated_delta_net_state_shape = classmethod(_hr_shape)


def _ordinal(self):
    global _TAB, _HDEC
    if self.prefix not in _ORD:
        layers = [
            l
            for l in QG.get_forward_context().no_compile_layers.values()
            if isinstance(l, QG.QwenGatedDeltaNetAttention)
        ]
        layers.sort(key=lambda l: int(re.search(r"layers\.(\d+)\.", l.prefix).group(1)))
        assert len(layers) == len(RANKS), f"alloc has {len(RANKS)} layers, model {len(layers)} GDN layers"
        for o, l in enumerate(layers):
            _ORD[l.prefix] = o
        if _TAB is None:
            l0 = layers[0]
            _TAB = HRTables(RANKS, H=l0.num_v_heads // l0.tp_size, P=l0.head_v_dim, N=l0.head_k_dim)
            _HDEC = HRGdnDecoder(
                _TAB, MG.MAXSEQS, G=MG.GROUP, overlap=MG.OVERLAP, NG=l0.num_k_heads // l0.tp_size
            )
            print(
                f"[MOLT-GDN-HR] {SPEC} | {len(layers)} GDN layers | slot {RTMAX} rank-rows | G<={MG.GROUP} "
                f"overlap={MG.OVERLAP}",
                flush=True,
            )
    return _ORD[self.prefix]


def _forward_core_hr(self, mixed_qkv, b, a, core_attn_out):
    raw = QG.get_forward_context().attn_metadata
    md = raw.get(self.prefix) if isinstance(raw, dict) else None
    if md is None:
        self._warmup_prefill_kernels(mixed_qkv, 0)
        return
    assert md.spec_sequence_masks is None, "MambaMolt: speculative decode not supported"
    conv_state = self.kv_cache[0] if QG.is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
    ssm_state = self.kv_cache[1]
    assert ssm_state.dtype == torch.float16, "MambaMolt needs mamba_ssm_cache_dtype='float16'"
    HK = self.num_k_heads // self.tp_size
    o = _ordinal(self)
    nat = md.num_actual_tokens
    mixed_qkv, b, a = mixed_qkv[:nat], b[:nat], a[:nat]
    conv_w = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
    idx_all = md.non_spec_state_indices_tensor
    if md.num_prefills > 0:
        x = QG.causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            conv_w,
            self.conv1d.bias,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=md.has_initial_state,
            cache_indices=idx_all,
            query_start_loc=md.non_spec_query_start_loc,
            metadata=md,
        ).transpose(0, 1)
    elif md.num_decodes > 0:
        x = QG.causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_w,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=idx_all[:nat],
            validate_data=True,
        )
    else:
        return
    nd = md.num_decodes
    if md.num_prefills > 0:
        q, k, v, g, beta = QG.fused_post_conv_prep(
            conv_output=x[nd:],
            a=a[nd:],
            b=b[nd:],
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=HK,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        ii = md.prefill_state_indices.long()
        has = md.prefill_has_initial_state
        init = torch.where(has[:, None, None, None], hr_dense(_TAB, ssm_state, ii, o), 0.0)
        _STAT["prefill_calls"] += 1
        out, last = self.chunk_gated_delta_rule(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=init,
            output_final_state=True,
            cu_seqlens=md.prefill_query_start_loc,
            chunk_indices=md.chunk_indices,
            chunk_offsets=md.chunk_offsets,
            use_qk_l2norm_in_kernel=False,
            aiter_prefill_metadata=md.aiter_prefill_metadata,
        )
        hr_handoff(_TAB, MG.topk_svd, last.float(), ii, ssm_state, o)
        _STAT["handoff"] += ii.numel()
        core_attn_out[nd:nat] = out.squeeze(0)
    if nd > 0:
        idx1 = idx_all[:nd] if idx_all.dim() == 1 else idx_all[:nd, 0]
        if idx1.dtype != torch.int32 or idx1.stride(0) != 1:
            idx1 = idx1.to(torch.int32).contiguous()
        xd = x[:nd] if x.stride(-1) == 1 else x[:nd].contiguous()
        _HDEC.layer(
            o, ssm_state, idx1, xd, a[:nd], b[:nd], self.A_log, self.dt_bias, core_attn_out[:nd].view(nd, -1)
        )
        _STAT["decode_calls"] += 1


QG.QwenGatedDeltaNetAttention._forward_core = _forward_core_hr
print(
    f"[MOLT-GDN-HR] patched QwenGatedDeltaNetAttention for head-wise ranks: {SPEC} | slot {RTMAX} rank-rows "
    f"(avg rank {sum(map(sum, RANKS)) / len(RANKS) / len(RANKS[0]):.2f})",
    flush=True,
)
