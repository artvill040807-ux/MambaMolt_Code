# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# _forward_core_molt is adapted from vLLM 0.32.0 (vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py) and
# modified: the dense recurrent state is replaced by MambaMolt's low-rank factors. See THIRD_PARTY.md.
"""vLLM 0.32 integration for the GDN layers of Qwen3.5, uniform rank."""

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
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as QG

from molt_gdn import GdnGroupDecoder

if os.environ.get("MOLT_HANDOFF", "2") == "0":  # exact SVD (slow, reference only)

    def topk_svd(X, k, **kw):
        Uf, Sf, Vh = torch.linalg.svd(X.float(), full_matrices=False)
        return (
            Uf[..., :k].transpose(-1, -2).contiguous(),
            Sf[..., :k].contiguous(),
            Vh[..., :k, :].contiguous(),
        )

else:
    from fast_handoff2 import topk_svd

K = int(os.environ.get("MOLT_RANK", "8"))
GROUP = int(os.environ.get("MOLT_GROUP", "6"))
OVERLAP = os.environ.get("MOLT_OVERLAP", "0") == "1"
MAXSEQS = int(os.environ.get("MOLT_MAX_SEQS", "256"))
assert 1 <= K <= 15 and GROUP >= 1
_STAT = {"handoff": 0, "decode_calls": 0, "prefill_calls": 0}

# 1. state shape
_orig_shape = MU.MambaStateShapeCalculator.gated_delta_net_state_shape.__func__


def _molt_shape(
    cls, tp_world_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel_size, num_spec=0
):
    assert num_spec == 0, "MambaMolt: speculative decode / MTP not supported"
    conv, temporal = _orig_shape(
        cls, tp_world_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel_size, num_spec
    )
    HV, V, Kd = temporal
    return conv, (HV * K * (V + Kd + 1),)


MU.MambaStateShapeCalculator.gated_delta_net_state_shape = classmethod(_molt_shape)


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


_GDEC = None
_ORD = {}


def _ordinal(self):
    global _GDEC
    if self.prefix not in _ORD:
        layers = [
            l
            for l in QG.get_forward_context().no_compile_layers.values()
            if isinstance(l, QG.QwenGatedDeltaNetAttention)
        ]
        layers.sort(key=lambda l: int(re.search(r"layers\.(\d+)\.", l.prefix).group(1)))
        for o, l in enumerate(layers):
            _ORD[l.prefix] = o
        if _GDEC is None:
            l0 = layers[0]
            _GDEC = GdnGroupDecoder(
                MAXSEQS,
                len(layers),
                G=GROUP,
                overlap=OVERLAP,
                k=K,
                H=l0.num_v_heads // l0.tp_size,
                P=l0.head_v_dim,
                N=l0.head_k_dim,
                NG=l0.num_k_heads // l0.tp_size,
            )
            print(
                f"[MOLT-GDN] group truncation: {len(layers)} GDN layers, HV={_GDEC.H} HK={_GDEC.HK} "
                f"V={_GDEC.P} K={_GDEC.N}, G<={GROUP} (MTARGET={_GDEC.mtarget}), overlap={OVERLAP}",
                flush=True,
            )
    return _ORD[self.prefix]


# 2. _forward_core (non-spec subset of 0.32)
def _forward_core_molt(self, mixed_qkv, b, a, core_attn_out):
    raw = QG.get_forward_context().attn_metadata
    md = raw.get(self.prefix) if isinstance(raw, dict) else None
    if md is None:  # vLLM profile run
        self._warmup_prefill_kernels(mixed_qkv, 0)
        return
    assert md.spec_sequence_masks is None, "MambaMolt: speculative decode not supported"
    conv_state = self.kv_cache[0] if QG.is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
    ssm_state = self.kv_cache[1]
    HV, HK = self.num_v_heads // self.tp_size, self.num_k_heads // self.tp_size
    U_all, S_all, V_all = _views(ssm_state, HV, self.head_v_dim, self.head_k_dim)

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
    nd = md.num_decodes  # decode rows first (1 token each), then prefill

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
        dense = torch.einsum("bhkp,bhk,bhkn->bhpn", U_all[ii].float(), S_all[ii].float(), V_all[ii].float())
        init = torch.where(has[:, None, None, None], dense, 0.0)
        _STAT["prefill_calls"] += 1
        o, last = self.chunk_gated_delta_rule(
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
        _handoff(last, ii, U_all, S_all, V_all)
        core_attn_out[nd:nat] = o.squeeze(0)

    if nd > 0:
        idx1 = idx_all[:nd] if idx_all.dim() == 1 else idx_all[:nd, 0]
        if idx1.dtype != torch.int32 or idx1.stride(0) != 1:
            idx1 = idx1.to(torch.int32).contiguous()
        xd = x[:nd] if x.stride(-1) == 1 else x[:nd].contiguous()
        o = _ordinal(self)
        _GDEC.layer(
            o, ssm_state, idx1, xd, a[:nd], b[:nd], self.A_log, self.dt_bias, core_attn_out[:nd].view(nd, -1)
        )
        _STAT["decode_calls"] += 1


QG.QwenGatedDeltaNetAttention._forward_core = _forward_core_molt


def stats():
    return dict(_STAT)


print(
    f"[MOLT-GDN] patched vLLM 0.32 QwenGatedDeltaNetAttention: rank {K}, group G={GROUP} overlap={OVERLAP}, "
    f"handoff v{os.environ.get('MOLT_HANDOFF', '2')}",
    flush=True,
)
