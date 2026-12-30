"""NVFP4 fake quantization of the weights and INT4 fake quantization of the KV cache.

env: WQ=nvfp4|none, KVQ=4|0, KV_ROT=1|0
"""

import os, math, torch

WQ, KVQ, KV_ROT = (
    os.environ.get("WQ", "none"),
    int(os.environ.get("KVQ", "0")),
    os.environ.get("KV_ROT", "1") == "1",
)
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_MIDS = (_GRID[1:] + _GRID[:-1]) / 2
EXCLUDE = ("embed", "lm_head", "conv1d", "router", "norm")


@torch.no_grad()
def qdq_nvfp4(w, block=16):
    shape, dt = w.shape, w.dtype
    x = w.float().reshape(-1, shape[-1])
    pad = (-x.shape[1]) % block
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    x = x.reshape(-1, block)
    gscale = (x.abs().max() / (448.0 * 6.0)).clamp_min(1e-12)  # FP32 tensor scale
    bscale = ((x.abs().amax(1, keepdim=True) / 6.0) / gscale).clamp(max=448.0)
    bscale = bscale.to(torch.float8_e4m3fn).float()  # FP8 E4M3 block scale
    s = torch.where(bscale > 0, bscale * gscale, torch.ones_like(bscale))
    y = x / s
    a = y.abs().clamp(max=6.0)
    q = _GRID.to(x.device)[torch.bucketize(a, _MIDS.to(x.device))] * torch.sign(y)
    out = (q * s).reshape(-1, shape[-1] + pad)[:, : shape[-1]]
    return out.reshape(shape).to(dt)


@torch.no_grad()
def quantize_weights(model):
    n_t, n_p = 0, 0
    for name, p in model.named_parameters():
        if p.dim() < 2 or any(e in name.lower() for e in EXCLUDE):
            continue
        p.data.copy_(qdq_nvfp4(p.data))
        n_t += 1
        n_p += p.numel()
    print(f"[WQ] NVFP4 fake-quant: {n_t} tensors, {n_p/1e9:.2f}B params (excluded: {EXCLUDE})", flush=True)


_H = {}


def _had(n, dev):
    if (n, dev) not in _H:
        H = torch.ones(1, 1, device=dev)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        _H[(n, dev)] = H / math.sqrt(n)
    return _H[(n, dev)]


@torch.no_grad()
def qdq_kv(x, bits=4):
    D = x.shape[-1]
    xf = x.float()
    rot = KV_ROT and (D & (D - 1)) == 0
    if rot:
        xf = xf @ _had(D, x.device)
    qmax = 2 ** (bits - 1) - 1
    s = (xf.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-8)
    xf = (xf / s).round().clamp(-qmax - 1, qmax) * s
    if rot:
        xf = xf @ _had(D, x.device).T
    return xf.to(x.dtype)


def patch_kv_cache():
    import transformers.cache_utils as CU

    hit = []
    for nm in dir(CU):
        cls = getattr(CU, nm)
        if not (isinstance(cls, type) and "update" in vars(cls)) or "Linear" in nm or "Mamba" in nm:
            continue
        if not any(k in nm for k in ("DynamicLayer", "SlidingWindowLayer", "StaticLayer")):
            continue
        orig = cls.update

        def upd(self, key_states, value_states, *a, _orig=orig, **k):
            return _orig(self, qdq_kv(key_states, KVQ), qdq_kv(value_states, KVQ), *a, **k)

        cls.update = upd
        hit.append(nm)
    print(f"[KVQ] INT{KVQ} per-token/head (rot={KV_ROT}) patched: {hit}", flush=True)


def apply(model):
    if WQ == "nvfp4":
        quantize_weights(model)
    if KVQ:
        patch_kv_cache()
    if WQ == "none" and not KVQ:
        print("[QB] backbone BF16 (no W/KV quant)", flush=True)
