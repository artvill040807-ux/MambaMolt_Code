"""Packs a fake-quantized Qwen3.5 checkpoint into NVFP4 (W4A16).

usage: quant_qwen_nvfp4.py SRC_FQ DST DETECT_JSON
"""

import os, sys, re, json, shutil, time, collections, torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.quantization import QuantizationConfig, preset_name_to_scheme
from compressed_tensors.quantization.utils.helpers import generate_gparam, calculate_qparams
from compressed_tensors.compressors.quantized_compressors.nvfp4_quantized import NVFP4PackedCompressor

src, dst, detf = sys.argv[1], sys.argv[2], sys.argv[3]
already = json.load(open(detf))
LIN = re.compile(
    r"^model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))\.weight$"
)
FUSE = [("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("in_proj_qkv", "in_proj_z")]
t0 = time.time()
dev = "cuda"
os.makedirs(dst, exist_ok=True)
scheme = preset_name_to_scheme("NVFP4A16", ["Linear"])
args = scheme.weights
comp = NVFP4PackedCompressor()
wmap = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
shards = sorted(set(wmap.values()))
targets = [k for k in wmap if LIN.match(k)]
notq = [k for k in targets if not already.get(k, False)]
assert not notq, f"linear layers whose fq values are not NVFP4 (packing would change them): {notq[:5]}"
amax = {}
for sh in shards:
    with safe_open(f"{src}/{sh}", "pt", device=dev) as f:
        for k in f.keys():
            if k in targets:
                amax[k] = f.get_tensor(k).float().abs().max()
grp = collections.defaultdict(list)
for k in amax:
    base, leaf = k.rsplit(".", 2)[0], k.split(".")[-2]
    for gi, g in enumerate(FUSE):
        if leaf in g:
            grp[(base, gi)].append(k)
for (base, gi), ks in grp.items():
    assert len(ks) == len(FUSE[gi]), (base, ks)
    m = torch.stack([amax[k] for k in ks]).max()
    for k in ks:
        amax[k] = m
print(f"[Q] targets {len(amax)}, shared-global-scale groups {len(grp)}", flush=True)
new_map, stat = {}, collections.defaultdict(lambda: [0, 0, 0.0])
for sh in shards:
    out = {}
    with safe_open(f"{src}/{sh}", "pt", device=dev) as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k in amax:
                W = t.float()
                gs = generate_gparam(-amax[k].reshape(1), amax[k].reshape(1))
                o, i = W.shape
                assert i % 16 == 0, (k, W.shape)
                scale, _ = calculate_qparams(
                    W.view(o, i // 16, 16).amin(-1), W.view(o, i // 16, 16).amax(-1), args, global_scale=gs
                )
                packed = comp.compress_weight(weight=W, scale=scale, global_scale=gs, quantization_args=args)[
                    "weight_packed"
                ]
                Wd = comp.decompress_weight(
                    {"weight_packed": packed, "weight_scale": scale, "weight_global_scale": gs}
                ).float()
                d = (Wd - W).abs()
                s = stat[k.split(".")[-2]]
                s[0] += W.numel()
                s[1] += int((d > 0).sum())
                s[2] = max(s[2], d.max().item() / W.abs().max().item())
                b = k[:-7]
                out[b + ".weight_packed"] = packed.cpu()
                out[b + ".weight_scale"] = scale.cpu()
                out[b + ".weight_global_scale"] = gs.cpu()
            else:
                out[k] = t.cpu()
    save_file(out, f"{dst}/{sh}", metadata={"format": "pt"})
    new_map.update({k: sh for k in out})
    print(f"[Q] wrote {sh} {time.time() - t0:.0f}s", flush=True)
for kind, (n, nd, mx) in sorted(stat.items()):
    print(
        f"[Q-CHECK] {kind}: {nd:,} of {n:,} elements differ from fq ({nd / n:.2e}), max diff / max {mx:.2e}",
        flush=True,
    )
idx = json.load(open(f"{src}/model.safetensors.index.json"))
idx["weight_map"] = new_map
json.dump(idx, open(f"{dst}/model.safetensors.index.json", "w"), indent=2)
ign = ["lm_head", "re:.*visual.*", "re:.*mtp.*", "re:.*linear_attn\\.in_proj_[ab]$", "re:.*in_proj_ba$"]
q = QuantizationConfig(
    config_groups={"group_0": scheme},
    quant_method="compressed-tensors",
    format="nvfp4-pack-quantized",
    quantization_status="compressed",
    ignore=ign,
)
cfg = json.load(open(f"{src}/config.json"))
cfg["quantization_config"] = q.model_dump(mode="json")
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=2)
for fn in os.listdir(src):
    p = f"{src}/{fn}"
    if (
        os.path.isfile(p)
        and not fn.endswith(".safetensors")
        and fn not in ("config.json", "model.safetensors.index.json")
    ):
        shutil.copy(p, dst)
print(f"[Q] done {time.time() - t0:.0f}s ignore={ign}", flush=True)
