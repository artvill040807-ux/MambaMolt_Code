"""Writes an NVFP4 (W4A16) checkpoint from the safetensors files of a Mamba-2 hybrid."""

import os, sys, re, json, shutil, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.quantization import QuantizationConfig, preset_name_to_scheme
from compressed_tensors.quantization.utils.helpers import generate_gparam, calculate_qparams
from compressed_tensors.compressors.quantized_compressors.nvfp4_quantized import NVFP4PackedCompressor

TARGET = re.compile(r"\.(in_proj|out_proj|q_proj|k_proj|v_proj|o_proj|up_proj|down_proj)\.weight$")
QKV = re.compile(r"^(.*)\.(q_proj|k_proj|v_proj)\.weight$")


def quantize_one(W, amax, args, comp):
    """W [out, in] -> packed 4-bit weights, block scales, global scale"""
    W = W.float()
    gs = generate_gparam(-amax.reshape(1), amax.reshape(1))
    out, inn = W.shape
    assert inn % 16 == 0, (out, inn)
    Wg = W.view(out, inn // 16, 16)
    scale, _ = calculate_qparams(Wg.amin(-1), Wg.amax(-1), args, global_scale=gs)
    packed = comp.compress_weight(weight=W, scale=scale, global_scale=gs, quantization_args=args)[
        "weight_packed"
    ]
    return packed, scale, gs, W


def main(src, dst, check=True):
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(dst, exist_ok=True)
    scheme = preset_name_to_scheme("NVFP4A16", ["Linear"])
    args = scheme.weights
    comp = NVFP4PackedCompressor()

    idx_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
    else:
        with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}
    shards = sorted(set(wmap.values()))

    # pass 1: amax of every target weight; q/k/v share the max of the three
    amax = {}
    for sh in shards:
        with safe_open(os.path.join(src, sh), "pt", device=dev) as f:
            for k in f.keys():
                if TARGET.search(k):
                    amax[k] = f.get_tensor(k).float().abs().max()
    groups = {}
    for k in amax:
        m = QKV.match(k)
        if m:
            groups.setdefault(m.group(1), []).append(k)
    for ks in groups.values():
        shared = torch.stack([amax[k] for k in ks]).max()
        for k in ks:
            amax[k] = shared
    kinds = {}
    for k in amax:
        kinds[TARGET.search(k).group(1)] = kinds.get(TARGET.search(k).group(1), 0) + 1
    print(
        f"[Q] target linear weights {len(amax)}: {kinds} | qkv groups sharing global scale {len(groups)}",
        flush=True,
    )

    # pass 2: quantize + write shards
    new_map, errs = {}, []
    for sh in shards:
        out = {}
        with safe_open(os.path.join(src, sh), "pt", device=dev) as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in amax:
                    packed, scale, gs, W = quantize_one(t, amax[k], args, comp)
                    base = k[: -len(".weight")]
                    out[base + ".weight_packed"] = packed.cpu()
                    out[base + ".weight_scale"] = scale.cpu()
                    out[base + ".weight_global_scale"] = gs.cpu()
                    if check and len(errs) < 6:
                        Wd = comp.decompress_weight(
                            {"weight_packed": packed, "weight_scale": scale, "weight_global_scale": gs}
                        ).float()
                        errs.append((k, ((Wd - W).norm() / W.norm()).item()))
                else:
                    out[k] = t.cpu()
        save_file(out, os.path.join(dst, sh), metadata={"format": "pt"})
        for k in out:
            new_map[k] = sh
        print(f"[Q] wrote {sh} ({len(out)} tensors) {time.time() - t0:.0f}s", flush=True)
    for k, e in errs:
        print(f"[Q] dequant rel err {e:.3e}  {k}", flush=True)

    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))
        idx["weight_map"] = new_map
        json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)

    qcfg = QuantizationConfig(
        config_groups={"group_0": scheme},
        quant_method="compressed-tensors",
        format="nvfp4-pack-quantized",
        quantization_status="compressed",
        ignore=["lm_head"],
    )
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["quantization_config"] = qcfg.model_dump(mode="json")
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)

    for fn in os.listdir(src):  # tokenizer, remote code, chat template, generation config
        p = os.path.join(src, fn)
        if (
            os.path.isfile(p)
            and not fn.endswith(".safetensors")
            and fn not in ("config.json", "model.safetensors.index.json")
            and not os.path.exists(os.path.join(dst, fn))
        ):
            shutil.copy(p, dst)
    q = cfg["quantization_config"]
    print(
        "[Q] format:",
        q.get("format"),
        "| ignore:",
        q.get("ignore"),
        "| weights:",
        {
            kk: q["config_groups"]["group_0"]["weights"][kk]
            for kk in ("num_bits", "type", "strategy", "group_size")
        },
        flush=True,
    )
    print(f"[Q] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
