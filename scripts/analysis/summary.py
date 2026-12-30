"""Prints the numbers of Sec. 3.2, Table 5 and App. A.1."""

import sys, glob, os, numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "results/analysis"
MAMBA = [
    ("Nano 9B v2", "NVIDIA-Nemotron-Nano-9B-v2"),
    ("Nemotron-H 8B", "Nemotron-H-8B-Reasoning-128K"),
    ("Nemotron-3-Nano 4B", "NVIDIA-Nemotron-3-Nano-4B-BF16"),
    ("Granite-4.0-H-Tiny", "granite-4.0-h-tiny"),
    ("Mamba2-2.7B", "mamba2-2.7b-hf"),
]


def load(name):
    p = os.path.join(D, name)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def rk(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


def spear(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rk(a[m]), rk(b[m]))[0, 1])


print("== rank_cause: median over heads | Spearman with state top-1")
COLS = ["real", "nodecay", "randkey", "randval", "neff", "wkey1", "wval1"]
for label, tag in MAMBA + [("Qwen3.5 9B", "qwen35_9b")]:
    Z = load(f"rank_cause_{tag}_T2048.npz")
    if Z is None:
        print(f"  {label:20s} missing")
        continue
    A = Z["ALL"]
    med = np.nanmedian(A, 0)
    print(
        f"  {label:20s} heads {len(A):5d} | top1 {med[0]:.3f} | no-decay {med[1]:.3f} | rand-key {med[2]:.3f} | rand-val {med[3]:.3f}"
        f" | N_eff {med[4]:.1f} | rho: -log N_eff {spear(-np.log(A[:, 4]), A[:, 0]):.2f} key {spear(A[:, 5], A[:, 0]):.2f} val {spear(A[:, 6], A[:, 0]):.2f}"
    )

print(
    "== b_stuck: token-shared share of B_t (median [range]) | state top-1 (median / min) | layers < 0.95 | corr"
)
S_all, T_all = [], []
for label, tag in MAMBA:
    Z = load(f"b_stuck_{tag}_T2048.npz")
    if Z is None:
        print(f"  {label:20s} missing")
        continue
    s, t = Z["share"], Z["top1"]
    S_all.append(s)
    T_all.append(t)
    print(
        f"  {label:20s} {np.median(s):.2f} [{s.min():.2f}-{s.max():.2f}] | {np.median(t):.4f} / {t.min():.3f} | {int((t < 0.95).sum())}/{len(t)}"
        f" | r {np.corrcoef(s, t)[0, 1]:.2f}"
    )
if S_all:
    s, t = np.concatenate(S_all), np.concatenate(T_all)
    print(f"  pooled over {len(s)} layers: Pearson r {np.corrcoef(s, t)[0, 1]:.2f}")

print("== b_abl: median over layers | orig | bias 0 | input mean 0 | both 0 | |mean conv(x)|/|bias|")
for label, tag in MAMBA:
    Z = load(f"b_abl_{tag}_T2048.npz")
    if Z is None:
        print(f"  {label:20s} missing")
        continue
    m = np.median(Z["R"], 0)
    print(f"  {label:20s} " + " | ".join(f"{x:.3f}" for x in m[:4]) + f" | {m[4]:.2f}")

print("== qwen_k: token-shared key share (median [range]) | state top-1 median | corr")
for label, tag in (("Qwen3.5 9B", "qwen35_9b"), ("Qwen3.5 4B", "qwen35_4b")):
    Z = load(f"qwen_k_{tag}_T2048.npz")
    if Z is None:
        print(f"  {label:20s} missing")
        continue
    s, t = Z["share"], Z["top1"]
    print(
        f"  {label:20s} {np.median(s):.2f} [{s.min():.2f}-{s.max():.2f}] | {np.median(t):.4f} | r {np.corrcoef(s, t)[0, 1]:.2f}"
    )
