#!/bin/bash
# HRC calibration (Algorithm 1): per-head loss scores on Pile (400 x 512 tokens) -> norm-median aggregation ->
# per-layer allocation with candidate ranks {1, 2, 4, 8, 15} at mean rank 4 and 8 (harness/robust_alloc.py).
# The new allocation goes to results/calib/<model>/norm-median/b4|b8/alloc_layer_cap15.json (shipped files are not
# overwritten) and is compared head by head with the allocation used in the paper's tables.
# usage: bash scripts/calib/run.sh <nemotron8b_r|nano9b_it|htiny_it|nano4b|mamba2|qwen35_it|qwen4b|gdn> [scores|alloc|compare|all]
#   SEQS=800 collects 800 sequences instead (Appendix B.4 sample-size check) into results/calib/<model>_n800;
#   the compare step then reports agreement with the 400-sequence allocation used in the paper.
#   Uniform allocations (all heads at rank 4 or 8) only copy a shape; see scripts/calib/uniform.py.
#   DRY=1 prints the commands only.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
M=${MODELS:-$ROOT/models}; R=${RESULTS:-$ROOT/results}
HPY=${HF_PY:-python}; QPY=${VLLM_PY:-python}
m=${1:-}; step=${2:-all}; SEQS=${SEQS:-400}; O=$R/calib/$m; [ "$SEQS" != 400 ] && O=${O}_n$SEQS
HE="CGS2=0 REORTHO=0 PREFILL_Q=0 HF_HUB_DISABLE_XET=1 WQ=nvfp4 KVQ=4 OMP_NUM_THREADS=4 HR_FUSED=1 PYTORCH_ALLOC_CONF=expandable_segments:True LG_FAST=1"
QENV="QCHUNK=0 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True"
case $m in
  nemotron8b_r) K=mamba; MD=nvidia/Nemotron-H-8B-Reasoning-128K; RK=1,2,4,8,11,12,13,14,15; REF4="$R/cap_sweep/nemotron8b_r/alloc.json#c15"; REF8="$R/sweep/shed_nemotron8b_r.json#shed8" ;;
  nano9b_it)    K=mamba; MD=nvidia/NVIDIA-Nemotron-Nano-9B-v2; RK=1,2,4,8,11,12,13,14,15; REF4="$R/sweep/shed_nano9b_it.json#shed4"; REF8="$R/sweep/shed_nano9b_it.json#shed8" ;;
  htiny_it)     K=mamba; MD=ibm-granite/granite-4.0-h-tiny; RK=1,2,4,8,11,12,13,14,15; REF4="$R/cap15_v1/htiny_it/alloc.json#b4_c15"; REF8="$R/cap15_v1/htiny_it/alloc.json#b8_c15" ;;
  nano4b)       K=mamba; MD=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16; RK=1,2,4,8,15; C=$R/small3/calib/nano4b/norm-median ;;
  mamba2)       K=mamba; MD=$M/mamba2-2.7b-hf; RK=1,2,4,8,15; C=$R/small3/calib/mamba2/norm-median ;;
  qwen35_it)    K=qwen; MD=$M/Qwen3.5-9B-NVFP4fq; BS=4; C=$R/calib400/qwen35_it/c15/norm-median ;;
  qwen4b)       K=qwen; MD=$M/Qwen3.5-4B-NVFP4fq; BS=8; C=$R/small3/calib/qwen4b/c15/norm-median ;;
  gdn)          K=gdn; MD=m-a-p/1.3B-100B-GatedDeltaNet-pure; C=$R/gdn_shed/c15/norm-median ;;
  *) echo "usage: $0 <nemotron8b_r|nano9b_it|htiny_it|nano4b|mamba2|qwen35_it|qwen4b|gdn> [scores|alloc|compare|all]"; exit 1 ;;
esac
[ -n "$C" ] && { REF4=$C/b4/alloc_layer_cap15.json; REF8=$C/b8/alloc_layer_cap15.json; }
run(){ if [ -n "$DRY" ]; then echo "$*"; else mkdir -p $O; "$@"; fi; }
scores(){ [ -z "$DRY" ] && [ -f $O/lg16_seq.npz ] && { echo "[skip] $O/lg16_seq.npz"; return; }
  case $K in
    mamba) cd "$ROOT/harness"; run env $HE MODEL=$MD $HPY -u ha_lossgrad16.py --seqs $SEQS --seqlen 512 --batch 8 --ranks $RK --out $O/lg16.npz ;;
    qwen)  cd "$ROOT/serving"; run env $QENV $QPY -u qwen_lossgrad16.py --model $MD --out $O/lg16.npz --seqs $SEQS --seqlen 512 --batch $BS --ranks 1,2,4,8,15 ;;
    gdn)   cd "$ROOT/gdn_pure"; run $HPY -u gdn_lossgrad16.py --model $MD --seqs $SEQS --batch 8 --out $O/lg16.npz ;;
  esac; }
alloc(){ cd "$ROOT/harness"; run $HPY robust_alloc.py $O/lg16_seq.npz 15 $O; }
compare(){ [ -n "$DRY" ] && { echo "compare $O/norm-median/b4|b8 with $REF4 | $REF8"; return; }
  $HPY - "$O" "$REF4" "$REF8" <<'PY'
import json, sys
O, refs = sys.argv[1], sys.argv[2:]
flat = lambda x: [v for y in (x.values() if isinstance(x, dict) else x) for v in flat(y)] if isinstance(x, (dict, list)) else [x]
def load(spec):
    p, _, k = spec.partition("#"); d = json.load(open(p)); return flat(d[k] if k else d[next(iter(d))])
for b, ref in zip((4, 8), refs):
    new, old = load(f"{O}/norm-median/b{b}/alloc_layer_cap15.json"), load(ref)
    same = sum(x == y for x, y in zip(new, old)) / len(old) if len(new) == len(old) else float("nan")
    print(f"b{b}: new mean {sum(new)/len(new):.2f} max {max(new)} | paper allocation {ref} | heads identical {100*same:.1f}% ({len(old)} heads)")
PY
}
case $step in scores) scores ;; alloc) alloc ;; compare) compare ;; all) scores; alloc; compare ;; *) echo "unknown step $step"; exit 1 ;; esac
