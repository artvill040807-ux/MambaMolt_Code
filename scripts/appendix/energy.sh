#!/bin/bash
# Appendix B.4 ("Why a loss-based score"): state energy vs. the loss score on Nemotron Nano 9B v2.
#   alloc : energy-based allocations at mean rank 4 (relative / absolute discarded energy, candidates {1,2,4,8,15})
#           -> results/abl_energy_v2/nano_alloc_energy_b4.json; their PPL rows are run by scripts/appendix/hrc.sh alloc
#   gain  : share of the loss-score gain captured by the top 20% of heads under each criterion (90.3 / 55.7 / 43.7%)
#           and Spearman correlations (0.82 / 0.51); the loss score comes from the HRC calibration scores (lg16_seq.npz)
#   summary: recomputes the gain numbers from a saved CSV without a GPU.
#   Energies are taken from the Dense decode state of the BF16 model (no weight or KV quantization),
#   16 Pile sequences x 512 tokens, every 32 tokens.
# usage: bash scripts/appendix/energy.sh [alloc|gain|summary|all]     DRY=1 prints the commands only.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
R=${RESULTS:-$ROOT/results}; PY=${HF_PY:-python}
ALLOC=$R/abl_energy_v2/nano_alloc_energy_b4.json; CSV=$R/energy_vs_loss/nano_r1to15_pile.csv
SCORES=${SCORES:-$R/robust_cap/nano9b_it/lg16_seq.npz}; [ -f "$SCORES" ] || SCORES=$R/calib/nano9b_it/lg16_seq.npz
EG="MODEL=nvidia/NVIDIA-Nemotron-Nano-9B-v2 CGS2=0 REORTHO=0 PREFILL_Q=0 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True"
UN="-u WQ -u KVQ -u DENSE_FP16 -u FACT_DTYPE -u S_DTYPE"
run(){ local out=$1; shift
  if [ -n "$DRY" ]; then echo "env $UN $EG $*"; return; fi
  [ -f "$out" ] && { echo "[skip] $out"; return; }
  mkdir -p "$(dirname "$out")"; (cd "$ROOT/harness" && env $UN $EG "$@" > "${out%.*}.log" 2>&1) || echo "[FAIL] ${out%.*}.log"
  grep -aE "^\[EN2\] energy|^\[EG\]|^  " "${out%.*}.log" | grep -v token; }
alloc(){ run $ALLOC SHED_REF=$R/sweep/shed_nano9b_it.json#shed4 $PY energy_alloc.py $ALLOC; }
gain(){ run $CSV $PY energy_vs_loss.py $SCORES $CSV; }
summary(){ (cd "$ROOT/harness" && ENERGY_CSV=$CSV $PY energy_vs_loss.py $SCORES /tmp/energy_vs_loss_check.csv); }
case ${1:-all} in
  alloc) alloc ;; gain) gain ;; summary) summary ;;
  all) alloc; gain ;;
  *) echo "usage: $0 [alloc|gain|summary|all]"; exit 1 ;;
esac
