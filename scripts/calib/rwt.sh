#!/bin/bash
# RWT calibration file of Mamba-2 2.7B (671 MB, not shipped). Needed by the r8, r4 and uN rows of tables 11 and 16.
# usage: bash scripts/calib/rwt.sh mamba2        writes results/rwt/mamba2.pt (DRY=1 prints the command)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); R=${RESULTS:-$ROOT/results}; M=${MODELS:-$ROOT/models}
[ "${1:-}" = mamba2 ] || { echo "usage: $0 mamba2"; exit 1; }
C="env MODEL=$M/mamba2-2.7b-hf HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 PYTORCH_ALLOC_CONF=expandable_segments:True ${HF_PY:-python} -u rwt_calib_mamba.py $R/rwt/mamba2.pt"
[ -n "${DRY:-}" ] && { echo "$C"; exit; }
[ -f $R/rwt/mamba2.pt ] && { echo "[skip] $R/rwt/mamba2.pt"; exit; }
cd $ROOT/harness && $C
