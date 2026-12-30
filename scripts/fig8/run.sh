#!/bin/bash
# Figure 8 (Appendix A.2): Nemotron Nano 9B v2 with BF16 weights (no weight or KV quantization), Dense decoding as the reference.
#   run.sh a        subspace overlap with the rank-k basis 1-64 tokens earlier (harness/diag_stale.py): 4 WikiText-2 + 4 C4 sequences,
#                   anchors at tokens 512, 2048, 4096
#   run.sh b        relative state error over 8,192 decoded tokens (harness/diag_cmp.py), one WikiText-2 and one C4 sequence: MambaMolt at
#                   uniform rank 4 with the final factor storage and with all factors in FP16, and a fixed rank-4 basis from token 128
#                   ROWS adds others, e.g. ROWS=uni4.sr,uni4.sigma (the single-change rows of the factor-storage ablation)
#   run.sh summary  print the numbers
# HF_PY, RESULTS as in scripts/final/run.sh. T=1024 gives a quick check. DRY=1 prints the commands.
set -u; ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); R=${RESULTS:-$ROOT/results}; O=$R/fig8; HPY=${HF_PY:-python}; DRY=${DRY:-}; T=${T:-8192}
for v in $(env | grep -oE '^(MOLT|HR)_[A-Z0-9_]*'); do unset $v; done; unset MOLT WQ KVQ FACT_DTYPE S_DTYPE
SW="MOLT_GROUP=6 MOLT_OVERLAP=1 MOLT_MAMBA_WARPS=1 HR_K3C=1 HR_K3G=1 HR_QB_GRP=16 HR_GMAX_M=196608 HR_PSPLIT=1 MOLT_GS2=4 MOLT_K3_NOGS=1 MOLT_ZROW=1 MOLT_ZROW_TOL=0.0000019073486328125 MOLT_ZROW_V=1"
go(){ local log=$1; shift; [ -n "$DRY" ] && { echo "[harness] $*"; return; }; mkdir -p $O; [ -f $log ] && { echo "[skip] $log"; return; }; echo "[run] $log"
  if ( cd $ROOT/harness && "$@" ) > $log.part 2>&1; then mv $log.part $log; grep -aE '^\[CMP\]  ' $log; else mv $log.part ${log%.log}.fail; echo "[FAIL] ${log%.log}.fail"; exit 1; fi; }
a(){ go $O/stale.log env OMP_NUM_THREADS=4 MODEL=nvidia/NVIDIA-Nemotron-Nano-9B-v2 GRAPH=0 NSEQ=4 ANCHORS=512,2048,4096 MAXAGE=64 OUT=$O/stale.npz $HPY diag_stale.py; }
b(){ local n=cmp${ROWS:+_$(echo $ROWS | tr ',' '_')}_$T; go $O/$n.log env OMP_NUM_THREADS=4 $SW MODEL=nvidia/NVIDIA-Nemotron-Nano-9B-v2 RESULTS=$R T=$T ${ROWS:+ROWS=$ROWS} OUT=$O/$n.npz $HPY -u diag_cmp.py; }
case ${1:-} in a) a;; b) b;; all) a; b;; summary) $HPY "$ROOT/scripts/fig8/summary.py" $O;; *) sed -n '2,10p' "$0" | cut -c3-; exit 1;; esac
