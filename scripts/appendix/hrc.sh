#!/bin/bash
# Appendix B.4 (rank allocation) and D.3 (overlap, prefill, workspace): Nemotron Nano 9B v2, NVFP4 weights + INT4 KV, final kernels.
#   hrc.sh alloc      perplexity of the relative and absolute discarded-energy allocations at mean rank 4, WikiText-2 2K and 8K,
#                     with HRC and Dense at 8K (their 2K values: run.sh table1 nano all wiki2k)
#   hrc.sh cap_ppl    rank cap 8, 11, 12, 13, 14, WikiText-2 2K (cap 15 is r4 in table1); CAPS="8 11" runs a part
#   hrc.sh cap_lat    decode latency of Dense and caps 8, 11-15 at batch 1, 64, 256; three interleaved runs (RUNS), medians
#   hrc.sh overlap    decode latency with and without side-stream overlap: r4+HRC and uniform rank 4 before stabilization
#   hrc.sh prefill    completion time of a 2K prefill at batch 1, 8, 32; six runs each, the first is dropped
#   hrc.sh workspace  working memory of the decoder for 4,096 requests
#   hrc.sh all        everything above
# Paths as in scripts/final/run.sh. DRY=1 prints the commands. Latencies need an idle GPU. Logs: results/appendix/
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RESULTS_DIR=${RESULTS:-$ROOT/results}
OUT=$RESULTS_DIR/appendix
HF_PYTHON=${HF_PY:-python}
VLLM_PYTHON=${VLLM_PY:-python}
DRY=${DRY:-}
FAILED=0

for name in $(env | grep -oE '^(MOLT|HR|PILOT|FIN)_[A-Z0-9_]*'); do unset $name; done
unset MOLT T4_ROW TAU_TEST DENSE_FP16 FACT_DTYPE S_DTYPE
export HF_HUB_DISABLE_XET=1 TQDM_MININTERVAL=10

CHECKPOINT=${MODELS:-$ROOT/models}/NVIDIA-Nemotron-Nano-9B-v2-NVFP4A16
HRC4=$RESULTS_DIR/sweep/shed_nano9b_it.json#shed4
UNIFORM4=$RESULTS_DIR/sweep/uni_nano9b_it.json#uni4
CAP_ALLOC=$RESULTS_DIR/cap_sweep/nano_cap_alloc.json
ENERGY_ALLOC=$RESULTS_DIR/abl_energy_v2/nano_alloc_energy_b4.json

STABILIZE="MOLT_GS2=4 MOLT_K3_NOGS=1 MOLT_ZROW=1 MOLT_ZROW_TOL=0.0000019073486328125 MOLT_ZROW_V=1"
STORE="MOLT_S32=1 MOLT_SR=1 MOLT_SR_SEED=${SR_SEED:-0}"
KERNEL="MOLT=1 VLLM_USE_V2_MODEL_RUNNER=0 MOLT_GROUP=6 MOLT_MAMBA_WARPS=1 HR_K3C=1 HR_K3G=1 HR_QB_GRP=16 HR_GMAX_M=196608"
FINAL="$KERNEL HR_PSPLIT=1 $STABILIZE $STORE"
DENSE="MOLT=0 VLLM_USE_V2_MODEL_RUNNER=0 SSM_DTYPE=float32"
HF_EVAL="MODEL=nvidia/NVIDIA-Nemotron-Nano-9B-v2 CGS2=0 REORTHO=0 PREFILL_Q=0 WQ=nvfp4 KVQ=4 DENSE_FP16=0"
HF_EVAL="$HF_EVAL OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True"

# run_cell NAME FOLDER SUCCESS_PATTERN [VAR=value ...] COMMAND ...
run_cell() {
  local name=$1 folder=$2 pattern=$3 file=$OUT/$1
  shift 3
  if [ -n "$DRY" ]; then
    echo "[$folder] env $*"
    return
  fi
  mkdir -p "$(dirname $file)"
  if [ -f $file.log ]; then
    echo "[skip] $file.log"
    return
  fi
  echo "[run] $name"
  if (cd $ROOT/$folder && env "$@") > $file.part 2>&1 && grep -aqE "$pattern" $file.part; then
    mv $file.part $file.log
    grep -aE "$pattern" $file.log | tail -n 3 | cut -c1-200
  else
    mv $file.part $file.fail
    echo "[FAIL] $file.fail"
    FAILED=1
  fi
}

require_idle_gpu() {
  [ -n "$DRY" ] && return
  if [ -n "$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU busy: timings need an idle GPU" >&2
    exit 1
  fi
}

# ---------------------------------------------------------------- perplexity: NAME ALLOCATION

perplexity_2k() {
  run_cell ppl/$1_2k harness '^\[RESULT\]' $FINAL MOLT_OVERLAP=1 $HF_EVAL \
    $HF_PYTHON -u final_kernel.py ha_eval_kernel.py --names "rankfin:$2" --data wiki --limit 0 --batch 80 --out $OUT/ppl/$1_2k
}

perplexity_8k() {
  local args=(--data wiki --seq 8193 --max_streams 8 --batch 8 --out $OUT/ppl/$1_8k.pt)
  if [ $1 = dense ]; then
    run_cell ppl/dense_8k harness 'PPL@1K' $HF_EVAL HR_FUSED=1 \
      $HF_PYTHON -u granite_long_decode.py --method dense "${args[@]}"
  else
    run_cell ppl/$1_8k harness 'PPL@1K' $FINAL MOLT_OVERLAP=1 $HF_EVAL \
      $HF_PYTHON -u final_kernel.py granite_long_decode.py --method "rankfin:$2" "${args[@]}"
  fi
}

alloc() {
  local kind
  for kind in rel abs; do
    perplexity_2k energy_$kind "$ENERGY_ALLOC#energy_${kind}_b4"
    perplexity_8k energy_$kind "$ENERGY_ALLOC#energy_${kind}_b4"
  done
  perplexity_8k dense
  perplexity_8k hrc "$HRC4"
}

cap_ppl() {
  local cap
  for cap in ${CAPS:-8 11 12 13 14}; do perplexity_2k cap$cap "$CAP_ALLOC#c$cap"; done
}

# ---------------------------------------------------------------- latency: FOLDER CONFIG ...

latency() {
  local folder=$1 run config switches
  shift
  for run in $(seq ${RUNS:-3}); do
    for config in "$@"; do
      require_idle_gpu
      case $config in
        dense) switches=$DENSE ;;
        cap*) switches="$FINAL MOLT_OVERLAP=1 HR_WARP_MIN_N=10 MOLT_HR=$CAP_ALLOC#c${config#cap} SSM_DTYPE=float16" ;;
        hrc_*) switches="$FINAL MOLT_OVERLAP=${config#hrc_} HR_WARP_MIN_N=10 MOLT_HR=$HRC4 SSM_DTYPE=float16" ;;
        uniform_*) switches="$KERNEL MOLT_OVERLAP=${config#uniform_} HR_PSPLIT=0 HR_WARP_MIN_N=99 MOLT_HR=$UNIFORM4 SSM_DTYPE=float16" ;;
      esac
      run_cell $folder/${config}_run$run serving 'decode ms/step' $switches KV_DTYPE=int4_per_token_head GPU_UTIL=0.80 \
        BATCHES=1,64,256 MOLT_MAX_SEQS=256 $VLLM_PYTHON bench_v32.py $CHECKPOINT
    done
  done
  [ -n "$DRY" ] || $VLLM_PYTHON "$ROOT/scripts/appendix/latency.py" $OUT/$folder "$@"
}

cap_lat() { latency cap_lat dense cap8 cap11 cap12 cap13 cap14 cap15; }
overlap() { latency overlap hrc_1 hrc_0 uniform_1 uniform_0; }

prefill() {
  local config switches
  local batches=1,1,1,1,1,1,8,8,8,8,8,8,32,32,32,32,32,32
  for config in dense r4; do
    require_idle_gpu
    switches=$DENSE
    [ $config = r4 ] && switches="$FINAL MOLT_OVERLAP=1 HR_WARP_MIN_N=10 SSM_DTYPE=float16 MOLT_MAX_SEQS=32 MOLT_HR=$HRC4"
    run_cell prefill/$config serving '^\[DEC\]' $switches KV_DTYPE=int4_per_token_head GPU_UTIL=0.90 MAX_BT=16384 \
      IN_LEN=2048 WARM=1 STEPS=1 UNIQUE_REQ_IDS=1 OUTD=$OUT/prefill BATCHES=$batches $VLLM_PYTHON bench_lat.py $CHECKPOINT $config
  done
  [ -n "$DRY" ] || $VLLM_PYTHON "$ROOT/scripts/appendix/latency.py" $OUT/prefill
}

workspace() {
  run_cell workspace serving '^\[WS\]' $FINAL MOLT_OVERLAP=1 HR_WARP_MIN_N=10 MOLT_HR=$HRC4 $VLLM_PYTHON workspace.py
}

case ${1:-} in
  alloc | cap_ppl | cap_lat | overlap | prefill | workspace) $1 ;;
  all) alloc; cap_ppl; cap_lat; overlap; prefill; workspace ;;
  *) sed -n '2,/^set -u/p' "$0" | grep '^#' | cut -c3-; exit 1 ;;
esac
exit $FAILED
