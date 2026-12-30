#!/bin/bash
# Figure 5: decode efficiency on one GPU (paper: RTX PRO 6000, 96 GB).
#   run.sh MODEL PANEL [METHOD] [2k|8k]     MODEL: nano | qwen | super     METHOD: dense dense16 r8 r4 r2 (nano) or all
#   run.sh MODEL summary                    print the finished numbers
#   a    state-update kernel time (side-stream overlap off), 2K
#   b    decode step at one batch for all methods (Nano 370, Qwen 560, Super 44), 2K and 8K
#   c    throughput at the batches of the figure, 2K and 8K. Requests that do not fit wait; the figure uses the number decoding at once
#   cap  maximum concurrency reported by vLLM, 2K and 8K
#   all  panels a, b and c
# Each point: 8 warm-up + 48 decode steps, prefill excluded, then 16 profiled steps for the kernel times. Needs an idle GPU.
# Paths as in scripts/final/run.sh (MODELS, RESULTS, VLLM_PY). DRY=1 prints the commands. Logs: results/fig5/<model>/<panel>/<length>/
set -u
source "$(dirname "$0")/methods.sh"

model=${1:-}
panel=${2:-}
method=${3:-all}
length=${4:-all}
if [ -z "$panel" ]; then
  sed -n '2,/^set -u/p' "$0" | grep '^#' | cut -c3-
  exit 1
fi
set_model $model || exit 1
OUT=$RESULTS_DIR/fig5/$model
DRY=${DRY:-}
FAILED=0

if [ $panel = summary ]; then
  exec $VLLM_PYTHON "$ROOT/scripts/fig5/summary.py" $OUT
fi
if [ $method != all ]; then
  case " $METHODS " in
    *" $method "*) METHODS=$method ;;
    *) echo "$model has no method $method ($METHODS)" >&2; exit 1 ;;
  esac
fi
lengths="2k 8k"
[ $length = all ] || lengths=$length

# Buffer slots of MambaMolt: the power of two that holds the batch
buffer_slots() {
  local slots=512
  [ $model = super ] && slots=64
  while [ $slots -lt $1 ]; do slots=$((slots * 2)); done
  echo $slots
}

require_idle_gpu() {
  if [ -n "$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU busy: timings need an idle GPU" >&2
    exit 1
  fi
}

# bench PANEL LENGTH METHOD NAME BATCHES OVERLAP
bench() {
  local panel=$1 length=$2 method=$3 name=$4 batches=$5 overlap=$6
  local dir=$OUT/$panel/$length tokens=2048 command
  [ $length = 8k ] && tokens=8192
  command="env $(method_env $model $method $overlap) IN_LEN=$tokens PROF=1 WARM=8 STEPS=48 PSTEPS=16"
  command="$command MOLT_MAX_SEQS=$(buffer_slots ${batches##*,}) OUTD=$dir BATCHES=$batches $VLLM_PYTHON bench_lat.py $CHECKPOINT $name"
  if [ -n "$DRY" ]; then
    echo "[serving] $command"
    return
  fi
  if [ -f $dir/$name.log ]; then
    echo "[skip] $dir/$name.log"
    return
  fi
  require_idle_gpu
  mkdir -p $dir
  echo "[run] fig5 $panel $model $length $name B=$batches"
  if (cd $ROOT/serving && $command) > $dir/$name.part 2>&1; then
    mv $dir/$name.part $dir/$name.log
    grep -aE '^\[DEC\]' $dir/$name.log | cut -c1-150
  else
    mv $dir/$name.part $dir/$name.fail
    echo "[FAIL] $dir/$name.fail"
    FAILED=1
  fi
}

panel_a() {
  local small largest largest_fp32 method batch
  case $model in
    nano) small=128,256 largest=944 largest_fp32=420 ;;
    qwen) small=128,256 largest=1446 largest_fp32=512 ;;
    super) small=16,32 largest=103 largest_fp32=44 ;;
  esac
  for method in $METHODS; do
    [ $method = dense ] && batch=$largest_fp32 || batch=$largest
    bench a 2k $method $method $small 0
    bench a 2k $method ${method}_max $batch 0
  done
}

panel_b() {
  local batch length method
  case $model in nano) batch=370 ;; qwen) batch=560 ;; super) batch=44 ;; esac
  for length in $lengths; do
    for method in $METHODS; do bench b $length $method $method $batch 1; done
  done
  # state part of the bars: overlap off, 2K
  for method in $METHODS; do
    case $method in r*) bench b 2k $method ${method}_state $batch 0 ;; esac
  done
}

# Batches of panel (c). Each word is one run.
batches_c() {
  local small=1,32,128,256,512
  [ $model = super ] && small=1,16,32,48,64
  case $model:$1:$2 in
    nano:*:dense) echo $small ;;
    nano:*:dense16) echo $small 1024 ;;
    nano:2k:r8) echo $small 1024,2048,3072 ;;
    nano:2k:r4) echo $small 1024,2048,3072,4096 ;;
    nano:2k:r2) echo $small 1024,2048,3072,4096 4181 ;;
    nano:8k:r8) echo $small 1024,1536 ;;
    nano:8k:*) echo $small 1024,1536,2048 ;;
    qwen:2k:dense) echo $small 640,768,899 ;;
    qwen:2k:dense16) echo $small 768,1024 1446 ;;
    qwen:2k:r8) echo $small 768,1024,2048 2741 ;;
    qwen:2k:r4) echo $small 768,1024,2048 2968 ;;
    qwen:8k:dense) echo $small 571 ;;
    qwen:8k:dense16) echo $small 745 765 ;;
    qwen:8k:r8) echo $small 745 768 985 ;;
    qwen:8k:r4) echo $small 745 768 1011 ;;
    super:*:dense) echo 1,16,32,48 54 ;;
    super:2k:dense16) echo $small,96 103 ;;
    super:2k:r8) echo $small,96 103 128,192,256,384,512 ;;
    super:2k:r4) echo $small,96 103 128,192,256,384,512,640 ;;
    super:8k:dense16) echo $small 90 ;;
    super:8k:r8) echo $small 90 96,128,192,256,320 ;;
    super:8k:r4) echo $small 90 96,128,192,256,320,352,384 ;;
  esac
}

panel_c() {
  local length method batches index
  for length in $lengths; do
    for method in $METHODS; do
      index=0
      for batches in $(batches_c $length $method); do
        index=$((index + 1))
        bench c $length $method ${method}_$index $batches 1
      done
    done
  done
}

# Raises max_num_seqs until it covers the concurrency that vLLM reports.
panel_cap() {
  local length method max_length slots log concurrency env
  for length in $lengths; do
    max_length=2296
    [ $length = 8k ] && max_length=8440
    for method in $METHODS; do
      env=$(method_env $model $method 1)
      slots=$(buffer_slots 1)
      if [ -n "$DRY" ]; then
        echo "[serving] env $env MAX_LEN=$max_length MAX_SEQS=<n> MOLT_MAX_SEQS=<n> $VLLM_PYTHON cap_probe.py $CHECKPOINT ${method}_$length"
        continue
      fi
      mkdir -p $OUT/cap
      while :; do
        require_idle_gpu
        log=$OUT/cap/${method}_${length}_$slots.log
        (cd $ROOT/serving && env $env MAX_LEN=$max_length MAX_SEQS=$slots MOLT_MAX_SEQS=$slots \
          $VLLM_PYTHON cap_probe.py $CHECKPOINT ${method}_$length) > $log 2>&1
        concurrency=$(grep -aoE 'Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+' $log | head -1 | awk '{printf "%d", $NF}')
        if [ -z "$concurrency" ]; then
          echo "[FAIL] $log"
          FAILED=1
          break
        fi
        if [ $concurrency -le $slots ]; then
          echo "[cap] $model $length $method $concurrency"
          break
        fi
        slots=$(buffer_slots $concurrency)
      done
    done
  done
}

case $panel in
  a | b | c | cap) panel_$panel ;;
  all) panel_a; panel_b; panel_c ;;
  *) echo "panel: a | b | c | cap | all | summary" >&2; exit 1 ;;
esac
exit $FAILED
