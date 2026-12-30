# Reasoning (Tables 3 and 17-19) and AIME 2026. Sourced by run.sh.
# Three seeds, AIME 2025 eight. Answers cut at the length limit count as wrong (summary.py).
# NSAMP, SAMP0: number of seeds and first seed. LIMIT: number of problems.

run_reasoning() {
  local row=$1 task=$2 seeds=3 seed
  case $task in
    aime25) seeds=8 ;;
    aime26) seeds=4; [ $model = nano ] && seeds=8 ;;
  esac
  # Qwen at mean rank 4 and 2 writes long answers. One seed at a time keeps vLLM from preempting requests.
  if [ $group = table3 ] && { [ $model$row = qwenr4 ] || [ $model$row = qwenr2 ]; }; then
    if [ -z "${NSAMP:-}" ]; then
      for seed in $(seq 0 $((seeds - 1))); do
        reasoning_cell $row $task ${row}_${task}_s$seed 1 $seed
      done
      return
    elif [ $NSAMP = 1 ]; then
      reasoning_cell $row $task ${row}_${task}_s${SAMP0:-0} 1 ${SAMP0:-0}
      return
    fi
  fi
  reasoning_cell $row $task ${row}_$task ${NSAMP:-$seeds} ${SAMP0:-0}
}

# reasoning_cell ROW TASK NAME SEEDS FIRST_SEED
reasoning_cell() {
  local row=$1 task=$2 name=$3 seeds=$4 first=$5 key path switches json
  local settings
  case $model in
    nano) key=nano9b_it ;;
    nemotron) key=nemotron8b_r ;;
    qwen) key=qwen35_it ;;
  esac
  settings=(MKEY=$key KV_DTYPE=int4_per_token_head MAXB=256 TQDM_MININTERVAL=30 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
  case $model in
    nano) settings+=(PSTYLE=nemo GPQA_STYLE=boxed M500_SYS=/think MAXNEW=65536 GPU_UTIL=0.80) ;;
    nemotron) settings+=(PSTYLE=nemo GPQA_STYLE=boxed "M500_SYS={'reasoning': True}" MAXNEW=32768 GPU_UTIL=0.85) ;;
    qwen) settings+=(M500_SYS=none TEMP=1.0 TOP_P=0.95 TOP_K=20 MIN_P=0 PRES_PEN=1.5 MAXNEW=65536 GPU_UTIL=0.80) ;;
  esac
  path=$(checkpoint $model)
  switches="MOLT=0 VLLM_USE_V2_MODEL_RUNNER=0"
  [ $row = dense ] || switches="$(final_switches $model) MOLT_HR=$(allocation $model $row)"
  [ $group = aime26 ] && use_bf16_model

  [ -n "$DRY" ] || mkdir -p $ROOT/serving/logs
  run_cell $name serving '^\[DONE\]' "${settings[@]}" $switches NSAMP=$seeds SAMP0=$first ${LIMIT:+LIMIT=$LIMIT} \
    $VLLM_PYTHON -u reason_vllm.py $path $task final_${model}_$row
  json=$ROOT/serving/logs/reason_final_${model}_${row}_$task.json
  [ -n "$DRY" ] || [ ! -f $json ] || mv $json $OUT/$name.json
}

# AIME 2026: unquantized model, with the allocation and RWT calibrated on it. Changes the variables of reasoning_cell.
use_bf16_model() {
  if [ $model = nano ]; then
    path=$MODELS_DIR/NVIDIA-Nemotron-Nano-9B-v2
    settings+=(KV_DTYPE=auto MAXNEW=81920 GPU_UTIL=0.85 MAXB=32)
    [ $row = dense ] || switches+=" MOLT_HR=$RESULTS_DIR/bf16/alloc_nano.json#shed${row#r}"
  else
    path=$MODELS_DIR/Qwen3.5-9B
    settings+=(KV_DTYPE=auto MAXNEW=81920 GPU_UTIL=0.85 MAXB=20)
    [ $row = dense ] || switches+=" MOLT_HR=$RESULTS_DIR/bf16/alloc_qwen.json#f15_lg16_b8L_c15_d0 MOLT_METRIC=$(rwt_file qwen_bf16)"
  fi
}
