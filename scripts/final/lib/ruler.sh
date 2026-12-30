# RULER (Tables 2 and 13-15) and RULER at 2K on pure SSMs (Table 16). Sourced by run.sh.

run_ruler() {
  local row=$1 column=$2 data system args
  if [ $model = qwen ]; then
    ruler_qwen $row $column
    return
  fi
  case $model in
    nano) data=nano9b system=/no_think ;;
    nemotron) data=nemotron8b system="{'reasoning': False}" ;;
  esac
  [ $column = 16k ] || data=${data}_$column
  args=(--chat --system "$system" --data $RULER_DIR/$data --limit 50 --out $OUT/${row}_$column.json)
  if [ $row = dense ]; then
    run_cell ${row}_$column harness '^\[DONE\]' $HF_EVAL HR_FUSED=1 DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u granite_ruler.py --method dense "${args[@]}"
  else
    run_cell ${row}_$column harness '^\[DONE\]' $(final_switches $model) $HF_EVAL DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u final_kernel.py granite_ruler.py --method "rankfin:$(allocation $model $row)" "${args[@]}"
  fi
}

ruler_qwen() {
  local row=$1 column=$2 max_length batch switches="VLLM_USE_V2_MODEL_RUNNER=0"
  case $column in
    16k) max_length=17408 batch=64 ;;
    32k) max_length=33792 batch=32 ;;
    64k) max_length=66560 batch=16 ;;
  esac
  [ $row = dense ] || switches="$(final_switches qwen) MOLT_HR=$(allocation qwen $row)"
  run_cell ${row}_$column serving '^\[DONE\]' \
    HF_HUB_DISABLE_XET=1 KV_DTYPE=int4_per_token_head MAXLEN=$max_length MAXB=$batch GPU_UTIL=0.85 $switches \
    $VLLM_PYTHON -u qwen_ruler_vllm.py --model $(checkpoint qwen) --data $RULER_DIR/qwen3_$column --limit 50 \
    --tag ${row}_$column --out $OUT
}

run_ruler_2k() {
  local row=$1 tasks=niah_single_1,niah_single_2,niah_multikey_1 args big=
  if [ $model = gdn ]; then
    if [ $row = dense ]; then
      run_cell $row gdn_pure 'DONE' $HF_PYTHON -u gdn_ruler.py $(hub_id gdn) $RULER_DIR/gdn_2k 50 $OUT $tasks dense
    else
      run_cell $row gdn_pure 'DONE' $(final_switches gdn) \
        $HF_PYTHON -u gdn_final.py gdn_ruler_hr.py $(hub_id gdn) $RULER_DIR/gdn_2k 50 $OUT $tasks "$row=$(allocation gdn $row)"
    fi
    return
  fi
  args=(--tasks $tasks --data $RULER_DIR/mamba2_2k --limit 50 --out $OUT/$row.json)
  if [ $row = dense ]; then
    run_cell $row harness '^\[DONE\]' $HF_EVAL DENSE_FP16=0 MODEL=$(hub_id mamba2) \
      $HF_PYTHON -u granite_ruler.py --method dense "${args[@]}"
  else
    [ ${row#[ru]} -gt 15 ] && big=FIN_BIG=1       # the kernels stop at rank 15; larger ranks run in PyTorch
    run_cell $row harness '^\[DONE\]' $(final_switches mamba2) $big $HF_EVAL DENSE_FP16=0 MODEL=$(hub_id mamba2) \
      $HF_PYTHON -u final_kernel.py granite_ruler.py --method "rankfin:$(allocation mamba2 $row)" "${args[@]}"
  fi
}
