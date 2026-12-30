# Perplexity (Tables 1, 10 and 11). Sourced by run.sh.

run_perplexity() {
  local row=$1 column=$2 data=wiki length=2048
  case $column in c4*) data=c4 ;; esac
  case $column in
    *20k) length=20480 ;;
    8k) length=8192 ;;
  esac
  case $model in
    qwen | qwen4b) perplexity_qwen ;;
    gdn) perplexity_gdn ;;
    *) if [ $length = 20480 ]; then perplexity_long; else perplexity_short; fi ;;
  esac
}

# The functions below read row, column, data and length from run_perplexity.

perplexity_qwen() {
  local chunks=0 rank=${row#r} alloc args
  [ $length = 20480 ] && chunks=16
  args=(--model $(checkpoint $model) --data $data --seqlen $length --max_chunks $chunks --batch 16 --out $OUT/${row}_$column)
  if [ $row = dense ]; then
    run_cell ${row}_$column serving 'QPPL-DONE' KVQ=1 $QWEN_EVAL \
      $VLLM_PYTHON -u qwen_ppl.py --methods dense "${args[@]}"
  else
    alloc=$(allocation $model $row)
    run_cell ${row}_$column serving 'QPPL-DONE' $(final_switches $model) MOLT_HR=$alloc KVQ=1 $QWEN_EVAL \
      $VLLM_PYTHON -u qwen_ppl_final.py --methods b${rank}S --alloc ${alloc%/b$rank/*} "${args[@]}"
  fi
}

perplexity_gdn() {
  local out=$OUT/${row}_$column.json
  if [ $row = dense ]; then
    run_cell ${row}_$column gdn_pure RESULT \
      $HF_PYTHON -u gdn_ppl.py --model $(hub_id gdn) --methods dense --seqlen 2048 --data $data --out $out
  else
    run_cell ${row}_$column gdn_pure RESULT $(final_switches gdn) \
      $HF_PYTHON -u gdn_final.py gdn_ppl_hr.py --model $(hub_id gdn) --seqlen 2048 --data $data --batch 16 \
      --names $row --alloc "$(allocation gdn $row)" --out $out
  fi
}

# Mamba-2 models, sequences of 20,480 tokens
perplexity_long() {
  local args=(--data $data --seq 20481 --max_streams 16 --batch 16 --out $OUT/${row}_$column.pt)
  if [ $row = dense ]; then
    run_cell ${row}_$column harness 'PPL@1K' $HF_EVAL HR_FUSED=1 DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u granite_long_decode.py --method dense "${args[@]}"
  else
    run_cell ${row}_$column harness 'PPL@1K' $(final_switches $model) $HF_EVAL DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u final_kernel.py granite_long_decode.py --method "rankfin:$(allocation $model $row)" "${args[@]}"
  fi
}

# Mamba-2 models, sequences of 2,048 or 8,192 tokens
perplexity_short() {
  local batch=80 args
  [ $length = 8192 ] && batch=40
  [ $model$row = htinydense ] && batch=32
  args=(--data $data --limit 0 --batch $batch --out $OUT/${row}_$column)
  [ $group = table11 ] && args+=(--seqlen $length)
  if [ $row != dense ]; then
    run_cell ${row}_$column harness '^\[RESULT\]' $(final_switches $model) $HF_EVAL DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u final_kernel.py ha_eval_kernel.py --names "rankfin:$(allocation $model $row)" "${args[@]}"
  elif [ $group = table11 ]; then
    run_cell ${row}_$column harness '^\[RESULT\]' $HF_EVAL HR_FUSED=1 DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u ha_eval_kernel.py --names dense "${args[@]}"
  else
    run_cell ${row}_$column harness '^\[RESULT\]' $HF_EVAL HR_FUSED=1 MODEL=$(hub_id $model) \
      $HF_PYTHON -u dense_prec.py --modes fp32 "${args[@]}"
  fi
}
