# Ablation (Table 4) and zeroing threshold (App. B.3). Sourced by run.sh.
# Each row of Table 4 adds one step. Rows before 'hrc' use a uniform rank (nano 4, qwen 8).
# Columns: 20k, 2k, 8k = perplexity; kl = KL from Dense on the 20k texts; kl_aime = KL on AIME 2026 solutions (App. D.2); latency.

ALL_OFF="HR_PSPLIT=0 MOLT_ZROW=0 MOLT_ZROW_V=0 MOLT_GS2=0 MOLT_K3_NOGS=0 MOLT_S32=0 MOLT_SR=0"
FIXED_BASIS_DIR=$RESULTS_DIR/abl_build_20261106
# Dense logits of the kl column: about 70 GiB (nano) or 133 GiB (qwen). One file per run, unless KL_KEEP=1 keeps it for later runs.
KL_FILE=${KL_DIR:-/dev/shm}/mambamolt_kl_$model
[ -n "${KL_KEEP:-}$DRY" ] || KL_FILE+=_$$
KL_DENSE=

no_cell() { [ $asked = all ] || echo "[none] $table $model $1: ${2:-not a cell of the paper}"; }

run_ablation() {
  local row=$1 column=$2 uniform hrc switches= alloc= pattern hook=()
  case $row in
    fullsvd | spec | parallel) no_cell "$row $column"; return 0 ;;   # latency only
    final) [ $model = qwen ] || { no_cell "$row $column"; return 0; } ;;
  esac
  case $column in
    kl) ablation_kl_wiki; return ;;
    kl_aime) ablation_kl_aime $row; return ;;
  esac
  pattern='RESULT|PPL@1K'
  [ $model = qwen ] && pattern=QPPL-DONE
  ablation_row
}

# Perplexity run of one row. Reads row, column, pattern and hook (a script that wraps the perplexity script).
ablation_row() {
  if [ $model = nano ]; then
    uniform=$(allocation nano u4) hrc=$(allocation nano r4)
  else
    uniform=$(allocation qwen u8) hrc=$(allocation qwen r8)
  fi
  case $row in
    online) switches="$ALL_OFF T4_ROW=on" alloc=$uniform ;;
    fusion) switches="$ALL_OFF T4_ROW=fu" alloc=$uniform ;;
    stab) switches="MOLT_S32=0 MOLT_SR=0 T4_ROW=st" alloc=$uniform ;;
    store) switches="T4_ROW=sr" alloc=$uniform ;;
    hrc) switches="T4_ROW=sr" alloc=$hrc ;;
    final) switches="T4_ROW=rwt" alloc=$hrc ;;
  esac
  ablation_ppl_$model
}

# KL(Dense || row) per token on the texts of the 20k column. The Dense run stores its logits in KL_FILE for the other rows;
# run.sh deletes the file at the end. KL_LEN=128 is a quick check on short texts.
ablation_kl_wiki() {
  local target=$row tokens=${KL_LEN:-20480}
  [ $row = dense ] && return 0
  [ $model = qwen ] && tokens=$((tokens - 1))
  if [ -z "$KL_DENSE" ] && [ ! -f $OUT/${target}_kl.log ] && [ ! -f $KL_FILE ]; then
    KL_DENSE=started
    [ -n "$DRY" ] || rm -f $OUT/dense_kl.log
    row=dense
    hook=("KL_MODE=dense")
    kl_cell
  fi
  if [ -z "$DRY" ] && [ ! -f $OUT/${target}_kl.log ] && [ ! -f $KL_FILE ]; then
    echo "[FAIL] $target kl: no Dense logits (see $OUT/dense_kl.fail)"
    FAILED=1
    return
  fi
  row=$target
  hook=("KL_MODE=row")
  kl_cell
}

kl_cell() {
  pattern='^\[KL\]'
  hook+=("KL_MODEL=$model" "KL_ROW=$row" "KL_FILE=$KL_FILE" KL_TEXTS=14 "KL_TOKENS=$tokens" "KL_OUT=$OUT/${row}_kl_tokens.pt")
  ablation_row
}

remove_kl_file() { [ -n "${KL_KEEP:-}" ] || rm -f $KL_FILE $KL_FILE.part $KL_FILE.tokens; }

# The two functions below read row, column, switches, alloc, pattern and hook. With hook set, kl_record.py runs the same script.

ablation_ppl_nano() {
  local settings="$HF_EVAL MODEL=$(hub_id nano)" option=--method args record=
  [ ${#hook[@]} = 0 ] || record=kl_record.py
  case $column in
    2k)
      settings+=" PILOT_CHUNKS=32 PILOT_SEQLEN=2048"
      option=--methods
      args=(granite_ppl_sweep.py --data wiki --seqlen 2048 --batch 32 --out $OUT/${row}_$column)
      ;;
    8k) args=(granite_long_decode.py --data wiki --seq 8193 --max_streams 8 --batch 8 --out $OUT/${row}_$column.pt) ;;
    20k) args=(granite_long_decode.py --data wiki --seq 20481 --max_streams 16 --batch 16 --out $OUT/${row}_$column.pt) ;;
    kl)
      args=(granite_long_decode.py --data wiki --seq $((tokens + 1)) --max_streams 16 --batch 16 --out $OUT/${row}_$column.pt)
      [ -n "${KL_LEN:-}" ] && args+=(--max_streams 14)
      ;;
  esac
  case $row in
    dense)
      run_cell ${row}_$column harness "$pattern" "${hook[@]}" $settings DENSE_FP16=0 \
        $HF_PYTHON -u $record abl_run.py "${args[@]}" $option dense ;;
    dense16)
      run_cell ${row}_$column harness "$pattern" "${hook[@]}" $settings DENSE_FP16=1 \
        $HF_PYTHON -u $record abl_run.py "${args[@]}" $option dense ;;
    fixed)      # fix4: basis of rank 10, which uses the memory of rank 4
      run_cell ${row}_$column harness "$pattern" "${hook[@]}" $settings DENSE_FP16=0 GL=1 OVERLAP=0 HR_FUSED=0 POST_READOUT=1 \
        FIX_BASIS=$FIXED_BASIS_DIR/nano9b_it/fix_basis.pt \
        $HF_PYTHON -u $record abl_run.py "${args[@]}" $option fix4 ;;
    *)
      run_cell ${row}_$column harness "$pattern" "${hook[@]}" $(final_switches nano) $switches $settings DENSE_FP16=0 \
        $HF_PYTHON -u $record final_kernel.py "${args[@]}" $option "rankfin:$alloc" ;;
  esac
}

ablation_ppl_qwen() {
  local args folder=$QWEN_ALLOC record=
  [ ${#hook[@]} = 0 ] || record=../harness/kl_record.py
  case $column in
    2k) args=(--seqlen 2048 --max_chunks 32 --batch 16) ;;
    8k) args=(--seqlen 8192 --max_chunks 8 --batch 8) ;;
    20k) args=(--seqlen 20480 --max_chunks 16 --batch 16) ;;
    kl)
      args=(--seqlen $((tokens + 1)) --max_chunks 16 --batch 16)
      [ -n "${KL_LEN:-}" ] && args+=(--max_chunks 14)
      ;;
  esac
  args+=(--model $(checkpoint qwen) --data wiki --out $OUT/${row}_$column)
  [ "$alloc" = "$(allocation qwen u8)" ] && folder=$RESULTS_DIR/qwen_final2/uni
  case $row in
    dense)
      run_cell ${row}_$column serving "$pattern" "${hook[@]}" KVQ=1 $QWEN_EVAL \
        $VLLM_PYTHON -u $record qwen_ppl.py --methods dense "${args[@]}" ;;
    dense16)
      run_cell ${row}_$column serving "$pattern" "${hook[@]}" KVQ=1 $QWEN_EVAL \
        $VLLM_PYTHON -u $record qwen_ppl.py --methods exact16 "${args[@]}" ;;
    fixed)
      run_cell ${row}_$column serving "$pattern" "${hook[@]}" KVQ=1 $QWEN_EVAL QENG=torch \
        QFIX_BASIS=$FIXED_BASIS_DIR/qwen35_it/fix_basis.pt \
        $VLLM_PYTHON -u $record qwen_ppl.py --methods fix16 "${args[@]}" ;;
    final)
      run_cell ${row}_$column serving "$pattern" "${hook[@]}" $(final_switches qwen) $switches KVQ=1 $QWEN_EVAL \
        $VLLM_PYTHON -u $record qwen_ppl_final.py --methods b8S --alloc $folder "${args[@]}" ;;
    *)
      run_cell ${row}_$column serving "$pattern" -u MOLT_METRIC "${hook[@]}" $(qwen_switches_without_rwt) $switches KVQ=1 $QWEN_EVAL \
        $VLLM_PYTHON -u $record qwen_ppl_final.py --methods b8S --alloc $folder "${args[@]}" ;;
  esac
}

# KL from Dense on four AIME 2026 solutions written by the Dense model, BF16 weights (App. D.2)
# The texts are not in the repository (copyright): without them the column stops with a message; in a run of all columns it is left out.
ablation_kl_aime() {
  local row=$1 settings rwt= texts=$RESULTS_DIR/kl_texts/$model.json
  if [ -z "$DRY" ] && [ ! -f $texts ]; then
    [ -n "${KL_TEXTS_NOTE:-}" ] || echo "[STOP] kl_aime: $texts not found. The AIME 2026 texts are not included (copyright)." \
      "Make them from Dense solutions; the file format is in the README, section \"Table 4\"." >&2
    KL_TEXTS_NOTE=shown
    [ "$columns" = kl_aime ] && exit 1
    FAILED=1
    return 0
  fi
  case $row in
    dense) return 0 ;;
    final) rwt=MOLT_METRIC=$(rwt_file qwen_bf16) ;;
  esac
  settings="HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8 PYTORCH_ALLOC_CONF=expandable_segments:True"
  settings+=" RESULTS=$RESULTS_DIR SR_SEED=${SR_SEED:-0} ${KL_LEN:+KL_LEN=$KL_LEN}"
  if [ $model = nano ]; then
    run_cell ${row}_kl_aime harness '^\[KL\]' $(final_switches nano) $settings MODEL=$(hub_id nano) \
      $HF_PYTHON -u ablation_kl.py nano $row $OUT/${row}_kl_aime.pt
  else
    run_cell ${row}_kl_aime harness '^\[KL\]' HR_K3G=1 HR_K3C=1 HR_QB_GRP=1 $STABILIZE $rwt $settings MODEL=$MODELS_DIR/Qwen3.5-9B \
      $VLLM_PYTHON -u ablation_kl.py qwen $row $OUT/${row}_kl_aime.pt
  fi
}

# Decode ms/step at batch 1, 64, 256. Three interleaved runs (LATENCY_RUNS); summary.py takes the median. Needs an idle GPU.
# 'parallel' is "w/ parallel core SVD"; it is the final row of nano. The final row of qwen adds RWT.
run_latency() {
  local row=$1 repeat=$2 switches uniform hrc base special plain stable final group tuned=
  [ $model$row = nanofinal ] && row=parallel
  base="MOLT=1 SSM_DTYPE=float16 MOLT_GROUP=6 HR_K23=0 HR_SKIP= HR_NOWAIT=0"
  if [ $model = nano ]; then
    base+=" MOLT_MAMBA_WARPS=1"
    special="HR_K3C=1 HR_K3G=1 HR_GMAX_M=196608 HR_PSPLIT=1 MOLT_OVERLAP=1"
    group=16 plain= stable= final=
    tuned=VLLM_TUNED_CONFIG_FOLDER=$RESULTS_DIR/ssm_tuned      # launch settings of the Dense kernel (README, Notes)
    uniform=$(allocation nano u4) hrc=$(allocation nano r4)
  else
    base+=" HR_SWEEPS=6 MOLT_GDN_WARPS=1"
    special="HR_K3C=1 HR_K3G=1 MOLT_OVERLAP=1"
    group=1 plain=MOLT_MOD=molt_gdn_hr32 stable=MOLT_MOD=molt_gdn_hrf32
    final="MOLT_MOD=molt_gdn_hrpf32 MOLT_METRIC=$(rwt_file qwen)"
    uniform=$(allocation qwen u8) hrc=$(allocation qwen r8)
  fi
  case $row in
    # estimated rows: only the parts are timed, summary.py adds them to dense16
    online)
      if [ $model = nano ]; then
        run_cell online_latency_run$repeat kernels '^\[PART\] incr B=256' $HF_PYTHON -u update_parts.py dense,incr 1,64,256
      else
        run_cell online_latency_dense_run$repeat kernels '^\[PART\] dense B=256' $VLLM_PYTHON -u update_parts_gdn.py dense 1,64,256
        run_cell online_latency_run$repeat kernels '^\[PART\] incr B=256' $HF_PYTHON -u update_parts_gdn.py incr 1,64,256
      fi
      return ;;
    fullsvd)
      if [ $model = qwen ]; then
        [ $repeat = 1 ] && no_cell "fullsvd latency" "not part of this release"
        return 0
      fi
      run_cell fullsvd_latency_run$repeat kernels '^\[PART\] full B=1 ' $HF_PYTHON -u update_parts.py full 1
      [ $repeat = 1 ] && run_cell fullsvd_latency_large kernels '^\[PART\] full B=256' $HF_PYTHON -u update_parts.py full 64,256 1 1
      return ;;
    dense) switches="MOLT=0 SSM_DTYPE=float32 $tuned" ;;
    dense16) switches="MOLT=0 SSM_DTYPE=float16 $tuned" ;;
    fusion) switches="$base $plain MOLT_OVERLAP=0 HR_WARP_MIN_N=99 HR_K3C=0 HR_K3G=0 MOLT_HR=$uniform" ;;
    spec) switches="$base $plain $special HR_PSPLIT=0 HR_WARP_MIN_N=99 MOLT_HR=$uniform" ;;
    stab) switches="$base $stable $special HR_WARP_MIN_N=99 $STABILIZE MOLT_HR=$uniform" ;;
    store) switches="$base $stable $special HR_WARP_MIN_N=99 $STABILIZE $STORE MOLT_HR=$uniform" ;;
    hrc) switches="$base $stable $special HR_WARP_MIN_N=99 $STABILIZE $STORE MOLT_HR=$hrc" ;;
    parallel) switches="$base $stable $special HR_WARP_MIN_N=10 $STABILIZE $STORE MOLT_HR=$hrc" ;;
    final) switches="$base $final $special HR_WARP_MIN_N=10 $STABILIZE $STORE MOLT_HR=$hrc" ;;
    fixed) [ $repeat = 1 ] && no_cell "fixed latency"; return 0 ;;
  esac
  run_cell ${row}_latency_run$repeat serving 'decode ms/step' HR_QB_GRP=$group VLLM_USE_V2_MODEL_RUNNER=0 \
    KV_DTYPE=int4_per_token_head TQDM_MININTERVAL=10 BATCHES=1,64,256 MOLT_MAX_SEQS=256 GPU_UTIL=0.80 $switches \
    $VLLM_PYTHON bench_v32.py $MODELS_DIR/$([ $model = nano ] && echo NVIDIA-Nemotron-Nano-9B-v2 || echo Qwen3.5-9B)-NVFP4A16
}

# Mean rank 4 with HRC, without the second Gram-Schmidt pass; qwen without RWT
run_threshold() {
  local row=$1 switches="MOLT_GS2=0 MOLT_K3_NOGS=0 HR_PSPLIT=0 TAU_TEST=1" tolerance
  if [ $row = none ]; then
    switches+=" MOLT_ZROW=0 MOLT_ZROW_V=0"
  else
    tolerance=$(python3 -c "print(format(2.0 ** -${row#t}, '.30f'))")
    switches+=" MOLT_ZROW=1 MOLT_ZROW_V=1 MOLT_ZROW_TOL=$tolerance"
  fi
  if [ $model = qwen ]; then
    run_cell $row serving QPPL-DONE $(qwen_switches_without_rwt) $switches T4_ROW=sr KVQ=1 $QWEN_EVAL \
      $VLLM_PYTHON -u qwen_ppl_final.py --model $(checkpoint qwen) --alloc $QWEN_ALLOC --methods b4S \
      --data wiki --seqlen 8192 --max_chunks 8 --batch 8 --out $OUT/$row
  else
    run_cell $row harness 'PPL@1K' $(final_switches $model) $switches $HF_EVAL DENSE_FP16=0 MODEL=$(hub_id $model) \
      $HF_PYTHON -u final_kernel.py granite_long_decode.py --method "rankfin:$(allocation $model r4)" \
      --data pile --seq 2049 --max_streams 16 --batch 16 --out $OUT/$row.pt
  fi
}
