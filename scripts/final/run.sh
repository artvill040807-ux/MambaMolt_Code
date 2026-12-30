#!/bin/bash
# One entry point for every table of the paper.
#   run.sh TABLE MODEL ROW [COLUMN]      ROW and COLUMN may be 'all'.  Example: run.sh table1 nano r4 wiki2k
#   run.sh TABLE summary                 print the finished numbers
#
# table1 | table10            nano qwen | nemotron htiny          rows ROWS     columns wiki2k c4_2k wiki20k c4_20k         perplexity
# table2 | table13-15        nano nemotron qwen                  rows ROWS     columns 16k 32k 64k                        RULER
# table3 | table17-19        nano nemotron qwen                  rows ROWS     columns math500 gpqa minerva aime25        reasoning
# table4                     nano qwen                           rows T4       columns 20k (perplexity; also 2k 8k), kl, kl_aime, latency  ablation
# threshold                  nano nemotron qwen                  rows none t10 t12 t14 t16 t19 t20 (tN = 2^-N)            zeroing threshold (App. B.3)
# table11                    nano4b qwen4b mamba2 gdn            rows ROWS     columns 2k 8k c4_2k (mamba2, gdn: 2k c4_2k)         more models
# table16                    mamba2 gdn                          rows dense r8 r4 u64 u32 u16 u8 u4                       RULER 2K, pure SSMs
# aime26                     nano qwen                           rows dense r8 r4 (qwen: dense r8)                       AIME 2026, unquantized (BF16)
#   ROWS  dense | r8 r4 r2 = MambaMolt with HRC at mean rank 8, 4, 2          uN = uniform rank N
#   T4    dense dense16 fixed online fusion stab store hrc final(qwen: + RWT)   latency only: fullsvd(nano) spec parallel(= final of nano)
#
# MambaMolt = FP32 Sigma + stochastic rounding of U and V + HRC; RWT is on for qwen, qwen4b, mamba2 and gdn.
# HF_PY, VLLM_PY: Python of each environment. MODELS, RESULTS, RULER_DATA: folders. SR_SEED: rounding seed (0).
# KL_DIR, KL_KEEP, KL_LEN: Dense logits and quick check of the kl column (README). LATENCY_RUNS: timing runs (3, as in the paper).
# DRY=1 prints the environment and the command. Finished runs are skipped. Logs: results/<table>/<model>/<row>_<column>.log
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

usage() {
  sed -n '2,/^set -u/p' "$HERE/run.sh" | grep '^#' | cut -c3-
  exit 1
}

table=${1:-}
model=${2:-}
row=${3:-}
column=${4:-all}
[ -n "$model" ] || usage

for part in common perplexity ruler reasoning ablation; do
  source "$HERE/lib/$part.sh"
done

# Tables that share one experiment also share one result folder.
case $table in
  table10) group=table1 ;;
  table13 | table14 | table15) group=table2 ;;
  table17 | table18 | table19) group=table3 ;;
  *) group=$table ;;
esac
OUT=$RESULTS_DIR/$group/$model

if [ "$model" = summary ]; then
  exec $VLLM_PYTHON "$HERE/summary.py" "$RESULTS_DIR/$group" $group
fi

rows="dense r8 r4 r2"
columns=-
case $group in
  table1)
    run=run_perplexity
    models="nano qwen nemotron htiny"
    columns="wiki2k c4_2k wiki20k c4_20k"
    ;;
  table2)
    run=run_ruler
    models="nano nemotron qwen"
    columns="16k 32k 64k"
    ;;
  table3)
    run=run_reasoning
    models="nano nemotron qwen"
    columns="math500 gpqa minerva aime25"
    ;;
  table4)
    run=run_ablation
    models="nano qwen"
    rows="dense dense16 fixed fullsvd online fusion spec stab store hrc parallel final"
    columns="20k 2k 8k kl kl_aime latency"
    ;;
  threshold)
    run=run_threshold
    models="nano nemotron qwen"
    rows="none t10 t12 t14 t16 t19 t20"
    ;;
  table11)
    run=run_perplexity
    models="nano4b qwen4b mamba2 gdn"
    columns="2k 8k c4_2k"
    case $model in mamba2 | gdn) columns="2k c4_2k" ;; esac
    ;;
  table16)
    run=run_ruler_2k
    models="mamba2 gdn"
    rows="dense r8 r4 u64 u32 u16 u8 u4"
    ;;
  aime26)
    run=run_reasoning
    models="nano qwen"
    rows="dense r8 r4"
    [ $model = qwen ] && rows="dense r8"
    columns=aime26
    ;;
  *) usage ;;
esac

contains() { case " $1 " in *" $2 "*) return 0 ;; esac; return 1; }
contains "$models" $model || die "$table has no model $model"
[ -n "$row" ] || usage
asked=$row
if [ $row != all ]; then
  contains "$rows" $row || die "$table has no row $row (rows: $rows)"
  rows=$row
fi
if [ $column != all ]; then
  contains "$columns" $column || die "$table has no column $column (columns: $columns)"
  columns=$column
fi

for column in $columns; do
  [ $table$column$DRY = table4kl ] && trap remove_kl_file EXIT
  if [ $column = latency ]; then
    for repeat in $(seq ${LATENCY_RUNS:-3}); do
      for row in $rows; do run_latency $row $repeat; done
    done
  else
    for row in $rows; do $run $row $column; done
  fi
done
exit $FAILED
