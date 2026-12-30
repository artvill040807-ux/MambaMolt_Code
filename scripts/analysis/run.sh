#!/bin/bash
# Analysis figures and tables (Sec. 3.2, Fig. 2/3/6/7, Table 5, App. A.1). CPU only, BF16 checkpoints from the Hub,
# WikiText-2 test, first 2,048 tokens (chunk 0). Every script writes its .npz into results/analysis/ (the working directory).
#   statemap : Nano 9B v2 final states (layers 0/13/25) -> state-map head pick; per-token writes of layer 13 (last 64 tokens)
#   spectrum : per-head singular values of the final state (Fig. 3a) for Nano, Nemotron-H 8B, H-Tiny, Qwen3.5 9B
#   compare  : singular values of weight matrices and KV-cache K/V for the same four models (Fig. 3a reference lines)
#   writes   : per-token writes of representative heads (Fig. 6: H-Tiny, Mamba2-2.7B; Fig. 7: Qwen3.5 9B incl. no-forget variant)
#   cause    : why the state is low-rank (Table 5, App. A.1): token-shared share of B_t / key, rank-1 energy, value side,
#              conv-bias ablation, source of the token-shared part
#   BLOCK=0 lets Nemotron models import their own modeling code (it needs mamba_ssm); BLOCK=1 hides GPU-only packages.
# usage: bash scripts/analysis/run.sh [statemap|spectrum|compare|writes|cause|all]     DRY=1 prints the commands only.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
R=${RESULTS:-$ROOT/results}; O=$R/analysis; PY=${HF_PY:-python}; A=$ROOT/analysis
NANO=nvidia/NVIDIA-Nemotron-Nano-9B-v2; NEMO=nvidia/Nemotron-H-8B-Reasoning-128K; NANO4=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
HTINY=ibm-granite/granite-4.0-h-tiny; MB2=AntonV/mamba2-2.7b-hf; Q9=Qwen/Qwen3.5-9B; Q4=Qwen/Qwen3.5-4B
run(){ local s=$1 log=$2; shift 2
  if [ -n "$DRY" ]; then echo "env CUDA_VISIBLE_DEVICES= T=2048 $* $PY $s.py"; return; fi
  mkdir -p $O; echo "[run] $s $*"; (cd $O && env CUDA_VISIBLE_DEVICES= T=2048 "$@" $PY $A/$s.py > $O/$log.log 2>&1) || echo "[FAIL] $O/$log.log"; }
statemap(){ run dump_nano_states_cpu nano_states MID=$NANO; run pick_state_map pick_state_map
            run dump_writes writes_L13 MID=$NANO LI=13 K=64; run cut_writes cut_writes; }
spectrum(){ run dump_spectrum spec_nano NAME=nano MID=$NANO BLOCK=0; run dump_spectrum spec_nemotronh8b NAME=nemotronh8b MID=$NEMO BLOCK=0
            run dump_spectrum spec_htiny NAME=htiny MID=$HTINY BLOCK=1; run dump_spectrum spec_qwen35_9b NAME=qwen35_9b MID=$Q9 BLOCK=1; }
compare(){ for x in "nano $NANO 0" "nemotronh8b $NEMO 0" "htiny $HTINY 1" "qwen35_9b $Q9 1"; do set -- $x
             run dump_compare cmp_$1 NAME=$1 MID=$2 BLOCK=$3 NT=12; done; }
writes(){ run pick_head pick_htiny MID=$HTINY BLOCK=1 NPICK=3 K=64; run pick_head pick_mamba2 MID=$MB2 BLOCK=1 NPICK=3 K=64
          run gdn_pick pick_qwen NAME=qwen35_9b MID=$Q9 BLOCK=1 NPICK=3 K=64; run gdn_nf nf_qwen NAME=qwen35_9b MID=$Q9 BLOCK=1 LAYER=19 HEAD=16; }
cause(){ for x in "nano $NANO 0" "nemotronh8b $NEMO 0" "nano4b $NANO4 0" "htiny $HTINY 1" "mamba2 $MB2 1"; do set -- $x
           run b_stuck3 b_stuck_$1 MID=$2 BLOCK=$3; run b_abl b_abl_$1 MID=$2 BLOCK=$3; run rank_cause rank_cause_$1 MID=$2 BLOCK=$3; done
         for x in "nano $NANO 0" "htiny $HTINY 1" "mamba2 $MB2 1"; do set -- $x
           run value_cause value_cause_$1 MID=$2 BLOCK=$3; run mean_source msrc_$1 MID=$2 BLOCK=$3; done
         run b_sub b_sub_htiny MID=$HTINY BLOCK=1; run b_sub b_sub_mamba2 MID=$MB2 BLOCK=1
         run qwen_k qwen_k_9b NAME=qwen35_9b MID=$Q9 BLOCK=1; run qwen_k qwen_k_4b NAME=qwen35_4b MID=$Q4 BLOCK=1
         run qwen_cause qwen_cause_9b NAME=qwen35_9b MID=$Q9 BLOCK=1; run qwen_sub qwen_sub_9b NAME=qwen35_9b MID=$Q9 BLOCK=1; }
case ${1:-all} in
  statemap|spectrum|compare|writes|cause) $1 ;;
  all) statemap; spectrum; compare; writes; cause ;;
  *) echo "usage: $0 [statemap|spectrum|compare|writes|cause|all]"; exit 1 ;;
esac
