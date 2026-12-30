# Paths, models, rank allocations and kernel switches shared by all tables. Sourced by run.sh.

RESULTS_DIR=${RESULTS:-$ROOT/results}
MODELS_DIR=${MODELS:-$ROOT/models}
RULER_DIR=${RULER_DATA:-$ROOT/data/ruler}
HF_PYTHON=${HF_PY:-python}
VLLM_PYTHON=${VLLM_PY:-python}
DRY=${DRY:-}
FAILED=0

die() {
  echo "run.sh: $*" >&2
  exit 1
}

# Every switch is set below, so settings left in the calling shell are dropped.
for name in $(env | grep -oE '^(MOLT|HR|RB|FIN|GDN|PILOT)_[A-Z0-9_]*'); do unset $name; done
unset MOLT T4_ROW TAU_TEST FACT_DTYPE S_DTYPE SWEEPS DENSE_FP16 DECODE_NO_ROT DECODE_FP_SSD LG_FAST KVQ WQ GL OVERLAP
unset VLLM_TUNED_CONFIG_FOLDER POST_READOUT FIX_BASIS QFIX_BASIS QPOST TEMP TOP_P TOP_K MIN_P PRES_PEN LIMIT_ MODEL
export HF_HUB_DISABLE_XET=1

# ---------------------------------------------------------------- models

hub_id() {
  case $1 in
    nano) echo nvidia/NVIDIA-Nemotron-Nano-9B-v2 ;;
    nemotron) echo nvidia/Nemotron-H-8B-Reasoning-128K ;;
    htiny) echo ibm-granite/granite-4.0-h-tiny ;;
    nano4b) echo nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 ;;
    mamba2) echo $MODELS_DIR/mamba2-2.7b-hf ;;
    gdn) echo m-a-p/1.3B-100B-GatedDeltaNet-pure ;;
  esac
}

# 4-bit checkpoints for vLLM
checkpoint() {
  case $1 in
    nano) echo $MODELS_DIR/NVIDIA-Nemotron-Nano-9B-v2-NVFP4A16 ;;
    nemotron) echo $MODELS_DIR/Nemotron-H-8B-Reasoning-128K-NVFP4A16 ;;
    qwen) echo $MODELS_DIR/Qwen3.5-9B-NVFP4fq ;;
    qwen4b) echo $MODELS_DIR/Qwen3.5-4B-NVFP4fq ;;
  esac
}

# ---------------------------------------------------------------- per-head ranks, as FILE#KEY

QWEN_ALLOC=$RESULTS_DIR/calib400/qwen35_it/c15/norm-median
QWEN4B_ALLOC=$RESULTS_DIR/small3/calib/qwen4b/c15/norm-median

hrc_allocation() {
  local model=$1 rank=$2
  local file=alloc_layer_cap15.json key=f15_lg16_b${2}L_c15_d0
  case $model:$rank in
    nano:2) echo "$RESULTS_DIR/sweep/shed2_nano9b_it.json#shed2" ;;
    nano:*) echo "$RESULTS_DIR/sweep/shed_nano9b_it.json#shed$rank" ;;
    nemotron:8) echo "$RESULTS_DIR/sweep/shed_nemotron8b_r.json#shed8" ;;
    nemotron:4) echo "$RESULTS_DIR/cap_sweep/nemotron8b_r/alloc.json#c15" ;;
    nemotron:2) echo "$RESULTS_DIR/sweep/shed2_nemotron8b_r.json#shed2" ;;
    htiny:2) echo "$RESULTS_DIR/cap15_v1/htiny_it/alloc_b2.json#b2_c15" ;;
    htiny:*) echo "$RESULTS_DIR/cap15_v1/htiny_it/alloc.json#b${rank}_c15" ;;
    qwen:*) echo "$QWEN_ALLOC/b$rank/$file#$key" ;;
    qwen4b:*) echo "$QWEN4B_ALLOC/b$rank/$file#$key" ;;
    gdn:*) echo "$RESULTS_DIR/gdn_shed/c15/norm-median/b$rank/$file#$key" ;;
    *) echo "$RESULTS_DIR/small3/calib/$model/norm-median/b$rank/$file#$key" ;;
  esac
}

uniform_allocation() {
  local model=$1 rank=$2 file=$RESULTS_DIR/uniform_$1.json layers heads
  case $model in
    nano) layers=27 heads=128 ;;
    qwen) layers=24 heads=32 ;;
    mamba2) layers=64 heads=80 ;;
    gdn) layers=24 heads=8 ;;
  esac
  [ -f $file ] || python3 - $file $layers $heads <<'PY'
import json, sys

path, layers, heads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ranks = {f"u{r}": {str(i): [r] * heads for i in range(layers)} for r in (4, 8, 16, 32, 64)}
json.dump(ranks, open(path, "w"))
PY
  echo "$file#u$rank"
}

# r8 -> HRC at mean rank 8, u8 -> uniform rank 8
allocation() {
  case $2 in
    u*) uniform_allocation $1 ${2#u} ;;
    *) hrc_allocation $1 ${2#r} ;;
  esac
}

rwt_file() { echo $RESULTS_DIR/rwt/$1.pt; }

# ---------------------------------------------------------------- kernel switches

STABILIZE="MOLT_GS2=4 MOLT_K3_NOGS=1 MOLT_ZROW=1 MOLT_ZROW_TOL=0.0000019073486328125 MOLT_ZROW_V=1"
STORE="MOLT_S32=1 MOLT_SR=1 MOLT_SR_SEED=${SR_SEED:-0}"

# Switches of the final method
final_switches() {
  local common="MOLT=1 VLLM_USE_V2_MODEL_RUNNER=0 MOLT_MAX_SEQS=256 MOLT_GROUP=6 MOLT_OVERLAP=1 HR_K3C=1 HR_K3G=1 $STABILIZE $STORE"
  case $1 in
    nano) echo "$common MOLT_MAMBA_WARPS=1 HR_QB_GRP=16 HR_GMAX_M=196608 HR_PSPLIT=1" ;;
    nemotron | htiny) echo "$common MOLT_MAMBA_WARPS=1 HR_QB_GRP=16 HR_GMAX_M=196608" ;;
    nano4b) echo "$common MOLT_MAMBA_WARPS=1 HR_QB_GRP=1 HR_GMAX_M=196608 HR_PSPLIT=1" ;;
    mamba2) echo "$common MOLT_MAMBA_WARPS=1 HR_QB_GRP=1 HR_GMAX_M=196608 FIN_RWT=$(rwt_file mamba2)" ;;
    qwen | qwen4b) echo "$common MOLT_GDN_WARPS=1 HR_SWEEPS=6 HR_QB_GRP=1 MOLT_MOD=molt_gdn_hrpf32 MOLT_METRIC=$(rwt_file $1)" ;;
    gdn) echo "GDN_FIN=1 GDN_METRIC=$(rwt_file gdn) MOLT_SR_SEED=${SR_SEED:-0}" ;;
  esac
}

qwen_switches_without_rwt() { final_switches qwen | sed 's/ MOLT_METRIC=[^ ]*//'; }

# Evaluation settings: NVFP4 weights and INT4 KV
HF_EVAL="CGS2=0 REORTHO=0 PREFILL_Q=0 WQ=nvfp4 KVQ=4 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True"
QWEN_EVAL="QENG=kernel QREORTH=0 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True"

# ---------------------------------------------------------------- running one cell

# run_cell NAME FOLDER SUCCESS_PATTERN [VAR=value ...] COMMAND ...
run_cell() {
  local name=$1 folder=$2 pattern=$3 log arg code
  shift 3
  log=$OUT/$name.log
  if [ -n "$DRY" ]; then
    echo "[$folder] env $*"
    return
  fi
  for arg in "$@"; do
    case $arg in
      FIN_RWT=* | *_METRIC=*)
        [ -f "${arg#*=}" ] || die "missing RWT calibration ${arg#*=} (mamba2: bash scripts/calib/rwt.sh mamba2)" ;;
    esac
  done

  mkdir -p $OUT
  if [ -f $log ]; then
    echo "[skip] $log"
    return
  fi
  echo "[run] $table $model $name"
  echo "[ENV] $*" > $log.part
  (cd $ROOT/$folder && env "$@") >> $log.part 2>&1
  code=$?

  if grep -aqE '^\[STOP\] nan/inf' $log.part; then
    mv $log.part $log
    echo "[NAN] $log"
  elif [ $code = 0 ] && grep -aqE "$pattern" $log.part; then
    mv $log.part $log
    grep -aE "$pattern" $log | tail -n 2 | cut -c1-200
  else
    mv $log.part $OUT/$name.fail
    echo "[FAIL] $OUT/$name.fail"
    FAILED=1
  fi
}
