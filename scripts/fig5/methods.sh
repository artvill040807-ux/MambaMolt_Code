# Models, HRC allocations and switches for Figure 5 (decode efficiency, vLLM 0.32). Sourced by run.sh.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MODELS_DIR=${MODELS:-$ROOT/models}
RESULTS_DIR=${RESULTS:-$ROOT/results}
VLLM_PYTHON=${VLLM_PY:-python}

for name in $(env | grep -oE '^(MOLT|HR)_[A-Z0-9_]*'); do unset $name; done
unset MOLT VLLM_TUNED_CONFIG_FOLDER
# FlashInfer needs ninja from the vLLM environment.
export PATH=$(dirname "$(command -v "$VLLM_PYTHON" || echo /usr/bin/python)"):$PATH

# NVFP4 weights, INT4 KV, 90% of the GPU memory
BASE="HF_HUB_DISABLE_XET=1 TQDM_MININTERVAL=10 KV_DTYPE=int4_per_token_head GPU_UTIL=0.90 MAX_BT=16384"
STABILIZE="MOLT_ZROW=1 MOLT_ZROW_TOL=0.0000019073486328125 MOLT_ZROW_V=1 MOLT_GS2=4 MOLT_K3_NOGS=1"
STORE="MOLT_S32=1 MOLT_SR=1 MOLT_SR_SEED=${SR_SEED:-0}"

# Sets CHECKPOINT, METHODS and MODEL_ENV.
set_model() {
  METHODS="dense dense16 r8 r4"
  case $1 in
    nano)
      CHECKPOINT=$MODELS_DIR/NVIDIA-Nemotron-Nano-9B-v2-NVFP4A16
      METHODS="$METHODS r2"
      MODEL_ENV=$BASE
      ;;
    qwen)
      CHECKPOINT=$MODELS_DIR/Qwen3.5-9B-NVFP4A16
      MODEL_ENV="$BASE VLLM_USE_FLASHINFER_SAMPLER=0"
      ;;
    super)      # INT4_KV_FIX: see serving/int4_kv_fix.py
      CHECKPOINT=$MODELS_DIR/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
      MODEL_ENV="$BASE FLASHINFER_CUDA_ARCH_LIST=12.0a INT4_KV_FIX=1"
      ;;
    *)
      echo "unknown model '$1' (nano | qwen | super)" >&2
      return 1
      ;;
  esac
}

# Per-head ranks as FILE#KEY. Super uses the Nemotron-H 8B allocation mapped to its 40 layers.
allocation() {
  local model=$1 rank=${2#r}
  case $model:$rank in
    nano:2) echo "$RESULTS_DIR/sweep/shed2_nano9b_it.json#shed2" ;;
    nano:*) echo "$RESULTS_DIR/sweep/shed_nano9b_it.json#shed$rank" ;;
    qwen:*) echo "$RESULTS_DIR/calib400/qwen35_it/c15/norm-median/b$rank/alloc_layer_cap15.json#f15_lg16_b${rank}L_c15_d0" ;;
    super:4) echo "$RESULTS_DIR/super_proxy/alloc_shed_proxy_c15.json#super_shed4" ;;
    super:8) echo "$RESULTS_DIR/super_proxy/alloc_shed_proxy_1118.json#super_shed8" ;;
  esac
}

# method_env MODEL METHOD OVERLAP: environment of one method
method_env() {
  local model=$1 method=$2 overlap=$3 env
  case $method in
    dense)
      env="$MODEL_ENV MOLT=0 VLLM_USE_V2_MODEL_RUNNER=0"
      [ $model = qwen ] || env="$env SSM_DTYPE=float32"      # the GDN state is FP32 by default
      ;;
    dense16)
      env="$MODEL_ENV MOLT=0 VLLM_USE_V2_MODEL_RUNNER=0 SSM_DTYPE=float16"
      ;;
    *)
      env="$MODEL_ENV MOLT=1 SSM_DTYPE=float16 VLLM_USE_V2_MODEL_RUNNER=0 MOLT_GROUP=6 MOLT_OVERLAP=$overlap"
      env="$env MOLT_HR=$(allocation $model $method) HR_K3C=1 HR_K3G=1 $STABILIZE $STORE"
      if [ $model = qwen ]; then
        env="$env MOLT_MOD=molt_gdn_hrpf32 MOLT_METRIC=$RESULTS_DIR/rwt/qwen.pt MOLT_GDN_WARPS=1 HR_SWEEPS=6 HR_QB_GRP=1"
      else
        env="$env MOLT_MAMBA_WARPS=1 HR_WARP_MIN_N=10 HR_QB_GRP=16 HR_GMAX_M=196608"
        [ $model = nano ] && env="$env HR_PSPLIT=1"
      fi
      ;;
  esac
  case $model:$method in      # launch settings of the Dense kernel for head size 80 (README, Notes)
    nano:dense*) env="$env VLLM_TUNED_CONFIG_FOLDER=$RESULTS_DIR/ssm_tuned" ;;
  esac
  echo "$env"
}
