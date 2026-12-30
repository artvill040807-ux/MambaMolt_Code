#!/bin/bash
# NVFP4 weight checkpoints used in the paper (weights only; the KV cache is quantized to INT4 at run time).
#   NVFP4fq  : BF16 tensors that hold NVFP4 values (fq_ckpt.py, the HF harness quantizer); Qwen3.5 accuracy runs in vLLM
#   NVFP4A16 : compressed-tensors nvfp4-pack-quantized checkpoints for vLLM (efficiency runs, Mamba reasoning/RULER in vLLM)
#     - Nemotron Nano 9B v2, Nemotron-H 8B: quant_nvfp4.py on the BF16 release (data-free, group 16, lm_head kept)
#     - Qwen3.5-9B: packed from its NVFP4fq checkpoint (fq_detect.py + quant_qwen_nvfp4.py)
#     vLLM fuses q/k/v and gate/up and needs one global scale per fused group, so these checkpoints hold slightly different
#     4-bit values than the per-matrix fake quantization of the HF harness (same format and bits).
#   Nemotron 3 Super NVFP4 is NVIDIA's release and is downloaded as is (efficiency only).
#   The HF harness quantizes Nemotron / Nano / H-Tiny weights in memory (WQ=nvfp4) and needs no checkpoint.
# Environments: HF_PY = harness env, QUANT_PY = checkpoint-export env (compressed-tensors 0.11.0, requirements/quant.txt).
# usage: bash scripts/prepare/checkpoints.sh [nano|nemotron|qwen9b_fq|qwen4b_fq|qwen9b_a16|bf16|super|all]   DRY=1 prints the commands.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); M=${MODELS:-$ROOT/models}; S=$ROOT/serving
HF_PY=${HF_PY:-python}; QUANT_PY=${QUANT_PY:-python}
snap(){ $HF_PY -c "from huggingface_hub import snapshot_download as s; print(s('$1', revision='$2'))"; }   # Hub snapshot path
run(){ if [ -n "$DRY" ]; then echo "$*"; else echo "[run] $*"; eval "$@" || { echo "[FAIL] $*"; exit 1; }; fi; }
src(){ [ -n "$DRY" ] && echo "<snapshot $1@${2:0:8}>" || snap $1 $2; }
nano(){     run "$QUANT_PY $S/quant_nvfp4.py $(src nvidia/NVIDIA-Nemotron-Nano-9B-v2 6533e8de2c68e4536bf7c411d7a3ce5734111476) $M/NVIDIA-Nemotron-Nano-9B-v2-NVFP4A16"; }
nemotron(){ run "$QUANT_PY $S/quant_nvfp4.py $(src nvidia/Nemotron-H-8B-Reasoning-128K 2dcbcfd95b103843b6ad8e79690f34480ce5a5ae) $M/Nemotron-H-8B-Reasoning-128K-NVFP4A16"; }
qwen9b_fq(){ run "FQ_EXTRA_EXCLUDE=visual,mtp FQ_CHECK=0 $HF_PY $S/fq_ckpt.py $(src Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a) $M/Qwen3.5-9B-NVFP4fq"; }
qwen4b_fq(){ run "FQ_EXTRA_EXCLUDE=visual,mtp FQ_CHECK=0 $HF_PY $S/fq_ckpt.py $(src Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) $M/Qwen3.5-4B-NVFP4fq"; }
qwen9b_a16(){ run "$HF_PY $S/fq_detect.py $M/Qwen3.5-9B-NVFP4fq $M/qwen9b_fq_detect.json"
              run "$QUANT_PY $S/quant_qwen_nvfp4.py $M/Qwen3.5-9B-NVFP4fq $M/Qwen3.5-9B-NVFP4A16 $M/qwen9b_fq_detect.json"; }
bf16(){ local x; for x in "nvidia/NVIDIA-Nemotron-Nano-9B-v2 6533e8de2c68e4536bf7c411d7a3ce5734111476 NVIDIA-Nemotron-Nano-9B-v2" "Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a Qwen3.5-9B"; do set -- $x      # unquantized models (aime26; Qwen also for kl_aime of table4)
          run "$HF_PY -c \"from huggingface_hub import snapshot_download as s; s('$1', revision='$2', local_dir='$M/$3')\""; done; }
super(){ run "$HF_PY -c \"from huggingface_hub import snapshot_download as s; s('nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4', revision='ff433f5493e25d631c9f12b5d55c674229923d02', local_dir='$M/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4')\""; }
case ${1:-all} in
  nano|nemotron|qwen9b_fq|qwen4b_fq|qwen9b_a16|bf16|super) $1 ;;
  all) nano; nemotron; qwen9b_fq; qwen4b_fq; qwen9b_a16; bf16; super ;;
  *) echo "usage: $0 [nano|nemotron|qwen9b_fq|qwen4b_fq|qwen9b_a16|bf16|super|all]"; exit 1 ;;
esac
