#!/bin/bash
# scripts/ruler/prepare.sh: RULER needle-in-a-haystack data (CPU only), exactly as used in the paper
#   official NVIDIA/RULER at commit c3f5e3b, synthetic tasks niah_single_3 / niah_multikey_2 / niah_multivalue / niah_multiquery,
#   base template, random seed 42 (prepare.py default). 16K: 500 samples per task for the Mamba-2 models (evaluation uses the
#   first 50 with --limit 50); 32K / 64K and all Qwen3.5 lengths: 50 samples. Lengths are counted with each model's tokenizer.
#   Table 16 pure models: mamba2_2k / gdn_2k (2K, niah_single_1/2 + niah_multikey_1, 50 samples).
#   Output: data/ruler/{mamba2_2k,gdn_2k,nano9b,nano9b_32k,nano9b_64k,nemotron8b,nemotron8b_32k,nemotron8b_64k,qwen3_16k,qwen3_32k,qwen3_64k}
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); D=${RULER_DATA:-$ROOT/data/ruler}; PY=${HF_PY:-python}; M=${MODELS:-$ROOT/models}
mkdir -p $D; cd $D
[ -d RULER ] || { git clone https://github.com/NVIDIA/RULER.git; git -C RULER checkout c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a; }
$PY -m pip install -q wonderwords html2text beautifulsoup4 nltk tenacity pyyaml
J=$D/RULER/scripts/data/synthetic/json
[ -s $J/PaulGrahamEssays.json ] || (cd $J && $PY download_paulgraham_essay.py | tail -3)
declare -A TOK=( [nano9b]=nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base [nemotron8b]=nvidia/Nemotron-H-8B-Base-8K [qwen3]=$M/Qwen3.5-9B-NVFP4fq )
gen(){ local m=$1 L=$2 n=$3 dir=$4 t f
  for t in niah_single_3 niah_multikey_2 niah_multivalue niah_multiquery; do f=$D/$dir/$t/validation.jsonl
    [ -f $f ] && [ $(wc -l < $f) -eq $n ] && { echo "[SKIP] $dir $t"; continue; }
    (cd $D/RULER/scripts/data && PATH=$(dirname $(command -v $PY)):$PATH $PY prepare.py --save_dir $D/$dir --benchmark synthetic --task $t \
      --tokenizer_path ${TOK[$m]} --tokenizer_type hf --max_seq_length $L --model_template_type base --num_samples $n > $D/prep_${dir}_$t.log 2>&1)
    echo "[DATA] $dir $t: $(wc -l < $f) samples"; done; }
for m in nano9b nemotron8b; do gen $m 16384 500 $m; gen $m 32768 50 ${m}_32k; gen $m 65536 50 ${m}_64k; done
gen qwen3 16384 50 qwen3_16k; gen qwen3 32768 50 qwen3_32k; gen qwen3 65536 50 qwen3_64k
# Table 16 (pure models, 2K): niah_single_1 / niah_single_2 / niah_multikey_1, 50 samples each, base template
for spec in "mamba2_2k|$M/mamba2-2.7b-hf" "gdn_2k|m-a-p/1.3B-100B-GatedDeltaNet-pure"; do dir=${spec%%|*}; tok=${spec#*|}
  for t in niah_single_1 niah_single_2 niah_multikey_1; do f=$D/$dir/$t/validation.jsonl
    [ -f $f ] && [ $(wc -l < $f) -eq 50 ] && { echo "[SKIP] $dir $t"; continue; }
    (cd $D/RULER/scripts/data && PATH=$(dirname $(command -v $PY)):$PATH $PY prepare.py --save_dir $D/$dir --benchmark synthetic --task $t \
      --tokenizer_path $tok --tokenizer_type hf --max_seq_length 2048 --model_template_type base --num_samples 50 > $D/prep_${dir}_$t.log 2>&1)
    echo "[DATA] $dir $t: $(wc -l < $f) samples"; done; done
echo "[RULER-DATA-DONE] $D"
