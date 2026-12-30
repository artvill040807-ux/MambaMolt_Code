# MambaMolt

Code for *MambaMolt*: low-rank recurrent-state compression for Mamba-2 / Gated DeltaNet hybrid LLMs.
The decode-time state of every head is kept as rank-r factors (U, Σ, V) and updated incrementally each token
(readout-first, fused Triton kernels); a head-wise rank calibration (HRC) assigns ranks under a mean-rank budget.
Σ is stored in FP32, U and V in FP16 with stochastic rounding. Readout-weighted truncation (RWT) is used for the Gated DeltaNet
models and Mamba-2 2.7B.

## Layout
| Folder | Contents |
|---|---|
| `kernels/` | Triton kernels for the rank-r update (readout + K1, Jacobi core SVD, rotation / renormalization) |
| `harness/` | HuggingFace evaluation harness for Mamba-2 hybrids: perplexity, long decode, RULER, HRC calibration, analyses |
| `serving/` | vLLM 0.32 integration, benchmarks, reasoning evaluation, Qwen3.5 (GDN) path, checkpoint tools |
| `gdn_pure/` | Pure Gated DeltaNet 1.3B (flash-linear-attention) path for Tables 11 and 16 |
| `analysis/` | CPU analyses of the dense state (Sec. 3.2, Fig. 2/3/6/7, Table 5, App. A.1) |
| `scripts/` | `final/run.sh` runs every table (settings in `final/lib/`); separate scripts for figures, calibration and data (`DRY=1` prints the commands, except for `ruler/prepare.sh`) |
| `requirements/` | Pinned packages of the three Python environments (see Installation) |
| `results/` | Artifacts the scripts read: HRC allocations, RWT calibrations (`rwt/`), fixed bases, calibration scores, Dense kernel launch settings (`ssm_tuned/`) |

## Requirements
- Linux with one NVIDIA GPU. All numbers in the paper were measured on an NVIDIA RTX PRO 6000 Blackwell Server Edition
  (96 GB), driver 580.159; timings on other GPUs will differ.
- CUDA 12.8 for the HF harness and CUDA 13.0 for vLLM 0.32 (both come with the PyTorch wheels below).
- Python 3.12 (3.13 for the checkpoint-export environment).

## Installation
vLLM 0.32 and the HF harness need different PyTorch versions, so the code uses three environments. Versions are pinned to the ones used for the paper.

| Variable | Used by | Requirements |
|---|---|---|
| `HF_PY` | `harness/`, `analysis/`, `gdn_pure/`, `kernels/`, calibration, RULER data | `requirements/hf.txt` (torch 2.10, transformers 5.16.1, mamba-ssm 2.3.2, flash-linear-attention 0.6.0) |
| `VLLM_PY` | `serving/` | `requirements/vllm.txt` (vLLM 0.32.0, torch 2.13) |
| `QUANT_PY` | NVFP4A16 checkpoint export | `requirements/quant.txt` (compressed-tensors 0.11.0, torch 2.8) |

```bash
# HF harness
python3.12 -m venv venvs/hf
venvs/hf/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
venvs/hf/bin/pip install -r requirements/hf.txt
venvs/hf/bin/pip install --no-build-isolation causal-conv1d==1.6.2.post1 mamba-ssm==2.3.2.post1

# vLLM 0.32
python3.12 -m venv venvs/vllm && venvs/vllm/bin/pip install -r requirements/vllm.txt

# checkpoint export
python3.13 -m venv venvs/quant && venvs/quant/bin/pip install -r requirements/quant.txt

export HF_PY=$PWD/venvs/hf/bin/python VLLM_PY=$PWD/venvs/vllm/bin/python \
       QUANT_PY=$PWD/venvs/quant/bin/python
```
Scripts also read `MODELS` (default `models/`) and `RESULTS` (default `results/`).

## Quick start
MambaMolt (mean rank 4 with HRC) against the Dense baseline on Nemotron Nano 9B v2, WikiText-2 at 2K:
```bash
bash scripts/final/run.sh table1 nano dense wiki2k
bash scripts/final/run.sh table1 nano r4 wiki2k
bash scripts/final/run.sh table1 summary
```

## Preparation
```bash
bash scripts/prepare/checkpoints.sh all   # NVFP4 checkpoints (pinned Hub revisions)
bash scripts/ruler/prepare.sh             # RULER data (official RULER at a fixed commit, seed 42)
```
`scripts/ruler/prepare.sh` does not support `DRY=1`: it always downloads RULER, installs a few Python packages and writes the data.

WikiText-2, C4 and Pile are loaded from the Hugging Face Hub by the harness. `results/` already contains every allocation and
calibration file the scripts need; `scripts/calib/run.sh` regenerates the HRC allocations.

## Reproducing the paper
The table experiments use one command. It covers the Dense model and MambaMolt. Table 5 is in `scripts/analysis`.

Not included in this repository:
- the compared methods (SketchSSM, DSQ-H8, PU, STEPQuant and our reimplementation of ReBasis), and so their rows in every table and figure;
- Table 6 (effect of RWT on ten models), Table 7 (factor-storage ablation) and Table 12 (effect of HRC and RWT on additional 20K streams);
- the estimated "Online full SVD" latency of Qwen3.5 in Table 4 (the Nemotron Nano one is included);
- scripts for Fig. 1 (memory breakdown) and Fig. 9 (rank allocation);
- the AIME 2026 texts of the `kl_aime` column (App. D.2), because the problems are under copyright (see *Table 4* below);
- two MambaMolt points of Fig. 10 (AIME 2026): Nemotron Nano at mean rank 2 and Qwen3.5 at mean rank 4. `aime26` runs the others.

```bash
bash scripts/final/run.sh TABLE MODEL ROW [COLUMN]     # ROW and COLUMN may be 'all'
bash scripts/final/run.sh TABLE summary                # print the finished numbers
```
| Table | MODEL | ROW | COLUMN |
|---|---|---|---|
| `table1` (perplexity) | `nano` `qwen` | `dense` `r8` `r4` `r2` | `wiki2k` `c4_2k` `wiki20k` `c4_20k` |
| `table10` (perplexity) | `nemotron` `htiny` | same | same |
| `table2`, `table13`-`table15` (RULER) | `nano` `nemotron` `qwen` | same | `16k` `32k` `64k` |
| `table3`, `table17`-`table19` (reasoning) | `nano` `nemotron` `qwen` | same | `math500` `gpqa` `minerva` `aime25` |
| `table4` (ablation) | `nano` `qwen` | `dense` `dense16` `fixed` `fullsvd` `online` `fusion` `spec` `stab` `store` `hrc` `parallel` `final` | `20k` `kl` `latency`; also `kl_aime` (App. D.2) `2k` `8k` |
| `threshold` (App. B.3) | `nano` `nemotron` `qwen` | `none` `t10` `t12` `t14` `t16` `t19` `t20` | - |
| `table11` (more models) | `nano4b` `qwen4b` `mamba2` `gdn` | `dense` `r8` `r4` `r2` | `2k` `8k` `c4_2k` (`mamba2`, `gdn`: no `8k`) |
| `aime26` (AIME 2026, unquantized) | `nano` `qwen` | `dense` `r8` `r4` (`qwen`: `dense` `r8`) | - |
| `table16` (RULER 2K, pure SSMs) | `mamba2` `gdn` | `dense` `r8` `r4` `u64` `u32` `u16` `u8` `u4` | - |

`r8`, `r4`, `r2` are MambaMolt with HRC at mean rank 8, 4, 2; `uN` is uniform rank N. `DRY=1` prints the environment and the
command of each cell. Finished cells are skipped; logs go to `results/<table>/<model>/`.

**Mamba-2 2.7B** (`mamba2`, Tables 11 and 16) needs its RWT calibration file first. It is 671 MB and not shipped:
```bash
bash scripts/calib/rwt.sh mamba2       # writes results/rwt/mamba2.pt; about one minute on the GPU above, plus the download of the Pile validation file
```

**Table 4.**
- `kl` is KL(Dense FP32 || row) per token on the 14 WikiText-2 streams of the `20k` column, with the same NVFP4 weights, INT4 KV and
  rounding seed 0. The Dense run comes first and stores its logits in `KL_DIR` (default `/dev/shm`): about 70 GiB for `nano` and 133 GiB
  for `qwen`, deleted when `run.sh` ends. `KL_KEEP=1` keeps the file so that later runs of other rows can reuse it.
- `kl_aime` is the KL of App. D.2 on four AIME 2026 solutions of 24,576 tokens, written by the Dense BF16 model. The texts are not included
  because the problems are under copyright, so make them yourself and save them as `results/kl_texts/nano.json` and `qwen.json`:
  ```
  {"model": "<model name>", "problems": [9, 13, 17, 27], "tokens": [[...], [...], [...], [...]]}
  ```
  `problems` are the problem numbers counted from 0 (the paper uses these four, sample 0). `tokens` has one list of token ids per problem:
  the chat prompt followed by the solution, cut to 24,576 ids; all four lists must have the same length. `run.sh aime26 nano dense` (or
  `qwen`) writes Dense solutions to `results/aime26/<model>/dense_aime26.json`, entry `"9_0"` for problem 9, sample 0 (`text` holds the
  solution without the prompt). New solutions differ from ours, so the KL will not match the paper exactly. Without the file `kl_aime` stops with a message.
- `KL_LEN=128` runs either KL column on short texts as a quick check; delete those logs before the full run.
- `latency` prints ms/step at batch 1, 64 and 256 (the paper reports 256). `hrc` is "+ HRC" and `parallel` is "w/ parallel core SVD".
  `final` adds RWT for `qwen`; for `nano` it is the same run as `parallel`. `qwen` uses the NVFP4A16 checkpoint here.
- The latencies of `fullsvd` and `online` are estimates: `run.sh` times the state updates alone, and `summary` prints *dense FP16 decode
  step - dense update + SVD update*, so run `dense16` as well.

The perplexity of `online` changes slightly between runs (up to 0.4% in our tests), because its readout uses a GPU sum
(`index_add_`) with no fixed order.

**Figures and appendix.** Same kernels and switches as the tables; `DRY=1` prints the commands.
```bash
bash scripts/fig5/run.sh MODEL PANEL [METHOD] [2k|8k]   # nano qwen super; panels a b c; MODEL summary prints the numbers
bash scripts/fig8/run.sh a|b|summary                    # subspace overlap; state error over 8,192 tokens
bash scripts/appendix/hrc.sh alloc|cap_ppl|cap_lat      # App. B.4: energy-based allocations, rank cap
bash scripts/appendix/hrc.sh overlap|prefill|workspace  # App. D.3
bash scripts/appendix/energy.sh                         # App. B.4: energy against the loss score
```
Fig. 5 covers the Dense model and MambaMolt. Calibration and the other analyses: `scripts/calib`, `scripts/analysis`.

## Code map
| Component | Files |
|---|---|
| MambaMolt in vLLM 0.32, Mamba-2 hybrids | `serving/molt_vllm32.py` (patch), `molt_hr32.py` (per-head ranks), `hr_vllm.py`, `hr_dec.py` (rank-class buffers, group truncation, side-stream overlap), `molt_kernels.py`, `molt_group.py` |
| Rank-k update kernels (readout + K1, K2 Jacobi core SVD, K3 rotation) | `serving/hr_k3c.py`, `hr_k3g.py`, `hr_k23.py`, `trunc_kn.py`; standalone versions in `kernels/` (`readout_k1.py`, `trunc_k123.py`, `rankk_triton_h.py`, `hr_fused.py`) |
| Prefill to rank-k handoff | `serving/fast_handoff2.py`, `fast_handoff.py`, `ho_split.py` |
| FP32 Σ and stochastic rounding | `serving/hr_store.py` |
| RWT | `serving/hr_gdnp.py`, `hr_gdnpf.py`, `hr_pk.py`, `hr_k3p.py`, `hr_k3gp.py`, `molt_gdn_hrpf32.py` (Gated DeltaNet), `hr_mambap.py` (Mamba-2) |
| Final kernels in the HF harness | `harness/final_kernel.py`, `gdn_pure/gdn_final.py`, `serving/qwen_ppl_final.py` |
| MambaMolt in vLLM 0.32, Qwen3.5 Gated DeltaNet | `serving/molt_gdn32.py`, `molt_gdn_hr32.py`, `hr_gdn.py`, `molt_gdn.py` |
| HF harness (accuracy) | `harness/granite_common.py` (model loading, decode replacement, rank-k engine), `hr_engine.py` (per-head ranks), `quant_backbone.py` (NVFP4 weights, INT4 KV); entry points `granite_ppl_sweep.py`, `granite_long_decode.py`, `granite_ruler.py` |
| Pure GDN models (FLA) | `gdn_pure/` |
| HRC calibration (Algorithm 1) | loss scores: `harness/ha_lossgrad16.py`, `serving/qwen_lossgrad16.py`, `gdn_pure/gdn_lossgrad16.py`; allocation: `harness/make_alloc.py`, `robust_alloc.py` |
| Benchmarks and tasks (vLLM) | `serving/bench_lat.py`, `bench_v32.py`, `qwen_ppl.py`, `qwen_ruler_vllm.py`, `reason_vllm.py`, `reason_tasks.py` |
| Analyses (Table 5, Fig. 2/3/6/7, App. A.1) | `analysis/` |

The `granite_*` names are historical; these harness files serve every Mamba-2 hybrid (Nemotron-H, Nano, Granite-4.0-H).

## Notes
- **Timing.** Fig. 5: one run per point, 8 warm-up + 48 decode steps, prefill excluded. Table 4 latency and the overlap numbers:
  median of three interleaved runs. Timings need an idle GPU.
- **Dense kernel of Nano.** vLLM 0.32 ships no launch settings for head size 80, so the Dense timings of Nano (Table 4, Fig. 5) use the
  settings in `results/ssm_tuned/`, made with vLLM's `benchmarks/kernels/benchmark_selective_state_update.py` on the GPU above. They
  are read through `VLLM_TUNED_CONFIG_FOLDER`; on another GPU model vLLM falls back to its defaults. Accuracy runs use the defaults.
- **vLLM checkpoints.** vLLM fuses q/k/v and gate/up and needs one global scale per fused group, so the NVFP4A16 checkpoints hold
  slightly different 4-bit values than the per-matrix fake quantization of the HF harness (same format and bit width).
  Qwen3.5 accuracy runs use the fake-quant checkpoint (NVFP4fq); its NVFP4A16 checkpoint is used for efficiency only.
- **`threshold`** uses the maximum-rank-15 allocations at mean rank 4 without the second Gram-Schmidt pass; Qwen3.5 without RWT.
- **Table 16.** Mamba-2 uniform ranks above 15 use a PyTorch version of the same update; the GDN model uses PyTorch for all ranks.
- **Reasoning.** An answer cut at the length limit counts as wrong. Qwen3.5 at mean rank 4 and 2 runs one seed at a time
  (`<row>_<task>_s<seed>`): with several seeds in one run, long answers fill the KV cache and vLLM preempts requests.
- **RULER.** The prompt state is compressed with a randomized FP32 SVD; if its eigendecomposition does not converge it is
  repeated in FP64. Perplexity runs start from one token and use an exact FP64 SVD for the first state.
- **Stochastic rounding** is seeded by `SR_SEED` (default 0, the paper setting).
- **Super** (Nemotron 3 Super 120B) is efficiency-only; its HRC allocation maps the Nemotron-H 8B allocation onto its 40 layers.
  `serving/super_proxy_1118.py` makes the r8 allocation (`results/super_proxy/alloc_shed_proxy_1118.json`).
- Rows marked † in Table 4 are estimates: latency from component timings (see above), MFLOP from operation counts.
- `shed` in script and file names is HRC (earlier name).
- vLLM 0.32 has a bug in its INT4 KV rotation that affects models with 2 KV heads (Super). `serving/int4_kv_fix.py` works around it; the
  Fig. 5 script turns it on for Super only.
- Kernel defaults are not the paper setting; `scripts/final/run.sh` sets every switch.

## License
MIT (`LICENSE`), except for the parts adapted from other projects: vLLM (Apache-2.0), flash-linear-attention (MIT), RULER scoring and
NeMo-Skills prompts (Apache-2.0). `THIRD_PARTY.md` lists the files and origins; the license texts are in `LICENSES/`.
