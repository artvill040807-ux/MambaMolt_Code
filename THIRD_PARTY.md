# Third-party code and data

The code in this repository is released under the MIT License (`LICENSE`), except for the parts below.

| File | Origin | License |
|---|---|---|
| `serving/molt_vllm32.py`, `serving/molt_hr32.py` | `conv_ssm_forward` of vLLM 0.32.0 (`vllm/model_executor/layers/mamba/mamba_mixer2.py`), modified | Apache-2.0 (`LICENSES/Apache-2.0.txt`) |
| `serving/molt_gdn32.py`, `serving/molt_gdn_hr32.py`, `serving/molt_gdn_hrf32.py`, `serving/molt_gdn_hrpf32.py` | `_forward_core` of vLLM 0.32.0 (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`), modified | Apache-2.0 (`LICENSES/Apache-2.0.txt`) |
| `gdn_pure/fla_molt.py` | `GatedDeltaNet.forward` of flash-linear-attention 0.6.0 (`fla/layers/gated_deltanet.py`), modified | MIT (`LICENSES/MIT-flash-linear-attention.txt`) |
| `harness/granite_ruler.py`, `serving/qwen_ruler_vllm.py`, `gdn_pure/gdn_ruler.py`, `gdn_pure/gdn_ruler_hr.py` | Answer cleaning and `string_match_all` scoring rewritten after RULER (`scripts/eval/`, commit c3f5e3b) | Apache-2.0 (`LICENSES/Apache-2.0.txt`) |
| `serving/reason_vllm.py` | Wording of three prompts from NeMo-Skills | Apache-2.0 (`LICENSES/Apache-2.0.txt`) |

Data:
- The AIME 2026 texts of the `kl_aime` column are not included because the problems are under copyright. The README describes the file to make.
- `results/ssm_tuned/` was written by vLLM's `benchmarks/kernels/benchmark_selective_state_update.py`.
- RULER data are generated with the official RULER repository at a fixed commit (`scripts/ruler/prepare.sh`), which is not included.
