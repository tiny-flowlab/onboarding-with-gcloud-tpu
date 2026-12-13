# Changelog

All notable changes to `onboarding-with-gcloud-tpu` (`onboarding-with-gcloud-tpu`) are documented in this file.

## [v1.1.0] — 2026-12-14

### Performance & Runtime Upgrades (`torch-tpu 0.3.0` · `vllm-torchtpu 0.34.0`)

Verified on GCP Cloud TPU (`v6e-1` and `v6e-4` in `us-east5`) against the `v1.0.0` November 2026 baseline (`torch-tpu 0.2.0` / `libtpu 0.0.52` / `vllm-torchtpu 0.29.0`):

1. **Pure PyTorch / Transformers & Diffusers (`torch-tpu 0.3.0`, `libtpu 0.0.54`, `torch 2.15.0+cpu`, `transformers 5.27.1`)**:
   - **Transformers (`Qwen/Qwen3-0.6B` on `v6e-1`)**: `strict eager` steady-state throughput **+42.6%** (`1.91s → 1.34s`, `10.47 → 14.93 tok/s`); `TORCH_TPU_DEFER_AND_FUSE=1` first-pass compile **-28.3%** (`17.93s → 12.86s`) and steady-state **+8.2%** (`0.53s → 0.49s`, `40.82 tok/s`).
   - **Diffusers (`Qwen/Qwen-Image-2.1`, 1024×1536, 40 steps on `v6e-1`)**: text encoding **-38.6%** (`11.74s → 7.21s`); `float32` VAE first-image decode **3.34× faster** (`11.50s → 3.44s`, steady `0.54s/img`, peak `32.35 GB` without OOM); steady `compile` throughput maintained at `14.67s/img` (`~245 img/hr`).
   - **New Model Support — `OpenMOSS-Team/MOSS-Image-SFT` (`Apache 2.0`, 27.2 GB, 1024×1024, 50 steps on `v6e-1`)**:
     - Added staged TorchTPU runner and 3-mode benchmark ([`bench/moss-image-torchtpu.py`](bench/moss-image-torchtpu.py), [`bench/moss-image-modes.sh`](bench/moss-image-modes.sh), [`bench/prompt-moss-bench.txt`](bench/prompt-moss-bench.txt)).
     - `Qwen3_5Model` text encoder (including GDN `linear_attention`) runs unmodified on TPU (`2.09s` prompt / `0.96s` negative, `20s` wall).
     - `torch.compile(backend="tpu", fullgraph=True)` across the 42 DiT blocks achieves **`14.19s/img`** (`253.7 img/hr`, peak `11.03 GB`); `fuse` cold compile improved **-40.5%** vs. `0.2.0` (`316s → 188.07s`); `AutoencoderKLFlux2` `float32` decode takes `0.38s/img` steady.

2. **vLLM Serving Engine (`vllm-torchtpu 0.34.0`, `vllm-torchtpu-core 0.34.0`)**:
   - *Layer note*: `vllm-torchtpu-core==0.34.0` currently pins `torch==2.13.0+cpu`, `torch-tpu==0.2.0`, and `libtpu==0.0.50` in PyPI metadata, so these gains reflect pure serving-engine and compiler-adaptor improvements from `0.29.0 → 0.34.0`.
   - **`Qwen/Qwen3-0.6B` (`v6e-1`, `TP=1`)**: `c=32` output throughput **2.02× (+102.3%)** (`2,146.09 → 4,341.38 tok/s`); `c=1`/`c=32` P99 TTFT **-96.7% / -94.9%** (`2,972 → 98.6 ms`, `7,151 → 363 ms`); `c=32` P99 TPOT **-77.8%** (`34.81 → 7.72 ms`).
   - **`google/gemma-4-31B-it` (`v6e-4`, `TP=4`, `fp8` KV)**: `c=64` output throughput **+49.7%** (`1,054.56 → 1,578.62 tok/s`, compute cost per 1M output tokens **-33.2%**); `c=32` **+43.9%**; `c=1` P99 TTFT **-90.4%** (`2,443 → 234 ms`); 0 failed requests.
   - **`Qwen/Qwen3.8-27B` (`v6e-4`, `TP=4`, `auto` KV)**: `c=64` output throughput **+10.7%** (`1,838.80 → 2,034.67 tok/s`); `c=32` **+25.1%** (`1,135.56 → 1,420.12 tok/s`); `c=1` P99 TTFT **-93.5%** (`2,415 → 157 ms`); 0 failed requests.

### Scripts, Bootstrap & Bug Fixes

- **`bootstrap/setup.sh`**:
  - Added `--index-strategy unsafe-best-match` to `uv pip install` so legacy `requests==2.28.1` on the PyTorch CPU index no longer shadows newer PyPI `requests` required by `vllm-torchtpu>=0.32`.
  - Upgraded `--vllm` minimum pin to `"vllm-torchtpu>=0.34"` and printed exact `torch`, `torch-tpu`, `libtpu`, `transformers`, `accelerate`, and `vllm-torchtpu-core` versions on completion.
- **`bin/tpu-race`**: Fixed Bash array index iteration (`for ((idx=0; idx<${#_zone_arr[@]}; idx++))`) across request submission and abort cleanup loops.
- **`bin/export-public`**: Added `CHANGELOG.md` and `bench/moss-image-*` scripts to the public export allowlist.

### Documentation

- Updated EN/KO `README.md`, Codelab Chapters `03`, `04`, `05`, and Appendix `08`, and agent skills (`torchtpu-image-gen`, `torchtpu-serving-bench`) with `v1.1.0` setup instructions, layer separation notes, `MOSS-Image-SFT` guide, and updated benchmarks.

---

## [v1.0.0] — 2026-11-30

- Initial public release of the TorchTPU onboarding starter kit, Antigravity guardrails (`.agents/hooks.json`, 4 skills), CLI lifecycle scripts (`bin/*`), bilingual EN/KO codelabs (`00`–`08`), and interactive `/site/` reader.
