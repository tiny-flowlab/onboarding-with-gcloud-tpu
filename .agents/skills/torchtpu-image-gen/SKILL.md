---
name: torchtpu-image-gen
description: >-
  Run Diffusers image models (e.g., Qwen-Image 2.1) on TorchTPU (device="tpu") with staged loading,
  benchmark execution modes (eager / TORCH_TPU_DEFER_AND_FUSE=1 / torch.compile) or batch-generate images,
  and compare against alternative runtimes (MaxDiffusion JAX, torchax) in runs/. Examples: "Run Qwen-Image on TorchTPU",
  "Compare fuse vs compile image generation speed", "Batch generate 20 images", "TorchTPU로 Qwen-Image 돌려줘",
  "fuse랑 compile 이미지 생성 속도 비교해줘", "이미지 20장 대량 생성해줘".
---

# TorchTPU Image Generation & Acceleration Runbook (`torchtpu-image-gen`)

Follow `tpu-lifecycle` for provisioning, teardown, and safety rules. This runbook focuses on running and accelerating Diffusers models with **pure PyTorch + TorchTPU (`torch_tpu`)**. Always respond in the user's language (English by default; Korean if the user writes in Korean).

## 1. Choosing an Execution Path
| Path | Env (`tpu-up` flag) | Best For | Reference Speed (`v6e-1`, ~1024px, `torch-tpu 0.3.0`) |
|---|---|---|---|
| **Primary: TorchTPU + Diffusers** | `--diffusers` (`~/venv`) | Running standard PyTorch/Diffusers code on TPU and batch generation | `Qwen-Image 2.1` (1024×1536): eager 30.1s → **fuse 16.6s / compile 14.7s** (`float32` VAE cold decode `3.44s`); `MOSS-Image-SFT` (1024×1024): **compile 14.2s** |
| Alt A: MaxDiffusion (JAX) | `--maxdiffusion` (`~/venv-md`) | Peak speed on officially supported models (`FLUX.2-klein`) | `FLUX.2-klein 4B` (1024×1024): **0.55s/img** (limited Korean text rendering) |
| Alt B: torchax (PyTorch→JAX) | `--torchax` (`~/venv-tx`) | Maximum JAX JIT speed for models unsupported by MaxDiffusion | `Qwen-Image 2.1` (1024×1024): **7.95s/img** (requires pinned versions & patches) |

## 2. $0 Pre-Flight Checks (Before Provisioning)
1. **Check HBM budget**:
   - `v6e-1` has 32 GB HBM. Pipelines exceeding ~27–32 GB—such as `Qwen/Qwen-Image-2.1` (~33 GB total plus ~32 GB peak during `float32` VAE decode) and `OpenMOSS-Team/MOSS-Image-SFT` (~27.2 GB total)—must use **staged execution** (`encode` → `latent` → fresh-process `decode`). (`enable_model_cpu_offload()` also works, but is much slower at 52–69s/img.)
   - For `OpenMOSS-Team/MOSS-Image-SFT`, use `bench/moss-image-torchtpu.py` and `bench/moss-image-modes.sh` (compiles the 42 `transformer.layers` blocks individually with `fullgraph=True`; `Qwen3_5Model` text encoding runs natively on `torch-tpu 0.3.0` at ~2.1s).
2. **CPU `--tiny` smoke test (mandatory after code/compile edits)**:
   - Before provisioning a TPU, run with `COMPILE_BACKEND=eager` and `--tiny` on CPU to catch graph-break or tracing bugs (e.g., `.tolist()` or timer hook interference).
3. **Exclude duplicate weights**:
   - Inspect repo files via the HF API (`?blobs=true`) and pass `HF_EXCLUDE` to skip `assets/*` or duplicate single-file checkpoints.

## 3. Running & Benchmarking TorchTPU (`--diffusers`)
1. Provision & bootstrap:
   - `bin/tpu-race <prefix> v6e-1 --diffusers`
2. Pull model weights (can run once `~/venv/bin/hf` is ready):
   - `ZONE="$ZONE" HF_EXCLUDE='assets/*' bin/model-pull "$TPU" Qwen/Qwen-Image-2.1`
3. Upload prompt & benchmark scripts:
   - Prompt file format: `<name><TAB><prompt>`
   - Changing prompt token length triggers XLA recompilation—reuse a fixed prompt across seeds (or fixed padding length) for maximum batch throughput.
   ```bash
   source config/env.sh
   gc compute tpus tpu-vm scp bench/qwen-image-torchtpu.py bench/image-torchtpu-modes.sh bench/prompt-winter-forest.txt "$TPU:~/" --zone="$ZONE"
   ```
4. Compare execution modes + batch-generate with the fastest mode (`image-torchtpu-modes.sh`):
   - Benchmarks `eager` (default), `fuse` (`TORCH_TPU_DEFER_AND_FUSE=1`), and `compile` (`torch.compile` on transformer blocks) over `CMP_SEEDS` images each, picks the fastest steady-state mode (excluding image #1), then generates and decodes `SEEDS` images (`SEEDS=0` runs the comparison only).
   ```bash
   ZONE="$ZONE" bin/tpu-ssh "$TPU" \
     "(W=1024 H=1536 CMP_SEEDS=3 SEEDS=20 MODES='eager fuse compile' setsid nohup bash ~/image-torchtpu-modes.sh ~/models/Qwen/Qwen-Image-2.1 ~/prompt-winter-forest.txt > ~/out/torchtpu-modes.log 2>&1 < /dev/null &)"
   ```
5. **Runtime tips**:
   - Measure peak TPU memory on TorchTPU with `torch.accelerator.max_memory_allocated()`.
   - If high-resolution (e.g., 1024×1536) `float32` VAE decode hits an OOM error, `image-torchtpu-modes.sh` automatically retries with `bfloat16`.
   - Leave full-resolution PNGs in `$BUCKET/results/<tpu>/`; keep only JPEG previews, `timing.jsonl`, and `summary.txt` in local `runs/` (10 GB local cap).

## 4. Teardown & Reporting
1. As soon as `__TORCHTPU_MODES_DONE__` appears, run `ZONE="$ZONE" bin/tpu-down "$TPU"` and verify 0 resources with `bin/check-clean`.
2. Record per-mode cold-compile and steady-state latency, images/hr, estimated cost per image, and visual quality notes (explicitly labeled as agent-observed) in `runs/<YYYY-MM-DD>-<summary>/README.md`.
