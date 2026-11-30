# 04. Diffusers Image Generation & 2× Speedup

> **Language:** English | [한국어](ko/04-torchtpu-diffusers.md)

Hugging Face `diffusers` pipelines run natively on **TorchTPU (`torch_tpu`)** as well. In this chapter, you run **`Qwen/Qwen-Image-2.1`** (~33 GB total weights, supporting crisp English and Korean text rendering) on a single **`v6e-1` chip** with 32 GB HBM. You will also benchmark execution modes (`DEFER_AND_FUSE` and `torch.compile`) that double throughput, and review JAX alternatives (`MaxDiffusion` and `torchax`).

---

## 4-1. Fitting a 33 GB Pipeline on 32 GB HBM: Offload vs. Staged Execution

`Qwen-Image 2.1` consists of three components (text encoder + diffusion Transformer + VAE). Calling `pipe.to("tpu")` on all three at once exceeds the 32 GB HBM limit. There are two solutions:

| Strategy | How It Works | Measured `v6e-1` Speed | Trade-offs |
|---|---|---|---|
| **1. `pipe.enable_model_cpu_offload()`** | Built-in Diffusers offload (detects `"tpu"` automatically and shuttles modules CPU↔TPU per step) | 52–69s/image | Works with one line of code, but pays heavy transfer overhead on every image |
| **2. Staged execution (`--mode staged`)** | (1) Encode prompt (`embeds.pt`) and exit → (2) Load only the Transformer to generate latents → (3) Run VAE decode in a fresh process to write PNGs | eager 27–31s → **fuse 15.5s / compile 14.6s** | Cleanly frees HBM between stages; maximum throughput for batching a prompt |

> **High-resolution VAE memory tip**: Decoding 1024×1536 images in `float32` peaks at **32.18 GB HBM**, right on the edge of OOM. [`bench/image-torchtpu-modes.sh`](../bench/image-torchtpu-modes.sh) automatically falls back to `bfloat16` VAE decode if `float32` fails. On TorchTPU, inspect peak HBM with `torch.accelerator.max_memory_allocated()`.

---

## 4-2. Benchmarking Three TorchTPU Execution Modes (2× Speedup)

TorchTPU's default `strict eager` mode synchronizes after every op—safe for debugging, but slow. Two optimizations double generation speed with minimal changes (`v6e-1`, 1024×1536, 40 steps):

| Mode | Configuration | Image #1 (incl. setup/compile) | Steady-State Speed (Image #2+) | Notes |
|---|---|---|---|---|
| **`eager`** (default) | Default | ~31.0s | **31.0s/img** | Good for debugging; per-op sync overhead |
| **`fuse`** | `TORCH_TPU_DEFER_AND_FUSE=1` | 44.0s | **15.46s/img (2.0×)** | Zero code changes; bit-identical latents across VMs |
| **`compile`** | `compile_repeated_blocks()` (`backend="tpu"`) on Transformer blocks | **26.5s** | **14.62s/img (2.1×)** | Fastest warm-up and highest steady-state throughput |

> **Why compile repeated blocks instead of the whole pipeline?**
> Applying `torch.compile(fullgraph=True)` across an entire Diffusers model triggers graph breaks from `Tensor.tolist()` inside `pos_embed` and timer hooks (`time.time()`). Compiling only the core repeated Transformer blocks via `compile_repeated_blocks()` avoids graph breaks cleanly.

### Optional $0 Local CPU `--tiny` Smoke Test

After modifying compile code, download only the config files (no `.safetensors` weights) and verify all three staged phases on your local CPU before booting a TPU:

```bash
# Run in a local CPU venv with diffusers, torchvision, accelerate, and huggingface_hub
uv pip install "diffusers==0.42.1" torchvision transformers accelerate huggingface_hub \
  --extra-index-url https://download.pytorch.org/whl/cpu

# 1) Pull config files only (< 50 MB)
hf download Qwen/Qwen-Image-2.1 --exclude '*.safetensors' '*.bin' 'assets/*' --local-dir /tmp/qi-cfg

# 2) Run staged CPU smoke tests (encode -> COMPILE_BACKEND=eager latent -> decode)
python3 bench/qwen-image-torchtpu.py /tmp/qi-cfg bench/prompt-winter-forest.txt /tmp/qi-smoke \
  --mode staged --phase encode --device cpu --tiny --steps 2 --width 64 --height 64
COMPILE_BACKEND=eager python3 bench/qwen-image-torchtpu.py /tmp/qi-cfg bench/prompt-winter-forest.txt /tmp/qi-smoke \
  --mode staged --phase latent --device cpu --tiny --compile --steps 2 --width 64 --height 64 --seeds 1 --rounds 1
python3 bench/qwen-image-torchtpu.py /tmp/qi-cfg bench/prompt-winter-forest.txt /tmp/qi-smoke \
  --mode staged --phase decode --device cpu --tiny --width 64 --height 64 --vae-dtype bfloat16
```

---

## 4-3. Running Mode Comparison & Batch Generation

> **Avoid double billing**: If `demo-ob` from Chapter 03 is still running, either delete it first (`bin/tpu-down demo-ob`) or reuse it directly with `bin/tpu-setup "$TPU" diffusers` instead of launching a second TPU.

### ① Provision & Stage Model (`--diffusers`)

```bash
# Install torch_tpu + diffusers==0.42.1 + accelerate + torchvision into ~/venv
bin/tpu-race img v6e-1 --diffusers

# Export winner name and zone (replace with your WIN= / ZONE= output)
export TPU=img-ob ZONE=us-east5-b

# Pull weights (skip unused assets/*)
ZONE="$ZONE" HF_EXCLUDE='assets/*' bin/model-pull "$TPU" Qwen/Qwen-Image-2.1
```

### ② Upload Scripts & Run (`bench/image-torchtpu-modes.sh`)

Prompt files use `<name><TAB><prompt>` one-line records (see [`bench/prompt-winter-forest.txt`](../bench/prompt-winter-forest.txt)). Keeping the prompt token length constant across seeds avoids XLA recompilation.

```bash
source config/env.sh

gc compute tpus tpu-vm scp \
  bench/qwen-image-torchtpu.py bench/image-torchtpu-modes.sh bench/prompt-winter-forest.txt \
  "$TPU:~/" --zone="$ZONE"

# Benchmark eager / fuse / compile (3 images each), pick the fastest mode, then generate & decode 20 images (~12–18 min)
# (Uses setsid + nohup to survive SSH disconnects; pass SEEDS=0 to benchmark modes only)
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "(W=1024 H=1536 CMP_SEEDS=3 SEEDS=20 MODES='eager fuse compile' setsid nohup bash ~/image-torchtpu-modes.sh ~/models/Qwen/Qwen-Image-2.1 ~/prompt-winter-forest.txt > ~/out/torchtpu-modes.log 2>&1 < /dev/null &)"
```

### ③ Monitor & Tear Down Immediately on Completion

```bash
# Poll progress until __TORCHTPU_MODES_DONE__ appears
ZONE="$ZONE" bin/tpu-ssh "$TPU" "tail -n 20 ~/out/torchtpu-modes/summary.txt"

# Sync results to $BUCKET and delete the TPU once done (required before Chapter 05)
ZONE="$ZONE" bin/tpu-down "$TPU"
```

---

## 4-4. Comparing JAX Alternatives (`MaxDiffusion`, `torchax`)

`bootstrap/setup.sh` also includes two optional JAX stacks *(note: the reference speeds below are at 1024×1024, whereas Section 4-2 used 1024×1536)*:

- **`--maxdiffusion` (`bench/image-bench.sh`)**: Delivers **0.55s/image** at 1024×1024 on officially supported models like `black-forest-labs/FLUX.2-klein-4B` (trade-off: extending it to unsupported models takes more effort, and `FLUX.2-klein` struggles with Korean text rendering).
- **`--torchax` (`bench/qwen-image-torchax.py`)**: Runs PyTorch `Qwen-Image 2.1` through JAX JIT down to **7.95s/image** at 1024×1024 (requires pinning `torch==2.10.*` and model-specific mask-static patches).
- **Bottom line**: When onboarding new Diffusers models quickly with minimal code changes, **TorchTPU + `fuse` / `compile`** offers the best balance (~14.6s/image at 1024×1536, or ~240 images/hour).

---

## 4-5. Delegate to Antigravity (`torchtpu-image-gen` Skill)

> **Prompt for Antigravity**:
> `"Run Qwen/Qwen-Image-2.1 at 1024×1536 on a v6e-1 with TorchTPU diffusers. Estimate time and cost first; once I approve, compare eager, fuse, and compile over 3 images each, generate 20 images with the winner, pull only summaries and previews into runs/, and delete the TPU immediately."`

Next, scale up to a 4-chip `v6e-4` to serve ~30B LLMs at high throughput with vLLM-TorchTPU and reusable XLA caches:

← [Previous: 03. First Transformers Load on TorchTPU](03-torchtpu-transformers.md) | [Contents](README.md) | **[Next: 05. vLLM-TorchTPU Serving & Compile Caching →](05-vllm-torchtpu-serving.md)**
