# 03. First Transformers Load on TorchTPU

> **Language:** English | [한국어](ko/03-torchtpu-transformers.md)

Running PyTorch models on TPU used to mean rewriting training or inference loops around low-level XLA wrappers. With **TorchTPU (`torch_tpu`)**, you keep your standard PyTorch and Hugging Face Transformers code and simply change the target device from `"cuda"` to **`"tpu"`**.

In this chapter, you validate the script on your local CPU for $0, then load `Qwen/Qwen3-0.6B` on `v6e-1` to test `device_map="tpu"` and measure cold-compile vs. steady-state latency.

---

## 3-1. What `bootstrap/setup.sh` Installs

When a TPU VM turns `ACTIVE`, `bin/tpu-up` and `bin/tpu-setup` run [`bootstrap/setup.sh`](../bootstrap/setup.sh) across all workers. The core TorchTPU installation is concise:

```bash
# Important: without --extra-index-url pointing to PyTorch CPU wheels, uv pulls multi-GB CUDA wheels.
# --index-strategy unsafe-best-match prevents legacy requests (2.28.1) on the CPU index from shadowing PyPI.
uv venv --python 3.12 ~/venv
source ~/venv/bin/activate
uv pip install --index-strategy unsafe-best-match torch_tpu huggingface_hub transformers accelerate \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

Right after install, `setup.sh` verifies TPU device visibility with a 2×2 matrix multiply:

```python
import torch
x = torch.ones((2, 2), device="tpu")
print("TPU OK:", x.device, (x @ x).cpu().sum().item())  # TPU OK: tpu:0 8.0
```

---

## 3-2. Local CPU Smoke Test ($0, Optional)

[`bench/hf-device-map-tpu.py`](../bench/hf-device-map-tpu.py) tests two behaviors automatically:
1. **`device_map="tpu"` support**: Checks whether `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, device_map="tpu")` succeeds directly (falling back to `.to("tpu")` if unsupported).
2. **Cold vs. steady-state latency**: Runs **two consecutive 20-token generations** to separate pass 1 (XLA graph compilation) from pass 2 (cached steady-state execution).

Pass `--tiny` (a randomly initialized miniature Qwen3 model) on your local CPU to verify the script end-to-end in ~5 seconds before spending anything on TPU. If you don't have `torch`, `transformers`, and `accelerate` locally, either skip straight to Section 3-3 or create a lightweight CPU venv (in `--tiny` mode, `-` serves as a placeholder for the model path):

```bash
# One-time setup if torch/transformers/accelerate are not installed locally (CPU only)
# Without uv, use: python3 -m venv .venv && source .venv/bin/activate && pip install ...
uv venv .venv && source .venv/bin/activate
uv pip install torch transformers accelerate --extra-index-url https://download.pytorch.org/whl/cpu

python3 bench/hf-device-map-tpu.py - /tmp/hf-smoke --tiny --device cpu
cat /tmp/hf-smoke/hf-device-map.json
```

Seeing `__HF_DEVICE_MAP_DONE__` confirms the script and arguments work cleanly.

---

## 3-3. Run `Qwen/Qwen3-0.6B` on TPU

Set your TPU name and zone from Chapter 02 (`WIN=` / `ZONE=` printed by `bin/tpu-race`, or your `bin/tpu-up` name and `$ZONE`):

```bash
export TPU=demo-ob ZONE=us-east5-b
```

### ① Cache & Stage the Model (`bin/model-pull`)

Instead of downloading weights to your laptop, `bin/model-pull` downloads directly from Hugging Face on the TPU VM and backs up a copy to `$BUCKET/models/Qwen/Qwen3-0.6B` (~1.5 GB, ~45s on first pull; subsequent pulls from your same-region bucket take seconds):

```bash
# Checks the bucket first; if missing, downloads on the VM with hf and syncs back with gcloud storage rsync
ZONE="$ZONE" bin/model-pull "$TPU" Qwen/Qwen3-0.6B
```

### ② Copy & Run the Benchmark Script

```bash
source config/env.sh

# Upload the verification script to the TPU VM
gc compute tpus tpu-vm scp bench/hf-device-map-tpu.py "$TPU:~/" --zone="$ZONE"

# Run on TPU (outputs go to ~/out/hf-qwen3/ and are synced to $BUCKET by bin/tpu-down)
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "~/venv/bin/python ~/hf-device-map-tpu.py ~/models/Qwen/Qwen3-0.6B ~/out/hf-qwen3"
```

### ③ Reading the Results

Reference measurements on `v6e-1` (`Qwen/Qwen3-0.6B`, `bfloat16`, 20 tokens):
- **`method`: `"device_map"`**, **`param_device`: `"tpu:0"`** — `from_pretrained(..., device_map="tpu")` works out of the box.
- **`torch-tpu 0.2.0` vs. `0.3.0` (`libtpu 0.0.54`, `torch 2.15.0+cpu`, `transformers 5.27.1`)**:

| Mode (`device_map="tpu"`) | Version | Load | Pass 1 (`run 1`, incl. compile) | Pass 2 (`run 2`, steady) | Steady Throughput | Change (`run 2`) |
|---|---|---:|---:|---:|---:|---|
| **Default (`strict eager`)** | `0.2.0` | `2.5s` | `4.43s` | `1.91s` | `10.47 tok/s` | Baseline |
| **Default (`strict eager`)** | **`0.3.0`** | `3.4s` | **`3.30s`** (`-25.5%`) | **`1.34s`** (`-29.8%`) | **`14.93 tok/s`** | **`+42.6%`** |
| **Fused (`DEFER_AND_FUSE=1`)** | `0.2.0` | `2.2s` | `17.93s` | `0.53s` | `37.74 tok/s` | Baseline |
| **Fused (`DEFER_AND_FUSE=1`)** | **`0.3.0`** | `2.4s` | **`12.86s`** (`-28.3%`) | **`0.49s`** (`-7.5%`) | **`40.82 tok/s`** | **`+8.2%`** |

> **Key takeaway**: Never judge TPU speed from the first run alone. Because pass 1 pays XLA compilation overhead, always measure steady-state latency from pass 2 onward. Upgrading to `torch-tpu 0.3.0` also speeds up `strict eager` by **+42.6%** and cuts `DEFER_AND_FUSE=1` compilation time by **28.3%**.

### ④ Tear Down or Reuse for Chapter 04

Chapter 04 also runs on `v6e-1`. **If you are taking a break or provisioning a fresh TPU later, delete this TPU now to avoid idle billing.** If you are continuing directly into Chapter 04, install the Diffusers extras onto the running TPU:

```bash
# Option A) Finish Chapter 03 and stop billing (recommended)
ZONE="$ZONE" bin/tpu-down "$TPU"

# Option B) Reuse the running TPU for Chapter 04 Diffusers
ZONE="$ZONE" bin/tpu-setup "$TPU" diffusers
```

---

## 3-4. Delegate to Antigravity (`torchtpu-serving-bench` Skill)

> **Prompt for Antigravity**:
> `"First verify hf-device-map-tpu.py locally on CPU using --tiny ($0). Once it passes, estimate the cost of a v6e-1 run, get my approval, spin up the TPU, benchmark Qwen/Qwen3-0.6B (device_map='tpu' support and pass 1 vs. pass 2 latency), tear down the TPU immediately, and confirm 0 remaining resources."`

That single prompt drives the entire loop—local verification, cost gate, provisioning, bucket caching, benchmarking, result collection, and zero-billing teardown (~11–15 minutes total, ~$0.5–$0.7).

Next, learn how to run a 33 GB image generation pipeline on a 32 GB `v6e-1` chip and double its speed:

← [Previous: 02. Provisioning TPUs](02-tpu-allocation.md) | [Contents](README.md) | **[Next: 04. Diffusers Image Generation & 2× Speedup →](04-torchtpu-diffusers.md)**
