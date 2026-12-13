# 05. vLLM-TorchTPU Serving & Compile Caching

> **Language:** English | [한국어](ko/05-vllm-torchtpu-serving.md)

To serve 27B–32B LLMs (`bfloat16` weights ~56–62 GB) at high concurrency, pair **`v6e-4` (4 chips, 128 GB total HBM, ~$10.8/hr on-demand)** with **`vllm-torchtpu`**.

In this chapter, you serve an OpenAI-compatible endpoint with `vllm serve` using **`TP=4` (4-chip tensor parallelism)**, measure throughput and **TTFT (Time to First Token)**, and cut XLA cold-start compilation from **7–8 minutes down to ~106 seconds** by pinning KV cache memory and caching compiled graphs in GCS.

---

## 5-1. Watch Out for `vllm-torchtpu` `0.0.0` & Dependency Traps

In [`bootstrap/setup.sh`](../bootstrap/setup.sh), the `--vllm` mode enforces `--index-strategy unsafe-best-match` and a minimum version constraint:

```bash
uv pip install --index-strategy unsafe-best-match \
  torch_tpu huggingface_hub transformers accelerate "vllm-torchtpu>=0.34" \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

- **`0.0.0` placeholder trap**: PyPI hosts an empty `0.0.0` placeholder build of `vllm-torchtpu` with no dependencies. Without a lower bound, a `torch` version conflict causes the resolver to silently install `0.0.0` and report success. `bootstrap/setup.sh` verifies `vllm-torchtpu != "0.0.0"` right after setup.
- **`requests==2.28.1` shadowing trap**: The PyTorch CPU index hosts legacy `requests==2.28.1`, which hides newer PyPI `requests>=2.33.0` needed by `vllm-torchtpu>=0.32` unless `--index-strategy unsafe-best-match` is passed.
- **Runtime layer note (`torch-tpu` pin)**: `vllm-torchtpu-core==0.34.0` currently pins `torch==2.13.0+cpu`, `torch-tpu==0.2.0`, and `libtpu==0.0.50` in PyPI metadata. Keep `--vllm` and `--diffusers` (`torch-tpu 0.3.0`) in separate VMs or venvs.

---

## 5-2. Why Vanilla Compile Caches Still Recompile (and How 99% KV Pinning Fixes It)

Loading weights on `v6e-4` takes only ~10 seconds, while **XLA graph compilation takes ~450–500 seconds (7–8 minutes)**. Because ephemeral TPU VMs lose `~/.cache/vllm` on deletion, `bin/tpu-down` backs it up to `$BUCKET/cache/vllm/`.

However, restoring `~/.cache/vllm` alone **still triggers a 6+ minute full recompile** on the second run:
1. At startup, vLLM measures remaining free HBM in real time to compute how many KV cache blocks fit.
2. The TPU XLA cache key (`compiler_hash`) encodes that **exact KV block count**.
3. Even a few dozen megabytes of run-to-run variance in free HBM changes the KV block count and invalidates the entire cache!

### Solution: Pin KV Cache Memory to 99% of Available HBM (`~/.cache/vllm/kv-pin/`)
[`bench/vllm-bench.sh`](../bench/vllm-bench.sh) and [`bench/vllm-batch.sh`](../bench/vllm-batch.sh) automate this:
- **First run**: Reads `total_hbm_avail_gb` from `serve.log`, saves **99%** (in bytes) to `~/.cache/vllm/kv-pin/<config-hash>`, and `bin/vllm-cache push` uploads it to `$BUCKET` alongside the cache.
- **Subsequent runs**: Passes the pinned byte value via `--kv-cache-memory-bytes`, locking the KV block count deterministically.
- **Measured impact** (`Qwen3.8-27B`, `v6e-4`, `TP=4`): Cold start drops from **461s → 106s** (~6 minutes faster, saving ~$1.1 per restart with zero recompilations).
  *(Note: Because run 1 has no pinned value yet, the reusable cache is built on run 2 once KV pinning takes effect, and reused from run 3 onward.)*

---

## 5-3. Serving & Benchmarking Large Models

### ① Raw `vllm serve` Command (Inside TPU VM)

```bash
source ~/venv/bin/activate
vllm serve ~/models/google/gemma-4-31B-it \
  --served-model-name gemma-4-31B-it \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --port 8000
```

- `--language-model-only`: Disables the vision tower on multimodal Gemma 4 checkpoints for text-only serving, freeing HBM for the KV cache.
- Once listening, verify from a second SSH session inside the VM using `curl -s http://127.0.0.1:8000/health` or `/v1/chat/completions`.

### ② End-to-End Benchmark with Cache Sync

Run these steps in order (**do not run `bin/tpu-down` while the background benchmark is still running**):

**Step 1: Provision `v6e-4` & stage weights**

```bash
# 1. Race v6e-4 + install vllm + auto-pull any existing compile cache from $BUCKET
bin/tpu-race srv v6e-4 --vllm

# 2. Export winner name and zone (match WIN= / ZONE= output), then pull model weights
export TPU=srv-ob ZONE=us-east5-b
ZONE="$ZONE" bin/model-pull "$TPU" google/gemma-4-31B-it
```

**Step 2: Upload & run benchmark script (~15–25 min)**

Signature: `vllm-bench.sh <hf-model-id> <tp=4> <max-model-len=8192> [extra vllm serve flags...]`.

```bash
source config/env.sh
gc compute tpus tpu-vm scp bench/vllm-bench.sh "$TPU:~/" --zone="$ZONE"
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "CONCS='1 8 32 64' nohup bash ~/vllm-bench.sh google/gemma-4-31B-it 4 8192 --language-model-only --kv-cache-dtype=fp8 > ~/out/run-gemma4.log 2>&1 < /dev/null &"
```

**Step 3: Wait for completion, then back up & delete immediately**

```bash
# 1) Confirm the completion marker ('완료: .../out/gemma-4-31B-it') appears at the end of the log
ZONE="$ZONE" bin/tpu-ssh "$TPU" "tail -n 30 ~/out/run-gemma4.log"

# 2) Only after completion: sync ~/out and ~/.cache/vllm to $BUCKET and delete the TPU
ZONE="$ZONE" bin/tpu-down "$TPU"
```

> **Caution 1 (Never import `vllm` while a server is running)**: Avoid running commands like `vllm serve --help` on a VM with an active vLLM server—importing `vllm` can initialize or contend for the TPU device and crash the live server.

> **Caution 2 (97 GB boot disk limit)**: Cloud TPU VMs ship with ~97 GB of disk. Combining 50–60 GB model weights with 20+ GB of `~/.cache/vllm` from an older model can trigger `[Errno 28] No space left on device`. Check `df -h ~` and prune previous model caches before switching large checkpoints.

---

## 5-4. Architecture-Dependent Impact of FP8 KV Cache & `v0.34.0` Gains

Whenever testing serving recipes or flags, **always benchmark the `base` configuration on the same VM** ([`bench/vllm-recipe.sh`](../bench/vllm-recipe.sh)). Results on `v6e-4` differ sharply by model architecture:

- **`google/gemma-4-31B-it`**: `--kv-cache-dtype=fp8` **doubles KV token capacity (56,221 → 112,484)**, boosts concurrency-64 throughput by **+27%** (and up to **1,578.62 tok/s** on `vllm-torchtpu 0.34.0`), and cuts mean TTFT roughly in half.
- **`Qwen/Qwen3.8-27B`**: Because of its hybrid linear-attention architecture (Gated DeltaNet), KV slot sizing is bounded by linear state size—FP8 KV yields no speedup, and `auto` (`base`) achieves the highest throughput (**2,034.67 output tok/s** at concurrency 64 on `v0.34.0`).

### Verified `vllm-torchtpu 0.29.0 → 0.34.0` Performance & Tail-Latency Gains (`Failed requests: 0`)

| Model / Topology | Metric | `v0.29.0` | **`v0.34.0`** | Change |
|---|---|---:|---:|---|
| **`Qwen/Qwen3-0.6B`** (`v6e-1`, `TP=1`, `bf16`) | `c=32` output throughput | `2,146.09 tok/s` | **`4,341.38 tok/s`** | **`2.02× (+102.3%)`** |
| | `c=1` / `c=32` P99 TTFT | `2,972 ms` / `7,151 ms` | **`98.6 ms`** / **`362.6 ms`** | **`-96.7%` / `-94.9%`** |
| **`google/gemma-4-31B-it`** (`v6e-4`, `TP=4`, `fp8` KV) | `c=32` / `c=64` output throughput | `805.76` / `1,054.56 tok/s` | **`1,159.61`** / **`1,578.62 tok/s`** | **`+43.9%` / `+49.7%`** |
| | `c=1` P99 TTFT / `c=64` P99 TPOT | `2,443 ms` / `66.14 ms` | **`234.4 ms`** / **`39.17 ms`** | **`-90.4%` / `-40.8%`** |
| **`Qwen/Qwen3.8-27B`** (`v6e-4`, `TP=4`, `auto` KV) | `c=32` / `c=64` output throughput | `1,135.56` / `1,838.80 tok/s` | **`1,420.12`** / **`2,034.67 tok/s`** | **`+25.1%` / `+10.7%`** |
| | `c=1` / `c=32` P99 TTFT | `2,415 ms` / `6,430 ms` | **`157.0 ms`** / **`1,620 ms`** | **`-93.5%` / `-74.8%`** |

---

## 5-5. Delegate to Antigravity (`torchtpu-serving-bench` Skill)

> **Prompt for Antigravity**:
> `"Benchmark google/gemma-4-31B-it on v6e-4 comparing base vs. FP8 KV cache. Estimate duration and cost for my approval first, run a fair comparison on the same VM with bench/vllm-recipe.sh, push the compile cache to GCS, tear down the TPU, and summarize the results table in runs/."`

Next, put this serving setup to work on thousands of items using preemption-resilient Spot batching:

← [Previous: 04. Diffusers Image Generation & 2× Speedup](04-torchtpu-diffusers.md) | [Contents](README.md) | **[Next: 06. Spot Batch Inference & TPU Economics →](06-spot-batch-and-economics.md)**
