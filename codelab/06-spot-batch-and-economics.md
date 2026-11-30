# 06. Spot Batch Inference & TPU Economics

> **Language:** English | [한국어](ko/06-spot-batch-and-economics.md)

Spinning up a TPU and waiting 6–8 minutes for compilation is overkill for a handful of interactive prompts. **Cloud TPU delivers unmatched price-performance when batch-processing thousands of documents or generating hundreds of images in bulk.**

This chapter walks through **`bin/tpu-batch`**—a preemption-resilient batch driver that resumes without duplicates—and shows how to calculate real-world unit economics.

---

## 6-1. Preemption-Resilient Batch Architecture (`bin/tpu-batch`)

Spot TPUs cost a fraction of on-demand pricing, but GCP can reclaim them at any moment. [`bin/tpu-batch`](../bin/tpu-batch) and [`bench/vllm-batch.sh`](../bench/vllm-batch.sh) protect your job with three mechanisms:

1. **Immediate compile-cache backup on startup**: Waiting until `bin/tpu-down` to back up caches risks losing freshly compiled XLA graphs if a Spot VM is preempted mid-run. Instead, `vllm-batch.sh` pushes `~/.cache/vllm` to `$BUCKET/cache/vllm/` the moment the server passes its health check.
2. **60-second result sync & zero-duplicate resume**: Workers sync outputs to `$BUCKET/jobs/<job>/out/out-*.jsonl` every 60 seconds. After a preemption, the driver provisions a replacement TPU, skips every `id` already recorded with an `"output"` key in `$BUCKET`, and processes **only the remaining items**.
3. **Flexible provisioning (`--any` / `--spot-only`)**: Defaults to `--any` (races on-demand and Spot concurrently across zones); pass `--spot-only` when minimizing cost outweighs queue wait time.

---

## 6-2. Preparing and Running a Batch Job

### ① Prepare `input.jsonl` & Upload to GCS

Create a JSONL file with one request per line (`id` required; supports `messages` or `prompt`):

```json
{"id": "doc-0001", "messages": [{"role": "user", "content": "Summarize the following text in three sentences: ..."}], "max_tokens": 512}
{"id": "doc-0002", "messages": [{"role": "user", "content": "Summarize the following text in three sentences: ..."}], "max_tokens": 512}
```

Upload it to `$BUCKET/jobs/<job-name>/input.jsonl`:

```bash
source config/env.sh
gc storage cp my-input.jsonl "$BUCKET/jobs/my-summary-job/input.jsonl"
```

### ② Run `bin/tpu-batch` (Foreground Driver)

```bash
# Default uses --any (on-demand + Spot race). Pass --spot-only for lowest cost. Append vllm serve flags after '--'
MAXLEN=16384 CONCURRENCY=64 \
  bin/tpu-batch my-summary-job google/gemma-4-31B-it v6e-4 \
  -- --language-model-only --kv-cache-dtype=fp8

# Spot-only example (may fail to allocate within 60m in congested regions)
# MAXLEN=16384 CONCURRENCY=64 bin/tpu-batch my-summary-job google/gemma-4-31B-it v6e-4 --spot-only -- --language-model-only --kv-cache-dtype=fp8
```

- Progress counts print every 60 seconds and log to `logs/batch-my-summary-job/driver.log`.
- On completion, `bin/tpu-batch` calls `bin/tpu-down` automatically and prints `__BATCH_OK__`.
- If a single TPU run exceeds `TIMEOUT_MIN` (default `180` minutes), the driver automatically tears down the TPU to prevent runaway billing and prints `__BATCH_TIMEOUT__` (re-run the exact same command to resume; set `KEEP_ON_TIMEOUT=1` only if you intentionally want the TPU left running).
- Pressing `Ctrl+C` triggers automatic cleanup of the active TPU; verify `CLEAN` afterward with `bin/check-clean`.

### ③ Download Completed Outputs

```bash
mkdir -p logs/out-my-summary-job
gc storage cp "$BUCKET/jobs/my-summary-job/out/out-*.jsonl" logs/out-my-summary-job/
```

---

## 6-3. Real-World TPU Unit Economics

Estimating total job time from short synthetic benchmarks often misleads. **Re-estimate total ETA and cost from your actual steady-state throughput (items/sec or images/sec) measured during the first 5 minutes.**

### Case 1: Structured Analysis of 13,709 Long Documents on a 31B Model (`v6e-4`, ~$10.8/hr)
- **Workload**: ~24.56M input tokens + ~7.28M output tokens (`Gemma 4 31B`, FP8 KV, concurrency 64–96)
- **Observed throughput**: **~1.9 items/sec** (including a simulated preemption where the TPU was force-deleted mid-run—the replacement resumed the remaining 6,785 items with **0 duplicates and 0 failures**)
- **Total cost**: ~$29 across two on-demand `v6e-4` runs totaling 161 minutes → **~$2.1 per 1,000 items (~0.2¢/item)**, and less than half that on Spot.
- **Bonus optimization**: Keeping the leading system prompt identical across requests pushes vLLM **prefix caching** hit rates to ~50%, making long system instructions nearly free.

### Case 2: High-Resolution (1024×1536) Batch Image Generation (`v6e-1`, TorchTPU `compile`)
- **Observed speed**: 26.5s for image #1, then **14.62s/image steady state** (~**240 images/hour**)
- **Unit cost**:
  - On `v6e-1` on-demand (~$2.7/hr): generating ~100 images in 30 minutes (including ~4 min for boot and model sync) costs ~$1.35 → **~$0.013/image**
  - Drops **below $0.01/image** on Spot capacity.

---

## 6-4. Delegate Large Batch Jobs to Antigravity (`/goal` Recommended)

For batch jobs lasting 30+ minutes, pair your prompt with `/goal` so Antigravity monitors progress through completion and final cleanup verification:

> **Prompt for Antigravity**:
> `"/goal Process the 5,000 items in $BUCKET/jobs/my-summary-job/input.jsonl using Gemma 4 31B with FP8 KV. Check the input count and estimate the cost range for my approval first, run bin/tpu-batch with Spot, report back 5 minutes after startup with real items/sec and projected ETA/cost, and verify 0 remaining resources once finished."`

In the final chapter, learn how to verify $0 billing across all five resource types and manage bucket storage costs:

← [Previous: 05. vLLM-TorchTPU Serving & Compile Caching](05-vllm-torchtpu-serving.md) | [Contents](README.md) | **[Next: 07. Safe Teardown & Zero-Billing Verification →](07-cleanup-and-zero-billing.md)**
