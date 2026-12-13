---
name: torchtpu-serving-bench
description: >-
  Load LLMs on TorchTPU (Transformers and vLLM-TorchTPU), reuse XLA compile caches, benchmark throughput
  across concurrency levels (vllm-bench.sh), compare thinking-mode prompts (vllm-prompt.sh), run
  preemption-resilient batch jobs (bin/tpu-batch), and report in runs/. Examples: "Run Qwen3-0.6B on TorchTPU",
  "Benchmark Gemma 4 vLLM throughput on v6e-4", "Run a 10k batch job", "Qwen3-0.6B TorchTPU로 올려봐",
  "v6e-4에서 Gemma 4 vLLM 처리량 재줘", "1만 건 배치 돌려줘".
---

# TorchTPU LLM Loading, vLLM Serving & Batch Runbook (`torchtpu-serving-bench`)

Follow `tpu-lifecycle` for provisioning, teardown, and safety rules. This runbook covers TorchTPU LLM execution and vLLM optimization. Always respond in the user's language (English by default; Korean if the user writes in Korean).

## 1. $0 Pre-Flight Verification (Before Provisioning)
1. **Verify official model ID & memory footprint**:
   - Query `curl -s "https://huggingface.co/api/models/<org>/<model>"` for `safetensors.total` (`× 2` ≈ bf16 bytes), `gated`, and `config.architectures`.
   - Size weights + KV cache against 32 GB HBM per `v6e` chip (e.g., 27B–31B bf16 ≈ 56–62 GB fits `v6e-4` with `TP=4`).
2. **Local CPU smoke test (mandatory after script edits)**:
   - Run `python3 bench/hf-device-map-tpu.py - /tmp/hf-smoke --tiny --device cpu` to catch code and argument bugs at $0.
3. **Verify thinking-mode templates (when using `vllm-prompt.sh`)**:
   - Inspect `chat_template.jinja` in the HF repo for supported `enable_thinking` / `reasoning_effort` values and the matching vLLM `--reasoning-parser` (e.g., Qwen3.8 accepts `low`/`medium`/`xhigh`, rejecting `high`).

## 2. Path A — Direct Transformers Loading (`device="tpu"` / `device_map="tpu"`)
Best for small models and single-chip verification (uses the default `bootstrap/setup.sh` install):
1. `ZONE=.. bin/tpu-up <name> v6e-1` (or `bin/tpu-race`)
2. `ZONE=.. bin/model-pull <name> Qwen/Qwen3-0.6B`
3. Copy and run `bench/hf-device-map-tpu.py`:
   ```bash
   source config/env.sh
   gc compute tpus tpu-vm scp bench/hf-device-map-tpu.py "$TPU:~/" --zone="$ZONE"
   ZONE="$ZONE" bin/tpu-ssh "$TPU" "~/venv/bin/python ~/hf-device-map-tpu.py ~/models/Qwen/Qwen3-0.6B ~/out/hf-check"
   ```
4. Compare the first generation pass (includes XLA compilation) against the second pass (cached steady-state execution).

## 3. Path B — High-Throughput vLLM-TorchTPU Serving & Benchmarking (`--vllm`)
1. Provision with `bin/tpu-race <prefix> v6e-4 --vllm` (`tpu-setup` installs `vllm-torchtpu>=0.34` with `--index-strategy unsafe-best-match` and automatically pulls matching compile caches from `$BUCKET`).
   - *Layer note*: `vllm-torchtpu-core==0.34.0` currently pins `torch==2.13.0+cpu`, `torch-tpu==0.2.0`, and `libtpu==0.0.50` in PyPI metadata—keep `--vllm` separate from pure `torch-tpu 0.3.0` (`--diffusers`/default) venvs.
   - Reference `v0.34.0` throughput (`CONCS="1 8 32 64"`, `Failed requests: 0`): `Qwen/Qwen3-0.6B` (`v6e-1`, `c=32`) **4,341 tok/s**; `google/gemma-4-31B-it` (`v6e-4`, `fp8`, `c=64`) **1,579 tok/s**; `Qwen/Qwen3.8-27B` (`v6e-4`, `auto`, `c=64`) **2,035 tok/s**.
2. **Understand XLA compile caching & KV memory pinning**:
   - Most of a vLLM TPU server's cold start (6–8 min) is spent in XLA compilation.
   - Because the TPU cache key (`compiler_hash`) includes the **allocated KV block count**, tiny run-to-run fluctuations in free HBM invalidate the entire cache.
   - `bench/vllm-bench.sh` and `bench/vllm-batch.sh` pin **99% of available HBM** (`total_hbm_avail_gb`) on the first run into `~/.cache/vllm/kv-pin/` and pass `--kv-cache-memory-bytes` on subsequent runs (cutting cold start from ~460s to ~106s).
   - Keep serving flags such as `--max-model-len` consistent per model to preserve cache hits.
3. **Measure throughput (`bench/vllm-bench.sh`)**:
   ```bash
   gc compute tpus tpu-vm scp bench/vllm-bench.sh "$TPU:~/" --zone="$ZONE"
   ZONE="$ZONE" bin/tpu-ssh "$TPU" "nohup bash ~/vllm-bench.sh <hf-model-id> 4 8192 --language-model-only > ~/out/run-bench.log 2>&1 < /dev/null &"
   ```
   - When evaluating FP8 KV cache (`--kv-cache-dtype=fp8`), **always benchmark the `base` config on the same VM** (`bench/vllm-recipe.sh`). For example, Gemma 4 31B gains +27% throughput at concurrency 64 with FP8 KV, whereas Qwen3.8-27B gains nothing due to its hybrid linear attention architecture.
   - Never run commands that import `vllm` (even `vllm serve --help`) on a VM with a live vLLM server—it can conflict with the active TPU device.
4. **Prompt & thinking-mode comparison (`bench/vllm-prompt.sh`)**:
   - Upload the user's unmodified prompt as `bench/<name>-prompt.txt` and collect outputs, token throughput, and TTFT for thinking mode off vs. on.

## 4. Path C — Preemption-Resilient Batch Processing (`bin/tpu-batch`)
Best for thousands of summarization or classification requests where TPU price-performance excels:
1. Upload JSONL records (`{"id": "...", "messages": [...]}`) to `$BUCKET/jobs/<job-name>/input.jsonl`.
2. After the first 5 minutes of processing, use the observed items/sec rate to recalculate total ETA and cost.
3. Launch:
   ```bash
   MAXLEN=16384 CONCURRENCY=64 bin/tpu-batch <job-name> <hf-model-id> v6e-4 --any -- --language-model-only --kv-cache-dtype=fp8
   ```
   - `vllm-batch.sh` pushes the compile cache to `$BUCKET` right after startup so replacement VMs recover quickly on preemption, and skips IDs already saved under `$BUCKET/jobs/<job-name>/out/` for zero-duplicate resume.

## 5. Teardown & Reporting (`runs/`)
1. Run `ZONE="$ZONE" bin/tpu-down "$TPU"` and confirm 0 remaining resources with `bin/check-clean`.
2. Pull summaries via `bin/results-pull "$TPU" <YYYY-MM-DD>-<summary>` and record topology, active duration, estimated cost, versions, and throughput/quality tables in `runs/<run-name>/README.md`.
