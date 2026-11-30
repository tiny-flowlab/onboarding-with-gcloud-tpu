# TorchTPU Hands-On Codelab with Antigravity and gcloud CLI

> **Language:** English | [한국어](ko/README.md)

A practical onboarding codelab for **PyTorch / local GPU (CUDA) developers** who are new to Google Cloud and Cloud TPUs. **Work alongside an AI coding agent (Antigravity) to provision TPUs with zero billing surprises; load, accelerate, serve, and batch-process language and image models on TorchTPU; and tear down all resources cleanly to 0 billable resources.**

---

## Moving from Local CUDA to Cloud TPU

If you are used to running models on an NVIDIA GPU (`cuda`) in your workstation or lab server, your PyTorch model code stays nearly identical on Cloud TPU—only **where the hardware runs and how storage is persisted** change.

| Area | Local GPU (CUDA) | Cloud TPU (`onboarding-with-gcloud-tpu`) |
|---|---|---|
| **Compute device** | Dedicated GPU in your machine (`device="cuda"`) | Ephemeral remote TPU VM (`device="tpu"`) |
| **Billing model** | Owned hardware (electricity only) | Billed by the second while `ACTIVE` → **delete immediately when done** |
| **Model storage** | Local SSD / `~/.cache/huggingface` | **Same-region private GCS bucket** (weights & caches persist after TPU deletion) |
| **Core stack** | PyTorch, Transformers, Diffusers, vLLM | TorchTPU + the same Transformers / Diffusers / vLLM-TorchTPU APIs |

### 30-Second TPU Cheat Sheet (for CUDA Developers)

| Term | What It Means |
|---|---|
| **`v6e-1` / `v6e-4`** | 1 `v6e` chip (**32 GB HBM**, ~$2.7/hr on-demand) / 4 chips (**128 GB HBM**, ~$10.8/hr on-demand) |
| **HBM (High Bandwidth Memory)** | TPU's equivalent of GPU **VRAM** (models exceeding 32 GB require staged loading on `v6e-1` or `TP=4` on `v6e-4`) |
| **XLA compilation** | Static-graph compiler for TPU. The first run (or a new tensor shape) incurs compile time; subsequent runs run much faster |
| **`Spot` (preemptible)** | Deeply discounted capacity that GCP can reclaim with short notice when demand spikes |
| **`TP=4` (Tensor Parallelism)** | Splits large models (e.g., 27B–31B) across 4 TPU chips for combined HBM and parallel inference |

---

## Prerequisites

Prepare the following on your local machine before Chapter 00 (Chapters 00 and 01 verify everything at $0):

1. **Clone the repository and choose your track**
   - Clone and enter the project directory:
     ```bash
     git clone https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu.git onboarding-with-gcloud-tpu && cd onboarding-with-gcloud-tpu
     ```
   - **Terminal-only track**: Complete 100% of the codelab using raw `gcloud` commands and `bin/*` scripts—Antigravity (`agy`) is optional (check Section 0-0, then jump to Chapter 01).
   - **Antigravity track**: Launch `agy` in this directory to activate `AGENTS.md` rules, on-demand skills, and billing safety hooks automatically.
2. **Google Cloud (GCP) project & billing**
   - Create a GCP project ([official guide](https://cloud.google.com/resource-manager/docs/creating-managing-projects)) and link a billing account or TPU Builder credits ([Billing console](https://console.cloud.google.com/billing)).
3. **`gcloud CLI` (Google Cloud SDK) installed & authenticated**
   - Every provisioning, SSH, bucket, and cleanup step runs through `gcloud`.
   - Verify install: `gcloud --version` (or `~/.local/google-cloud-sdk/bin/gcloud`)
   - Authenticate: `gcloud auth login`
4. **Local baseline tools**
   - Linux / WSL2 / macOS shell (`bash` or `zsh`), `git`, `python3`, `curl`
   - Optional $0 CPU smoke tests (`--tiny --device cpu` in Chapters 03–04) require `torch` and `transformers` via `uv` (or `python3 -m venv` + `pip`).
5. **Hugging Face account/token (optional)**
   - The default models in this codelab (`Qwen3-0.6B`, `Qwen-Image-2.1`, `gemma-4-31B-it`) are public (`gated=false`) and need no token. Set `HF_TOKEN` only when using gated models.

> **Interactive Browser Reader (Optional)**: Run `python3 -m http.server 8080` from the repository root and open `http://localhost:8080/site/` for a sidebar, progress tracker, EN/KO switcher, and copy buttons.

---

## How Each Chapter Is Structured

Chapters 00–07 present **three perspectives side by side**:
1. **Raw Commands (`gcloud` / Console)**: See the exact underlying APIs and flags.
2. **Repository Scripts (`bin/*`, `bench/*`)**: Run hardened one-liners that prevent common mistakes.
3. **Antigravity Control (Prompts · Skills · Hooks)**: Learn how to delegate tasks to the agent safely under `AGENTS.md`, `.agents/skills/`, and `.agents/hooks.json`.

---

## Three Data & Billing Rules to Remember

- **Rule 1 (Ephemeral compute)**: Queued TPUs (`WAITING_FOR_RESOURCES` / `PENDING`) cost **$0**, but billing starts by the second once `ACTIVE` / `RUNNING`. Delete TPUs as soon as your job finishes.
- **Rule 2 (Same-region bucket persistence)**: Store multi-gigabyte weights, XLA caches, and raw logs in a private GCS bucket in the **same region** as your TPU ($0 intra-region transfer, ~$0.02/GB-month). Keep local disk usage under 10 GB.
- **Rule 3 ($0 validation first)**: Finish quota lookups, model size/license checks, and CPU `--tiny` smoke tests before provisioning any TPU.

---

## Table of Contents & Estimated Cost

| Chapter | Topic | Est. Time | Est. GCP Cost |
|---|---|---|---|
| [00. Pre-Flight Setup & Antigravity Guardrails](00-antigravity-control.md) | Inspect GCP/`gcloud`/local tools, `AGENTS.md` rules, `.agents/skills/` runbooks, `.agents/hooks.json` gates, `/plan` workflow | 10 min | **$0** |
| [01. Environment Check, Quotas & Private Bucket](01-env-and-bucket.md) | Auto-generate `.env` (`bin/init-env`), discover existing `gcloud`, avoid regional quota illusions (`view=FULL`), create same-region bucket | 10 min | **$0** (empty bucket) |
| [02. Provisioning TPUs (Queue · Flex-start · Race)](02-tpu-allocation.md) | Cloud TPU queued resources vs. GCE Flex-start, racing zones & Spot with `bin/tpu-race`, synchronous cleanup of losers | 10 min (excl. wait) | Bills once `ACTIVE` (`v6e-1` ~$2.7/hr) |
| [03. First Transformers Load on TorchTPU](03-torchtpu-transformers.md) | `bootstrap/setup.sh`, `device="tpu"` & `device_map="tpu"`, `Qwen/Qwen3-0.6B` cold compile vs. steady-state latency | 15 min | `v6e-1` **~$0.5–$0.7** |
| [04. Diffusers Image Generation & 2× Speedup](04-torchtpu-diffusers.md) | Staged loading `Qwen/Qwen-Image-2.1` (33 GB on 32 GB HBM), `eager` vs. `DEFER_AND_FUSE` vs. `torch.compile`, JAX comparison | 25–35 min | `v6e-1` **~$1.2–$1.8** |
| [05. vLLM-TorchTPU Serving & Compile Caching](05-vllm-torchtpu-serving.md) | `v6e-4` `TP=4` serving, architecture-dependent FP8 KV gains, 99% KV pinning + GCS cache cutting cold-start time by ~75% | 30–45 min | `v6e-4` **~$5–$8** (Spot discounts) |
| [06. Spot Batch Inference & TPU Economics](06-spot-batch-and-economics.md) | Preemption-resilient `bin/tpu-batch`, immediate cache push, real-world cost math for 10k+ docs & 100 images | Workload-dependent | Deep Spot savings |
| [07. Safe Teardown & Zero-Billing Verification](07-cleanup-and-zero-billing.md) | `bin/tpu-down`, five-point resource audit (`bin/check-clean`), `bin/model-gc`, logging experiments in `runs/` | 5 min | **Back to $0** |
| [Appendix. Kaggle TPU & Troubleshooting](08-alternative-runtimes-and-troubleshooting.md) | Running `v5litepod-8` via Kaggle CLI, fixes for `stockout`, disk exhaustion, hook schemas & missing packages | 10 min | **$0** |

> Tip: You can complete Chapters 00–01 and the `--tiny --device cpu` smoke tests in Chapters 03–04 entirely on your local machine for **$0**.
