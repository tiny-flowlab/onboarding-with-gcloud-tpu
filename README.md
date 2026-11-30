# onboarding-with-gcloud-tpu — TorchTPU Starter Kit & Hands-On Codelab for Antigravity and gcloud CLI

> **Language:** English | [한국어](README.ko.md)

An end-to-end onboarding toolkit for PyTorch developers and Google TPU Builder participants getting started with Cloud TPU. **Use an AI coding agent (Antigravity, `agy`) or standard terminal commands (`gcloud`) to provision TPUs with zero billing surprises; load, accelerate, serve, and batch-process language and image models on TorchTPU; and tear down all resources cleanly to $0.**

This repository provides two things side by side:
1. **Production-ready Antigravity guardrails & operational scripts** (`AGENTS.md`, `.agents/skills/`, `.agents/hooks.json`, `bin/*`, `bootstrap/*`, `bench/*`)
2. **Step-by-step hands-on codelab** ([codelab/README.md](codelab/README.md) — raw `gcloud` commands + wrapper scripts + Antigravity prompts in every chapter)

---

## Three Core Operating Principles

| Principle | How It Works |
|---|---|
| **1. Treat TPUs as ephemeral compute** | Queued requests (`WAITING_FOR_RESOURCES` / `PENDING`) cost $0, but billing starts by the second the moment a TPU turns `ACTIVE` / `RUNNING`. Delete TPUs immediately when a run finishes and verify zero remaining resources with `bin/check-clean`. |
| **2. Keep data in a same-region private GCS bucket** | Store multi-gigabyte model weights, XLA compilation caches, and raw outputs in a private GCS bucket in the same region as your TPUs. Never download large weights to your local machine (keep local disk usage under 10 GB). |
| **3. Enforce agent guardrails in two layers** | Alongside `AGENTS.md` rules and `.agents/skills/` runbooks, `.agents/hooks.json` intercepts billable creation commands (`force_ask`) and blocks dangerous remote kill patterns (`deny`) before execution. |

---

## 5-Minute Quick Start ($0 Pre-Flight Check)

This toolkit works both **standalone in any terminal (`gcloud` + `bin/*`)** and **with Antigravity (`agy`)**. You can complete every chapter and script in the codelab without installing Antigravity.

> **Prerequisites**: Create a GCP project ([official guide](https://cloud.google.com/resource-manager/docs/creating-managing-projects)), link a billing account or credits ([Billing console](https://console.cloud.google.com/billing)), and run `gcloud auth login`. Once authenticated, `bin/init-env` below populates `.env` automatically.

```bash
# 0. Clone the repository
git clone https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu.git onboarding-with-gcloud-tpu
cd onboarding-with-gcloud-tpu

# 1. Auto-generate local .env from your gcloud config & existing bucket ($0, gitignored)
bin/init-env
# Edit .env only if you want to override defaults (or create manually: cp .env.example .env)

# 2. Run the $0 environment check (a missing bucket warning is expected before Chapter 01)
bin/check-env

# 3. Verify zero active or queued billable resources
#    (On a brand-new project, run after enabling APIs in Chapter 01; CHECK_FAILED is expected beforehand)
bin/check-clean

# 4. (Optional) Launch Antigravity in this directory
agy
```

> **Interactive Browser Reader (Optional)**: Run `python3 -m http.server 8080` from the repository root and open `http://localhost:8080/site/` for a chapter sidebar, progress tracking, EN/KO switcher, and one-click code copy. *(The same `/site/` path works directly on GitHub Pages.)*

If you launched Antigravity, start with a zero-cost inspection prompt like:
> `"Check my .env setup and verify actual per-zone TPU quotas in us-east5. Do not create any billable resources."`

---

## Repository Structure

```text
onboarding-with-gcloud-tpu/
├── AGENTS.md                  # Always-on Antigravity rules (cost gates, 10GB cap, $0 cleanup)
├── README.ko.md               # Korean project overview
├── .agents/
│   ├── hooks.json             # Lifecycle hooks (SessionStart · PreToolUse · Stop)
│   ├── hooks/                 # Cost-confirmation (force_ask) & hazard-blocking (deny) scripts
│   └── skills/                # 4 on-demand runbooks (onboarding, lifecycle, serving, image gen)
├── .env.example               # Local environment template (used by bin/init-env or manual copy)
├── config/env.sh              # Shared env loader & validator (bash / zsh compatible)
├── bin/                       # CLI tools for provisioning, SSH, model caching, batching & cleanup
├── bootstrap/setup.sh         # TPU VM bootstrapper (TorchTPU, vLLM, Diffusers, JAX)
├── bench/                     # Verified TorchTPU model loading, benchmarking, image & batch scripts
├── codelab/                   # English codelab (Chapters 00–07 + Appendix 08)
│   └── ko/                    # Korean codelab (Chapters 00–07 + Appendix 08)
├── site/                      # Browser-based EN/KO codelab reader
└── runs/                      # Experiment report template & local run logs
```

---

## Command Reference

| Command | Billing | Description |
|---|---|---|
| `bin/init-env` | $0 | Auto-generate `.env` from active `gcloud` account, project, and same-region bucket |
| `bin/check-env` | $0 | Validate `.env`, `gcloud` auth, enabled APIs, bucket settings, and 10 GB local disk cap |
| `bin/check-clean` | $0 | Confirm 0 queued TPU requests, TPU VMs, Flex-start VMs, disks, and reserved IPs across all zones |
| `bin/tpu-status` | $0 | List all queued and active TPU resources |
| `bin/tpu-up <name> [v6e-1] [--spot] [--vllm\|--diffusers]` | **Bills once ACTIVE** | Queue a single-zone TPU, wait until `ACTIVE`, and run bootstrap |
| `bin/tpu-race <prefix> [v6e-1] [--vllm\|--diffusers]` | **Bills once ACTIVE** | Race on-demand + Spot across zones, keep the first `ACTIVE` TPU, and cancel the rest |
| `bin/tpu-ssh <tpu> "<cmd>"` | While TPU is running | Run a command across all TPU VM workers (`--worker=all`) |
| `bin/model-pull <tpu> <hf-model-id>` | While TPU is running | Sync weights from `$BUCKET` if cached, or download on VM from HF and back up to `$BUCKET` |
| `bin/vllm-cache pull\|push <tpu> \| ls` | Bucket storage | Sync vLLM XLA compilation cache with `$BUCKET` (~75% faster cold starts) |
| `bin/tpu-batch <job> <hf-model-id> [v6e-4]` | **Bills once ACTIVE** | Run preemption-resilient batch inference with automatic resume |
| `bin/tpu-down <tpu>` | Stops billing | Sync `~/out` and compile caches to `$BUCKET`, then delete the TPU immediately |
| `bin/results-pull <tpu> <run-name>` | $0 | Pull summaries and previews (≤ 1 MB) from `$BUCKET/results/` into `runs/` |
| `bin/model-gc [--delete <id>...]` | Reduces storage cost | Audit cached model sizes, last-used dates, and monthly storage cost; delete stale models |
| `bin/check-public-ready` | $0 | Scan files for hardcoded project IDs, accounts, or secrets before committing |

Continue to the **[Codelab Table of Contents (codelab/README.md)](codelab/README.md)**.

---

## Verification Baseline & Billing Notice

- **Verification baseline**: Package versions (`diffusers==0.42.1`, `vllm-torchtpu>=0.29`, `torchax==0.0.13`) and reference hourly rates (`v6e-1` ~$2.7/hr, `v6e-4` ~$10.8/hr) were verified in **`us-east5` as of November 2026**. Actual pricing varies by region, Spot availability, and GCP billing terms—check [Google Cloud TPU Pricing](https://cloud.google.com/tpu/pricing) for current rates.
- **Billing responsibility**: You are solely responsible for creating, maintaining, and deleting all cloud resources (TPUs, Compute Engine VMs, disks, GCS storage, and networking) under your GCP account. Always verify `CLEAN` with `bin/check-clean` when finished.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
