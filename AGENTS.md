# onboarding-with-gcloud-tpu — Antigravity Agent Operating Rules

Always-on workspace rules for safely onboarding and running experiments on Google Cloud TPU (focused on TorchTPU) and the Google TPU Builder program.

## 1. Language & Communication (Highest Priority)
- Always respond in the user's language (English by default; Korean if the user writes in Korean). Keep status updates and short async completion lines in the user's language, even right after long command logs.
- Explain cloud and infrastructure concepts clearly without assuming prior GCP experience. Whenever a decision is required, use `ask_question` with **2–4 multiple-choice options (recommended option first, stating estimated cost and risk for each choice)**.

## 2. Personal Config Separation & Security
- Keep project IDs, GCS bucket names, personal accounts, and notification script paths strictly in local `.env` (gitignored). Never hardcode them in code, docs, or scripts.
- Run `bin/check-public-ready` before committing or sharing externally to guarantee zero secret or PII leaks.

## 3. Pre-Flight Cost Checks & Zero-Billing Teardown (Highest Priority)
- A TPU is **ephemeral compute** billed by the second from the moment it turns `ACTIVE` / `RUNNING`. Queued states (`WAITING_FOR_RESOURCES` / `PENDING`) cost $0, but billing begins immediately upon provisioning.
- Cap TPU queue wait time (`WAITING_FOR_RESOURCES` / `PENDING`) at **60 minutes maximum**. If capacity is not granted within 60 minutes, cancel and delete the request immediately, verify with `bin/check-clean`, and report to the user.
- Before executing any command that creates or deletes billable cloud resources (`bin/tpu-up`, `bin/tpu-race`, `bin/tpu-batch`, `gcloud compute tpus ... create`, `gcloud compute instances create`, bucket creation, bulk deletion, etc.), always present and get explicit user approval for:
  1. **Estimated hourly and total cost** (`unit rate × chip count × expected hours`), and
  2. **Potential orphaned resources on failure/abort and the cleanup procedure**.
- Complete all **$0 local checks** before provisioning a TPU: `view=FULL` quota lookup, Hugging Face API model size/architecture/license check, `uv pip install --dry-run`, and CPU `--tiny` smoke tests.
- Immediately after work finishes, run `bin/tpu-down` to sync `~/out` and compile caches to `$BUCKET` and delete the TPU, then **verify and report 0 remaining TPUs, queued requests, Flex-start VMs, disks, and reserved IPs with `bin/check-clean`**.

## 4. Data Placement & 10 GB Local Disk Cap
- Keep total local disk usage for this project **under 10 GB** (notify the user in advance if an operation could exceed this limit).
- Store model weights, datasets, checkpoints, and large raw outputs in a **same-region private GCS bucket (`$BUCKET`)** rather than downloading large models locally:
  - `$BUCKET/models/<hf-model-id>/`: Model weights (audit models unused for 30+ days with `bin/model-gc`; delete only after user approval)
  - `$BUCKET/cache/vllm/`: vLLM XLA compilation caches and pinned KV memory values
  - `$BUCKET/results/<tpu-name>/`: Raw experiment outputs (`bin/results-pull` fetches only files ≤ 1 MB into `runs/`)
  - `$BUCKET/jobs/<job-name>/`: Spot batch job inputs and outputs

## 5. Model Provenance & Package Verification
- Default strictly to **official publisher organizations on Hugging Face** (e.g., `Qwen/`, `google/`, `black-forest-labs/`). Always get prior approval before using third-party fine-tuned, quantized, or uncensored models.
- Never guess model specs from memory—query the Hugging Face API in real time for current model IDs, parameter counts (`safetensors.total`), licenses, and `gated` status.
- Before installing CLI tools, check existing paths (`~/.local`, `/opt`, `~/.config`, etc., not just `$PATH`) to avoid duplicate installs. After installing Python packages, verify the actual installed version (checking for `0.0.0` placeholder builds).

## 6. Antigravity Control & Remote Execution Safety
- For complex experiments or new setups, align on the plan and estimated cost first via `/plan`.
- When a task matches an on-demand skill in `.agents/skills/` (`tpu-onboard-check`, `tpu-lifecycle`, `torchtpu-serving-bench`, `torchtpu-image-gen`), read its `SKILL.md` first and follow the runbook.
- Never chain process termination with a restart on one line (`pkill -f <pattern>; <restart-cmd>`), locally or over SSH—it kills your own shell and triggers SSH retries. Always inspect PIDs first with `pgrep -f '[p]attern'` and run a standalone `kill <PID>`.
- Never poll background jobs with a self-matching `pgrep -f` loop. Use Antigravity's async task notifications, `kill -0 <PID>`, or explicit completion markers (`__DONE_...__`).
- After every experiment, record the objective, TPU config, active duration, estimated cost, package versions, and results table in `runs/<YYYY-MM-DD>-<summary>/README.md`.
