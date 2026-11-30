# 00. Pre-Flight Setup & Antigravity Guardrails

> **Language:** English | [한국어](ko/00-antigravity-control.md)

On a local GPU, an infinite loop or hung script only costs electricity. On Cloud TPU, you rent remote accelerators **billed by the second**—a single oversight translates directly into cloud spend.

This chapter covers two essentials before you provision anything:
1. **Your $0 baseline**: Verify that `gcloud CLI`, your GCP project, and billing are ready.
2. **Three-layer agent guardrails**: Understand how rules, skills, and hooks prevent an AI coding agent (Antigravity) from causing billing leaks.

---

## 0-0. Check Local Prerequisites (GCP · `gcloud CLI` · Tools)

Verify from your terminal that your machine can talk to GCP ($0 cost):

```bash
# 1) Check existing gcloud installs first (avoid duplicate installs)
command -v gcloud || ls ~/.local/google-cloud-sdk/bin/gcloud ~/google-cloud-sdk/bin/gcloud 2>/dev/null

# 2) Verify CLI version and active Google account
gcloud --version
gcloud auth list

# 3) List accessible GCP project IDs
gcloud projects list
```

- **If `gcloud` is not installed**: Follow the [official Google Cloud CLI installation guide](https://cloud.google.com/sdk/docs/install), then sign in with `gcloud auth login`.
- **If you have no project or billing linked**: Create a GCP project using the [official GCP project creation guide](https://cloud.google.com/resource-manager/docs/creating-managing-projects) and attach a billing account or credits in the [Google Cloud Billing console](https://console.cloud.google.com/billing). Once your project and login are ready, `bin/init-env` in Chapter 01 populates `.env` automatically. *(Any GCS bucket in the same project is accessible from TPU VMs via `--scopes=cloud-platform`.)*
- **Verify basic local tools**: Confirm `git --version`, `python3 --version`, and `curl --version` work inside your cloned repository directory.

> **Using the terminal without Antigravity (`agy`)?**
> Sections 0-1 through 0-5 explain Antigravity's safety hooks and skills. If you plan to run raw `gcloud` commands and `bin/*` scripts directly in your terminal, jump straight to **[01. Environment Check, Quotas & Private Bucket →](01-env-and-bucket.md)** after checking Section 0-0.

---

## 0-1. Why Guardrails Matter for TPU Workflows

Early real-world experiments exposed several failure modes when applying local-GPU habits to Cloud TPU:

- **Idle billing from self-matching polls**: A `pgrep -f` polling loop matched its own shell command line and never exited, leaving a ~$10/hr `v6e-4` idle for 10 minutes.
- **Self-terminating remote commands**: Chaining `pkill -f bench.sh && bash bench.sh` over SSH killed the active SSH shell itself, prompting `gcloud` to retry the command automatically.
- **Quota illusions & duplicate SDK installs**: Installing a second copy of `gcloud` because it wasn't on `$PATH`, or requesting TPUs based on a `512`-core regional default when actual per-zone limits were `0`.

`onboarding-with-gcloud-tpu` prevents these failures by design using **Antigravity's three-layer guardrail system**, rather than relying on memory alone.

---

## 0-2. Three-Layer Guardrails in `onboarding-with-gcloud-tpu`

Antigravity automatically loads `AGENTS.md` and `.agents/` from the repository root—no plugins required.

| Layer | Location | When It Runs | Purpose |
|---|---|---|---|
| **1. Always-on Rules** | [`AGENTS.md`](../AGENTS.md) | Every conversation turn | Enforces language matching, pre-flight cost estimates, multiple-choice approvals, 10 GB local cap, and $0 teardown |
| **2. On-demand Skills** | [`.agents/skills/*/SKILL.md`](../.agents/skills/) | Loaded only when a matching task starts | Provides focused runbooks for onboarding, lifecycle, vLLM caching, and Diffusers acceleration without bloating context |
| **3. Lifecycle Hooks** | [`.agents/hooks.json`](../.agents/hooks.json) | Session start, before shell commands, and before turn exit | Forces confirmation on billable commands (`force_ask`) and hard-blocks unsafe patterns (`deny`) regardless of model behavior |

---

## 0-3. Overview of the Four Built-In Skills

Describe your goal in plain language, and Antigravity loads the matching `SKILL.md` runbook:

1. **`tpu-onboard-check`**: Inspects `.env`, existing `gcloud` installs, per-zone quotas, and private GCS bucket settings at $0.
2. **`tpu-lifecycle`**: Guides cost estimation and multiple-choice approval → `tpu-race` / Flex-start provisioning → verifying losers are deleted → `model-pull` → `tpu-down` → `check-clean` verification.
3. **`torchtpu-serving-bench`**: Covers direct Transformers loading, `vllm-torchtpu` `TP=4` serving, 99% KV-pin compile cache reuse, and preemption-resilient batching (`tpu-batch`).
4. **`torchtpu-image-gen`**: Covers staged loading for large Diffusers pipelines (`Qwen-Image 2.1`) and benchmarking/batching across `eager`, `DEFER_AND_FUSE`, and `torch.compile`.

---

## 0-4. Hard Guardrails Enforced by `hooks.json`

Prompt rules alone cannot guarantee zero mistakes, so `.agents/hooks/pre-command-guard.sh` and `stop-check.sh` guard tool calls deterministically:

1. **Mandatory user confirmation (`"decision": "force_ask"`)**
   - Intercepts `bin/tpu-up`, `bin/tpu-race`, `bin/tpu-batch`, `gcloud`/`gc` resource creation (`compute tpus ... create`, `compute instances create`, `compute disks create`, `compute addresses create`, `storage buckets create`), `bin/model-gc --delete`, and recursive GCS deletions (`storage rm -r`, `storage buckets delete`)—even if you previously selected "Always allow".
2. **Immediate block on hazards & unconfigured runs (`"decision": "deny"`)**
   - Blocks chained self-killing commands like `pkill -f ... && ...` and rejects TPU/bucket creation if `.env` still holds placeholder values.
3. **Zero-resource exit reminder (`Stop` hook)**
   - If a TPU/VM creation command ran during the session (`.agents/.state/tpu_touched`) and `bin/check-clean` hasn't cleared it yet, the `Stop` hook prompts the agent once before ending the turn.
   - **Note:** Antigravity expects `Stop` in `hooks.json` as a **flat array (`[{"type": "command", ...}]`)** without an inner `{"hooks": [...]}` wrapper.
4. **60-minute queue wait limit (`AGENTS.md`, `tpu-up`, `tpu-race`)**
   - Queued requests (`WAITING_FOR_RESOURCES` / `PENDING`) time out at 60 minutes, cancel automatically, and clean up to $0.

You can test the `PreToolUse` hook locally right now for $0:

```bash
# 1) Billable command test: returns "deny" before .env is configured, "force_ask" once configured
echo '{"toolCall":{"name":"run_command","args":{"CommandLine":"bin/tpu-up demo v6e-1"}},"hookEventName":"PreToolUse"}' \
  | (cd .agents && ./hooks/pre-command-guard.sh)

# 2) Unsafe chained pkill test: always returns "deny"
echo '{"toolCall":{"name":"run_command","args":{"CommandLine":"pkill -f test.sh && bash test.sh"}},"hookEventName":"PreToolUse"}' \
  | (cd .agents && ./hooks/pre-command-guard.sh)

# 3) Clean up the temporary marker if .env was already configured during the test
rm -f .agents/.state/tpu_touched
```

---

## 0-5. Practical Antigravity Tips (Slash Commands & Async Runs)

Keep these workflows in mind when running `agy` (Antigravity CLI) or Antigravity IDE in this repository:

- **Start complex work with `/plan`**: The agent inspects model sizes, compatibility, and estimated costs at $0 and presents an execution plan before creating any resource.
- **Expect multiple-choice cost gates**: When choosing between topologies (`v6e-1` vs. `v6e-4`) or queue modes (on-demand+Spot race vs. Spot-only), the agent presents options with hourly rates.
- **Use background tasks + `/goal` for long jobs**: Long runs like `tpu-race` or multi-hour `tpu-batch` jobs run asynchronously; `/goal` keeps the agent driving the job through final `bin/check-clean` verification without stopping prematurely.
- **Use `/compact` when context grows long**: Compress lengthy benchmark output between runs so the agent stays sharp.

> **Sample first prompt for Antigravity**:
> `"Verify that the rules, skills, and hooks in this repository are active, and walk me through the $0 next steps."`

Next, populate `.env`, inspect real per-zone TPU quotas, and create your private GCS bucket:

← [Contents (codelab/README.md)](README.md) | **[Next: 01. Environment Check, Quotas & Private Bucket →](01-env-and-bucket.md)**
