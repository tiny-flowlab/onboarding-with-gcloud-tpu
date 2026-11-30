---
name: tpu-lifecycle
description: >-
  Standard lifecycle runbook for provisioning a GCP TPU (single-zone tpu-up, multi-zone/Spot race tpu-race,
  or GCE Flex-start), bootstrapping the runtime, caching models in GCS, and tearing down cleanly to 0 billable
  resources (check-clean). Examples: "Spin up a v6e-1 TPU", "Grab the fastest available TPU", "Clean up my TPU",
  "v6e-1 하나 켜줘", "제일 빨리 잡히는 TPU로 받아줘", "TPU 다 썼으니 정리해줘".
---

# Standard TPU Lifecycle Runbook (`tpu-lifecycle`)

End-to-end provisioning, operation, and zero-billing teardown procedure enforcing `AGENTS.md` cost gates, the 10 GB local disk cap, and `$0` cleanup. Always respond in the user's language (English by default; Korean if the user writes in Korean).

## 0. Mandatory Pre-Flight Checks ($0)
1. Run `bin/check-clean` to verify no leftover active or queued resources exist.
2. Select the right TPU topology for the workload:
   - `v6e-1` (1 chip, 32 GB HBM): Small LLMs (≤ 8B), staged Diffusers execution (`Qwen-Image 2.1`), `FLUX.2-klein 4B`
   - `v6e-4` (4 chips, 128 GB HBM): 27B–32B bf16 serving and batch inference via vLLM (`TP=4`)
3. **Present Cost Estimate & Get Multiple-Choice Approval (`ask_question`)**:
   - State approximate on-demand rates (`v6e-1` ~$2.7/hr, `v6e-4` ~$10.8/hr at ~$2.7/chip-hr), Spot/Flex-start trade-offs, and estimated total cost for the expected runtime.
   - Example choices:
     1. `(Recommended) Multi-zone on-demand + Spot race, keeping only the first ACTIVE TPU (bin/tpu-race)`
     2. `Spot-only multi-zone race (lowest cost, higher wait/preemption risk)`
     3. `GCE Flex-start VM (supports --max-run-duration auto-delete)`
   - Never execute a provisioning command before the user approves.

## 1. Provisioning & Bootstrap
### Option A: `bin/tpu-race` (Recommended)
1. Launch asynchronously and wait for completion:
   `bin/tpu-race <prefix> <type> [--spot-only|--ondemand-only] [--vllm|--diffusers|--maxdiffusion|--torchax]`
2. Once `WIN=<name> ZONE=<zone>` appears, **immediately verify via `bin/tpu-status`** that all non-winning requests were deleted.
   - When racing expensive topologies (`v6e-4`, `v5p-8`), delete any stragglers synchronously with `gcloud compute tpus queued-resources delete <name> --zone <zone> --force --quiet`.
3. Check the final status output to verify package versions (confirming `vllm-torchtpu` did not fall back to the `0.0.0` placeholder).
4. Pass `ZONE=<winner-zone>` on all subsequent commands.

### Option B: Compute Engine Flex-start (Fallback Path)
Use this separate quota pool when Cloud TPU queues are congested (`--request-valid-for-duration` accepts `90s`–`2h`; image `ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`; **`--boot-disk-size=120GB` or larger is mandatory** since the default disk is 10 GB):
```bash
source config/env.sh
gc compute instances create <name> \
  --zone="$ZONE" --machine-type=ct6e-standard-1t \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --image-project=ubuntu-os-accelerator-images \
  --boot-disk-size=120GB \
  --provisioning-model=FLEX_START \
  --max-run-duration=1h \
  --request-valid-for-duration=2h \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --scopes=cloud-platform
```
- If a queue stalls beyond 30 minutes, do not upgrade to a pricier topology unilaterally—ask the user via `ask_question` whether to keep waiting, try Flex-start, or cancel. Never exceed the **60-minute queue wait limit**; if unallocated at 60 minutes, delete the request immediately and confirm `CLEAN` with `bin/check-clean`.

## 2. Model Preparation (`bin/model-pull`)
- `ZONE=<winner-zone> bin/model-pull <tpu-name> <hf-model-id>`
- Syncs from `$BUCKET/models/<id>` if already cached; otherwise downloads from Hugging Face directly on the TPU VM and backs up to `$BUCKET` (0 local disk used).
- Set `HF_EXCLUDE='<pattern>'` for Diffusers repos containing duplicate single-file weights (e.g., ComfyUI checkpoints) to save time and storage fees.

## 3. Remote Process Control & Error Handling
- Never poll with a self-matching `pgrep -f <pattern>` loop (leaves the TPU billing while idle). Track the PID (`kill -0 $pid`) or explicit completion markers.
- Never chain `pkill -f ... && ...` (blocked by the `PreToolUse` hook). Find the PID with `pgrep -f '[p]attern'` first, then run a standalone `kill <PID>`.
- On errors, back up logs first and report elapsed active time and accrued cost before asking the user via `ask_question` whether to debug on the live TPU or tear down and retry later.

## 4. Teardown & Zero-Billing Verification (Mandatory)
1. Run `ZONE=<winner-zone> bin/tpu-down <tpu-name>` (backs up `~/out` → `$BUCKET/results/<tpu-name>/` and vLLM compile caches, then deletes the TPU).
   - For Flex-start VMs, run `gc compute instances delete <name> --zone="$ZONE" --quiet`.
2. **Run `bin/check-clean`**:
   - Confirm 0 queued TPU requests (`queued-resources`), TPU VMs (`tpu-vm`), GCE instances (`instances`), disks (`disks`), and reserved IPs (`addresses`).
3. Run `bin/model-gc` to report current GCS bucket model storage usage and estimated monthly cost.
