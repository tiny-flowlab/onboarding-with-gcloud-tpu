# 07. Safe Teardown & Zero-Billing Verification

> **Language:** English | [한국어](ko/07-cleanup-and-zero-billing.md)

This is the single most important step of any TPU workflow. **"Done" does not mean your model finished generating—it means you verified 0 remaining billable resources and audited your bucket storage footprint.** *(Refer to this standard teardown checklist whenever wrapping up work from Chapters 02–06.)*

---

## 7-1. Back Up Outputs & Caches, Then Delete Immediately (`bin/tpu-down`)

A TPU VM's local disk disappears permanently the moment the TPU is deleted. [`bin/tpu-down`](../bin/tpu-down) runs three steps cleanly:
1. Syncs `~/out` to `$BUCKET/results/<tpu-name>/`.
2. Pushes `~/.cache/vllm` (if present) to `$BUCKET/cache/vllm/`.
3. Deletes the TPU and its queued resource immediately via `queued-resources delete --force --quiet` (proceeding with deletion even if backup fails so billing never lingers).

### ① Raw `gcloud` Commands

```bash
source config/env.sh

# Back up outputs (optional)
gc compute tpus tpu-vm ssh my-tpu --zone="$ZONE" --worker=0 \
  --command="if [ -d ~/out ]; then gcloud storage rsync -r ~/out $BUCKET/results/my-tpu; else echo '~/out missing, skipped'; fi"

# Force-delete queued resource and TPU VM
gc compute tpus queued-resources delete my-tpu --zone="$ZONE" --force --quiet
```

### ② Repository Script

```bash
# Uses $TPU and $ZONE set earlier (or pass your TPU name and zone explicitly)
ZONE="$ZONE" bin/tpu-down "$TPU"
# Add --no-sync to skip bucket upload and delete immediately
```

---

## 7-2. Five-Point Zero-Billing Audit (`bin/check-clean`)

Deleting a Cloud TPU VM alone is not enough. Depending on which provisioning paths you tried, billable or pending resources can linger in any of five places:

1. **Cloud TPU queued requests (`queued-resources`)**: Even though a queued request costs `$0` while waiting, an uncancelled request can provision at 3 a.m. and start billing!
2. **Cloud TPU VMs (`tpu-vm`)**: Standalone TPU VMs created without a queue.
3. **Compute Engine VMs (`instances`)**: `PENDING` or `RUNNING` **Flex-start (`ct6e-*`)** VMs from Chapter 02 (invisible to `bin/tpu-status`!).
4. **Orphaned persistent disks (`disks`)**: Boot or data disks left unattached after VM deletion.
5. **Reserved static IP addresses (`addresses`)**: Unused static external/internal IPs billed hourly.

### One-Line Integrated Audit

```bash
bin/check-clean
```

Example output *(CLI messages are in Korean; verify `[0건 확인]` on all five checks and `결과: CLEAN`)*:
```text
== 과금·대기 자원 통합 점검 (프로젝트: ...) ==
[0건 확인] Cloud TPU 대기열 요청 (queued-resources)
[0건 확인] Cloud TPU VM (tpu-vm)
[0건 확인] Compute Engine VM 인스턴스 (Flex-start 포함)
[0건 확인] Compute Engine 영구 디스크 (disks)
[0건 확인] 예약된 외부/내부 IP 주소 (addresses)

결과: CLEAN (남아 있는 TPU·VM·디스크·IP 과금 자원이 0건입니다)
```

Only when all five queries succeed with 0 items (`CLEAN`) does `bin/check-clean` clear `.agents/.state/tpu_touched`, satisfying Antigravity's `Stop` hook. *(If any query fails due to auth or network errors, it exits with `CHECK_FAILED` and preserves the marker.)*

---

## 7-3. Pull Small Summaries & Audit Bucket Storage (`results-pull` & `model-gc`)

### ① Pull Summaries Within the 10 GB Local Cap (`bin/results-pull`)
Keep multi-hundred-MB `serve.log` files and full-size PNGs in GCS, and pull only summaries, JSON metrics, and JPEG previews (≤ 1 MB) into `runs/<run-name>/raw/`:

```bash
bin/results-pull "$TPU" "$(date +%F)-v6e1-qwen3-smoke"
```

Document the run's objective, active duration, estimated cost, and benchmark tables in `runs/<run-name>/README.md` using the [`runs/README.md`](../runs/README.md) template.

### ② Audit Bucket Storage & Prune Stale Models (`bin/model-gc`)
Testing multiple large models quickly adds 150–200 GB (~$3–$4/month) to `$BUCKET/models/`. `bin/model-pull` updates `.last-used` on every pull, and `bin/model-gc` summarizes size, age (default 30 days), and monthly storage cost:

```bash
# List per-model size, last-used date, and estimated monthly cost (read-only)
bin/model-gc

# Permanently delete models you no longer need (PreToolUse hook prompts for confirmation)
bin/model-gc --delete Qwen/Qwen3-0.6B
```

### ③ Optional: Watchdog Cron, Credit Tracking & Leak Scan
- `bin/tpu-watch`: Add to an hourly cron to alert via `NOTIFY_CMD` if any TPU or GCE VM stays up past `ALERT_HOURS` (default 4h).
- `bin/credit`: Read remaining GCP credits (approximate USD) from a Pub/Sub billing budget subscription (`BUDGET_SUB`).
- `bin/check-public-ready`: Scan files for personal project IDs, emails, or tokens before committing or publishing externally.

---

## 7-4. Antigravity Wrap-Up Prompt

> **Prompt for Antigravity**:
> `"Back up outputs from my TPU and delete it, then run bin/check-clean to confirm 0 remaining TPUs, queued requests, Flex-start VMs, disks, and reserved IPs. Check monthly bucket storage cost with bin/model-gc and summarize total runtime, estimated cost, and results in runs/."`

Congratulations—you are ready to run custom models and large-scale TPU workloads safely with `onboarding-with-gcloud-tpu` under Antigravity's rules, skills, and safety hooks.

See the appendix for a $0 Kaggle TPU fallback and solutions to common real-world errors:

← [Previous: 06. Spot Batch Inference & TPU Economics](06-spot-batch-and-economics.md) | [Contents](README.md) | **[Next: Appendix. Kaggle TPU & Troubleshooting →](08-alternative-runtimes-and-troubleshooting.md)**
