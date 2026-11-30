---
name: tpu-onboard-check
description: >-
  Run $0 pre-flight checks before creating any GCP TPU: inspect local environment (.env, gcloud path & auth),
  actual per-zone TPU quotas (Cloud TPU and GCE Flex-start), same-region private GCS bucket config, and billing/credits.
  Examples: "Check my TPU onboarding status", "Check available TPU quotas in my project", "온보딩 상태 점검해줘", "버킷이랑 환경 준비됐는지 봐줘".
---

# TPU Onboarding Pre-Flight Check (`tpu-onboard-check`)

Verify that the environment is ready to provision TPUs safely at **$0 cost** without creating any billable resources. Always respond in the user's language (English by default; Korean if the user writes in Korean).

## 1. Locate Existing `gcloud` Installs (No Duplicate Installs)
1. Even if `gcloud` is missing from `$PATH`, do not install a second copy immediately.
2. Check existing locations first:
   - `command -v gcloud`
   - `$HOME/.local/google-cloud-sdk/bin/gcloud`
   - `$HOME/google-cloud-sdk/bin/gcloud`
   - `/opt/google-cloud-sdk/bin/gcloud` and `~/.config/gcloud`
3. Only if no installation exists anywhere, present the target path, official source URL, and shell profile changes via `ask_question` for approval before installing.

## 2. Configure `.env` & Run Basic Diagnostics
1. If `.env` does not exist in the repository root, run `bin/init-env` ($0) to populate `.env` automatically from `gcloud` (active account, default project, and same-region bucket). Present the generated `PROJECT_ID`, `REGION`, `ZONE`, `RACE_ZONES`, and `BUCKET` to the user and ask if any values need adjustment (fall back to copying `.env.example` only if `gcloud` lookup is unavailable).
2. Run `bin/check-env` and verify all checks pass:
   - Executable `gcloud` and active authenticated account
   - Target project access and required APIs (`tpu.googleapis.com`, `compute.googleapis.com`, `storage.googleapis.com`)
   - `$BUCKET` existence, region match (warn on cross-region egress fees if mismatched), `publicAccessPrevention=enforced`, and `softDeletePolicy`

## 3. Check Actual Per-Zone TPU Quotas (Avoid the Regional Default Illusion)
The Cloud Console often shows a regional default limit of `512` cores even when actual per-zone quotas are `0`. Always verify **per-zone limits** across both provisioning paths:

1. **Path A — Cloud TPU API Quotas (`view=FULL`)**:
   ```bash
   source config/env.sh
   TOKEN=$(gc auth print-access-token)
   curl -sf -H "Authorization: Bearer $TOKEN" \
     "https://serviceusage.googleapis.com/v1beta1/projects/$PROJECT/services/tpu.googleapis.com/consumerQuotaMetrics?view=FULL" \
     | REGION="$REGION" python3 -c 'import json,os,sys; reg=os.environ.get("REGION",""); d=json.load(sys.stdin); [print(m.get("metric"), "->", [(b.get("effectiveLimit"), b.get("dimensions")) for lim in m.get("consumerQuotaLimits",[]) for b in lim.get("quotaBuckets",[]) if not b.get("dimensions") or not reg or reg in str(b.get("dimensions"))]) for m in d.get("metrics",[]) if "tpu" in m.get("metric","").lower()]'
   ```
   Also list supported accelerator types per zone:
   ```bash
   printf '%s\n' "$RACE_ZONES" | tr ',' '\n' | while read -r z; do
     [ -n "$z" ] || continue
     echo "=== $z ==="
     gc compute tpus accelerator-types list --zone="$z" --format="value(type)" | grep -E '^(v6e|v5p|v5litepod)-(1|4|8)$' || true
   done
   ```
2. **Path B — Compute Engine Flex-start Machine Types (`ct6e`, etc.)**:
   ```bash
   source config/env.sh
   gc compute machine-types list --zones="$RACE_ZONES" --filter="name~ct6e" \
     --format="table(name,zone.basename(),guestCpus,memoryMb)"
   ```
3. **Important caveats to highlight**:
   - Even when nonzero quota numbers appear, on-demand queue submission for specific topologies (e.g., `v5p-8`) may be restricted while Spot requests succeed (`does not have permission to submit requests into this queue`).
   - Creating a Flex-start VM requires `--boot-disk-size=120GB` or larger (the default image boot disk is only 10 GB).

## 4. Check Zero Clean State & Credit/Budget
1. Run `bin/check-clean` to confirm 0 remaining TPUs, queued requests, GCE VMs, disks, or reserved IPs.
2. If Pub/Sub budget notifications are configured, check current spend with `bin/credit`; otherwise remind the user to verify remaining credits in the GCP Billing Console.
3. Summarize the findings in a per-zone capability table and wait for explicit approval before running any billable creation command.
