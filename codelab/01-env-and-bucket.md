# 01. Environment Check, Quotas & Private Bucket

> **Language:** English | [한국어](ko/01-env-and-bucket.md)

Before provisioning a TPU, configure local `.env`, verify `gcloud` authentication, check actual per-zone quotas, and create a private GCS bucket in the same region. Every step in this chapter costs **$0** (assuming an empty bucket).

> **Prerequisites**: `gcloud CLI` must be installed and authenticated (`gcloud auth login`). If you haven't created a GCP project yet, follow the [official Google Cloud project creation guide](https://cloud.google.com/resource-manager/docs/creating-managing-projects) and link billing in the [Billing console](https://console.cloud.google.com/billing). Once a project and login exist, `bin/init-env` below configures everything else automatically (verify via Section 0-0's `gcloud --version`, `gcloud auth list`, and `gcloud projects list`).

---

## 1-1. Create Local `.env` (Auto-Generated, Edit Only If Needed)

Keep personal project IDs and bucket names strictly inside `.env` (gitignored so they are never committed).

If `gcloud` is authenticated, a single command reads your active account, default project, and any existing same-region bucket to generate `.env` at **$0** (without overwriting an existing `.env`):

```bash
bin/init-env
```

Review the generated values—**edit `.env` only if you want a different project, region, or bucket** (`ZONE` and `RACE_ZONES` follow `REGION` automatically):

```bash
PROJECT_ID="my-tpu-project"           # Auto-detected from gcloud core/project
REGION="us-east5"                     # Recommended TPU region (v6e: us-east5)
ZONE="${REGION}-b"                    # Default single-zone target (tracks REGION)
RACE_ZONES="${REGION}-a,${REGION}-b"  # Zones raced by bin/tpu-race
BUCKET="gs://my-tpu-project-us-east5" # Existing same-region bucket or suggested default
```

> **Manual setup or overrides**: Pass flags directly (`bin/init-env --project <ID> --region <region> --bucket gs://<bucket>`) or copy the template manually (`cp .env.example .env`).
>
> **Avoid duplicate `gcloud` installs**: Even if `which gcloud` returns nothing, `gcloud` is often already installed under `~/.local/google-cloud-sdk/bin/gcloud`, `~/google-cloud-sdk/bin/gcloud`, or `/opt/google-cloud-sdk/bin/gcloud`. `config/env.sh` searches these paths automatically.

---

## 1-2. Create a Same-Region Private GCS Bucket

Why must the bucket live in the **exact same region** as your TPU?
- A TPU VM boot disk is ~97 GB and disappears when you delete the TPU.
- Transfers between a TPU and a same-region bucket (e.g., `us-east5` TPU ↔ `us-east5` bucket) cost **$0** and sustain hundreds of MB/s (copying a 33 GB image model in ~2–3 minutes).
- Cross-region buckets incur egress charges every time a VM pulls model weights.

### ① Raw `gcloud` Commands

> **What is `gc`?** Sourcing `config/env.sh` loads `.env` and defines a helper function `gc` that expands to `gcloud --project "$PROJECT"`. In any new terminal, either run `source config/env.sh` first or write `gcloud --project "$PROJECT"` explicitly.

```bash
source config/env.sh

# Enable required APIs (one-time per project)
gc services enable tpu.googleapis.com compute.googleapis.com storage.googleapis.com

# Create a private bucket in the same region
# - uniform-bucket-level-access: consistent IAM-only permissions
# - public-access-prevention: blocks public URLs at the bucket level
# - soft-delete-duration=0: avoids 7-day retention charges after deleting large weights
# (Bucket names are globally unique across GCP; append a suffix if already taken)
gc storage buckets create "$BUCKET" \
  --location="$REGION" \
  --uniform-bucket-level-access \
  --public-access-prevention \
  --soft-delete-duration=0
```

> **Restricted IAM / Organizational Projects Checklist**:
> If you are not a project `Owner`, you need `roles/tpu.admin`, `roles/compute.instanceAdmin.v1`, `roles/storage.admin`, `roles/serviceusage.serviceUsageAdmin`, and `roles/iam.serviceAccountUser`. Ensure the default Compute Engine service account also has `roles/storage.objectAdmin` on `$BUCKET` so TPU VMs can read and write weights/outputs.

Scripts organize the bucket into four standard prefixes automatically:
- `$BUCKET/models/<hf-model-id>/` — Cached Hugging Face weights (~$0.02/GB-month)
- `$BUCKET/cache/vllm/` — vLLM XLA compile caches and pinned KV memory values
- `$BUCKET/results/<tpu-name>/` — Raw outputs and server logs
- `$BUCKET/jobs/<job-name>/` — Spot batch inputs (`input.jsonl`) and outputs (`out/`)

### ② Diagnose Everything at Once (`bin/check-env`)

```bash
bin/check-env
```

`bin/check-env` checks `.env`, active `gcloud` login, required APIs, bucket region/security flags, and the 10 GB local disk cap in one pass.

---

## 1-3. Check Actual Per-Zone Quotas (Avoid the Regional Default Illusion)

In the Cloud Console, regional default quotas often display `512` cores even when actual per-zone limits are `0` (for example, `v5e` in `us-east5` showed a 512 regional default while zones `a`, `b`, and `c` all had `0` actual usable quota).

Always verify **which TPU types and machine types are actually enabled in each target zone** across both provisioning paths:

### ① Raw `gcloud` Quota Commands

```bash
source config/env.sh

# Path A: Supported Cloud TPU accelerator types per zone (bash & zsh compatible)
printf '%s\n' "$RACE_ZONES" | tr ',' '\n' | while read -r z; do
  [ -n "$z" ] || continue
  echo "=== Cloud TPU ($z) ==="
  gc compute tpus accelerator-types list --zone="$z" --format="value(type)" \
    | grep -E '^(v6e|v5p|v5litepod)-(1|4|8)$' || true
done

# Path B: Available Compute Engine Flex-start ct6e machine types
gc compute machine-types list --zones="$RACE_ZONES" --filter="name~ct6e" \
  --format="table(name,zone.basename(),guestCpus,memoryMb)"

# Detailed Service Usage quota limits (view=FULL) filtered to your target region
TOKEN=$(gc auth print-access-token)
curl -sf -H "Authorization: Bearer $TOKEN" \
  "https://serviceusage.googleapis.com/v1beta1/projects/$PROJECT/services/tpu.googleapis.com/consumerQuotaMetrics?view=FULL" \
  | REGION="$REGION" python3 -c 'import json,os,sys; reg=os.environ.get("REGION",""); d=json.load(sys.stdin); [print(m.get("metric"), "->", [(b.get("effectiveLimit"), b.get("dimensions")) for lim in m.get("consumerQuotaLimits",[]) for b in lim.get("quotaBuckets",[]) if not b.get("dimensions") or not reg or reg in str(b.get("dimensions"))]) for m in d.get("metrics",[]) if "tpu" in m.get("metric","").lower()]'
```

> **Caveat:** Even when a core count appears in quotas, on-demand queue submission for a topology may be blocked while Spot succeeds (e.g., `v5p-8` on-demand returning `does not have permission to submit requests into this queue`). Always confirm actual submission behavior on your first request in Chapter 02.

### ② Delegate to Antigravity (`tpu-onboard-check` Skill)

> **Prompt for Antigravity**:
> `"Run bin/check-env to verify my .env and bucket region, then check per-zone availability across RACE_ZONES for v6e and v5p via Cloud TPU queues, Spot, and Flex-start and summarize in a table. Do not create any billable resources."`

Once every check passes, move on to provisioning your first TPU:

← [Previous: 00. Pre-Flight Setup & Antigravity Guardrails](00-antigravity-control.md) | [Contents](README.md) | **[Next: 02. Provisioning TPUs →](02-tpu-allocation.md)**
