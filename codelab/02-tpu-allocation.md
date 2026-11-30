# 02. Provisioning TPUs (Queue · Flex-start · Race)

> **Language:** English | [한국어](ko/02-tpu-allocation.md)

Unlike standard CPU VMs, TPUs often do not boot immediately when requested. You wait in a queue until data center capacity opens up—in practice, the same `v6e` topology might allocate in 3 minutes one day and take 3–6 hours the next.

This chapter covers **two independent provisioning paths** and how to **race multiple zones and billing modes concurrently**, keeping only the first TPU that becomes `ACTIVE`.

> **Billing Rule**: Waiting in a queue (`WAITING_FOR_RESOURCES` / `PENDING`) costs **$0**. Billing starts the second capacity is allocated (`ACTIVE` / `RUNNING`) and stops only when you delete the resource.

---

## 2-1. Comparing the Two Provisioning Paths

These two paths draw from separate quota pools and schedulers—when one is congested, the other may allocate immediately.

| Feature | Path A: Cloud TPU Queued Resources | Path B: Compute Engine Flex-start |
|---|---|---|
| Console menu | Compute Engine → TPU → Queued resources | Compute Engine → VM instances → Create instance → TPUs tab |
| `gcloud` command | `gcloud compute tpus queued-resources create` | `gcloud compute instances create --provisioning-model=FLEX_START` |
| 1-chip / 4-chip names | `v6e-1` / `v6e-4` | `ct6e-standard-1t` / `ct6e-standard-4t` |
| Quota pool | Cloud TPU API quotas | Compute Engine API (preemptible) quotas |
| Pricing model | On-demand (~$2.7/chip-hr) or **Spot** (much cheaper, preemptible) | Flex-start discounted pricing |
| Max queue wait | `--valid-until-duration` (default `60m`, `WAIT_TIMEOUT_MIN`) | `--request-valid-for-duration` (**90s to 2h max**) |
| Auto-termination | Runs until you delete it manually | **Auto-deletes** at `--max-run-duration` (up to 7 days) — built-in cost cap |
| Queue → Active states | `WAITING_FOR_RESOURCES` → `ACTIVE` | `PENDING` → `RUNNING` |
| SSH command | `gcloud compute tpus tpu-vm ssh` | `gcloud compute ssh` |

---

## 2-2. Path A — Cloud TPU Queued Resources

This is the standard path used by all `bin/tpu-*` automation scripts in `onboarding-with-gcloud-tpu`.

### ① Raw `gcloud` Commands

```bash
source config/env.sh
RUNTIME=$(runtime_for v6e-1)   # v2-alpha-tpuv6e

# Submit queued request (auto-expires after 60m if unallocated; add --spot for Spot pricing)
gc compute tpus queued-resources create my-tpu \
  --node-id=my-tpu --zone="$ZONE" \
  --accelerator-type=v6e-1 --runtime-version="$RUNTIME" \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --valid-until-duration=60m

# Poll state: WAITING_FOR_RESOURCES ($0) -> PROVISIONING -> ACTIVE (billing starts)
gc compute tpus queued-resources describe my-tpu --zone="$ZONE" --format='value(state.state)'
```

> **Note**: Passing `--async` can hide immediate permission rejections. On a new topology/zone pair, either omit `--async` on your first attempt or verify with `bin/tpu-status` right after submission that the request actually queued.

### ② Repository Script (`bin/tpu-up`)

`bin/tpu-up` handles queue submission, polling until `ACTIVE`, and running `bootstrap/setup.sh` on all workers:

```bash
# Provision and install the base TorchTPU + Transformers stack
bin/tpu-up my-tpu v6e-1

# Request Spot capacity and install Diffusers (--vllm / --diffusers / --maxdiffusion / --torchax)
bin/tpu-up my-tpu v6e-1 --spot --diffusers
```

---

## 2-3. Path B — Compute Engine Flex-start

Flex-start is ideal for exploratory runs when you want a hard ceiling like `--max-run-duration=1h` so forgotten VMs **delete themselves automatically**.

### ① Creating via Cloud Console
1. Open **Compute Engine → VM instances → Create instance**.
2. Set a name, region, and zone (e.g., `us-east5-a` or `us-east5-b`).
3. Under **Machine configuration**, select the **TPUs** tab, generation **CT6E**, and machine type `ct6e-standard-1t` (1 chip).
4. Set **VM provisioning model** to **Flex-start** and set a short max run duration (e.g., 1 hour).
5. For **Boot disk image**, choose `ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` (project `ubuntu-os-accelerator-images`) and **increase disk size to at least 120 GB**. *(Important: the image's default boot disk is only **10 GB**, which fills up during setup. Also note that older docs referencing `ubuntu-accelerator-2204-amd64-with-tpu-v6e` are outdated—that image no longer exists.)*
6. Click **Create**. The VM queues as `PENDING` and transitions to `RUNNING` once allocated.

### ② Raw `gcloud` Commands

```bash
source config/env.sh

gc compute instances create my-flex-tpu \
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

# Check status and delete when finished (Flex-start VMs cannot be stopped/resumed—only deleted)
gc compute instances list --filter="name=my-flex-tpu"
# Teardown: gc compute instances delete my-flex-tpu --zone="$ZONE" --quiet
```

- `--request-valid-for-duration` is capped at `2h` (7,200 seconds); passing `3h` fails API validation.
- **Congested-region note**: In busy regions like `us-east5`, Flex-start can hit `stockout` or stay `PENDING` for more than 15–20 minutes. If it hasn't started within 20 minutes, cancel at $0 and switch to `bin/tpu-race`.
- **Script compatibility**: The helpers in Chapters 03–06 (`bin/tpu-setup`, `bin/tpu-ssh`, `bin/model-pull`, `bin/tpu-down`) target **Path A (Cloud TPU Queued Resources)**. Use Section 2-2 or 2-4 to follow the full codelab seamlessly, or bootstrap a Flex-start VM manually:
  ```bash
  gc compute scp bootstrap/setup.sh my-flex-tpu:~/ --zone="$ZONE"
  gc compute ssh my-flex-tpu --zone="$ZONE" --command="bash ~/setup.sh"
  ```

---

## 2-4. Cut Wait Times with Multi-Zone Racing (`bin/tpu-race`)

On days when a single-zone queue sits empty for hours, racing on-demand + Spot across `us-east5-a` and `us-east5-b` simultaneously often lands an open slot in minutes.

### ① Repository Script (`bin/tpu-race`)

```bash
# Submit 4 concurrent requests (RACE_ZONES a,b × on-demand & Spot), keep the first ACTIVE TPU, delete losers synchronously, and bootstrap
bin/tpu-race demo v6e-1
```

The command prints `WIN=demo-ob ZONE=us-east5-b` and exits with status `0`. Export those values so commands in later chapters work unchanged (if you used `bin/tpu-up my-tpu`, set `TPU=my-tpu ZONE=$ZONE`):

```bash
export TPU=demo-ob ZONE=us-east5-b
```

> **Preventing double billing & handling interrupts**: When capacity opens simultaneously, two requests can provision seconds apart. `bin/tpu-race` deletes all non-winning requests **synchronously with retries (`--force --quiet`)** and prints `bin/tpu-status` at the end. Pressing `Ctrl+C` during the wait automatically cancels submitted requests, but if your network drops mid-run, always verify 0 remaining requests with `bin/check-clean`. Only mix pricier topologies (`v6e-1` + `v6e-4`) if the smaller topology fails to allocate after 30+ minutes.

### ② Delegate to Antigravity (`tpu-lifecycle` Skill + `PreToolUse` Hook)

> **Prompt for Antigravity**:
> `"I need a v6e-1 TPU for ~20 minutes of hands-on testing. Calculate the estimated cost first, present provisioning options as multiple choice, and once I approve, spin up the fastest option and bootstrap it. Confirm 0 remaining losing requests as soon as a winner is selected."`

The moment the agent invokes `bin/tpu-race`, `.agents/hooks.json` (`PreToolUse`) triggers a mandatory `force_ask` confirmation prompt before any cloud request is sent.

Now let's run your first PyTorch model on the live TPU:

← [Previous: 01. Environment Check, Quotas & Private Bucket](01-env-and-bucket.md) | [Contents](README.md) | **[Next: 03. First Transformers Load on TorchTPU →](03-torchtpu-transformers.md)**
