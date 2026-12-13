# Appendix. Kaggle TPU & Troubleshooting

> **Language:** English | [한국어](ko/08-alternative-runtimes-and-troubleshooting.md)

Use this appendix for a **$0 Kaggle TPU batch fallback** outside GCP and quick fixes for common issues encountered while running `onboarding-with-gcloud-tpu`.

---

## A-1. Running `v5litepod-8` Batch Probes with Kaggle CLI

When GCP queues are backlogged or you want to test an 8-chip (`v5litepod-8`) script at **$0 cost** before spinning up a Cloud TPU, use a Kaggle batch kernel:

1. **Install Kaggle CLI & configure API token**:
   ```bash
   uv pip install kaggle   # or pip install kaggle
   # Download kaggle.json from Kaggle Settings -> API -> Create New Token, then save to ~/.kaggle/kaggle.json (chmod 600)
   ```
2. **Create kernel metadata, push, and fetch output**:
   Example `./my-kaggle-kernel/kernel-metadata.json`:
   ```json
   {
     "id": "<username>/<kernel-slug>",
     "title": "tpu-probe",
     "code_file": "probe.py",
     "language": "python",
     "kernel_type": "script",
     "accelerator": "tpuVmV5litepod8"
   }
   ```
   ```bash
   # Submit using the TPU VM accelerator ("tpuVmV5litepod8")
   kaggle kernels push -p ./my-kaggle-kernel
   kaggle kernels status <username>/<kernel-slug>
   kaggle kernels output <username>/<kernel-slug> -p logs/kaggle-probe
   ```
3. **Verified probe results (`v5litepod-8`)**:
   - Device detection: `TPU_ACCELERATOR_TYPE=v5litepod-8` (`/dev/vfio/0..7`); `jax.devices()` detects all 8 `TpuDevice(id=0..7)` chips.
   - TorchTPU verification: Installing `torch_tpu` in a venv passes `torch.ones((1024, 1024), device='tpu')` matmul cleanly (`TorchTPU OK: tpu:0 1073741824.0`).

---

## A-2. Practical Troubleshooting Reference

| Symptom / Error | Cause | Fix |
|---|---|---|
| `ValueError` / `ImportError` with `device_map="tpu"` | Older/manual environment missing `accelerate` or mismatched version | Add `uv pip install accelerate`, or use `.to("tpu")` directly on single-chip (`v6e-1`) |
| `vllm-torchtpu>=0.34` fails to resolve or installs `0.0.0` | Legacy `requests==2.28.1` on PyTorch CPU index shadows newer PyPI `requests` | Pass `--index-strategy unsafe-best-match` to `uv pip install` (built into `bootstrap/setup.sh`) |
| `vllm-torchtpu 0.34.0` installs `torch-tpu==0.2.0` instead of `0.3.0` | `vllm-torchtpu-core==0.34.0` pins `torch==2.13.0`, `torch_tpu==0.2.0`, `libtpu==0.0.50` | Expected behavior; keep `--vllm` and pure `torch-tpu 0.3.0` (`--diffusers`/default) in separate venvs |
| `403 Permission Denied` or Cloud TPU Service Agent error | Missing IAM roles (`roles/tpu.admin`, `roles/storage.admin`) or uninitialized TPU service agent | Review the Chapter 01 IAM checklist and run `gcloud beta services identity create --service=tpu.googleapis.com --project="$PROJECT"` once |
| Disk full while setting up GCE `Flex-start` VM | Default boot disk size on `ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` is only **10 GB** | Always pass `--boot-disk-size=120GB` or larger when creating the VM |
| `[Errno 28] No space left on device` during `v6e-4` vLLM compile | 97 GB boot disk filled by 50–60 GB model weights + 20+ GB `~/.cache/vllm` from an earlier model | Check `df -h ~`, prune old model entries under `~/.cache/vllm/torch_compile_cache`, and retry |
| GCE `Flex-start` (`ct6e-standard-1t` / `4t`) `stockout` or stuck `PENDING` | Flex-start capacity pool is exhausted in that zone | Cancel after 15–20 minutes ($0) and switch to `bin/tpu-race` (on-demand + Spot race) |
| `--spot-only` stalls near 60 minutes | Insufficient Spot capacity in target zones | Respect the 60-minute queue cap (`AGENTS.md`), cancel, and use `bin/tpu-race` / `bin/tpu-batch` default (`--any`) |
| Antigravity `Stop` hook or turn notification fails | `Stop` in `hooks.json` wrapped in `{"hooks": [...]}` fails schema parsing | Write `Stop` as a **flat array** `[{"type": "command", ...}]` and inspect Antigravity `cli.log` for hook parse errors |
| Killing a remote process drops your SSH session too | `pkill -f <pattern>; ...` matches its own shell command line | Inspect PIDs with `pgrep -f '[p]attern'` first, then run a standalone `kill <PID>` |

---

## A-3. Onboarding Completion Checklist

Confirm these five items when onboarding a new project or teammate:

- [ ] `bin/check-env` passes (`.env`, `gcloud`, required APIs, same-region private bucket, and 10 GB local disk cap) — optionally run `bin/credit` if Pub/Sub billing alerts are configured
- [ ] `bin/tpu-race`: TPU provisioned with 0 remaining losing queue requests
- [ ] At least one workload (`03` Transformers / `04` Diffusers / `05` vLLM / `06` `tpu-batch`) measured and logged in `runs/`
- [ ] `bin/tpu-down` → **`bin/check-clean` reports `CLEAN`** (0 remaining resources)
- [ ] `bin/check-public-ready` passes with 0 leaked project IDs, accounts, or secrets

---

← [Previous: 07. Safe Teardown & Zero-Billing Verification](07-cleanup-and-zero-billing.md) | [Contents (codelab/README.md)](README.md) | [Project Home (README.md)](../README.md)
