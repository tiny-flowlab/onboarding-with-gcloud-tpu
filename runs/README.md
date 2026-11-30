# Experiment Run Logs (`runs/`) Guide

Create a `runs/<YYYY-MM-DD>-<summary>/` directory for each TPU experiment and summarize it using the template below.
Keep large raw logs and PNG outputs in your GCS bucket (`$BUCKET/results/<tpu-name>/`); store only metrics ≤ 1 MB (`bin/results-pull`) and Markdown reports locally.

## Recommended `runs/<run-name>/README.md` Template

```markdown
# <Experiment Title> (YYYY-MM-DD)

## 1. Objective
- What did this run validate or compare?

## 2. Configuration & Cost
- TPU type / Zone / Billing model: e.g., `v6e-1` / `us-east5-b` / On-demand
- Active duration / Estimated cost: e.g., 18 min / ~$0.81
- Key package versions: `torch`, `torch_tpu`, `transformers` / `vllm` / `diffusers`
- Post-run `bin/check-clean`: Confirmed 0 remaining billable resources

## 3. Results Summary
| Config / Model | First Run (incl. compile) | Steady-State Speed | Peak HBM | Notes |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |

## 4. Observations & Takeaways
- Issues encountered, fixes applied, and improvements for the next run
```
