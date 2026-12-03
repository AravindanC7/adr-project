# Mentor-requested ablation suite

Status: exploratory replay analysis added after the experiment freeze. It does not change the
frozen router, contracts, failure map, thresholds, held-out decisions or headline policy. It makes
no model calls and uses only saved outcome rows.

## Question

Which parts of the router produce its detection rate and its burden on honest respondents?

## Fixed inputs and comparison rule

- Use the same frozen outcome files, pilot rows, bank, session folds, seeds and item split as the
  reported router run.
- Recalibrate each ablation's threshold using the same out-of-fold honest-session procedure. Never
  tune on the held-out model or OSMI answers.
- Report both `A_0.05` and `A_0.01`: TPR, honest pause rate, and checks per honest session, with the
  existing respondent-level bootstrap intervals.
- Label every row as an ablation or exploratory result. The frozen policy remains the headline.

## Rows

1. Drop one mechanism at a time: decoy, opinion trap, canary, style and behaviour when present.
2. Keep only one mechanism at a time.
3. Evidence cap: `0.50 A`, frozen `0.65 A`, `0.80 A`, and no cap.
4. Clearing: frozen clearing, clearing disabled, and the `0.65 B` negative floor (two-check
   clearing).
5. Selection penalties: burden penalty off, false-positive penalty off, and both off.

The existing `router_noclear` baseline is retained in the normal comparison. The explicit
`no_clearing` ablation is also written to `ablations.csv` so all requested variants appear in one
artifact.

## Run

Use the same input arguments as `run_real_router.py`:

```text
python scripts/ablation_suite.py \
  --ai-outcomes <frozen AI parquet files or folder> \
  --pilot-outcomes <cleaned pilot parquet> \
  --bank <the bank used by the reported run> \
  --run-id mentor-ablations
```

Outputs are under `results/real-router/<run-id>/`. `ablations.csv` is the compact requested table;
`comparison.csv`, `comparison.md`, `leave_one_out.csv`, `metrics.json` and `config.yaml` preserve
the detailed evidence and provenance. Results remain gitignored and belong in the team Drive.
