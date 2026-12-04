# Mentor-requested ablation suite

Status: exploratory replay analysis added after the experiment freeze. It does not change the
frozen router, contracts, failure map, thresholds, held-out decisions or headline policy. It makes
no model calls and uses only saved outcome rows.

## Question

Which parts of the router produce its detection rate and its burden on honest respondents?

## Fixed inputs and comparison rule

- Use the **calibration-split inputs from PR #51**, never the held-out Claude/OSMI `--final`
  inputs. The wrapper refuses `--final`. Run both the 44-session pilot and the sensitivity version
  excluding the four IDs in `pilot_data/low_effort_ids.txt`, with the same outcome files, bank,
  folds, seeds and calibration item split as #51.
- Recalibrate each ablation's threshold using the same out-of-fold honest-session procedure. Never
  tune on the held-out model or OSMI answers.
- Before writing any ablation row, reproduce the matching PR #51 main-router `A_0.05` and
  `A_0.01` thresholds and TPR from its stored `thresholds.csv`; stop loudly on any mismatch.
- Report both `A_0.05` and `A_0.01`: TPR, honest pause rate, and checks per honest session, with the
  existing respondent-level bootstrap intervals.
- Label every row as an ablation or exploratory result. The frozen policy remains the headline.
- Behaviour is skipped when it has no AI rows. Existing frozen no-cap and leave-one-out numbers
  from PR #65 remain the reported values; recomputed rows from this suite are a separate,
  like-for-like exploratory comparison.

## Rows

1. Drop one mechanism at a time: decoy, opinion trap, canary, style and behaviour when present.
2. Keep only one mechanism at a time.
3. Evidence cap: `0.50 A`, frozen `0.65 A`, `0.80 A`, and no cap.
4. Clearing: frozen clearing, clearing disabled, and the `0.65 B` negative floor (two-check
   clearing).
5. Selection penalties: burden penalty off, false-positive penalty off, and both off.

The existing `router_noclear` baseline is retained in the normal comparison. The explicit
`no_clearing` row reuses that identical calibrated result and is written to `ablations.csv` so all
requested variants appear in one artifact.

Plain-English interpretation of the new variants:

- `cap_0_50` / `cap_0_80` / `no_cap`: restrict one check more, less, or not at all.
- `no_clearing`: do not stop adding checks when evidence looks human.
- `two_check_clearing`: require more than one strong human-leaning check to clear.
- `no_burden_penalty`: choose checks without charging for respondent effort.
- `no_fp_penalty`: choose checks without penalising their honest false-flag rate.
- `no_penalties`: remove both selection penalties.
- `drop:<mechanism>` / `only:<mechanism>`: remove one check or keep just that check.

## Run

Do not retype or abbreviate the private, gitignored outcome paths. Copy the complete `command:`
line from each PR #51 source run's `inputs.txt`, change only `run_real_router.py` to
`ablation_suite.py`, and replace its `--run-id` as registered below. This preserves the exact AI
files, pilot file, bank, seeds, folds and flags that produced #51 while keeping `--final` absent.

```text
source: results/real-router/rq2-l012-floor750-reopen-all/inputs.txt
target --run-id: mentor-ablations-calibration-all
required sensitivity flag: none

source: results/real-router/rq2-l012-floor750-reopen-no-low-effort/inputs.txt
target --run-id: mentor-ablations-calibration-no-low-effort
required sensitivity flag: --exclude-sessions pilot_data/low_effort_ids.txt
```

If the copied no-low-effort command already contains `--exclude-sessions`, keep it once; do not
append the flag a second time. The wrapper records `threshold_source=frozen` for the unchanged main
row and `threshold_source=recalibrated (same procedure)` for every exploratory ablation row.

Outputs are under `results/real-router/<run-id>/`. `ablations.csv` is the compact requested table;
`comparison.csv`, `comparison.md`, `leave_one_out.csv`, `metrics.json` and `config.yaml` preserve
the detailed evidence and provenance. Results remain gitignored and belong in the team Drive.
Every new row is labelled `ablation (exploratory, after freeze)`. The PR adds the runner only; no
report-quality run is claimed until the two registered calibration commands finish.
