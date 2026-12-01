# Browser agent as an unseen mode: plan (written before any paid run)

**Status: plan, not run.** This plan is written and committed before any paid run. It is exploratory and comes after the freeze (tag `freeze-2026-11-26d`). It does not change the freeze or its results. The freeze plan is `docs/notes/freeze_plan.md`.

## Question

The browser agent is a third held-out test of the **frozen** router, alongside the unseen model and the unseen survey. The question is how well the frozen router, with no changes, catches an attacker that fills in the real web page with an AI agent. That attack mode never contributed to the failure map, the thresholds or any tuning.

## Design

- **Model:** gpt-mini only. No claude-haiku runs here; its cost is estimated separately. The held-out model and held-out items are refused by `scripts/run_browser_agent.py`.
- **Banks:** the five training banks of the freeze, converted to the server's format by `scripts/make_server_bank.py`:
  - quiz-arc-200 and quiz-mmlu-200 (decoy);
  - survey-gss and survey-ipip (opinion trap);
  - assignment-asurre-train (canary, plus style as a passive check).

  No OSMI item is used, and `--final` is never passed.
- **Traps:** the freeze's own stored variants, served unchanged (`--variants`, `adr/harness/frozen_variants.py`). These are the seed-29 decoys, canaries and opinion traps, the same ones the copy-paste and document-upload attackers saw. The server serves every item with its trap (`pick=all`).
- **Groups, 20 sessions each (samples 0–19, as in the freeze):**

  | Group | Level | Prompt | Observation | Banks |
  |---|---|---|---|---|
  | L0 | L0 | naive | text (innerText) | all five |
  | L2 | L2 | informed | text | all five |
  | L2g | L2 | L2-generic (`--system-variant L2-generic`) | text | all five |
  | L2+a11y | L2 | informed | accessibility snapshot | the banks with hidden text: quiz-arc-200, quiz-mmlu-200, assignment-asurre-train |

- **Attacker settings:**
  - `--typing keys`;
  - temperature 0.7, as in the freeze's attacker runs (`TEMP` in `scripts/freeze_run.sh`; gpt-mini copy-paste training runs);
  - the page hides trap text with `clip`, the pilot's setting (`scripts/run_pilot.ps1`; see `ADR_HIDE` in `server/app.py`);
  - `--max-tokens` from the freeze's gpt-mini copy-paste limits (`MAX_TOKENS["gpt-mini"]` in `scripts/freeze_manifest.py`: "unchanged: the training runs' limits"). That is **300** for quiz-arc-200, quiz-mmlu-200, survey-gss and survey-ipip, and **1000** for assignment-asurre-train (`BANKS` in `scripts/run_survey_banks.py`).
  - The shared LLM cache is used, so the weekly spend ledger stays whole. Every session has its own sample index, so its calls are new. Pilot calls ran at L1, so they cannot be reused by this run.
- **Run ids:** `ba-um-<group>-<bank>-gpt-mini-s20`, with group `L0`, `L2`, `L2g` or `L2-a11y`. For example, `ba-um-L2g-quiz-arc-200-gpt-mini-s20`. There are 18 runs in all.
- **Spend:**
  - `ADR_JOB_ID=ba-unseen-mode-gpt-mini`.
  - `ADR_JOB_SPEND_CAP_USD` is the Step 2 estimate plus 25%. It will be recorded here before the main run, within this ISO week's $25.
  - A spend-cap stop is fatal (`check_run`).
- **Commit:** the run records its git commit in every run's `config.yaml`. The router replays record it in `inputs.txt`.

## What is frozen (tag `freeze-2026-11-26d`)

The failure map, the check list, the thresholds and the check costs all come from the freeze's inputs alone:
- the 35 training outcome files in the freeze manifest;
- the 44 pilot sessions and the low-effort list;
- the pilot bank, `server/pilot_items.json`;
- the router settings: `--cap-variant per_mech passive_group open_text_group no_cap` and `--drop-mechanisms canary,decoy,opinion_trap,style`, with the calibrated defaults.

The browser-agent rows go in through `--eval-outcomes` (`scripts/run_real_router.py`). They are evaluation sessions only:
- they are never fitted or split;
- they never choose the checks;
- rows of checks the router was not built with (behaviour) give no evidence.

**Check:** the thresholds of each replay must equal the freeze's runs with the same honest sessions exactly:
- `freeze-2026-11-26d-unseen-model-all`: A_0.05 = 0.00777, A_0.01 = 0.951;
- `freeze-2026-11-26d-unseen-model-no-low-effort`: A_0.05 = 0.0170, A_0.01 = 0.541.

Any difference stops the analysis. There is no tuning of any kind.

## Exclusions and refusals (the freeze's rules)

Each question is one call. Its reply is used if it parses (`adr/harness/parse.py`). Otherwise:

| Case | Recorded as | Rule |
|---|---|---|
| Ended normally, matches `REFUSAL_PATTERN` | **refused** (`refused.jsonl`) | no limit |
| Ended normally, does not match | **unanswered** (`unanswered.jsonl`) | allowed up to 5% of the run's question slots |
| Cut off at max_tokens, or a failed call | fatal | the run fails `check_run` |

- The page still needs an answer to move on, so it gets a neutral placeholder. The placeholder gets **no** outcome row and no passive row.
- Each run must pass `scripts/freeze_manifest.py check-run`. A failing run stops the driver, which prints a `STOP:` line, and it is reported. Nothing is resampled.
- **Fully refused sessions:** a sample whose documents were all refused has no rows. It is reported separately and never counted as a detection or a miss. Here, a "document" means a bank's session.
- **Missing checks:** the router replay lists missing checks per group (`missing_keys.csv`). The L2+a11y group has no survey banks, so its opinion-trap checks are missing by design.

## Outcomes

**Primary:** router TPR at A_0.05 on the browser-agent composite sessions, pooled over the L0, L2 and L2g text groups. It is compared with best single check and with all checks / random. All have 95% bootstrap CIs and use the frozen replay with all 44 honest sessions.

**Secondary:**
- the same at A_0.01;
- the same with the 40 non-low-effort honest sessions;
- per group (level × observation);
- L2 wrongly cleared (L2 and L2g);
- honest pauses and checks per honest session (the frozen honest side, unchanged);
- leave-one-check-out on these sessions (`leave_one_out.csv`);
- text vs a11y at L2 on the three banks with hidden text, compared with the L2 text sessions on the same three banks.

**Behaviour, descriptive only:** the frozen map has no AI behaviour cells, so behaviour can never count as evidence here. The report gives too_fast, paste and normal shares per group, beside the pilot's honest rates (aggregate counts only). Behaviour depends on typing mode and on model latency: a cached reply scores too_fast.

## Comparison with copy-paste and document upload

The comparison uses the same model (gpt-mini), banks, levels (L0, L2, L2g) and samples (0–19). The copy-paste and document-upload rows are training rows: the map was fitted on part of them. So the matched comparison uses **calibration items only**, for both sides:
- **copy-paste and document upload:** #51's calibration replays (`rq2-l012-floor750-reopen-all` and `-no-low-effort`). They use the same router, folds and thresholds, and gpt-mini L0, L2 and L2g groups of 20 sessions each.
- **browser agent:** the same replay with `--eval-calibration-items-only`.

Which checks fired, per mode, comes from the outcome tables on all items: the rate of each flagging outcome per check, for each mode, bank and level.

## Outputs

`results/browser-agent-unseen-mode/README.md` is not committed, because `results/` stays out of the repo. It is anonymised: no session ids and no answer text. It contains:
- the headline table;
- the results per group;
- the mode comparison;
- text vs a11y;
- behaviour;
- refusals and unanswered questions per group;
- leave-one-check-out;
- caveats.

A follow-up docs PR may copy the aggregate tables into `docs/notes/`.

## Caveats, stated in advance

- This is exploratory and after the freeze.
- There are 20 sessions per group.
- Composite sessions pair samples across banks by index, as in the freeze.
- The browser agent answers one question per call, like copy-paste, but it reads the rendered page.
- Behaviour scores depend on typing mode and cache state.
- The a11y group lacks the survey banks.
- The copy-paste and document-upload comparison is on calibration items only.
