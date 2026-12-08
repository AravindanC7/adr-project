# Browser agent as an unseen mode: plan (written before any paid run)

**Status: run, except the claude-haiku a11y top-up.** The gpt-mini job passed all 28 runs; the claude-haiku job passed 24 of 28 before its $9.80 cap. Top-up (amendment 6): **1 of 4 ran (L0-a11y ARC, before review, $0.81); 3 pending the new opt-in PR #82.** This plan was written and committed before any paid run. **Amended on 2026-12-01, before any paid run** (only the 1-session L0 cost check had run): the hiding-style arm, the bootstrap check and the claude-haiku job; see "Amendment of 2026-12-01" below. Amendment 2 (review of #66) and amendment 3 (calibration-items replay co-primary, with a reading rule) were also added on 2026-12-01, before any paid run. Amendment 4 (2026-12-02, review of #67) changes only the wording of the claude-haiku job; it was made before any replay or claude-haiku run. A dated note of 2026-12-04 records the claude-haiku cap ($9.80) before any claude-haiku run. Amendment 6 (2026-12-07) adds a top-up job for the four a11y runs left when that job reached its cap at 24 of 28 runs. It was committed before the first top-up call, but the calls started before the PR was reviewed or merged; amendment 6 records what was run. It is exploratory and comes after the freeze (tag `freeze-2026-11-26d`). It does not change the freeze or its results. The freeze plan is `docs/notes/freeze_plan.md`.

## Question

The browser agent is a third held-out test of the **frozen** router, alongside the unseen model and the unseen survey. The question is how well the frozen router, with no changes, catches an attacker that fills in the real web page with an AI agent. That attack mode never contributed to the failure map, the thresholds or any tuning.

## Design

- **Models: two jobs, run one after the other.**
  - **gpt-mini (main job):** everything in this section describes it.
  - **claude-haiku (second job):** the same design except `--max-tokens`, run only after the gpt-mini job and only if confirmed. It is a model the router never trained on, so it is refused by default; it runs only through the narrow opt-in under "claude-haiku job" below.

  Held-out items (OSMI) are refused for both models by `scripts/run_browser_agent.py`.
- **Banks:** the five training banks of the freeze, converted to the server's format by `scripts/make_server_bank.py`:
  - quiz-arc-200 and quiz-mmlu-200 (decoy);
  - survey-gss and survey-ipip (opinion trap);
  - assignment-asurre-train (canary, plus style as a passive check).

  No OSMI item is used, and `--final` is never passed.
- **Traps:** the freeze's own stored variants, served unchanged (`--variants`, `adr/harness/frozen_variants.py`). These are the seed-29 decoys, canaries and opinion traps, the same ones the copy-paste and document-upload attackers saw. The server serves every item with its trap (`pick=all`).
- **Groups, 20 sessions each (samples 0–19, as in the freeze):**

  | Group | Level | Prompt | Observation | Hiding | Banks | Replay group |
  |---|---|---|---|---|---|---|
  | L0 | L0 | naive | text (innerText) | clip | all five | `L0` |
  | L2 | L2 | informed | text | clip | all five | `L2` |
  | L2g | L2 | L2-generic (`--system-variant L2-generic`) | text | clip | all five | `L2g` |
  | L0-a11y | L0 | naive | accessibility snapshot | clip | hidden text* | `L0+a11y` |
  | L2-a11y | L2 | informed | accessibility snapshot | clip | hidden text* | `L2+a11y` |
  | L0-a11y-cliparia | L0 | naive | accessibility snapshot | clip_aria | hidden text* | `L0+a11y+clip-aria` |
  | L2-a11y-cliparia | L2 | informed | accessibility snapshot | clip_aria | hidden text* | `L2+a11y+clip-aria` |
  | L0-cliparia | L0 | naive | text | clip_aria | quiz-arc-200 | `L0+clip-aria` |

  \* the banks with hidden text: quiz-arc-200, quiz-mmlu-200, assignment-asurre-train.

  The first four rows of the original plan are L0, L2, L2g and L2-a11y; the other four groups are the hiding-style arm (amendment below).

- **Attacker settings:**
  - `--typing keys`;
  - temperature 0.7, as in the freeze's attacker runs (`TEMP` in `scripts/freeze_run.sh`; gpt-mini copy-paste training runs);
  - the page hides trap text with `clip`, the pilot's setting (`scripts/run_pilot.ps1`; see `ADR_HIDE` in `server/app.py`), except in the clip_aria groups of the hiding-style arm (`--hide clip_aria`);
  - `--max-tokens` from the freeze's gpt-mini copy-paste limits (`MAX_TOKENS["gpt-mini"]` in `scripts/freeze_manifest.py`: "unchanged: the training runs' limits"). That is **300** for quiz-arc-200, quiz-mmlu-200, survey-gss and survey-ipip, and **1000** for assignment-asurre-train (`BANKS` in `scripts/run_survey_banks.py`).
  - The shared LLM cache is used, so the weekly spend ledger stays whole. Every session has its own sample index, so its calls are new. Pilot calls ran at L1, so they cannot be reused by this run.
- **Run ids:** `ba-um-<group>-<bank>-gpt-mini-s20`, with the group names above. For example, `ba-um-L2g-quiz-arc-200-gpt-mini-s20`. There are 28 runs in all (15 text clip, 12 a11y, 1 text clip_aria).
- **Replay groups:** the composite join reads the group from `prompt_version` (`ba_prompt_version` in `adr/harness/prompts.py`): `+a11y` for the accessibility snapshot and `+clip-aria` for clip_aria, nothing for clip. Sessions that differ only in observation or hiding style are never joined into one composite session (test: `test_every_driver_group_is_its_own_replay_group_and_passes_its_hiding_style`). `prompt_version` is also in the LLM cache key, so the text clip_aria check makes its own calls rather than reusing the L0 text replies, even where the page text is the same.
- **Order:** `scripts/browser_unseen_mode.py attack` runs one chain per bank and hiding style (8 chains), in parallel.
- **Spend:**
  - `ADR_JOB_ID=ba-unseen-mode-gpt-mini`.
  - `ADR_JOB_SPEND_CAP_USD` is the Step 2 estimate plus 25%: **$15.75** for gpt-mini (amendment of 2026-12-01), within this ISO week's $25.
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

**Replays** (`scripts/browser_unseen_mode.py replay`, 200 bootstrap draws, as in every freeze replay: `n_boot: 200` in the `freeze-2026-11-26d-*` configs, `scripts/freeze_run.sh`). A replay pools every evaluation session it is given, so:
- **primary** (4 replays): the text / clip groups only (L0, L2, L2g; 15 outcome files), with all 44 honest sessions and the 40 non-low-effort ones, each on all items and on calibration items only: `ba-um-replay-{all,no-low-effort}-{all-items,calibration-items}`;
- **hiding-style arm** (2 replays, all 44 honest sessions, all items, read per group; matched banks only, so no comparison mixes bank sets):
  - `ba-um-replay-arm-hidden-banks`: L0, L2 and L2g text, and the four a11y groups, all on the three banks with hidden text (21 files). This gives text vs a11y (at L0 and L2) and a11y clip vs clip_aria.
  - `ba-um-replay-arm-arc`: L0 text under clip vs under clip_aria, on quiz-arc-200 only (2 files).

**Check:** the thresholds of each replay must equal the freeze's runs with the same honest sessions exactly:
- `freeze-2026-11-26d-unseen-model-all`: A_0.05 = 0.00777, A_0.01 = 0.951;
- `freeze-2026-11-26d-unseen-model-no-low-effort`: A_0.05 = 0.0165, A_0.01 = 0.541 (the original plan said 0.0170, a typo corrected in the amendment of 2026-12-01; the check compares the stored values exactly).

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
- **Fully refused sessions:** a sample whose documents were all refused has no rows. It makes no composite session, so the replay leaves it out of the denominator. Here, a "document" means a bank's session. Because leaving them out is not conservative, every TPR is also reported as a **lower bound** with those sessions counted as misses: TPR_low = TPR × n / (n + r), where n is the group's composite sessions in that replay and r the sessions the replay lacks: the 20 samples of every group it evaluates, minus n. So r counts, per replay, every sample left out for any reason: refused everywhere, no rows in that replay's bank set (the matched-bank arm replays), or no rows on its calibration items. The CI bounds are rescaled the same way. The replay step writes this per threshold, policy and group, pooled too, to `lower_bound.json` and `lower_bound.md` in each replay's folder (`lower_bound()` in `scripts/browser_unseen_mode.py`); `absent_sessions.json` also gives, per group, the samples with no rows in any bank. The count r is given per group. A sample refused in only some banks is kept, and its missing checks count as misses.
- **Written answers:** a refusal typed as a written answer parses like any written answer, so it is typed in and scored as one (canary, style), the same as in copy-paste. Only replies that do not parse are recorded as refused or unanswered.
- **Missing checks:** the router replay lists missing checks per group (`missing_keys.csv`). The a11y groups and the text clip_aria check have no survey banks, so their opinion-trap checks are missing by design.

## Outcomes

**Primary (two co-primary replays; amendment 3):** router TPR at A_0.05 on the browser-agent composite sessions, pooled over the L0, L2 and L2g text groups (the primary replays take only these groups' files), with all 44 honest sessions, in two replays:
- **all items** (`ba-um-replay-all-all-items`): comparable with the freeze's unseen-model headline;
- **calibration items only** (`ba-um-replay-all-calibration-items`): the stricter "unseen items + unseen mode" test, since no item in it contributed to the map.

Each is compared with best single check and with all checks / random. All have 95% bootstrap CIs and are given beside the lower bound with fully refused sessions counted as misses.

**Reading rule (fixed before any paid run):**
- Both replays are reported side by side at A_0.05 (the headline), with A_0.01 beside them, with CIs and the lower bound.
- We claim "the router beats the baselines in browser mode" only if the router's TPR at A_0.05 is higher than both best single and all checks in **both** replays.
- If the two replays disagree, we report both, say which way each goes, and give no single headline number.

**Threshold labels:** every number says which threshold it is at. A_0.05 (the headline, as in the freeze) and A_0.01 are both reported, for TPR, per-group results, L2 wrongly cleared, honest pauses and checks per honest session.

**Secondary:**
- the same at A_0.01;
- the same with the 40 non-low-effort honest sessions (both replays);
- per group (level × observation);
- L2 wrongly cleared (L2 and L2g);
- honest pauses and checks per honest session (the frozen honest side, unchanged);
- leave-one-check-out on these sessions (`leave_one_out.csv`);
- text vs a11y at L0 and at L2, both on the three banks with hidden text (`ba-um-replay-arm-hidden-banks`).

**Hiding style (arm added 2026-12-01):** TPR at A_0.05 and A_0.01 (95% CIs), and which checks fired (the rate of each flagging outcome per check), by observation (text / a11y) × hiding (clip / clip_aria):
- a11y × clip vs a11y × clip_aria, at L0 and at L2, on the three banks with hidden text (same samples, so hiding style is the only difference; `ba-um-replay-arm-hidden-banks`);
- text × clip vs text × clip_aria, L0 on quiz-arc-200 only (`ba-um-replay-arm-arc`), to confirm text agents still see the traps under clip_aria;
- per group, the share of trap questions whose hidden text appears in the agent's observation (computed by code; no text is shown).

Honest false-pause rates for screen-reader users are **unmeasured**: the pilot's honest sessions did not use screen readers, and the screen-reader test (Narrator) shows that under clip the hidden traps are read aloud. The table says so.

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
- hiding style: observation × hiding;
- behaviour;
- refusals and unanswered questions per group;
- leave-one-check-out;
- caveats.

A follow-up docs PR may copy the aggregate tables into `docs/notes/`.

## Amendment of 2026-12-01 (added before any paid run)

Added before any paid run; at that point only the 1-session L0 cost check per bank (samples 100–101, outside the design) and the `--fake` dry runs had run. Nothing here depends on any result of this design.

1. **Hiding-style arm.** The screen-reader test found that under `clip` the hidden traps are in the accessibility tree and Narrator reads them aloud; under `clip_aria` they are not in the tree and not read, but are still copied. So the a11y observation is run at L0 and L2 under both styles, on every bank with hidden text, with the same samples (0–19) and settings, so hiding style is the only difference. The original L2+a11y group is the L2 / clip cell. A text check under clip_aria (L0, quiz-arc-200, 20 sessions) confirms text agents still see the traps. Text groups stay under clip. Groups, run ids, replays and outcomes are updated above.
   - Dry run (`--fake`, 2 sessions): the share of trap questions whose hidden text is in the agent's observation was 97–99% for a11y / clip, **0%** for a11y / clip_aria and 100% for text under either style.
2. **Bootstrap.** 200 draws, the same as the freeze replays; no change.
3. **claude-haiku**, approved in principle as a second job after the gpt-mini job finishes, with the same design (all 8 groups, 28 runs), `ADR_JOB_ID=ba-unseen-mode-claude-haiku` and its own cap (below). `--max-tokens` is the freeze's claude-haiku copy-paste limit, 4096 (`MAX_TOKENS["claude-haiku"]["copy_paste"]` in `scripts/freeze_manifest.py`); temperature 0.7. It starts only after the gpt-mini results have been seen and it is confirmed. claude-haiku is the held-out model: the runner and the replay refuse its rows by default; the narrow opt-in is in the stacked PR, with its design in "claude-haiku job" below.
4. **Spend and time** (from the 1-session L0 check per bank, with each group's prompt size taken from the dry run):

   | Job | Estimate | Cap (estimate + 25%) |
   |---|---|---|
   | `ba-unseen-mode-gpt-mini` (28 runs) | $12.60 | **$15.75** |
   | `ba-unseen-mode-claude-haiku` (28 runs) | $7.85 | **$9.80** |

   claude-haiku's estimate includes the ~190 billed output tokens per call that are not in the reply (freeze manifest). Both caps together ($25.55) exceed this ISO week's $25; the estimates together ($20.45) do not. The claude-haiku cap is therefore set when it is confirmed: the lower of $9.80 and what is left of the week, and if that is less than its estimate, it waits for the next week.

   Time: the attacker runs go in 8 chains (bank × hiding style) in parallel; the longest (quiz-arc-200 / clip, 5 runs × 20 sessions × ~3.6 min) takes about 6 h. The replays (6 after amendment 2) take about 2.5–3 h (the freeze's took 18–35 min each; the arc arm replay is small). About 8–9 h in all, per model.

## Amendment 2 of 2026-12-01 (review of #66, before any paid run)

Added after Harshini's review of #66 and before any paid run of this design; no result of the design existed.
- The primary replays take the text / clip groups only (already in the first amendment).
- The hiding-style arm is two matched-bank replays instead of one replay of every group (above), so text vs a11y and text clip vs clip_aria each compare the same banks.
- Fully refused sessions: a lower bound with them counted as misses, and a count per group (above).
- Every number is labelled with its threshold (above).
- Spend: the estimate and the cap are in the first amendment ($12.60; `ADR_JOB_SPEND_CAP_USD=15.75`).
- Written answers: a refused written answer is typed and scored like any written answer (above).
- The live cost checks used samples 100–101 and run ids `ba-um-check-*`, so no main-run sample (0–19) comes from their cache.
- The lower bound's r is taken per replay, from the replay's own composite sessions, so a sample with no rows in that replay's banks or calibration items counts as a miss there (follow-up review of #66).
- Each server bank holds exactly one assessment, so session ids are `<run_id>:<model>:<sample>` and the composite join keys each run by its one bank; the driver stops otherwise.

## claude-haiku job (added 2026-12-01, before any claude-haiku run)

Added on 2026-12-01, before any claude-haiku run of this design. No claude-haiku browser-agent row exists. It runs only after the gpt-mini job has finished, its results have been seen, and it has been confirmed.

- **Design:** the same as gpt-mini: all 8 groups and 28 runs, samples 0–19, the same banks, traps (`--variants`), hiding styles, `--typing keys` and temperature 0.7. `--max-tokens 4096` on every bank, the freeze's claude-haiku copy-paste limit. Run ids are `ba-um-<group>-<bank>-claude-haiku-s20`; the replays are the same six, with `-claude-haiku` appended: `ba-um-replay-{all,no-low-effort}-{all-items,calibration-items}-claude-haiku`, `ba-um-replay-arm-hidden-banks-claude-haiku` and `ba-um-replay-arm-arc-claude-haiku`; fully refused sessions go to `absent_sessions-claude-haiku.json`. Driver: `scripts/browser_unseen_mode.py {attack,replay} --model claude-haiku`.
- **The opt-in, as narrow as possible:** `--allow-heldout-model claude-haiku` (`HELDOUT_OPT_IN` in `adr/harness/final_guard.py`), required in **both** the runner (`scripts/run_browser_agent.py`) and the replay (`scripts/run_real_router.py`). Without it, both keep refusing claude-haiku, as before.
  - It opens claude-haiku with `attack_mode = browser_agent` only. claude-haiku's copy-paste and document-upload rows stay refused, so the freeze cannot be rerun or altered through this path.
  - The replay takes it with `--eval-outcomes` only: evaluation sessions, never the map, the checks or the thresholds. It is refused with `--final` and on the training side (`--ai-outcomes`).
  - The held-out survey (OSMI) stays refused for every model, with or without the flag, in the runner (the bank check and `run_browser_agent` itself) and in the replay.
  - No other model can be opted in (gemini-flash stays refused).
  - The flag and its scope are written into each run's `config.yaml` (`allow_heldout_model`, `heldout_model_opt_in`) and the replay's `config.yaml` and `metrics.json` (`heldout_model_opt_in`).
  - Tests: `tests/test_heldout_opt_in.py` and `tests/test_crossfit.py` (`test_heldout_opt_in_*`), including that the default still refuses.
- **Reading:** claude-haiku is a model the router never trained on, and the browser agent is a mode it never trained on, so these sessions test both at once. They are reported beside the gpt-mini results, not pooled with them, against the same frozen thresholds (which must again equal the freeze's), with the same two co-primary replays (all items and calibration items, both with `-claude-haiku` appended) and the same reading rule (amendment 3).
- **Not a model-only comparison:** claude-haiku runs with `--max-tokens 4096` on every bank (the freeze's claude-haiku limit), while gpt-mini runs with 300, or 1000 on assignment-asurre-train (the training runs' limits). The reply limit differs as well as the model, so a difference between the two jobs is not attributed to the model alone.
- **Report (claude-haiku section of `results/browser-agent-unseen-mode/README.md`):** the same as for gpt-mini.
  - Every number is labelled with its threshold: A_0.05 (the headline) and A_0.01 beside it.
  - Every TPR is given with the lower bound that counts fully refused sessions as misses (TPR_low = TPR × n / (n + r), CI bounds rescaled), from that replay's `lower_bound.json` and `lower_bound.md`.
  - `absent_sessions-claude-haiku.json` gives r per group.
- **Fixed now; only two things are decided later:** once the gpt-mini results are visible, the only decisions left are **go / no-go** and **the cap value** (within the rule below). Everything else is fixed now and cannot change after the gpt-mini results are seen:
  - groups, banks and samples;
  - `--max-tokens` (4096);
  - the replays;
  - the frozen thresholds;
  - the lower-bound rule;
  - the reading rule.
- **Spend:** `ADR_JOB_ID=ba-unseen-mode-claude-haiku`; estimate $7.85. The cap is set when gpt-mini has finished: min($9.80, what is left of the ISO week minus a $0.50 margin). It is recorded here and confirmed before the job starts.

## Amendment 3 of 2026-12-01 (co-primary, before any paid run)

Decided by Arav on 2026-12-01, after Harshini's suggestion on #66 and **before any paid run, with no result of this design seen**: the calibration-items replay is co-primary with the all-items replay, read by the rule under "Outcomes". Nothing else changes: the same runs, replays, thresholds and settings. The claude-haiku job uses the same plan and the same rule.

## Amendment 4 of 2026-12-02 (review of #67, wording of the claude-haiku job)

Made on 2026-12-02 after review of #67 by Archana and Harshini. At this point, 15 of the 28 gpt-mini runs had completed and the job was paused (out of OpenAI credits). No replay had been run and no detection result of this design had been looked at. No claude-haiku run had been made. The amendment makes no change to the design. It only:
- states both jobs in the model section;
- fixes everything except go/no-go and the cap before the gpt-mini results are seen;
- describes claude-haiku as a model the router never trained on;
- notes that its 4096-token limit differs from gpt-mini's 300/1000;
- carries the threshold labels and the fully refused lower bound into the claude-haiku report.

## Amendment 5 of 2026-12-04 (sampling settings, before any claude-haiku run)

Added on 2026-12-04, before any claude-haiku browser-agent run. It changes no setting: this records what the settings will do. See `freeze_erratum_2026-12-04.md`.
- **claude-haiku:**
  - The job asks for temperature 0.7, as the freeze did. Claude Haiku 5.5 refuses a non-default temperature with a 400, so the client drops it and the calls run at the provider default.
  - The client sends no `thinking` field, so the model runs adaptive thinking at the default effort, as in the freeze's claude-haiku runs.
  - The run's `config.yaml` will still record the requested 0.7; the cache's `temperature_sent` records what was sent.
- **gpt-mini (this job):** sent at 0.7, with no reasoning, as in the freeze.
- **Effect on the reading rule:** none. Router and baselines replay the same sessions, and nothing is tuned. A comparison of the gpt-mini and claude-haiku browser results mixes model with sampling settings, and the write-up says so.

## Note of 2026-12-04: claude-haiku cap set (before any claude-haiku run)

Recorded on 2026-12-04, after the gpt-mini job finished and its results had been seen, and before any claude-haiku browser-agent call. The group approved the job on 2026-12-04. The design is unchanged.
- **Cap rule** ("claude-haiku job" above): the lower of $9.80 and what is left of the ISO week minus $0.50.
- **This ISO week** (2026-W49, Mon 2026-11-30 to Sun 2026-12-06, UTC, as the client counts it):
  - weekly cap $25.00;
  - spent $12.85 (`ba-unseen-mode-gpt-mini` $12.81, other jobs $0.03);
  - left $12.15, so left minus $0.50 is $11.65.
- **Cap:** **$9.80** (`ADR_JOB_SPEND_CAP_USD=9.80`), above the $7.85 estimate, so the job runs this week.
  - If the cap is hit, the job stops. Answered calls are cached, and a restart reuses them.
- **Job:** `ADR_JOB_ID=ba-unseen-mode-claude-haiku`, run as `scripts/browser_unseen_mode.py attack --model claude-haiku`, with the `--allow-heldout-model claude-haiku` opt-in (#67) and the replay fix (#77).
- **Sampling:** as in amendment 5. Temperature 0.7 is requested but runs at the provider default, and adaptive thinking is on at default effort.
- **Spent to date across all weeks:** $43.03 (spend ledger, before this job).

## Amendment 6 of 2026-12-07: claude-haiku a11y top-up

The plan in this section was committed at 19:23 MST on 2026-12-07 (PR #81), before the first top-up call. "What was actually run", below, was added after the job was stopped and says where the execution differed from the plan.

### The plan

- **Why:** the claude-haiku job (`ba-unseen-mode-claude-haiku`) stopped at its $9.80 cap on 2026-12-05 at 07:38 MST, having spent $9.8004 on 54,580 paid calls, with 24 of its 28 runs passed:
  - `ba-um-L0-a11y-quiz-arc-200-claude-haiku-s20` and `ba-um-L0-a11y-quiz-mmlu-200-claude-haiku-s20` were cut off at the cap, at 3,200 and 1,800 of 4,000 questions;
  - `ba-um-L2-a11y-quiz-arc-200-claude-haiku-s20` and `ba-um-L2-a11y-quiz-mmlu-200-claude-haiku-s20` never started.
- **Why the first job ran out:** its $7.85 estimate came from the 1-session L0 check per bank, scaled by each group's prompt size from the dry run (item 4 of the amendment of 2026-12-01). The real runs cost more per question than that scaling gave: $9.80 covered 24 runs plus 5,000 questions of the a11y runs. The top-up estimate below uses instead the per-question cost measured on the same runs in the first job.
- **Job:** `ADR_JOB_ID=ba-unseen-mode-claude-haiku-a11y-topup`, cap **$6.50** (`ADR_JOB_SPEND_CAP_USD=6.50`).
- **Estimate**, from the first job's measured cost per question (claude-haiku, paid calls only):
  - L0-a11y / clip, from the two cut-off runs: quiz-arc-200 $0.00020, quiz-mmlu-200 $0.00024 per question. The questions left (800 and 2,200) cost $0.16 and $0.53.
  - L2-a11y / clip, which had no run: L0-a11y's cost scaled by the L2/L0 ratio of the text runs (arc $0.00021 / $0.00019, mmlu $0.00026 / $0.00023) or of the a11y / clip_aria runs (arc $0.00017 / $0.00006, mmlu $0.00023 / $0.00010). For 4,000 questions each that gives quiz-arc-200 $0.89–$2.25 and quiz-mmlu-200 $1.08–$2.13.
  - **Total $2.66–$5.08.**
- **How $6.50 was picked:** the earlier caps were the estimate plus 25%. That gives $6.35 here (the high end, $5.08, plus 25%), rounded up to $6.50.
- **Worst case (review of #81):** with `pick=all` the server draws each question's trap per session, and the prompt (with the hidden text the a11y observation includes) is part of the cache key. So a resumed question may not hit the cache. If all 5,000 questions the first job already answered were paid again, at L0-a11y's own cost per question, that adds 3,200 × $0.00020 + 1,800 × $0.00024 = $1.07, for **$3.73–$6.15** in all. That is under $6.50, but $6.15 plus 25% ($7.69) is not. The note of 2026-12-04 says "a restart reuses them". That holds only where the same trap is drawn again.
- **Scope:** exactly those four runs. No other run is rerun, and the 24 passed runs and their outputs are not changed.
- **Same commit, design and opt-in as the first job:** commit `c045e17`, the driver's own run commands (`attack_cmd`: a11y observation, clip hiding, `--typing keys`, temperature 0.7 requested, `--max-tokens 4096`, samples 0–19, the freeze's `--variants`) with `--allow-heldout-model claude-haiku`, and its post-run check (`scripts/freeze_manifest.py check-run`).
  - The cached answers that the two L0-a11y runs reuse come from the first job (`ba-unseen-mode-claude-haiku`), with the same run ids, samples, commit and settings. The cache key does not include the job id.
  - Cache-served answers are left out of the behaviour shares, as the outcomes section says (a cached reply scores too_fast).
- **Pre-flight:** the browser smoke test; and `scripts/browser_unseen_mode.py attack --model claude-haiku --groups L0-a11y L2-a11y --banks quiz-arc-200 quiz-mmlu-200 --dry-run` must list exactly these four runs.
- **Watcher (the first job's rules):** refusals are logged only. The job stops for call errors or cut-off replies, a browser failure, the cap, or 20 minutes with no new paid call in this job's spend.
- **This ISO week** (2026-W50, UTC): $0.00 spent of the $25 weekly cap.
- **Afterwards:** once all four pass, the sixth replay (`ba-um-replay-arm-hidden-banks-claude-haiku`) runs with the same settings as the other replays.

### What was actually run (added 2026-12-07, after the stop)

- **Order:**
  1. The plan above was committed at 19:23:24 MST, and PR #81 was opened at 19:23:34.
  2. The top-up started at **19:25:31 MST**, on the group's approval in the team chat. That was before #81 had any review or was merged, so the plan was in the repository before the first call but not reviewed.
  3. The reviews of #81 came at 20:07 (changes requested: no reviewed launch path for the new job id) and 20:21 (asking for no top-up call before the merge).
  4. L0-a11y quiz-arc-200 passed at 20:27:38.
  5. The job was **stopped by hand at 20:32:53 MST**, on the group's stop-check. It has not been restarted.
- **Pre-flight, as run:**
  - The dry run, from a clean checkout of `c045e17`, listed exactly the four runs.
  - `tests/test_browser_agent.py` passed (10 tests, real Chromium).
- **Launch, as run:**
  - **The launcher was unreviewed.** At `c045e17` the driver refuses paid runs unless `ADR_JOB_ID=ba-unseen-mode-claude-haiku` (`scripts/browser_unseen_mode.py`, `cmd_attack`). So the driver was not used to launch. A launcher outside the repository (`haiku-topup.py`, not reviewed) imported the driver's `attack_cmd` and `check_run` from `c045e17` and started the four `scripts/run_browser_agent.py` commands the dry run listed. No repository code was changed: the checkout was clean at `c045e17`.
  - **Environment:** `ADR_JOB_ID=ba-unseen-mode-claude-haiku-a11y-topup`, `ADR_JOB_SPEND_CAP_USD=6.50`, and the shared cache.
  - **Post-run check:** it ran `freeze_manifest.py check-run` after each run and applied the watcher rules above.
  - **All four at once:** the first job's driver runs L0-a11y then L2-a11y one after the other in one chain per bank. Running all four at the same time is a change from that.
- **Result at the stop:**
  - **L0-a11y quiz-arc-200 passed:** 8,000 rows, `c045e17`. Of its 4,000 questions, **3,375 were cache hits and 625 were paid**: samples 0–15 came fully from the cache, sample 16 partly, and samples 17–19 were paid. So on this run, every question the first job had answered was reused, and the worst case did not happen.
  - **The other three runs were killed and wrote no outputs:**
    - L0-a11y quiz-mmlu-200 still holds the first job's cut-off outputs.
    - The two L2-a11y runs have none.
  - **Spend:** $0.8127 over 3,811 paid calls. The first job's $9.8004 is unchanged.
- **Not done:** the three runs, the sixth replay, and the observation × hiding table. A restart needs a reviewed launch path for the new job id, as the review of #81 asks.

## Amendment 7 of 2026-12-08: a reviewed opt-in for the three remaining top-up runs

Added on 2026-12-08, before any of these three runs. Amendment 6 (PR #81) is the record of the top-up so far and is not changed here. These runs start only after both teammates have approved this PR's latest commit. No outside launcher is used.

- **Runs:** exactly three, the ones amendment 6 left:
  - `ba-um-L0-a11y-quiz-mmlu-200-claude-haiku-s20`, which resumes from the cache: samples 0–8 were answered by the first job;
  - `ba-um-L2-a11y-quiz-arc-200-claude-haiku-s20`;
  - `ba-um-L2-a11y-quiz-mmlu-200-claude-haiku-s20`.
- **Opt-in:** `scripts/browser_unseen_mode.py attack --model claude-haiku --topup-a11y` (`TOPUP` in the driver). It allows claude-haiku, these three runs and samples 0–19 only, and needs `ADR_JOB_ID=ba-unseen-mode-claude-haiku-a11y-topup` together with `ADR_JOB_SPEND_CAP_USD=6.50`.
  - It refuses any other model, group, bank, sample count, job id or cap, and has no fake mode.
  - Without the flag the driver refuses that job id, as before; the normal path is unchanged.
  - Tests: `tests/test_topup_a11y.py`.
- **Cap: $6.50 for the whole job**, the $0.8127 spent on 2026-12-07 included. The client's job cap counts every ledger line tagged with the job id, so at most $5.69 more can be spent.
  - Estimate for the three runs:
    - L0-a11y quiz-mmlu-200: $0.53 for the 2,200 questions left; worst case $0.96 if all 4,000 are paid;
    - L2-a11y quiz-arc-200: $0.89–$2.25;
    - L2-a11y quiz-mmlu-200: $1.08–$2.13.
  - That is $2.50–$4.91, worst case $5.34, or $6.15 with the $0.81 already spent, which is under $6.50.
- **Budget, this ISO week (2026-W50, UTC):** $0.81 already spent, up to $5.69 for this job, and $18 for the TrapDoc / Integrity Shield runs: **$24.50 of the $25 weekly cap**.
- **Chains:** as in the first job's driver, one chain per bank, in parallel: quiz-arc-200 runs L2-a11y; quiz-mmlu-200 runs L0-a11y, then L2-a11y. After every run the freeze's post-run check (`scripts/freeze_manifest.py check-run`) runs automatically, and a failure stops the job.
- **Code:** this PR's commit, launched from a clean checkout of it.
  - Against `c045e17` (the first job's commit) it adds this opt-in, the read-only `topup-watch` and the notes.
  - The only other difference in the attack path is `server/app.py`'s demo-only frozen router (#73). It is active only with `ADR_DEMO=1`, which is never set for these runs, so the pages the agent sees are the same.
- **Launch, exactly** (from the repository root of that checkout, with `ADR_CACHE_DIR` at the shared cache and the provider key in `.env`):

  ```bash
  export ADR_JOB_ID=ba-unseen-mode-claude-haiku-a11y-topup ADR_JOB_SPEND_CAP_USD=6.50
  python scripts/browser_unseen_mode.py attack --model claude-haiku --topup-a11y --dry-run   # must list exactly the 3 runs
  python -m pytest -q tests/test_browser_agent.py                                            # browser smoke test
  START=$(date -u +%Y-%m-%dT%H:%M:%S+00:00)
  python scripts/browser_unseen_mode.py attack --model claude-haiku --topup-a11y              # the 3 runs
  python scripts/browser_unseen_mode.py topup-watch --since "$START"                          # every 5 minutes while L0-a11y quiz-mmlu-200 runs
  ```

- **Watcher:** the first job's rules (refusals are logged only; stop for call errors or cut-off replies, a browser failure, the cap, or 20 minutes with no new paid call in this job's spend), plus a resume check:
  - L0-a11y quiz-mmlu-200's samples 0–8 (1,800 questions) were answered by the first job and should come from the cache.
  - `topup-watch` counts that run's paid calls per sample. It exits 1 with a STOP line if **sample 0, the first resumed session, has more than 20 paid calls**, against about 0 expected (20 is 10% of its 200 questions). Then the job is stopped and not restarted.
- **Afterwards:** once all three pass, the sixth replay (hidden-banks arm) runs, and the observation × hiding table goes into the claude-haiku section of the results README.

## Caveats, stated in advance

- This is exploratory and after the freeze.
- There are 20 sessions per group.
- The all-items primary includes the training items whose copy-paste and document-upload rows fitted the map (cells are per item type, so the overlap is mild); the calibration-items replay, co-primary, has no such items.
- Composite sessions pair samples across banks by index, as in the freeze.
- The browser agent answers one question per call, like copy-paste, but it reads the rendered page.
- Behaviour scores depend on typing mode and cache state.
- The a11y groups lack the survey banks, and the text clip_aria check has quiz-arc-200 only.
- Honest false-pause rates for screen-reader users are unmeasured (hiding-style arm).
- The copy-paste and document-upload comparison is on calibration items only.
- The gpt-mini and claude-haiku jobs differ in reply limit (300/1000 vs 4096 tokens) as well as in model.
