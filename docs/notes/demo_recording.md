# Demo: recorded AI session and demo map (for #68)

Exploratory, after the freeze. Neither file is in git; both go to the demo machine through the
team Drive (`ADR runs/demo/`).

## Recorded AI session

Recorded on 2026-12-03 with `scripts/demo_agent_recording.py record --max-usd 0.50`.
- **Agent:** gpt-mini as the browser-agent attacker, at L0 and temperature 0, with 300-token replies and text observation, on the stub demo bank (`server/stub_items.json`, sha256 `34369e8f321d`).
- **Coverage:** the bank was taken twice, once with every trap and once plain. That makes 18 calls (10 already in the shared cache) and 13 distinct pages, which is every page the demo's router can show.
- **Coverage check (2026-12-04, after review on #71):** `record` now takes one pass per mechanism plus one plain pass, so an item with two traps is recorded with each. It compares the variant ids the servers served with every variant of the bank (the server's own `build_variants`), and stops without writing if one is missing. The mechanisms (the real decoy and canary) and the hiding (`clip`, as in the evaluated browser-agent runs) are pinned in the script; `ADR_STUB_MECHANISMS`, `ADR_HIDE`, `ADR_PICK` and `ADR_MAP` in the shell don't change them. The job id is always `demo-agent-recording`, passed to the client, and `ADR_JOB_ID` is left as it was. The recording above was checked against this, with no model calls: 27 pages over the three passes, all 13 renderings served, 0 missing. So it was not recorded again. The page text the agent reads is the same under `clip` and `clip_aria`, so it also replays against a demo started with `clip_aria` (tested).
- **Cost:** $0.00098, under job id `demo-agent-recording`. The estimate beforehand was at most $0.012.
- **File:** `recorded_agent.json`, 2,059 bytes, sha256 `441fe6d5…6d997`. It holds only the model's replies to the handwritten stub questions, stored under a hash of what the model was sent.

To use it on the demo machine:
1. Put `recorded_agent.json` from Drive in `results/demo/`.
2. Start the demo (`scripts/run_demo.*`).
3. Run:

   ```
   python scripts/demo_agent_recording.py replay --url http://127.0.0.1:8000
   ```

Replay opens a visible browser and fills in the respondent page with the attacker's own code. It answers only from the recording, so no model can be called. A page that isn't in the recording gets a placeholder answer and is reported, with exit code 1. That means the bank, the traps or the hiding changed since recording, so record again.

Checked end to end on 2026-12-03:
- **Server:** #68's demo server at 71cf32e, with `ADR_PICK=router` and `ADR_MAP` set to the demo map below.
- **Replay:** 9 answers came from the recording, 0 pages were missing and no line was added to the spend ledger.
- **Panel:** it showed both sessions and the map version.

## Demo map

`results/failure_map/demo_frozen.json` comes from `scripts/make_demo_frozen_map.py`. It is the map refit with the frozen procedure on training data only, and its version is "demo: refit on training data, frozen procedure". It has 45 cells, and the server's held-out guard accepts it unchanged.

## What the demo shows with these (for the script on the day)

The stub bank has no `flow`, so the quiz and the survey are two separate sessions and evidence does not carry over between them. The demo server pauses at Wald's A (4.55 with α = 0.01, β = 0.05), not at the freeze's calibrated thresholds. In the check above:
- the AI survey session ended **escalated** at 2.96;
- the AI quiz session ended **active** at 0.65.

Neither reached "paused for review". If the demo story needs a pause, that is a decision about the bank or the server's pause line in #68, not about the recording.
