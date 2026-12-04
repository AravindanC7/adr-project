# Live demo

Mentor request 3. Owner: Harshini. Support: Arav (recorded AI session).

Two windows side by side:

* **Respondent page** (`http://127.0.0.1:8000/`): the normal page, unchanged. Nothing secret
  reaches it.
* **Presenter panel** (`/presenter.html#key=...`, only in demo mode): for each session, the running score against
  the pause, escalate and clear lines, the check the router picked for each question, the
  evidence each answer added, and the decision (collecting evidence, escalated, paused for
  review, cleared). Every change of decision is listed, e.g. "History: cleared at Q4 →
  reopened (active) at Q5", and a finished session shows its final state: paused, finished
  and cleared, or finished with no decision (score still between the lines).

By default, the lines on the panel are the plain Wald lines from the router's default alpha and
beta: **pause at 4.554, clear at -2.986** (escalate at 2.277, half the pause line). These default
lines are not the calibrated thresholds in the report (A_0.05, A_0.01, docs/notes/rq2_calibration.md);
see "Router thresholds" below for the setting that uses them. With the synthetic map, all the
numbers show how the router works, not how well.

## Start

Windows:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_demo.ps1
```

macOS / Linux / Git Bash: `scripts/run_demo.sh`

The script prints both addresses. Open the presenter link exactly as printed: the part after `#`
is the presenter key, and it changes every time the server starts. With a missing or wrong key
the panel says "Presenter key missing or wrong" in large letters; copy the link again.

By default the demo uses the stub questions and picks the map in this order:

1. `results/failure_map/demo_frozen.json`, the map refit on the training data with the frozen
   procedure (version "demo: refit on training data, frozen procedure"), if it exists;
2. otherwise the synthetic demo map `results/failure_map/demo_synthetic.json` (invented numbers,
   built automatically if missing).

The script prints which map it chose, e.g. "Map: ... (frozen refit map ...)" or "Map: ...
(SYNTHETIC fallback ...)". A map given explicitly always wins:
`.\scripts\run_demo.ps1 -Map <map file> -Items <bank file>` (`scripts/run_demo.sh --map <map file>`,
or `ADR_MAP=<map file>`). A map given explicitly must exist: if the file is missing, the script
stops with "Map file not found" instead of building a synthetic map under that name.

Router thresholds: by default the demo pauses at Wald's nominal A (4.55). With
`ADR_DEMO_ROUTER_RUN=results/real-router/rq2-l012-floor750-reopen-all` (and optionally
`ADR_DEMO_THRESHOLD=A_0.01`; A_0.05 by default) it uses the frozen calibrated router of that run
instead, read from the run's `config.yaml` and checked against its `thresholds.csv`. The panel
header names the router in use ("router: nominal Wald A", or "frozen router <run_id> at A_0.05").
With the frozen router the pause line (0.008 or 0.951) is below the escalate line (2.277), so
escalation can't happen: the panel hides the escalate marker and shows "escalate n/a". The run's two files come through the team Drive (results/ is not in git).
The server refuses this setting unless it scores every mechanism the run was calibrated with
(read from the run's `config.yaml`). Today it scores decoys and canaries only, so it refuses
`rq2-l012-floor750-reopen-all` (calibrated with opinion traps and style too): the setting is kept
for when the live server scores them all, and the demo runs at the nominal A.

To build the frozen refit map, once Arav's PR #71 is merged:
`python scripts/make_demo_frozen_map.py` (writes `results/failure_map/demo_frozen.json`, no model
calls). Without it the demo falls back to the synthetic map.

## Reset

Press **Reset demo** on the panel and then press it again within 4 seconds (the button asks
"Click again to clear every session"; there is no pop-up), or run
`.\scripts\run_demo.ps1 -Reset` (`scripts/run_demo.sh reset`). Every demo session is forgotten
and its file deleted. Restarting the server also clears the panel.

**Then reload the respondent page (F5).** A page left open across a reset says "This demo
session was reset. Reload the page (F5) to start again." when Next is pressed.

## Where data goes

Demo sessions are saved only in `demo_data/`, which git ignores. The server refuses to start the
demo with the pilot switched on, refuses a demo folder that is the same as, inside, or around
(containing) `pilot_data/`, `dry_run_data/` or the pilot's data folder (`ADR_DATA_DIR`), and
never uses the pilot's data folder setting. Reset only deletes session files in `demo_data/`.

## Saturday demo: live prototype, then the evaluated numbers from replay

The live page and the evaluated router are not the same system, and the demo says so.

* **Live page = prototype.** It runs on the pilot bank's questions (`server/pilot_items.json`,
  12 quiz questions then 12 survey questions; questions only, no participant responses) with
  the textbook pause line A = 4.55. It scores decoys and canaries (plus typing behaviour) only.
  The panel shows this under its header: "Prototype: scores decoy + canary + behaviour only, textbook
  threshold (A = 4.55). Evaluated results: see replay." Both launchers use the pilot bank when
  the file is there (`ADR_ITEMS` / `-Items` still wins) and print which bank they chose.
* **Recorded AI session.** Play the pilot-bank browser-agent recording (`demo_data/`, from the
  shared drive's `demo` folder) through the live page, as described in #71. It is a post-freeze
  demo asset, not an evaluation result.
* **Evaluated numbers = replay.** Show the figure from `scripts/demo_replay_figure.py`: the
  frozen router against the best single check and all checks, on the held-out unseen-model
  sessions at the frozen A_0.05, with 95% CIs, for both co-primary replays. It only reads stored
  replay outputs (`results/real-router/freeze-2026-11-26d-unseen-model-*/comparison.csv`); it
  makes no runs and no model calls, and it writes to `demo_data/` (gitignored). The PNG is also
  on the shared drive.

Why not the calibrated thresholds on the live page: they were calibrated with opinion traps and
style scored too, which the live server doesn't score yet. On the pilot bank they would pause
most honest respondents within the first few quiz questions (see #73). #73
keeps that setting for later and refuses to start while mechanisms are missing.

## Running order on the day

With the pilot bank there is one assessment, "Quiz and survey"; use it for both sessions. On
the stub bank (no pilot file):
use the **Stub survey** for both sessions, not the Stub quiz. On the quiz only decoys are
picked, and decoys alone can't reach the pause line, so an AI-like session done by hand does
not pause there.

1. Start the demo, open both windows, press Reset, then reload the respondent page (F5).
2. **Honest session:** pick the Stub survey and type answers at your normal speed. The score
   should drift down and the session should clear. A very fast answer after clearing can lift
   the score back above the clear line; the panel then shows "reopened" in the history.
3. **AI-like session, by hand:** reload the respondent page and pick the Stub survey again. On
   Q1, drag to select the question from its first word to the right edge of the card, ending
   just above the answer box, so the hidden line is copied too. Press **Ctrl+C**, click the
   answer box, press **Ctrl+V**, and press Next. The hidden-code check should say "included the
   hidden code", typing behaviour "pasted", and the session should pause after one question.
   (Later: play the recorded agent session instead, see "Still open".)
4. Reset between rehearsals, and reload the respondent page after each reset.

**Don't click the panel while a question is open on the respondent page.** The page counts time
away from the question: more than 2 seconds away counts as focus loss ("left the page"), which
is evidence toward AI. The panel updates by itself every second.

## Backup

Record one full run (both windows) before the day. If anything fails, play the recording.

## Still open

* **Which map (team decision D2).** The scripts now use the frozen refit map
  (`results/failure_map/demo_frozen.json`) when it is present and fall back to the synthetic map
  otherwise (see "Start"). Its version, "demo: refit on training data, frozen procedure", is not
  marked held-out or final, so the server accepts it as is. Still open until Arav's PR #71 (the
  script that builds it) is merged and the map is built.
* **Recorded AI session (Arav).** Needs a way to replay a recorded agent session against the
  demo server. Not built yet.
* **Backup recording.** Not made yet.
* **Same canary code in every session (question for Arav).** The server builds every variant
  once at startup with seed 0 (`build_variants`), and the canary code comes from the item id and
  that seed, so every session sees the same "harbor-..." code; each session's own seed is not
  used for it. Giving each demo session its own code would mean building variants per session
  and scoring against them, which changes shared variant and server code that the pilot also
  runs, so it is left as is. For the demo it doesn't matter (nobody compares sessions). Is it
  intended for the pilot and the final evaluation too, or could a code shared between people
  ever matter?
