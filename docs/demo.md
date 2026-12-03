# Live demo

Mentor request 3. Owner: Harshini. Support: Arav (recorded AI session).

Two windows side by side:

* **Respondent page** (`http://127.0.0.1:8000/`): the normal page, unchanged. Nothing secret
  reaches it.
* **Presenter panel** (`/presenter.html#key=...`, only in demo mode): for each session, the running score against
  the pause and clear lines, the check the router picked for each question, the evidence each
  answer added, and the decision (collecting evidence, escalated, paused for review, cleared).

## Start

Windows:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_demo.ps1
```

macOS / Linux / Git Bash: `scripts/run_demo.sh`

The script prints both addresses. Open the presenter link exactly as printed: the part after `#`
is the presenter key. Without it the panel shows nothing.

By default the demo uses the stub questions and the synthetic demo map (invented numbers, built
automatically if missing). To use a different map or question bank:
`.\scripts\run_demo.ps1 -Map <map file> -Items <bank file>`.

## Reset

Press **Reset demo** on the panel, or run `.\scripts\run_demo.ps1 -Reset`
(`scripts/run_demo.sh reset`). Every demo session is forgotten and its file deleted. Restarting
the server also clears the panel.

## Where data goes

Demo sessions are saved only in `demo_data/`, which git ignores. The server refuses to start the
demo with the pilot switched on, refuses a demo folder inside `pilot_data/` or `dry_run_data/`,
and never uses the pilot's data folder setting. Reset only deletes session files in `demo_data/`.

## Running order on the day

1. Start the demo, open both windows, press Reset.
2. **Honest session:** type answers on the respondent page. The score should drift down and the
   session should clear or finish without a pause.
3. **AI session:** play the recorded agent session (default, no API calls), or drive the browser
   agent live if time allows. The score should climb and the session should pause for review.
4. Reset between rehearsals.

## Backup

Record one full run (both windows) before the day. If anything fails, play the recording.

## Still open

* **Which map (team decision D2).** The proposal is the frozen real map, keeping the synthetic
  one as a fallback. The server already takes any finished map file through `-Map`, but it
  refuses maps whose version is marked held-out or final, so the frozen map may need a demo copy
  with a neutral version name. To be checked with Arav.
* **Recorded AI session (Arav).** Needs a way to replay a recorded agent session against the
  demo server. Not built yet.
* **Backup recording.** Not made yet.
