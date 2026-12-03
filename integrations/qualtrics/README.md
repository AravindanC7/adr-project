# Qualtrics prototype: setup

Mentor request 6. Test data only (D6 agreed by team, Dec 2). No real respondents: that would
need IRB review, and no IRB application has been made. Only team members take this survey.
What leaks and what doesn't: [docs/qualtrics.md](../../docs/qualtrics.md).

Files here:

* `question.js`: the question JavaScript, the same for every question.
* `test_items.json`: the 4 test questions (handwritten; two can carry a decoy, one a canary).

## 1. Run the server locally

From the repo root, with the server extras installed (`pip install -e ".[server]"`):

```bash
export ADR_QUALTRICS=1
export ADR_QUALTRICS_ORIGIN=https://asuengineering.co1.qualtrics.com   # your survey's origin, see step 3
uvicorn server.qualtrics:app --port 8000 --no-access-log --no-proxy-headers
```

PowerShell:

```powershell
$env:ADR_QUALTRICS="1"; $env:ADR_QUALTRICS_ORIGIN="https://asuengineering.co1.qualtrics.com"
uvicorn server.qualtrics:app --port 8000 --no-access-log --no-proxy-headers
```

Keep both flags: `--no-access-log` stops uvicorn printing every call with its client address,
and `--no-proxy-headers` stops it taking the person's IP from the tunnel's headers. The app
itself never reads, logs or saves an IP address.

Sessions are saved to `qualtrics_test_data/` (gitignored). The server refuses to start with
`ADR_PILOT=1`, `ADR_DEBUG_STATE=1` or `ADR_DEMO=1`, with `ADR_HIDE` set to anything but
`clip_aria`, or with a data folder inside `pilot_data/`, `dry_run_data/` or `demo_data/`.

At most 200 sessions can be open at once. A session nobody has used for 60 minutes is dropped
from memory (set `ADR_QUALTRICS_SESSION_TTL_MIN` to change the minutes), and a finished one is
dropped straight away, so abandoned previews do not use up the 200. The saved test files stay.

## 2. Put it behind an HTTPS tunnel

Qualtrics pages are HTTPS, so the browser only calls an HTTPS server. Use one of these
(install it yourself first; nothing here installs it):

* cloudflared, no account needed: `cloudflared tunnel --url http://localhost:8000`. On Windows
  the installer does not put it on PATH; run
  `& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://localhost:8000`.
  It prints an address like `https://<random words>.trycloudflare.com`. If it fails with a
  `429` error from Tunnelstore, wait about 2 minutes and try again.
* ngrok, needs a free account: `ngrok http 8000`. It prints an `https://...ngrok-free.app`
  address. ngrok's free plan shows a warning page to browsers first, which breaks the calls;
  cloudflared is simpler here.

The address changes every time the tunnel restarts. Stop the tunnel when you are done.

## 3. Build the survey in ASU Qualtrics

1. Sign in at https://asuengineering.co1.qualtrics.com with your ASU account and create a
   blank **Survey** project. Use the asuengineering brand: the plain asu brand has no Survey
   project type.
2. Note the origin in the browser's address bar (`https://asuengineering.co1.qualtrics.com`).
   Preview and the anonymous link should use the same origin; check once. That is
   `ADR_QUALTRICS_ORIGIN`. Restart the server if it was different.
3. Survey flow: add an **Embedded Data** element with one field, `__js_adr_t`, value left
   empty. (The New Survey Taking Experience only keeps a value set from JavaScript in a field
   whose name starts with `__js_`.) Qualtrics adds the element below the question block: use
   **Move** on it and drag it above the block. Save the flow.
4. Add 4 questions (one per test question), each of type **Text/Graphic**, all in the default
   block, each on its own page (add a page break between them). Leave the question text as a
   placeholder such as "Loading".
5. For the first question: click it, then **JavaScript** (the `</>` option under the question
   settings), delete what is there and paste all of `question.js`. Leave `SERVER` as
   `https://REPLACE-ME.trycloudflare.com` for now. Copying a question keeps its JavaScript, so
   you can make questions 2 to 4 by copying it.
6. Once the tunnel is up, set `SERVER` at the top of the JavaScript to your tunnel address (no
   trailing slash) in **all 4** questions. Put `REPLACE-ME` back when you stop the tunnel.
7. Survey options:
   * **Security → Anonymize responses: required.** Turn it on so Qualtrics does not record IP
     address and location (see docs/qualtrics.md).
   * The **Back** button is off by default; just check it is still off (the server takes each
     answer once).
8. Click **Preview**, turn **Mobile view** off, and take the survey. Each page should show the
   question with our own Next button. After question 4 the server has nothing more to ask.
   Preview may still run the survey in a hidden mobile frame; the JavaScript does nothing in a
   hidden frame, so one preview starts one session.

If a page says the question could not be loaded: check the tunnel is up, `SERVER` is right,
and the browser console (F12) for a CORS error, which means `ADR_QUALTRICS_ORIGIN` does not
match the address bar. If every page starts over at question 1, the token is not being kept:
check the Embedded Data field is named exactly `__js_adr_t` and sits above the block.

## 4. Stop and clean up

Stop uvicorn and the tunnel. Put `REPLACE-ME` back in all 4 questions. Delete
`qualtrics_test_data/` when the leak check is done. Delete or close the Qualtrics survey so the
link stops working.
