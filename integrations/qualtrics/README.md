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
export ADR_QUALTRICS_ORIGIN=https://asu.co1.qualtrics.com   # your survey's origin, see step 3
uvicorn server.qualtrics:app --port 8000
```

PowerShell: `$env:ADR_QUALTRICS="1"; $env:ADR_QUALTRICS_ORIGIN="https://asu.co1.qualtrics.com"`.

Sessions are saved to `qualtrics_test_data/` (gitignored). The server refuses to start with
`ADR_PILOT=1`, `ADR_DEBUG_STATE=1` or `ADR_DEMO=1`, or with a data folder inside
`pilot_data/`, `dry_run_data/` or `demo_data/`.

## 2. Put it behind an HTTPS tunnel

Qualtrics pages are HTTPS, so the browser only calls an HTTPS server. Use one of these
(install it yourself first; nothing here installs it):

* cloudflared, no account needed: `cloudflared tunnel --url http://localhost:8000`. It prints
  an address like `https://<random words>.trycloudflare.com`.
* ngrok, needs a free account: `ngrok http 8000`. It prints an `https://...ngrok-free.app`
  address. ngrok's free plan shows a warning page to browsers first, which breaks the calls;
  cloudflared is simpler here.

The address changes every time the tunnel restarts. Stop the tunnel when you are done.

## 3. Build the survey in ASU Qualtrics

1. Sign in at asu.qualtrics.com with your ASU account and create a blank survey.
2. Note the origin in the browser's address bar (for example `https://asu.co1.qualtrics.com`).
   Preview and the anonymous link should use the same origin; check once. That is
   `ADR_QUALTRICS_ORIGIN`. Restart the server if it was different.
3. Survey flow: add an **Embedded Data** element at the very top with one field, `adr_t`, value
   left empty. Move it above the question block. Save the flow.
4. Add 4 questions (one per test question), each of type **Text/Graphic**, each on its own page
   (add a page break between them). Leave the question text as a placeholder such as "Loading".
5. For each question: click it, then **JavaScript** (the `</>` option under the question
   settings), delete what is there, paste all of `question.js`, and set `SERVER` at the top to
   your tunnel address (no trailing slash).
6. Survey options: turn off the **Back** button (the server takes each answer once).
   Optional: in Survey options, turn on **Anonymize responses** so Qualtrics does not record IP
   address and location (see docs/qualtrics.md).
7. Click **Preview** and take the survey. Each page should show the question with your own
   Next button. After question 4 the server has nothing more to ask.

If a page says the question could not be loaded: check the tunnel is up, `SERVER` is right,
and the browser console (F12) for a CORS error, which means `ADR_QUALTRICS_ORIGIN` does not
match the address bar.

## 4. Stop and clean up

Stop uvicorn and the tunnel. Delete `qualtrics_test_data/` when the leak check is done.
Delete or close the Qualtrics survey so the link stops working.
