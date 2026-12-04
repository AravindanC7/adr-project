# Qualtrics prototype: what leaks

**Draft. D6 agreed by team (Dec 2): test data only; no IRB application made.**
Mentor request 6. Owner: Harshini. Leak check: Archana (not done yet).
For the report this is exploratory, future work.

Setup: [integrations/qualtrics/README.md](../integrations/qualtrics/README.md).
Server: `server/qualtrics.py`. Tests: `tests/test_qualtrics.py`.

## How it works

A Qualtrics survey of 4 test questions. Each Qualtrics page runs the same small piece of
JavaScript. It asks our server for the open question, draws it on the page, and sends the
answer back to our server when the person presses Next. The server then picks and scores the
checks exactly as our own page does; the Qualtrics layer runs the normal server inside itself.

The browser and Qualtrics only ever hold two random tokens: one for the session, one for the
open question. The server keeps the link from those tokens to its own session and question.
It is a separate app, off unless `ADR_QUALTRICS=1`, that refuses pilot mode and saves only to
`qualtrics_test_data/` (gitignored).

## What the browser gets

Per question: the question text, the options, the question type, "question n of total", and
the hidden trap text with where it goes, in a field named `aux` (the same neutral name as
our own page, so the reply does not label it as hidden). That is the same as our own page,
except that it does not say how the text is hidden: the Qualtrics server always uses the
default way (`clip_aria`) and the JavaScript hides it that one way. The trap text has to
reach the browser, because that is how the trap works.

Never: check names, outcome labels, hiding-mode names, scores, the router's status or decision, item ids,
variant ids, the server's session id or its own question token. A session paused for review
and one that finished get the same reply.

Checked by tests (`tests/test_qualtrics.py`): every reply in full test sessions, in both
pick modes, plus error replies, is searched for every check name, outcome label and session
status taken from the code (`adr/contracts`), for the hiding-mode names (clip, clear,
clip_aria), for field names like score, status, how or hidden, for item
ids and the server's session ids, and for any decimal number. The question JavaScript is
searched for check names too. Only the Qualtrics origin may call the server from a browser
(CORS, and other origins are refused). This lock only applies to browsers: a request with no
Origin header, such as curl against the tunnel address, is let through. That is not a leak,
because the replies hold nothing secret.

## What Qualtrics stores and sees

* **Embedded data:** only `__js_adr_t`, the session token. It appears in every response
  export. (The New Survey Taking Experience keeps a value set from JavaScript only in a field
  named `__js_...`; the first live test used `adr_t`, which was lost, so every page started a
  new session.)
* **Our questions and answers:** not stored in Qualtrics. The questions are Text/Graphic, so
  Qualtrics records no answer; the page is drawn in the browser and not saved.
* **The JavaScript:** saved in the survey and readable by anyone taking it (page source). It
  contains the tunnel address, no secrets.
* **Response metadata Qualtrics records by default:** IP address, approximate location
  (latitude and longitude from the IP), start and end time, duration, progress, and a
  response id. "Anonymize responses" (required in the setup) drops the IP and location.
* **Anyone with access to the survey** in Qualtrics sees these exports.

## What our server sees

* Each call's origin and the connection address. Behind a tunnel the connection comes from the
  tunnel; the tunnel passes the person's IP in a header. The app never reads, logs or saves
  either, and it is run with `--no-access-log --no-proxy-headers`, so uvicorn's console does not
  print a client address or take the IP from the tunnel's headers.
* The answers and counts and timings (time on question, keys pressed, pastes, focus changes;
  never what was typed). Saved in `qualtrics_test_data/<server session id>.jsonl`, as the
  normal server saves them.
* The tunnel provider (Cloudflare or ngrok) ends the HTTPS connection, so it can see the
  calls, including answers, and the person's IP.

## Remaining risks

* The trap text is in the page by design. Someone who reads the page source can find it, the
  same as on our own page.
* The JavaScript and API are public. Anyone with the tunnel address can start sessions and
  read questions; tokens only stop them answering someone else's session. CORS does not stop
  scripts outside a browser. Open sessions are capped at 200. A session idle for longer than
  `ADR_QUALTRICS_SESSION_TTL_MIN` minutes (default 60) is dropped from memory and a finished
  one is dropped at once, so abandoned sessions free their place in the cap. Their saved test
  files stay. After that, its token no longer works, so withdraw can no longer find it: delete
  the file in `qualtrics_test_data/` by hand.
* In router mode a session paused for review ends early, so the number of questions shown
  can hint at the decision. The default (`ADR_PICK=all`) asks every question.
* `__js_adr_t` in the Qualtrics export could be joined with our server's records while the server
  runs (the link is kept in memory only, not saved, and is forgotten once the session has
  been idle for the time limit).
* Reloading the first page before answering starts a second, empty session.
* Preview runs the survey a second time in a hidden mobile frame. The JavaScript does nothing
  in a hidden frame. Turn Mobile view off: if a mobile frame is visible it can start its own
  session.
* Telemetry here is a subset of our page's, so behaviour-check results are not comparable.

## Not tested yet (needs a run in ASU Qualtrics)

For each: leaks / does not leak / not tested.

| Question | Result |
|---|---|
| Does anything the browser receives contain a check name, score or id? | does not leak (tests) |
| Do Qualtrics exports keep anything from our server beyond the token? | does not leak in Preview (only `__js_adr_t`); live link not tested |
| Does Qualtrics strip, rewrite or show the hidden trap text? | does not leak in Preview (reached the page intact and stayed hidden); live link not tested |
| Does the hidden text reach copied text and a printed or saved PDF? | not tested |
| Does a screen reader read the hidden text? | not tested (hidden as `clip_aria` by default) |
| Do Preview and the live link behave the same? | not tested |
| Does the paused-for-review state show anywhere? | does not leak in the replies (tests); not tested in Qualtrics |
| Is the Qualtrics response id or IP sent to our server? | the JavaScript sends neither; the tunnel passes the IP; not checked live |

## Why real respondents need IRB review

Taking answers from people outside the team is human-subjects research. This survey also
records timings and pastes, uses hidden checks the person is not told about until afterwards,
and Qualtrics records IP address and location by default. ASU requires IRB review for that
before anyone takes it. No IRB application has been made, so only team members take this
survey, with made-up answers. Real respondents are future work.
