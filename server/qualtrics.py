"""Qualtrics prototype (mentor request 6): a Qualtrics survey asks this server for each question
and sends each answer back. Test data only (D6 agreed by team, Dec 2): no real respondents, which
would need IRB review; no IRB application has been made. docs/qualtrics.md.

Owner: Harshini. Leak check: Archana.

A separate app, not part of the respondent server (server/app.py) and off unless
ADR_QUALTRICS=1. It runs the normal server inside itself and talks to it in-process, so the
checks, scoring and saving are exactly the same; only these routes are reachable from outside:

    POST /qualtrics/start     {}                              -> {"t"}
    POST /qualtrics/next      {"t"}                           -> {"done", "q"}
    POST /qualtrics/answer    {"t", "k", "answer", "telemetry"} -> {"ok"}
    POST /qualtrics/withdraw  {"t"}                           -> {"ok"}

`t` is an opaque per-session token and `k` an opaque per-question token, both random. The
server maps them back to its own session id and one-time question token; neither of those ever
leaves the server. Qualtrics stores only `t`, in embedded data. Every call is a POST so tokens
are never in a URL (tunnel and access logs keep URLs). The browser gets the question's display
text and nothing else: no check names, scores, decisions, item or variant ids. A session that
is paused for review looks exactly like one that finished: {"done": true}.

Settings (environment variables):
  ADR_QUALTRICS=1             Required. Without it the app refuses to start.
  ADR_QUALTRICS_ORIGIN=<url>  Required. The Qualtrics origin(s) the survey runs on, comma
                              separated, each https://, e.g.
                              https://asuengineering.co1.qualtrics.com.
                              CORS allows only these, and a call from any other browser origin
                              is refused.
  ADR_QUALTRICS_DATA_DIR      Where test sessions are saved. Default qualtrics_test_data/
                              (gitignored). Refused inside pilot_data/, dry_run_data/ or
                              demo_data/, or if it is ADR_DATA_DIR.
  ADR_QUALTRICS_ITEMS         Question bank. Default integrations/qualtrics/test_items.json
                              (4 handwritten test questions: two with a decoy, one with a
                              canary).
  ADR_QUALTRICS_SESSION_TTL_MIN
                              Minutes a session may sit idle before it is dropped from memory.
                              Default 60. A finished session is dropped at once. Either way
                              its saved test file stays; only the token link is forgotten.
  ADR_PICK, ADR_MAP            As for server/app.py.
Refused with ADR_PILOT=1, ADR_DEBUG_STATE=1 or ADR_DEMO=1, and with ADR_HIDE set to anything
but clip_aria: hidden text is always hidden the default way, so the reply never has to say how
(the question JavaScript hides it that one way).

Run from the repo root (integrations/qualtrics/README.md). No access log and no proxy headers,
so the console never shows a client or forwarded IP address; the app itself never reads,
logs or saves it:
    ADR_QUALTRICS=1 ADR_QUALTRICS_ORIGIN=https://asuengineering.co1.qualtrics.com \
        uvicorn server.qualtrics:app --port 8000 --no-access-log --no-proxy-headers
"""

from __future__ import annotations

import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from adr.contracts import Telemetry
from server.app import RespondRequest, StartRequest, Step, create_app, load_bank, load_flow

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "qualtrics_test_data"
DEFAULT_ITEMS = ROOT / "integrations" / "qualtrics" / "test_items.json"
HIDE = "clip_aria"  # the only hiding mode here; question.js hides text this way
# Folders that hold real people's answers or other runs: never save Qualtrics tests there.
PROTECTED_DIRS = ("pilot_data", "dry_run_data", "demo_data")
MAX_OPEN_SESSIONS = 200  # a public tunnel: don't let anyone fill memory with sessions
DEFAULT_SESSION_TTL_MIN = 60.0  # idle sessions are dropped after this, so the cap frees up


# ---------------------------------------------------------------- bodies (what the browser sees)
class SessionToken(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: str


class AnswerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: str
    k: str
    answer: Any
    telemetry: Telemetry


class Aux(BaseModel):
    """Text that goes in the page out of sight (the trap text). Neutral names only, the same
    `aux` as the main page; how it is hidden is fixed (HIDE) and never sent."""

    text: str
    at: str  # before_stem | after_stem | after_options


class Question(BaseModel):
    k: str  # opaque per-question token
    type: str  # mcq | likert | numeric | open_text | ranking, so the page knows what to draw
    passage: str | None = None
    stem: str
    options: list[str] | None = None
    aux: Aux | None = None
    n: int  # "Question n of total"
    of: int


class Next(BaseModel):
    done: bool  # also true when paused for review: the page can't tell the difference
    q: Question | None = None


@dataclass
class _QSession:
    inner_id: str  # the server's own session id: never sent anywhere
    step: Step  # the server's last step, with its own one-time token: never sent either
    k: str | None  # our token for the open question
    seen: float  # when it was last used (clock seconds), for the idle time limit


# ---------------------------------------------------------------- guards
def check_data_dir(path: str | Path) -> Path:
    """The Qualtrics test folder, or ValueError if it could mix with other data: inside
    pilot_data/, dry_run_data/ or demo_data/, or overlapping ADR_DATA_DIR or ADR_DEMO_DATA_DIR
    in either direction (the same folder, inside it, or a folder that contains it)."""
    folder = Path(path).resolve()
    if any(part in PROTECTED_DIRS for part in folder.parts):
        raise ValueError(f"Qualtrics folder {folder} is inside {'/'.join(PROTECTED_DIRS)}; "
                         "use qualtrics_test_data/ (the default)")
    for var in ("ADR_DATA_DIR", "ADR_DEMO_DATA_DIR"):
        other = os.environ.get(var)
        if not other:
            continue
        other_dir = Path(other).resolve()
        if folder.is_relative_to(other_dir) or other_dir.is_relative_to(folder):
            raise ValueError(f"Qualtrics folder {folder} overlaps {var} {other_dir}; give it "
                             "its own folder, outside it and not around it")
    return folder


def parse_origins(raw: str | None) -> list[str]:
    origins = [o.strip().rstrip("/") for o in (raw or "").split(",") if o.strip()]
    if not origins:
        raise ValueError("set ADR_QUALTRICS_ORIGIN to the survey's Qualtrics origin, "
                         "e.g. https://asuengineering.co1.qualtrics.com")
    for o in origins:
        if "*" in o or not o.startswith("https://") or "/" in o[len("https://"):]:
            raise ValueError(f"bad ADR_QUALTRICS_ORIGIN entry {o!r}: one https:// origin each, "
                             "no wildcards, no path")
    return origins


def parse_ttl_minutes(raw: str | float | None) -> float:
    """ADR_QUALTRICS_SESSION_TTL_MIN as minutes, default 60; ValueError unless a number > 0."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return DEFAULT_SESSION_TTL_MIN
    try:
        minutes = float(raw)
    except ValueError:
        minutes = float("nan")
    if not minutes > 0 or minutes == float("inf"):
        raise ValueError(f"bad ADR_QUALTRICS_SESSION_TTL_MIN {raw!r}: minutes, a number above 0")
    return minutes


# ---------------------------------------------------------------- app
def create_qualtrics_app(
    enabled: bool | None = None,
    origins: str | None = None,
    data_dir: str | Path | None = None,
    bank_path: str | Path | None = None,
    session_ttl_min: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    **server_kw: Any,
) -> FastAPI:
    """Arguments left out come from the environment. `server_kw` goes to server.app.create_app
    (mechanisms, pick, map_path); pilot, data_dir and hide are always set here. `clock` is for
    tests of the idle time limit."""
    if enabled is None:
        enabled = os.environ.get("ADR_QUALTRICS") == "1"
    if not enabled:
        raise ValueError("the Qualtrics prototype is off; set ADR_QUALTRICS=1 to run it")
    for var in ("ADR_PILOT", "ADR_DEBUG_STATE", "ADR_DEMO"):
        if os.environ.get(var) == "1":
            raise ValueError(f"the Qualtrics prototype never runs with {var}=1 (test data only)")
    hide = server_kw.pop("hide", None) or os.environ.get("ADR_HIDE") or HIDE
    if hide != HIDE:
        raise ValueError(f"the Qualtrics prototype always hides text as {HIDE}; unset ADR_HIDE")
    allowed = parse_origins(origins if origins is not None
                            else os.environ.get("ADR_QUALTRICS_ORIGIN"))
    folder = check_data_dir(data_dir or os.environ.get("ADR_QUALTRICS_DATA_DIR")
                            or DEFAULT_DATA_DIR)
    ttl = 60 * parse_ttl_minutes(session_ttl_min if session_ttl_min is not None
                                 else os.environ.get("ADR_QUALTRICS_SESSION_TTL_MIN"))
    bank_path = bank_path or os.environ.get("ADR_QUALTRICS_ITEMS") or DEFAULT_ITEMS
    _, assessments = load_bank(bank_path)
    flow = load_flow(bank_path, assessments)
    first = flow.parts[0] if flow else next(iter(assessments))

    inner = create_app(bank_path=bank_path, pilot=False, data_dir=folder, hide=HIDE,
                       **server_kw)
    ep = {r.name: r.endpoint for r in inner.routes if hasattr(r, "endpoint")}
    inner_start, inner_respond, inner_withdraw = ep["start"], ep["respond"], ep["withdraw"]
    inner_release = inner.state.release  # frees the server's memory, keeps the saved file

    # Open sessions, by our token. A finished one moves to `finished` at once (only its server
    # session id, so withdraw can still delete the file, and a reload still gets "done"); it no
    # longer counts against the cap. Both forget a token after `ttl` seconds without a call.
    sessions: dict[str, _QSession] = {}
    finished: dict[str, tuple[str, float]] = {}  # token -> (server session id, last used)
    lock = threading.Lock()

    app = FastAPI(title="Survey server", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_methods=["POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
        max_age=600,
    )

    @app.middleware("http")
    async def only_qualtrics(request: Request, call_next):
        # CORS only stops a browser reading the reply; this stops other sites' pages calling.
        origin = request.headers.get("origin")
        if origin is not None and origin.rstrip("/") not in allowed:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return await call_next(request)

    def prune(now: float) -> None:
        """Forget sessions idle longer than the time limit (call with the lock held)."""
        for t in [t for t, s in sessions.items() if now - s.seen > ttl]:
            inner_release(sessions.pop(t).inner_id)
        for t in [t for t, (_, seen) in finished.items() if now - seen > ttl]:
            del finished[t]

    def get(t: str) -> _QSession | None:
        """The open session for `t`, None if it finished; 404 if unknown or expired. Call with
        the lock held."""
        now = clock()
        prune(now)
        s = sessions.get(t)
        if s is not None:
            s.seen = now
            return s
        if t in finished:
            finished[t] = (finished[t][0], now)
            return None
        raise HTTPException(404, "unknown or finished session")

    def keep(t: str, s: _QSession, step: Step) -> None:
        s.step = step
        if step.finished:  # release it now: out of memory and off the cap
            s.k = None
            del sessions[t]
            inner_release(s.inner_id)
            finished[t] = (s.inner_id, s.seen)
        else:
            s.k = secrets.token_urlsafe(16)

    @app.post("/qualtrics/start")
    def start() -> SessionToken:
        with lock:
            now = clock()
            prune(now)
            if len(sessions) >= MAX_OPEN_SESSIONS:
                raise HTTPException(503, "too many open test sessions")
            step = inner_start(StartRequest(assessment_id=first))
            t = secrets.token_urlsafe(24)
            s = sessions[t] = _QSession(inner_id=step.session_id, step=step, k=None, seen=now)
            keep(t, s, step)
        return SessionToken(t=t)

    @app.post("/qualtrics/next")
    def next_question(body: SessionToken) -> Next:
        """The open question, again on a page reload (same k), or done."""
        with lock:
            s = get(body.t)
            item = s.step.item if s else None
            if s is None or item is None:
                return Next(done=True)
            aux = Aux(text=item.aux.text, at=item.aux.at) if item.aux else None
            return Next(done=False, q=Question(
                k=s.k, type=item.item_type, passage=item.passage, stem=item.stem,
                options=item.options, aux=aux, n=item.position, of=item.total,
            ))

    @app.post("/qualtrics/answer")
    def answer(body: AnswerBody) -> dict[str, bool]:
        with lock:
            s = get(body.t)
            if s is None or s.k is None or not secrets.compare_digest(body.k, s.k):
                raise HTTPException(409, "that question is no longer open")
            req = RespondRequest(token=s.step.item.token, answer=body.answer,
                                 telemetry=body.telemetry)
            try:
                step = inner_respond(s.inner_id, req)
            except HTTPException as e:  # say what kind of answer is wanted, nothing else
                raise HTTPException(422 if e.status_code == 422 else 409,
                                    "not a valid answer" if e.status_code == 422
                                    else "that question is no longer open") from None
            keep(body.t, s, step)
        return {"ok": True}

    @app.post("/qualtrics/withdraw")
    def withdraw(body: SessionToken) -> dict[str, bool]:
        """Delete the session and its saved answers (the test file in the Qualtrics folder)."""
        with lock:
            prune(clock())
            s = sessions.pop(body.t, None)
            done = finished.pop(body.t, None)
            if s is None and done is None:
                raise HTTPException(404, "unknown or finished session")
            try:
                inner_withdraw(s.inner_id if s else done[0])
            except HTTPException:
                pass
        return {"ok": True}

    return app


def __getattr__(name: str) -> FastAPI:
    """`uvicorn server.qualtrics:app` builds the app on first use, so importing this module
    (tests, linters) never starts anything or needs ADR_QUALTRICS."""
    if name == "app":
        return create_qualtrics_app()
    raise AttributeError(name)
