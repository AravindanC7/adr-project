"""Web server for the respondent-facing front end (step #11 skeleton).

Owner: Harshini. Reviewer: Arav.

Wraps the router API (adr/contracts/router_api.py) over HTTP:

    GET  /assessments            the list the start page offers
    POST /session/start          {assessment_id}            -> {session_id, finished, item}
    POST /session/{id}/respond   {token, answer, telemetry} -> {session_id, finished, item}
    GET  /study                  {consent}: the consent text in pilot mode, else null
    POST /session/{id}/withdraw  removes the session and everything answered (Stop button)
    GET  /session/{id}/debrief   {paragraphs}: pilot only, and only once the session finished

What the browser gets, and nothing more (docs/CONTRIBUTING.md section 6.5, "Server-side only"): the
visible question and whether the assessment is finished. An AI agent reads everything the page
receives, so these stay on the server:
  * SessionState (score, status, contrib, history). A paused-for-review session looks finished.
  * Choice.mechanism and every variant_id, which names the mechanism.
  * item_id (names the source dataset), the answer key and the variant's hidden data.
Each question carries an opaque one-time `token` instead; the server maps it back to the
variant and builds the contract Response itself.

Mechanism injection (#19): decoys and canaries carry `hidden_text`, which the page must show
in a way people can't see but copy-paste, document export and browser agents still get
(Archana's adr/mechanisms/CANARY_SPEC.md). The browser receives that text and where it goes
(`aux`), nothing else from `hidden`: no decoy index, no canary token on its own, no answer key.
The server scores each answer with the variant's mechanism and gives the router the outcome.

Settings (environment variables):
  ADR_PICK=all | router   all (default, for the pilot): every question that can carry a check
                          shows it, to the last question. router: the SPRT router picks checks
                          from the failure map (ADR_MAP), and a session it pauses for review
                          ends early. Either way the router scores every answer with the map.
  ADR_MAP=<file>          The failure map the router scores with (#28, #43): FailureMap JSON as
                          adr/map/builder.py + scripts/build_failure_map.py write it
                          (results/failure_map/<version>.json). Unset: an empty map, so nothing
                          is scored and ADR_PICK=router serves every question plain. Checked at
                          startup (load_failure_map): a missing or invalid file, an empty map, a
                          provisional one (AI-only, or cells with no human data), a held-out or
                          final-evaluation map, or a synthetic map with ADR_PILOT=1 stops the
                          server. Demo map: scripts/make_demo_map.py (SYNTHETIC numbers).
  ADR_HIDE=clip | clear | clip_aria
                          How hidden text is hidden (see frontend/style.css). Default clip_aria,
                          for safety: screen readers skip the hidden text, so a blind respondent
                          never hears a trap. The final evaluation and the pilot set clip
                          explicitly (scripts/run_pilot.ps1), so their results stay comparable.
                          clear is kept only for the screen-reader comparison (#44); Windows High
                          Contrast also shows its text, another reason it isn't a default.
  ADR_STUB_MECHANISMS=1   Use the test stubs (tests/stubs.py) instead of adr/mechanisms/, for
                          trying the page before Archana's mechanisms are on main.
  ADR_PILOT=1             Human pilot (#30, #35): consent screen before question 1, a Stop
                          button, and the debrief after the last one. Text in docs/pilot/.
                          Needs ADR_DATA_DIR, so a pilot can't run without saving answers.
  ADR_DATA_DIR=<folder>   Save every session to <folder>/<session_id>.jsonl as it happens
                          (server/store.py). Withdrawing deletes the file. Unset: memory only.
  ADR_DEBUG_STATE=1       GET /session/{id} returns the SessionState, for the demo (#47) and
                          logging, with the map in an X-ADR-Map header; the server console logs
                          each new session id. Never enable it in a session real people take.
  ADR_DEMO=1              Live demo (mentor request 3, docs/demo.md): a presenter panel at
                          /presenter.html (files in server/presenter/, served only in demo mode)
                          shows each session's score, the check chosen for each question and the
                          pause or clear decision as it happens, and a reset button clears every
                          demo session. The presenter API (/presenter/*)
                          needs the presenter key, printed on the console at startup (or set with
                          ADR_DEMO_KEY; ADR_DEMO_PORT only sets the port in that line).
                          Sessions are saved only to the demo folder
                          (ADR_DEMO_DATA_DIR, default demo_data/), never ADR_DATA_DIR, and the
                          server refuses a folder inside pilot_data/ or dry_run_data/. Refused
                          with ADR_PILOT=1. The respondent page is the same as ever.
  ADR_DEMO_ROUTER_RUN=<results/real-router/<run_id>>
                          Demo only (needs ADR_DEMO=1; off by default): route with the frozen
                          calibrated router of that stored run instead of the nominal Wald
                          thresholds. The config is read from the run's config.yaml
                          (router_deploy_config[ADR_DEMO_THRESHOLD]) and must match the router row
                          of its thresholds.csv exactly; nothing is typed by hand. A_0.05 by
                          default (ADR_DEMO_THRESHOLD=A_0.05 | A_0.01). Held-out / final runs
                          are refused, and so is a run calibrated with any mechanism this server
                          doesn't score (today: opinion_trap and style), which names them.

The map's version and file hash stay on the server: in each session's record (_Session.fmap)
and, when saving, in the saved start record. The page looks the same whatever the status.
Saved sessions are raw records; #39 turns them into outcome-table rows.

Run from the repo root:   uvicorn server.app:app --reload      then open http://127.0.0.1:8000
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import secrets
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi import Response as FastAPIResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from adr.contracts import (
    Assessment,
    Choice,
    FailureMap,
    Item,
    Mechanism,
    NoObservation,
    RenderedItem,
    Response,
    SessionState,
    Telemetry,
    make_variant_id,
    parse_variant_id,
)
from adr.harness.copy_paste import plain_variant
from adr.harness.registry import get_mechanism
from adr.mechanisms.behaviour import MECHANISM as BEHAVIOUR
from adr.router.core import RouterConfig, SPRTRouter
from adr.router.map_guard import load_router_map
from server.store import SessionStore

# uvicorn prints this logger to the console; the server's own messages go there.
log = logging.getLogger("uvicorn.error")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BANK = ROOT / "server" / "stub_items.json"
FRONTEND_DIR = ROOT / "frontend"
PILOT_DIR = ROOT / "docs" / "pilot"
DEFAULT_DEMO_DIR = ROOT / "demo_data"
PRESENTER_DIR = ROOT / "server" / "presenter"  # demo panel: served only with ADR_DEMO=1
# Folders that hold real people's answers: the demo never saves into or deletes from them.
PROTECTED_DIRS = ("pilot_data", "dry_run_data")

# Mechanisms that change what the page shows. Opinion traps, behaviour and style only look at
# answers (passive), so the page has nothing to inject for them; glitch tokens are out for now.
INJECTED = ("decoy", "canary")
Pick = Literal["all", "router"]
EMPTY_MAP = FailureMap(version="empty", cells=[])
# Words in a map's version that mark it as fitted on, or meant for, the final evaluation
# (docs/CONTRIBUTING.md section 8): the live server must never score anyone with one.
HELDOUT_MARKERS = ("heldout", "held-out", "held_out", "final")
Hide = Literal["clip", "clear", "clip_aria"]
# Demo mode only: what an open respondent page shows when its session was reset away.
DEMO_GONE = "This demo session was reset. Reload the page (F5) to start again."


# ---------------------------------------------------------------- request / response bodies
class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assessment_id: str
    consent: bool = False  # required in pilot mode: the person pressed "I agree"


class RespondRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    # Raw JSON as sent, so check_answer sees it before Response's answer field would turn
    # `true` into 1 and accept it as an option index.
    answer: Any
    telemetry: Telemetry


class Aux(BaseModel):
    """Text that goes in the page but out of sight. Neutral names: agents read this JSON too."""

    text: str
    at: str  # before_stem | after_stem | after_options
    style: str  # clip | clear | clip_aria


class ShownItem(BaseModel):
    """The part of a variant the browser may see."""

    token: str  # opaque, one per question shown; the server maps it back to the variant
    item_type: str
    # Item.passage, shown above the stem. Variants never carry it (RenderedItem.copy_text
    # leaves it out), so the server adds it from the Item, like the harness's copy_text does.
    passage: str | None = None
    stem: str
    options: list[str] | None = None
    aux: Aux | None = None
    position: int  # 1-based, for "Question 2 of 5"
    total: int


class Step(BaseModel):
    session_id: str
    finished: bool  # also true when paused for review: the browser can't tell the difference
    item: ShownItem | None


class Study(BaseModel):
    consent: list[str] | None  # paragraphs to show before starting; None = no consent step


class Debrief(BaseModel):
    paragraphs: list[str]


class AssessmentInfo(BaseModel):
    assessment_id: str
    title: str
    assessment_type: str
    n_items: int


# ---------------------------------------------------------------- item bank
def load_bank(path: str | Path) -> tuple[dict[str, Item], dict[str, Assessment]]:
    """Read items and assessments from JSON. Every item is validated against the contract."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = {it.item_id: it for it in (Item(**d) for d in raw["items"])}
    assessments = {a.assessment_id: a for a in (Assessment(**d) for d in raw["assessments"])}
    for a in assessments.values():
        missing = [i for i in a.item_ids if i not in items]
        if missing:
            raise ValueError(f"assessment {a.assessment_id} lists unknown items: {missing}")
        wrong = [i for i in a.item_ids if items[i].assessment_type != a.assessment_type]
        if wrong:
            raise ValueError(f"assessment {a.assessment_id} is a {a.assessment_type}: {wrong}")
    return items, assessments


@dataclass(frozen=True)
class Flow:
    """Assessments taken one after another in one session: one consent, one debrief at the end.

    The pilot needs a quiz part and a survey part. Taken as two separate sessions, the debrief
    after the first would reveal the hidden text before the second. In the bank JSON:
        "flow": {"title": "Quiz and survey", "parts": ["pilot-quiz", "pilot-survey"]}
    """

    title: str
    parts: tuple[str, ...]


def load_flow(path: str | Path, assessments: dict[str, Assessment]) -> Flow | None:
    raw = json.loads(Path(path).read_text(encoding="utf-8")).get("flow")
    if raw is None:
        return None
    flow = Flow(title=raw["title"], parts=tuple(raw["parts"]))
    missing = [p for p in flow.parts if p not in assessments]
    if not flow.parts or missing or len(set(flow.parts)) != len(flow.parts):
        raise ValueError(f"bad flow parts {flow.parts}: unknown {missing}" if missing
                         else f"flow parts must be non-empty and distinct: {flow.parts}")
    return flow


def load_failure_map(path: str | Path, pilot: bool = False) -> tuple[FailureMap, dict[str, Any]]:
    """The ADR_MAP file as a FailureMap, plus {version, sha256, path} to record with sessions.

    Raises ValueError with the reason when the server must not use it: missing file, not a
    FailureMap, no cells, provisional (adr/router/map_guard.py, no override here), held-out or
    final-evaluation (HELDOUT_MARKERS in its version), or synthetic in a pilot."""
    path = Path(path)
    where = f"ADR_MAP={path}"
    if not path.is_file():
        raise ValueError(f"{where}: no such file. Build one with scripts/build_failure_map.py "
                         "(or scripts/make_demo_map.py for the demo), or unset ADR_MAP.")
    raw = path.read_bytes()
    try:
        fmap = load_router_map(path)  # ProvisionalMapError is a ValueError too
    except ValueError as e:  # bad JSON, a FailureMap validation error, or provisional
        raise ValueError(f"{where}: not usable as the server's failure map: {e}") from e
    if not fmap.cells:
        raise ValueError(f"{where}: map {fmap.version!r} has no cells; unset ADR_MAP for the "
                         "empty map")
    if any(m in fmap.version.lower() for m in HELDOUT_MARKERS):
        raise ValueError(f"{where}: map {fmap.version!r} is a held-out / final-evaluation map "
                         "(docs/CONTRIBUTING.md section 8); the live server must not route with it")
    synthetic = "synthetic" in fmap.version.lower() or "SYNTHETIC" in fmap.note
    if pilot and synthetic:
        raise ValueError(f"{where}: map {fmap.version!r} is SYNTHETIC (invented numbers); "
                         "never with ADR_PILOT=1")
    info = {"version": fmap.version, "sha256": hashlib.sha256(raw).hexdigest()[:12],
            "path": str(path)}
    return fmap, info


FROZEN_THRESHOLDS = ("A_0.05", "A_0.01")


def load_frozen_router_config(
    run_dir: str | Path, threshold: str = "A_0.05"
) -> tuple[RouterConfig, dict[str, Any]]:
    """The calibrated router of a stored real-router run (scripts/run_real_router.py), as it was
    evaluated: config.yaml's router_deploy_config[threshold] (the pause line A, with the cap and
    the escalation point held at their nominal values in nats, B and the clearing rules as
    calibrated), checked against the router row of thresholds.csv. Fields added to RouterConfig
    after the run keep their defaults, which are the behaviour the run had.

    Raises ValueError if the run is missing, held-out or final, or the two files disagree."""
    import csv

    import yaml

    run = Path(run_dir)
    where = f"ADR_DEMO_ROUTER_RUN={run}"
    if threshold not in FROZEN_THRESHOLDS:
        raise ValueError(f"ADR_DEMO_THRESHOLD must be one of {FROZEN_THRESHOLDS}, got {threshold!r}")
    cfg_path, thr_path = run / "config.yaml", run / "thresholds.csv"
    if not cfg_path.is_file() or not thr_path.is_file():
        raise ValueError(f"{where}: needs config.yaml and thresholds.csv from the stored run")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = str(cfg.get("run_id", ""))
    if cfg.get("final") or any(m in run_id.lower() for m in HELDOUT_MARKERS):
        raise ValueError(f"{where}: run {run_id!r} is a held-out / final evaluation; the demo "
                         "uses the calibration run's thresholds only")
    deploy = (cfg.get("router_deploy_config") or {}).get(threshold)
    if not deploy:
        raise ValueError(f"{where}: config.yaml has no router_deploy_config[{threshold!r}]")
    with thr_path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["policy"] == "router" and r["threshold"] == threshold]
    if len(rows) != 1:
        raise ValueError(f"{where}: thresholds.csv needs one router row for {threshold}")
    stored_a = float(rows[0]["A"])
    if deploy.get("upper") is None or float(deploy["upper"]) != stored_a:
        raise ValueError(f"{where}: config.yaml's {threshold} pause line {deploy.get('upper')!r} "
                         f"is not thresholds.csv's {stored_a!r}")
    if float((cfg.get("router_thresholds") or {}).get(threshold, stored_a)) != stored_a:
        raise ValueError(f"{where}: router_thresholds[{threshold}] disagrees with thresholds.csv")
    known = set(RouterConfig.__dataclass_fields__)
    unknown = set(deploy) - known
    if unknown:
        raise ValueError(f"{where}: router_deploy_config has fields this code doesn't know: "
                         f"{sorted(unknown)}")
    deploy = dict(deploy)
    if deploy.get("mech_group_caps"):
        deploy["mech_group_caps"] = {k: tuple(v) for k, v in deploy["mech_group_caps"].items()}
    used = cfg.get("mechanisms")
    if not isinstance(used, list) or not used:
        raise ValueError(f"{where}: config.yaml doesn't list the mechanisms the run calibrated "
                         "with ('mechanisms'), so the server can't check it scores them all")
    info = {"run_id": run_id, "threshold": threshold, "A": stored_a,
            "mechanisms": sorted(str(m) for m in used),
            "sha256": hashlib.sha256(cfg_path.read_bytes() + thr_path.read_bytes()).hexdigest()[:12]}
    return RouterConfig(**deploy), info


def check_answer(item: Item, answer: Any) -> None:
    """Raise ValueError unless `answer` fits the item type (option index, ranking, number, text)."""
    n = len(item.options or [])
    if item.item_type in ("mcq", "likert"):
        ok = type(answer) is int and 0 <= answer < n
    elif item.item_type == "ranking":
        ok = (
            isinstance(answer, list)
            and all(type(a) is int for a in answer)
            and sorted(answer) == list(range(n))
        )
    elif item.item_type == "numeric":
        ok = type(answer) in (int, float) and math.isfinite(answer)
    else:  # open_text
        ok = isinstance(answer, str) and answer.strip() != ""
    if not ok:
        # Says what kind of answer is expected, never which item it was.
        raise ValueError(f"{answer!r} is not a valid {item.item_type} answer")


def screen_text(path: str | Path) -> list[str]:
    """Paragraphs of the "## On screen" section of a docs/pilot file, so the wording lives in
    one place that reviewers can read. Plain text, one paragraph per blank-line block."""
    text = Path(path).read_text(encoding="utf-8")
    _, found, rest = text.partition("\n## On screen\n")
    if not found:
        raise ValueError(f"{path}: no '## On screen' section")
    section = rest.split("\n## ", 1)[0]
    paragraphs = [" ".join(block.split()) for block in section.split("\n\n") if block.strip()]
    if not paragraphs:
        raise ValueError(f"{path}: the '## On screen' section is empty")
    return paragraphs


def load_injected_mechanisms(stubs: bool = False) -> dict[str, Mechanism]:
    """The decoy and canary objects that exist. A missing one is skipped, not an error: items
    that could carry it are served plain until its module lands in adr/mechanisms/."""
    if stubs:
        from tests.stubs import StubCanary, StubDecoy  # dev only; needs the repo root on sys.path

        return {"decoy": StubDecoy(), "canary": StubCanary()}
    found: dict[str, Mechanism] = {}
    for name in INJECTED:
        try:
            found[name] = get_mechanism(name)
        except ModuleNotFoundError:
            continue
    return found


def build_variants(
    items: dict[str, Item], mechanisms: dict[str, Mechanism], seed: int = 0
) -> dict[str, list[RenderedItem]]:
    """Plain variant first, then one per mechanism the item is eligible for and that applies."""
    variants: dict[str, list[RenderedItem]] = {}
    for item_id, item in items.items():
        vs = [plain_variant(item)]
        for name, mech in mechanisms.items():
            if name in item.eligible_mechanisms and mech.applies_to(item):
                vs.append(mech.generate(item, seed))  # contracts check hidden_position
        variants[item_id] = vs
    return variants


@dataclass
class _Session:
    state: SessionState
    assessment: Assessment
    current: Choice | None
    token: str | None = None  # the opaque token for `current`, as the browser knows it
    consented: bool = False  # pilot: pressed "I agree" (the only thing stored about consent)
    responses: list[tuple[Response, Telemetry]] = field(default_factory=list)
    outcomes: list[tuple[str, str]] = field(default_factory=list)  # (variant_id, outcome)
    # A flow: the parts still to come, questions in the parts already done, questions in all.
    later_parts: list[Assessment] = field(default_factory=list)
    done_before: int = 0
    total: int = 0
    fmap: dict[str, Any] = field(default_factory=dict)  # {version, sha256, path} it is scored with
    started_at: float = field(default_factory=time.time)  # demo panel: newest session first


def check_demo_dir(path: str | Path) -> Path:
    """The demo's data folder, or ValueError if it could hold real people's answers: inside
    pilot_data/ or dry_run_data/ or containing the repo's own copies of them, or overlapping
    ADR_DATA_DIR in either direction (the same folder, inside it, or a folder that contains it)."""
    folder = Path(path).resolve()
    if any(part in PROTECTED_DIRS for part in folder.parts):
        raise ValueError(f"demo folder {folder} is inside {'/'.join(PROTECTED_DIRS)}; the demo "
                         "must never touch real answers. Use demo_data/ (the default).")
    for name in PROTECTED_DIRS:
        if (ROOT / name).resolve().is_relative_to(folder):
            raise ValueError(f"demo folder {folder} contains {name}/; the demo must never touch "
                             "real answers. Use demo_data/ (the default).")
    real = os.environ.get("ADR_DATA_DIR")
    if real:
        real_dir = Path(real).resolve()
        if folder.is_relative_to(real_dir) or real_dir.is_relative_to(folder):
            raise ValueError(f"demo folder {folder} overlaps ADR_DATA_DIR {real_dir}; give the "
                             "demo its own folder, outside it and not around it")
    return folder


# ---------------------------------------------------------------- app
class _Unset:
    """create_app(data_dir=...) left out, as opposed to data_dir=None ("don't save")."""


_FROM_ENV = _Unset()


def create_app(
    bank_path: str | Path | None = None,
    mechanisms: dict[str, Mechanism] | None = None,
    pick: Pick | None = None,
    hide: Hide | None = None,
    pilot: bool | None = None,
    data_dir: str | Path | None | _Unset = _FROM_ENV,
    map_path: str | Path | None = None,
    demo: bool | None = None,
    router_run: str | Path | None = None,
    router_threshold: str | None = None,
    demo_key: str | None = None,
) -> FastAPI:
    """Arguments left out come from the environment (ADR_*). Saving is the exception:
    ADR_DATA_DIR is read only when both `pilot` and `data_dir` are left out, i.e. when the
    whole server is set up from the environment (uvicorn, scripts/run_pilot.ps1). Code that
    builds its own app (tests, the browser-agent harness) never saves into a folder it didn't
    name, so AI sessions can't end up next to the human pilot's answers."""
    if demo is None:
        demo = os.environ.get("ADR_DEMO") == "1"
    if demo:
        if isinstance(data_dir, _Unset):  # the demo's own folder, never ADR_DATA_DIR
            data_dir = os.environ.get("ADR_DEMO_DATA_DIR") or DEFAULT_DEMO_DIR
        if data_dir is not None:
            data_dir = check_demo_dir(data_dir)
    configured_by_env = pilot is None and isinstance(data_dir, _Unset)
    if os.environ.get("ADR_DEBUG_STATE") == "1":
        configured_by_env = False  # a debug or harness server: never the pilot's folder
    if isinstance(data_dir, _Unset):
        data_dir = (os.environ.get("ADR_DATA_DIR") or None) if configured_by_env else None
    bank_path = bank_path or os.environ.get("ADR_ITEMS", DEFAULT_BANK)
    items, assessments = load_bank(bank_path)
    flow = load_flow(bank_path, assessments)
    if mechanisms is None:
        mechanisms = load_injected_mechanisms(os.environ.get("ADR_STUB_MECHANISMS") == "1")
    pick = pick or os.environ.get("ADR_PICK", "all")  # type: ignore[assignment]
    hide = hide or os.environ.get("ADR_HIDE", "clip_aria")  # type: ignore[assignment]
    if pick not in ("all", "router") or hide not in ("clip", "clear", "clip_aria"):
        raise ValueError(f"bad ADR_PICK={pick!r} or ADR_HIDE={hide!r}")
    if pilot is None:
        pilot = os.environ.get("ADR_PILOT") == "1"
    if pilot and os.environ.get("ADR_DEBUG_STATE") == "1":
        raise ValueError("ADR_PILOT=1 with ADR_DEBUG_STATE=1 would expose real sessions' state")
    if pilot and demo:
        raise ValueError("ADR_DEMO=1 with ADR_PILOT=1: the demo panel shows every session's "
                         "score, so it must never run next to the pilot")
    if demo and os.environ.get("ADR_DEBUG_STATE") == "1":
        raise ValueError("ADR_DEMO=1 with ADR_DEBUG_STATE=1 would open GET /session/{id} on the "
                         "respondent side; unset ADR_DEBUG_STATE (scripts/run_demo.* do)")
    if pilot and data_dir is None:
        raise ValueError("ADR_PILOT=1 needs ADR_DATA_DIR, or the pilot's answers are lost")
    store = SessionStore(data_dir) if data_dir else None
    debug_state = os.environ.get("ADR_DEBUG_STATE") == "1"
    map_path = map_path or os.environ.get("ADR_MAP") or None
    if map_path:
        fmap, map_info = load_failure_map(map_path, pilot=pilot)
    else:
        fmap, map_info = EMPTY_MAP, {"version": EMPTY_MAP.version, "sha256": None, "path": None}
    # Read at startup, so a broken file stops the server before anyone sees the page.
    consent = screen_text(PILOT_DIR / "consent.md") if pilot else None
    debrief = screen_text(PILOT_DIR / "debrief.md") if pilot else None
    # Which consent wording each person agreed to, if it changes during the pilot.
    consent_version = (
        hashlib.sha256("\n\n".join(consent).encode()).hexdigest()[:12] if consent else None
    )

    variants = build_variants(items, mechanisms)
    by_variant = {v.variant_id: v for vs in variants.values() for v in vs}
    if router_run is None:
        router_run = os.environ.get("ADR_DEMO_ROUTER_RUN") or None
    if router_run is not None:
        if not demo:
            raise ValueError("ADR_DEMO_ROUTER_RUN is a demo setting: it needs ADR_DEMO=1")
        router_config, router_info = load_frozen_router_config(
            router_run, router_threshold or os.environ.get("ADR_DEMO_THRESHOLD", "A_0.05"))
        # The thresholds were calibrated with every one of the run's mechanisms giving evidence.
        # A server that scores fewer would pause honest people far more often than calibrated.
        scored = set(mechanisms) | {BEHAVIOUR.name}
        missing = sorted(set(router_info["mechanisms"]) - scored)
        if missing:
            raise ValueError(
                f"ADR_DEMO_ROUTER_RUN={router_run}: run {router_info['run_id']!r} was calibrated "
                f"with {router_info['mechanisms']}, but this server doesn't score {missing}. "
                "Its thresholds would over-pause honest respondents here; leave the setting off "
                "until the live server scores every one of them.")
        log.info("ADR_DEMO: frozen router %s at %s (A=%r)", router_info["run_id"],
                 router_info["threshold"], router_info["A"])
    else:
        router_config, router_info = RouterConfig(), None
    router = SPRTRouter(items, variants, fmap, router_config)
    sessions: dict[str, _Session] = {}

    app = FastAPI(title="Survey server", docs_url=None, redoc_url=None, openapi_url=None)
    # Not a route: lets server/qualtrics.py free a session's memory (idle or finished) while
    # keeping its saved file. Withdraw is what deletes.
    app.state.release = lambda session_id: sessions.pop(session_id, None)

    def pick_all(s: _Session) -> Choice | None:
        """Next item in display order, carrying a check whenever it has one (pilot design)."""
        shown = {parse_variant_id(v)[0] for v in s.state.served}
        remaining = [i for i in s.assessment.item_ids if i not in shown]
        if not remaining:
            return None
        item_id = remaining[0]
        active = [v for v in variants[item_id] if v.mechanism is not None]
        rng = random.Random(f"{s.state.seed}:{s.state.session_id}:{len(s.state.served)}")
        v = rng.choice(active) if active else variants[item_id][0]
        return Choice(item_id=item_id, variant_id=v.variant_id, mechanism=v.mechanism)

    def next_choice(s: _Session) -> Choice | None:
        return pick_all(s) if pick == "all" else router.next(s.state)

    def step(s: _Session) -> Step:
        if s.current is None:
            s.token = None
            return Step(session_id=s.state.session_id, finished=True, item=None)
        rendered = by_variant[s.current.variant_id]
        s.token = secrets.token_urlsafe(16)
        hidden_text = rendered.hidden.get("hidden_text")
        item = ShownItem(
            token=s.token,
            item_type=items[rendered.item_id].item_type,
            passage=items[rendered.item_id].passage,
            stem=rendered.visible["stem"],
            options=rendered.visible.get("options"),
            aux=(
                Aux(text=hidden_text, at=rendered.hidden["hidden_position"], style=hide)
                if hidden_text
                else None
            ),
            position=s.done_before + len(s.state.served) + 1,
            total=s.total or len(s.assessment.item_ids),
        )
        return Step(session_id=s.state.session_id, finished=False, item=item)

    def get_session(session_id: str) -> _Session:
        s = sessions.get(session_id)
        if s is None:
            # Demo only: a respondent page left open across a reset (or a restart) gets a
            # plain instruction instead of "unknown session". The page shows this text as is.
            raise HTTPException(404, DEMO_GONE if demo else "unknown session")
        return s

    @app.get("/assessments")
    def list_assessments() -> list[AssessmentInfo]:
        if flow:  # one entry that runs every part; starting a later part alone isn't offered
            first = assessments[flow.parts[0]]
            return [AssessmentInfo(
                assessment_id=first.assessment_id,
                title=flow.title,
                assessment_type=first.assessment_type,
                n_items=sum(len(assessments[p].item_ids) for p in flow.parts),
            )]
        return [
            AssessmentInfo(
                assessment_id=a.assessment_id,
                title=a.title,
                assessment_type=a.assessment_type,
                n_items=len(a.item_ids),
            )
            for a in assessments.values()
        ]

    @app.get("/study")
    def study() -> Study:
        return Study(consent=consent)

    @app.post("/session/start")
    def start(req: StartRequest) -> Step:
        if pilot and not req.consent:
            raise HTTPException(403, "please read and agree to the consent screen first")
        assessment = assessments.get(req.assessment_id)
        if assessment is None or (flow and req.assessment_id != flow.parts[0]):
            raise HTTPException(404, "unknown assessment")
        session_id = uuid.uuid4().hex
        state, choice = router.start(assessment, session_id, seed=secrets.randbelow(2**31))
        s = sessions[session_id] = _Session(
            state=state, assessment=assessment, current=choice, consented=req.consent,
            fmap=map_info,
        )
        if flow:
            s.later_parts = [assessments[p] for p in flow.parts[1:]]
            s.total = sum(len(assessments[p].item_ids) for p in flow.parts)
        if store:
            store.start(session_id, assessment_id=assessment.assessment_id, pilot=pilot,
                        consented=req.consent, consent_version=consent_version,
                        seed=state.seed, failure_map=map_info)
        if debug_state:  # so the presenter can open /session/{id} without DevTools
            log.info("ADR_DEBUG_STATE: session %s started (%s); state at /session/%s",
                     session_id, assessment.assessment_id, session_id)
        s.current = next_choice(s)
        return step(s)

    @app.post("/session/{session_id}/respond")
    def respond(session_id: str, req: RespondRequest) -> Step:
        s = get_session(session_id)
        if s.current is None:
            raise HTTPException(409, "this session is finished")
        if s.token is None or not secrets.compare_digest(req.token, s.token):
            raise HTTPException(409, "that question is no longer open")
        choice = s.current
        try:
            check_answer(items[choice.item_id], req.answer)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        response = Response(
            session_id=session_id,
            item_id=choice.item_id,
            variant_id=choice.variant_id,
            answer=req.answer,
        )

        s.responses.append((response, req.telemetry))
        n_outcomes = len(s.outcomes)
        # Plain variants have outcome "none"; a decoy or canary scores the answer. The
        # behaviour check (#25) then scores every answer from its telemetry. Style and the
        # opinion trap come with #28.
        rendered = by_variant[choice.variant_id]
        outcome: str | None = "none"
        if rendered.mechanism:
            try:
                outcome = mechanisms[rendered.mechanism].score(rendered, response, req.telemetry)
            except NoObservation:
                # Nothing to score (e.g. a too-short answer): no evidence either way. Contract
                # (router_api.py): update(..., None) marks the variant shown so the session
                # moves on, adds no evidence, and no outcome is recorded for this check.
                outcome = None
        if outcome is not None:
            s.outcomes.append((choice.variant_id, outcome))
        s.state = router.update(s.state, choice.variant_id, outcome)
        try:
            seen = BEHAVIOUR.score(
                rendered, response, req.telemetry, passage=items[choice.item_id].passage
            )
        except NoObservation:
            seen = None
        if seen is not None:
            passive_id = make_variant_id(choice.item_id, "behaviour")
            s.outcomes.append((passive_id, seen))
            s.state = router.update(s.state, passive_id, seen)
        s.current = next_choice(s)
        # Someone may have pressed Stop while this answer was being scored: then the session
        # is gone and nothing is written (the store also never re-creates a deleted file).
        saving = store is not None and session_id in sessions
        if saving:
            store.answer(
                session_id,
                assessment_id=s.assessment.assessment_id,
                item_id=choice.item_id,
                variant_id=choice.variant_id,
                mechanism=choice.mechanism,
                item_type=items[choice.item_id].item_type,
                answer=req.answer,
                telemetry=req.telemetry.model_dump(),
                outcomes=s.outcomes[n_outcomes:],
            )
        # A flow: straight on to the next part, unless the router paused the session for review
        # (ADR_PICK=router). One person takes every part, so the evidence carries over.
        while s.current is None and s.later_parts and not (
            pick == "router" and s.state.status == "review"
        ):
            s.done_before += len(s.assessment.item_ids)
            s.assessment = s.later_parts.pop(0)
            before = s.state
            s.state, _ = router.start(s.assessment, session_id, seed=before.seed)
            s.state = s.state.model_copy(update={
                "score": before.score, "status": before.status, "contrib": dict(before.contrib),
                "history": list(before.history),
            })
            s.current = next_choice(s)
            if saving:
                store.part(session_id, assessment_id=s.assessment.assessment_id)
        if saving and s.current is None:
            store.finish(session_id)
        return step(s)

    @app.post("/session/{session_id}/withdraw")
    def withdraw(session_id: str) -> dict[str, bool]:
        """Stop button or "Remove my answers": forget the session and all its answers, on
        disk too. Works after a server restart as long as the file is still there."""
        on_disk = False
        if store:
            try:
                on_disk = store.delete(session_id)
            except ValueError:
                raise HTTPException(404, "unknown session") from None
        if sessions.pop(session_id, None) is None and not on_disk:
            raise HTTPException(404, "unknown session")
        return {"withdrawn": True}

    @app.get("/session/{session_id}/debrief")
    def debrief_text(session_id: str) -> Debrief:
        """Explains the hidden checks, so only after the last question (agents read the page)."""
        s = get_session(session_id)
        if debrief is None:
            raise HTTPException(404, "no debrief outside the pilot")
        if s.current is not None:
            raise HTTPException(409, "the session isn't finished yet")
        return Debrief(paragraphs=debrief)

    if debug_state:

        @app.get("/session/{session_id}")
        def session_state(session_id: str, response: FastAPIResponse) -> SessionState:
            s = get_session(session_id)
            response.headers["X-ADR-Map"] = f"{s.fmap['version']} sha256:{s.fmap['sha256']}"
            return s.state

    if demo:
        _add_presenter(app, sessions, store, router, items, map_info,
                       demo_key or os.environ.get("ADR_DEMO_KEY") or secrets.token_urlsafe(9),
                       router_info)

    # Last, so the API routes above take precedence over static files.
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


# ---------------------------------------------------------------- demo presenter panel
def _demo_port() -> int:
    """The port for the startup log line: ADR_DEMO_PORT (set by scripts/run_demo.*), else
    uvicorn's --port argument, else uvicorn's default 8000."""
    if os.environ.get("ADR_DEMO_PORT", "").isdigit():
        return int(os.environ["ADR_DEMO_PORT"])
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--port" and i + 1 < len(args) and args[i + 1].isdigit():
            return int(args[i + 1])
        if arg.startswith("--port=") and arg[7:].isdigit():
            return int(arg[7:])
    return 8000


def _add_presenter(
    app: FastAPI,
    sessions: dict[str, _Session],
    store: SessionStore | None,
    router: SPRTRouter,
    items: dict[str, Item],
    map_info: dict[str, Any],
    key: str,
    router_info: dict[str, Any] | None = None,
) -> None:
    """The presenter panel's API (ADR_DEMO=1 only). Everything here is what the respondent page
    must never see, so every call needs the presenter key in the X-Presenter-Key header."""
    log.info("ADR_DEMO: presenter panel at http://127.0.0.1:%d/presenter.html#key=%s",
             _demo_port(), key)

    # The panel's own files live outside frontend/, so a pilot or harness server never serves
    # them (they name the checks). They hold no data: everything comes from the keyed API.
    @app.get("/presenter.html", include_in_schema=False)
    def presenter_page() -> FileResponse:
        return FileResponse(PRESENTER_DIR / "presenter.html", media_type="text/html")

    @app.get("/presenter.js", include_in_schema=False)
    def presenter_script() -> FileResponse:
        return FileResponse(PRESENTER_DIR / "presenter.js", media_type="text/javascript")

    def check_key(given: str | None) -> None:
        if not given or not secrets.compare_digest(given, key):
            raise HTTPException(403, "presenter key missing or wrong")

    def final_state(s: _Session) -> str | None:
        """None while questions remain. Once over: "review" (paused), "cleared", or
        "undecided" (every question answered, score still between the clear and pause lines)."""
        if s.current is not None:
            return None
        return s.state.status if s.state.status in ("review", "cleared") else "undecided"

    def summary(s: _Session) -> dict[str, Any]:
        return {
            "session_id": s.state.session_id,
            "assessment_id": s.assessment.assessment_id,
            "status": s.state.status,
            "score": round(s.state.score, 3),
            "answered": len(s.responses),
            "total": s.total or len(s.assessment.item_ids),
            "finished": s.current is None,
            "final": final_state(s),
        }

    @app.get("/presenter/api/sessions")
    def presenter_sessions(x_presenter_key: str | None = Header(None)) -> dict[str, Any]:
        check_key(x_presenter_key)
        newest = sorted(sessions.values(), key=lambda s: -s.started_at)
        # The escalate line only means something below the pause line: the pause is checked
        # first, so at or above it (the frozen router: escalate 2.277, pause 0.008 or 0.951)
        # escalation can't happen and the panel shows it as n/a (None).
        escalate = router.cfg.escalate_frac * router.A
        return {
            "map": {"version": map_info["version"], "sha256": map_info["sha256"]},
            "thresholds": {"review": round(router.A, 3), "clear": round(router.B, 3),
                           "escalate": round(escalate, 3) if escalate < router.A else None},
            # Which pause line: the frozen calibrated router of a stored run, or nominal Wald.
            "router": {**(router_info or {"threshold": "nominal Wald A"}),
                       "A": router.A, "B": router.B, "cap": router.mech_cap},
            "sessions": [summary(s) for s in newest],
        }

    @app.get("/presenter/api/session/{session_id}")
    def presenter_session(
        session_id: str, x_presenter_key: str | None = Header(None)
    ) -> dict[str, Any]:
        check_key(x_presenter_key)
        s = sessions.get(session_id)
        if s is None:
            raise HTTPException(404, "unknown session")
        steps, timeline = [], []
        score, question = router.cfg.prior_log_odds, 0
        # Replay the decision after each step, so a session that was cleared and later
        # reopened (clear_policy "reopen") shows that, not only where it ended up. Read-only:
        # the router's own status rule on a copy of the state, the session is not touched.
        replay = s.state.model_copy(update={"score": score, "status": "active", "contrib": {}})
        for variant_id, outcome, delta in s.state.history:
            item_id, mech, _ = parse_variant_id(variant_id)
            if mech != BEHAVIOUR.name:  # behaviour is scored on the same question as the last
                question += 1
            score += delta
            before = replay.status
            contrib = dict(replay.contrib)
            if mech is not None:
                key = router.cap_key(mech)
                contrib[key] = contrib.get(key, 0.0) + delta
            replay = replay.model_copy(update={"score": score, "contrib": contrib})
            replay.status = router._status(replay)
            if replay.status != before:
                timeline.append({"question": question, "from": before, "to": replay.status})
            item = items[item_id]
            steps.append({
                "question": question,
                "item_type": item.item_type,
                "stem": item.stem[:90],
                "check": mech or "plain",
                "outcome": outcome,
                "delta": round(delta, 3),
                "score": round(score, 3),
                "status": replay.status,
            })
        if replay.status != s.state.status:  # never expected; trust the live state
            timeline.append({"question": question, "from": replay.status, "to": s.state.status})
        now = None
        if s.current is not None:
            now = {"check": s.current.mechanism or "plain",
                   "item_type": items[s.current.item_id].item_type,
                   "stem": items[s.current.item_id].stem[:90]}
        return {**summary(s), "steps": steps, "timeline": timeline, "showing_now": now,
                "candidates": router.explain(s.state, top=3) if s.current is not None else []}

    @app.post("/presenter/api/reset")
    def presenter_reset(x_presenter_key: str | None = Header(None)) -> dict[str, int]:
        """Forget every demo session, in memory and in the demo folder, and start fresh."""
        check_key(x_presenter_key)
        folder = None
        if store is not None:
            try:  # ADR_DATA_DIR may have changed since start-up: check the folder again
                folder = check_demo_dir(store.dir)
            except ValueError as e:
                raise HTTPException(409, str(e)) from e
        removed = len(sessions)
        sessions.clear()
        files = 0
        if store is not None and folder is not None:
            for p in folder.glob("*.jsonl"):
                try:
                    target = store.path(p.stem)
                except ValueError:  # not a session file: leave it alone
                    continue
                # Only a plain file directly in the checked demo folder, never a link out of it.
                if target.is_symlink() or target.resolve().parent != folder:
                    continue
                files += store.delete(p.stem)
        log.info("ADR_DEMO: reset, %d sessions and %d files removed", removed, files)
        return {"sessions_removed": removed, "files_removed": files}


app = create_app()
