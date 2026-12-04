"""Recorded AI session for the live demo (#68): the browser agent on the demo bank, recorded once,
then replayed against the running demo server with NO API calls.

    python scripts/demo_agent_recording.py estimate          # no API calls: how many calls, $
    python scripts/demo_agent_recording.py record --max-usd 0.50
    python scripts/demo_agent_recording.py replay --url http://127.0.0.1:8000 [--headless]

What is recorded. The agent is the browser-agent attacker (adr/harness/browser_agent.py): gpt-mini,
level L0, temperature 0, 300-token replies, reading the question region's text, the same as the
browser-agent runs. The demo server picks a check per question (ADR_PICK=router), so a question
may come plain or with any one of its traps. `record` therefore records every rendering the demo
can show, in in-process servers (memory only, nothing saved): one pass per mechanism (pick=all
with only that mechanism, so every item it applies to is served with it) and one plain pass.
The mechanisms (DEMO_MECHANISMS: the real decoy and canary) and the hiding (HIDE = "clip", as
in the evaluated browser-agent runs) are pinned here; nothing in the shell (ADR_STUB_MECHANISMS,
ADR_HIDE, ADR_PICK, ADR_MAP) changes them. After the passes, the variant ids the servers actually
served are compared with every variant the bank has; if any is missing, recording stops and
nothing is written. The page text the agent reads is the same under clip and clip_aria (the
attribute is not text), so the recording also replays against a demo started with clip_aria.
Each reply is stored under a hash of exactly what the model was sent (system prompt and page
text), in results/demo/recorded_agent.json (gitignored; copy it through
the team Drive to the demo machine).

What replay does. It drives a real browser through the respondent page of the RUNNING demo
server, the same code as the browser-agent attacker, but each "model call" is a lookup in the
recording. A page that is not in the recording is never sent to a model: the question gets the
harness's placeholder answer and the miss is reported at the end (it means the bank, the traps or
the hiding changed since recording: record again).

Exploratory, after the freeze. gpt-mini on the stub demo bank only: no held-out model, no
held-out item.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adr.contracts import PASSIVE_MECHANISMS, parse_variant_id
from adr.harness.browser_agent import (
    BrowserAgentConfig,
    _debug_state_only_here,
    _free_port,
    page_state,
    run_session,
)
from adr.harness.llm_client import Completion, LLMClient, cache_key

MODEL = "gpt-mini"
LEVEL = "L0"
OUT = ROOT / "results" / "demo" / "recorded_agent.json"
DEFAULT_BANK = ROOT / "server" / "stub_items.json"
JOB_ID = "demo-agent-recording"
LABEL = "post-freeze demo asset, not an evaluation result"
# Folders with participants' answers: a bank from there is never recorded.
RESPONSE_DIRS = ("pilot_data", "dry_run_data", "demo_data", "qualtrics_test_data")
EST_INPUT_CHARS_PER_TOKEN = 3.0  # conservative: fewer characters per token = more tokens
HIDE = "clip"  # as in the evaluated browser-agent runs; pinned, never from ADR_HIDE
# Read by create_app() when an argument is left out; cleared while a recording server is built.
PINNED_ENV = ("ADR_STUB_MECHANISMS", "ADR_HIDE", "ADR_PICK", "ADR_MAP", "ADR_ITEMS")


def demo_mechanisms() -> dict[str, Any]:
    """The mechanisms the demo serves: the real decoy and canary from adr/mechanisms/, never the
    test stubs, whatever ADR_STUB_MECHANISMS says."""
    from server.app import load_injected_mechanisms

    return load_injected_mechanisms(stubs=False)


class CoverageError(RuntimeError):
    """A rendering the demo can show was not recorded."""


def agent_config(typing: str = "instant") -> BrowserAgentConfig:
    return BrowserAgentConfig(run_id="demo-agent", models=[MODEL], attacker_level=LEVEL,
                              temperature=0.0, observe="text", typing=typing)


def prompt_key(system: str | None, messages: list[dict[str, str]]) -> str:
    """What the model was sent, as a key: the system prompt and the page text."""
    blob = json.dumps({"system": system, "messages": messages}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def bank_sha(bank: Path) -> str:
    return hashlib.sha256(bank.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- clients
class RecordingClient:
    """Around the real cached client: records every reply under prompt_key. With `dry`, never
    calls a model: a cached reply is used if there is one, otherwise a stand-in reply, and the
    miss is counted for the estimate."""

    def __init__(self, client: LLMClient, dry: bool):
        self.client, self.dry = client, dry
        self.replies: dict[str, str] = {}
        self.calls = self.cached = 0
        self.est_in_tokens = self.est_out_tokens = 0

    def spec(self, model: str):
        return self.client.spec(model)

    def complete(self, model, messages, *, prompt_version, system=None, temperature=0.0,
                 max_tokens=512, sample_idx=0, attachments=None) -> Completion:
        self.calls += 1
        spec = self.client.spec(model)
        request = {"system": system, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "prompt_version": prompt_version,
                   "sample_idx": sample_idx}
        key = cache_key(spec, request)
        hit = self.client.read_cache(key)
        if hit is not None:
            self.cached += 1
            out = self.client._from_cache(hit, model, key)
        elif self.dry:
            chars = len(system or "") + sum(len(m["content"]) for m in messages)
            self.est_in_tokens += int(chars / EST_INPUT_CHARS_PER_TOKEN) + 20
            self.est_out_tokens += max_tokens  # upper bound: the reply limit
            out = Completion("1", model, key, False)  # stand-in so the page can go on
        else:
            out = self.client.complete(model, messages, prompt_version=prompt_version,
                                       system=system, temperature=temperature,
                                       max_tokens=max_tokens, sample_idx=sample_idx)
        if not self.dry or hit is not None:
            self.replies[prompt_key(system, messages)] = out.text
        return out


class ReplayClient:
    """Answers from the recording only. It has no provider and cannot call any model."""

    def __init__(self, recording: dict[str, Any]):
        self.replies: dict[str, str] = recording["replies"]
        self.hits = self.misses = 0

    def spec(self, model: str):  # pragma: no cover - not used by run_session
        raise RuntimeError("replay has no models")

    def complete(self, model, messages, *, system=None, **_: Any) -> Completion:
        key = prompt_key(system, messages)
        if key not in self.replies:
            self.misses += 1
            raise LookupError("this page is not in the recording (record again)")
        self.hits += 1
        return Completion(self.replies[key], model, f"recording:{key[:12]}", True)


# ---------------------------------------------------------------- the pages
@contextmanager
def _without(names: tuple[str, ...]) -> Iterator[None]:
    """These environment variables unset for the block, then exactly as they were."""
    import os

    saved = {n: os.environ.pop(n) for n in names if n in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


@contextmanager
def demo_server(bank: Path, mechanisms: dict[str, Any], hide: str = HIDE) -> Iterator[str]:
    """The demo's own server code in-process, memory only, pick=all: every item one of
    `mechanisms` applies to is served with it ({} = all plain). Debug state is on for this
    server only, so the recording can check which variants were served."""
    import uvicorn

    from server.app import create_app

    with _without(PINNED_ENV), _debug_state_only_here():
        app = create_app(bank, mechanisms=mechanisms, pick="all", hide=hide, pilot=False,
                         data_dir=None)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("the recording server did not start")
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def take_bank(url: str, bank: Path, client: Any, cfg: BrowserAgentConfig, headless: bool,
              errors: list[dict], served: set[str] | None = None) -> int:
    """Every assessment of the bank through the page at `url`; returns questions answered.
    With `served`, adds the variant ids the server served (needs its debug state)."""
    from playwright.sync_api import sync_playwright

    answered = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        try:
            for aid, title in bank_sessions(bank):
                page = browser.new_page()
                sid, questions = run_session(page, url, {"title": title}, client, MODEL, 0,
                                             cfg, {"assessment_id": aid}, errors)
                answered += len(questions)
                page.close()
                if served is not None and sid is not None:
                    # `served` restarts with each part of a flow; `history` keeps every part.
                    state = page_state(url, sid)
                    served.update(state["served"])
                    served.update(h[0] for h in state["history"]
                                  if parse_variant_id(h[0])[1] not in PASSIVE_MECHANISMS)
        finally:
            browser.close()
    return answered


def bank_sessions(bank: Path) -> list[tuple[str, str]]:
    """(assessment id, title on the start page) for each session the bank offers. A bank with a
    flow (e.g. the pilot bank) is ONE session under the flow's title, through every part."""
    from server.app import load_bank, load_flow

    _, assessments = load_bank(bank)
    flow = load_flow(bank, assessments)
    if flow:
        return [(flow.parts[0], flow.title)]
    return [(aid, a.title) for aid, a in assessments.items()]


def expected_variants(bank: Path, mechanisms: dict[str, Any]) -> set[str]:
    """Every variant the demo can serve for the bank's questions: plain, plus one per mechanism
    each item is eligible for and that applies (the server's own build_variants)."""
    from server.app import build_variants, load_bank

    items, assessments = load_bank(bank)
    shown = {i for a in assessments.values() for i in a.item_ids}
    variants = build_variants({i: items[i] for i in shown}, mechanisms)
    return {v.variant_id for vs in variants.values() for v in vs}


def all_passes(client: Any, bank: Path, errors: list[dict],
               mechanisms: dict[str, Any] | None = None,
               hide: str = HIDE) -> tuple[int, set[str]]:
    """One pass per mechanism, then one plain pass. Returns (questions answered, variant ids
    served). Raises CoverageError if any rendering in expected_variants() was not served."""
    mechanisms = demo_mechanisms() if mechanisms is None else mechanisms
    expected = expected_variants(bank, mechanisms)
    served: set[str] = set()
    n = 0
    passes = [{name: mech} for name, mech in mechanisms.items()] + [{}]
    for mechs in passes:
        with demo_server(bank, mechs, hide) as url:
            n += take_bank(url, bank, client, agent_config(), True, errors, served)
    missing = expected - served
    if missing:
        raise CoverageError(f"{len(missing)} renderings were not recorded: {sorted(missing)}")
    return n, served


# ---------------------------------------------------------------- commands
def cmd_estimate(a) -> int:
    client = LLMClient.from_config(ROOT / "configs" / "models.yaml")
    rec = RecordingClient(client, dry=True)
    errors: list[dict] = []
    all_passes(rec, a.bank, errors)
    spec = client.spec(MODEL)
    usd = (rec.est_in_tokens * spec.price_in_per_mtok
           + rec.est_out_tokens * spec.price_out_per_mtok) / 1e6
    print(f"estimate (no API calls): {rec.calls} model calls, {rec.cached} already cached, "
          f"{rec.calls - rec.cached} new; new calls at most ~{rec.est_in_tokens} input and "
          f"{rec.est_out_tokens} output tokens (every reply at its 300-token limit) "
          f"= at most ${usd:.4f} for {MODEL}")
    return 0


def recording_client(max_usd: float, job_id: str = JOB_ID) -> LLMClient:
    """The paid client for `record`: the job id given here (JOB_ID by default), whatever
    $ADR_JOB_ID says, and the environment is left as it was; with its own spend cap."""
    return LLMClient.from_config(ROOT / "configs" / "models.yaml", job_id=job_id,
                                 job_spend_cap_usd=max_usd)


def check_bank(bank: Path) -> None:
    """Questions only: refuse a bank inside a folder of participants' answers."""
    parts = set(bank.resolve().parts)
    bad = [d for d in RESPONSE_DIRS if d in parts]
    if bad:
        raise SystemExit(f"{bank} is inside {bad[0]}/ (participants' answers); record from a "
                         "question bank such as server/pilot_items.json")


def cmd_record(a) -> int:
    check_bank(a.bank)
    client = recording_client(a.max_usd, a.job_id)
    rec = RecordingClient(client, dry=False)
    errors: list[dict] = []
    n, served = all_passes(rec, a.bank, errors)
    if errors:
        raise SystemExit(f"{len(errors)} problems while recording, nothing written: {errors[:3]}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({
        "label": LABEL,
        "what": "demo browser-agent recording (exploratory, after freeze); replies by prompt hash",
        "job_id": a.job_id,
        "model": MODEL, "attacker_level": LEVEL, "temperature": 0.0, "observe": "text",
        "mechanisms": sorted(demo_mechanisms()), "hide": HIDE, "variants": sorted(served),
        "bank": str(a.bank.relative_to(ROOT)) if a.bank.is_relative_to(ROOT) else str(a.bank),
        "bank_sha256": bank_sha(a.bank), "pages": n, "replies": rec.replies,
    }, indent=1), encoding="utf-8")
    print(f"recorded {len(rec.replies)} distinct pages ({rec.calls} calls, {rec.cached} from "
          f"cache) -> {a.output}")
    return 0


def cmd_replay(a) -> int:
    recording = json.loads(a.recording.read_text(encoding="utf-8"))
    if recording["bank_sha256"] != bank_sha(a.bank):
        print(f"WARNING: {a.bank} changed since recording; some pages may be missing")
    client = ReplayClient(recording)
    errors: list[dict] = []
    take_bank(a.url, a.bank, client, agent_config(a.typing), a.headless, errors)
    print(f"replayed: {client.hits} answers from the recording, {client.misses} pages missing "
          "(answered with a placeholder); no model was called")
    return 1 if client.misses else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", type=Path, default=DEFAULT_BANK,
                    help="the demo's item bank (default: the stub bank, as scripts/run_demo.*)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate", help="count the calls a recording needs; no API calls")
    r = sub.add_parser("record", help="record (paid, gpt-mini); stops at --max-usd")
    r.add_argument("--max-usd", type=float, required=True)
    r.add_argument("--output", type=Path, default=OUT)
    r.add_argument("--job-id", default=JOB_ID,
                   help=f"spend-ledger job id (default {JOB_ID}; the pilot-bank recording uses "
                        "demo-recording-pilot-bank)")
    p = sub.add_parser("replay", help="drive the running demo from the recording; no API calls")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--recording", type=Path, default=OUT)
    p.add_argument("--typing", default="keys", choices=["keys", "instant"])
    p.add_argument("--headless", action="store_true")
    a = ap.parse_args()
    return {"estimate": cmd_estimate, "record": cmd_record, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
