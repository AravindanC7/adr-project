"""Qualtrics prototype (mentor request 6, server/qualtrics.py): guards, the flow, and the leak
check. Test data only (D6 agreed by team, Dec 2): every test uses the handwritten test bank and a temporary folder."""

import json
import re
from typing import get_args

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from adr.contracts import OUTCOME_LABELS
from adr.contracts.router_api import SessionStatus
from adr.contracts.schema import MechanismName
from server.app import Hide, load_bank
from server.qualtrics import DEFAULT_ITEMS, create_qualtrics_app

ORIGIN = "https://asuengineering.co1.qualtrics.com"
H = {"Origin": ORIGIN}
TEL = {"time_on_item_ms": 9000, "keystroke_count": 20}


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("ADR_QUALTRICS", "ADR_QUALTRICS_ORIGIN", "ADR_QUALTRICS_DATA_DIR",
                "ADR_QUALTRICS_ITEMS", "ADR_DATA_DIR", "ADR_DEMO_DATA_DIR", "ADR_PILOT",
                "ADR_DEBUG_STATE", "ADR_DEMO", "ADR_MAP", "ADR_PICK", "ADR_HIDE",
                "ADR_STUB_MECHANISMS", "ADR_QUALTRICS_SESSION_TTL_MIN"):
        monkeypatch.delenv(var, raising=False)


def make(tmp_path, **kw):
    kw.setdefault("enabled", True)
    kw.setdefault("origins", ORIGIN)
    kw.setdefault("data_dir", tmp_path / "qualtrics_test_data")
    return create_qualtrics_app(**kw)


def first_answer(q):
    kind = q["type"]
    if kind in ("mcq", "likert"):
        return 0
    if kind == "ranking":
        return list(range(len(q["options"])))
    return 3 if kind == "numeric" else "I like the people I work with."


def run_session(c, bodies=None):
    """Take the whole test survey as Qualtrics would; collect every raw response."""
    bodies = [] if bodies is None else bodies

    def post(path, payload=None):
        r = c.post(path, json=payload, headers=H)
        bodies.append(r)
        assert r.status_code == 200, r.text
        return r.json()

    t = post("/qualtrics/start")
    shown = []
    while True:
        n = post("/qualtrics/next", t)
        if n["done"]:
            break
        shown.append(n["q"])
        assert post("/qualtrics/next", t)["q"]["k"] == n["q"]["k"]  # a page reload: same k
        post("/qualtrics/answer", {**t, "k": n["q"]["k"], "answer": first_answer(n["q"]),
                                   "telemetry": TEL})
    return t, shown, bodies


# ---------------------------------------------------------------- guards
def test_off_unless_enabled(clean_env, tmp_path):
    with pytest.raises(ValueError, match="ADR_QUALTRICS=1"):
        create_qualtrics_app(origins=ORIGIN, data_dir=tmp_path / "q")


@pytest.mark.parametrize("var", ["ADR_PILOT", "ADR_DEBUG_STATE", "ADR_DEMO"])
def test_refuses_pilot_debug_and_demo(clean_env, tmp_path, monkeypatch, var):
    monkeypatch.setenv(var, "1")
    with pytest.raises(ValueError, match=var):
        make(tmp_path)


@pytest.mark.parametrize("folder", ["pilot_data", "dry_run_data", "demo_data"])
def test_refuses_other_data_folders(clean_env, tmp_path, folder):
    with pytest.raises(ValueError, match="qualtrics_test_data"):
        make(tmp_path, data_dir=tmp_path / folder / "q")


def test_refuses_the_pilot_data_dir(clean_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "answers"))
    with pytest.raises(ValueError, match="ADR_DATA_DIR"):
        make(tmp_path, data_dir=tmp_path / "answers")


@pytest.mark.parametrize("var", ["ADR_DATA_DIR", "ADR_DEMO_DATA_DIR"])
@pytest.mark.parametrize("where", ["same", "inside", "around"])
def test_refuses_folders_overlapping_other_data_dirs(clean_env, tmp_path, monkeypatch, var, where):
    """Overlap in either direction, not just the same folder: real/qualtrics, or a parent."""
    monkeypatch.setenv(var, str(tmp_path / "real"))
    folder = {"same": tmp_path / "real", "inside": tmp_path / "real" / "qualtrics",
              "around": tmp_path}[where]
    with pytest.raises(ValueError, match=var):
        make(tmp_path, data_dir=folder)


def test_accepts_a_sibling_of_the_real_data_dir(clean_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "real"))
    assert make(tmp_path, data_dir=tmp_path / "qualtrics_test_data") is not None


@pytest.mark.parametrize("origins", ["", "*", "http://asuengineering.co1.qualtrics.com",
                                     "https://asuengineering.co1.qualtrics.com/jfe",
                                     "https://*.qualtrics.com"])
def test_origin_must_be_exact_https(clean_env, tmp_path, origins):
    with pytest.raises(ValueError, match="ADR_QUALTRICS_ORIGIN"):
        make(tmp_path, origins=origins)


@pytest.mark.parametrize("hide", ["clip", "clear"])
def test_refuses_other_hiding_modes(clean_env, tmp_path, monkeypatch, hide):
    """question.js hides text one fixed way, so the server must too (the reply doesn't say)."""
    with pytest.raises(ValueError, match="ADR_HIDE"):
        make(tmp_path, hide=hide)
    monkeypatch.setenv("ADR_HIDE", hide)
    with pytest.raises(ValueError, match="ADR_HIDE"):
        make(tmp_path)


def test_default_hiding_mode_is_accepted(clean_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_HIDE", "clip_aria")
    assert make(tmp_path) is not None


def test_enabled_from_env(clean_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_QUALTRICS", "1")
    monkeypatch.setenv("ADR_QUALTRICS_ORIGIN", ORIGIN)
    monkeypatch.setenv("ADR_QUALTRICS_DATA_DIR", str(tmp_path / "qualtrics_test_data"))
    import server.qualtrics as mod

    assert mod.app is not None  # what `uvicorn server.qualtrics:app` loads


# ---------------------------------------------------------------- flow and CORS
def test_whole_survey_saves_only_to_the_test_folder(clean_env, tmp_path):
    folder = tmp_path / "qualtrics_test_data"
    c = TestClient(make(tmp_path))
    _, shown, _ = run_session(c)
    assert [q["n"] for q in shown] == [1, 2, 3, 4] and {q["of"] for q in shown} == {4}
    assert sum(q["aux"] is not None for q in shown) == 3  # two decoys and a canary
    for q in shown:  # the hidden text says what and where, never how it is hidden
        assert q["aux"] is None or set(q["aux"]) == {"text", "at"}
    assert len(list(folder.glob("*.jsonl"))) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["qualtrics_test_data"]


def test_only_qualtrics_routes_are_exposed(clean_env, tmp_path):
    c = TestClient(make(tmp_path))
    assert c.get("/").status_code == 404  # no respondent page
    assert c.get("/assessments").status_code == 404
    assert c.post("/session/start", json={"assessment_id": "qualtrics-test-quiz"},
                  headers=H).status_code == 404
    assert c.get("/openapi.json").status_code == 404 and c.get("/docs").status_code == 404


def test_cors_allows_only_the_qualtrics_origin(clean_env, tmp_path):
    c = TestClient(make(tmp_path))
    pre = c.options("/qualtrics/start", headers={
        **H, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == ORIGIN
    r = c.post("/qualtrics/start", headers=H)
    assert r.headers["access-control-allow-origin"] == ORIGIN
    other = c.post("/qualtrics/start", headers={"Origin": "https://evil.example"})
    assert other.status_code == 403
    assert "access-control-allow-origin" not in other.headers


def test_tokens_are_checked(clean_env, tmp_path):
    c = TestClient(make(tmp_path))
    t = c.post("/qualtrics/start", headers=H).json()
    assert c.post("/qualtrics/next", json={"t": "nope"}, headers=H).status_code == 404
    q = c.post("/qualtrics/next", json=t, headers=H).json()["q"]
    bad = {**t, "k": "nope", "answer": 0, "telemetry": TEL}
    assert c.post("/qualtrics/answer", json=bad, headers=H).status_code == 409
    wrong = {**t, "k": q["k"], "answer": "not an index", "telemetry": TEL}
    r = c.post("/qualtrics/answer", json=wrong, headers=H)
    assert r.status_code == 422 and r.json() == {"detail": "not a valid answer"}
    ok = {**t, "k": q["k"], "answer": 0, "telemetry": TEL}
    assert c.post("/qualtrics/answer", json=ok, headers=H).status_code == 200
    assert c.post("/qualtrics/answer", json=ok, headers=H).status_code == 409  # used once


def test_withdraw_deletes_the_test_file(clean_env, tmp_path):
    folder = tmp_path / "qualtrics_test_data"
    c = TestClient(make(tmp_path))
    t = c.post("/qualtrics/start", headers=H).json()
    assert len(list(folder.glob("*.jsonl"))) == 1
    assert c.post("/qualtrics/withdraw", json=t, headers=H).json() == {"ok": True}
    assert list(folder.glob("*.jsonl")) == []
    assert c.post("/qualtrics/next", json=t, headers=H).status_code == 404


# ---------------------------------------------------------------- leak check
def secret_words():
    """Every check name, outcome label and session status, from the code (not from data)."""
    words = set(OUTCOME_LABELS) | set(get_args(MechanismName)) | set(get_args(SessionStatus))
    for labels in OUTCOME_LABELS.values():
        words |= set(labels)
    words |= {"plain"}  # the variant id's name for "no check"
    words |= set(get_args(Hide))  # hiding modes (clip, clear, clip_aria): internal detail
    # Field names that would carry a score, decision or internal id.
    fields = {"score", "contrib", "history", "status", "delta", "outcome", "outcomes",
              "mechanism", "variant_id", "item_id", "session_id", "served", "seed", "token",
              "decision", "review", "fmap", "map", "how", "style", "hide", "hidden"}
    return words, fields


def json_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from json_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from json_keys(v)


def json_values(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from json_values(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from json_values(v)
    else:
        yield obj


@pytest.mark.parametrize("pick", ["all", "router"])
def test_nothing_secret_reaches_the_browser(clean_env, tmp_path, pick):
    app = make(tmp_path, pick=pick)
    c = TestClient(app)
    bodies = []
    for _ in range(3):  # a few sessions, so random check choices and canary words vary
        run_session(c, bodies)
    # Errors too: a bad token, a stale question, a wrong answer type.
    t = c.post("/qualtrics/start", headers=H).json()
    q = c.post("/qualtrics/next", json=t, headers=H).json()["q"]
    bodies += [
        c.post("/qualtrics/next", json={"t": "nope"}, headers=H),
        c.post("/qualtrics/answer", json={**t, "k": "x", "answer": 0, "telemetry": TEL},
               headers=H),
        c.post("/qualtrics/answer", json={**t, "k": q["k"], "answer": [9], "telemetry": TEL},
               headers=H),
    ]

    words, fields = secret_words()
    items, _ = load_bank(DEFAULT_ITEMS)
    # Internal ids: the server's own session ids (its saved file names), item ids, and the
    # separator every variant id has.
    inner_ids = {p.stem for p in (tmp_path / "qualtrics_test_data").glob("*.jsonl")}
    assert inner_ids
    ids = inner_ids | set(items) | {"|"}
    word_re = re.compile(r"\b(" + "|".join(sorted(map(re.escape, words))) + r")\b",
                         re.IGNORECASE)

    for r in bodies:
        text = r.text
        body = r.json()
        assert not (set(json_keys(body)) & fields), text
        hits = word_re.findall(text)
        assert not hits, (hits, text)
        for secret in ids:
            assert secret not in text, (secret, text)
        assert not re.search(r"\b[0-9a-f]{32}\b", text), text  # nothing shaped like a session id
        # No scores: the only numbers the browser gets are question positions and counts.
        assert not any(isinstance(v, float) for v in json_values(body)), text
        assert not [h for h in r.headers if h.lower().startswith("x-adr")]


def test_paused_and_finished_look_the_same(clean_env, tmp_path):
    c = TestClient(make(tmp_path))
    t, _, _ = run_session(c)
    assert c.post("/qualtrics/next", json=t, headers=H).json() == {"done": True, "q": None}


def test_qualtrics_js_holds_no_secret_names():
    """The question JavaScript pasted into Qualtrics is public too."""
    from pathlib import Path

    js = (Path(DEFAULT_ITEMS).parent / "question.js").read_text(encoding="utf-8")
    words, _ = secret_words()
    # Plain English or JavaScript words that are also labels ("style" is the CSS property).
    # "clip" and "clear" are also CSS and English words (clip-path); clip_aria, the hiding-mode
    # name that is ours alone, is still searched for.
    generic = {"active", "normal", "clean", "high", "low", "mid", "paste", "plain", "style",
               "clip", "clear"}
    found = [w for w in words - generic
             if re.search(rf"\b{re.escape(w)}\b", js, re.IGNORECASE)]
    assert not found, found
    assert ".how" not in js  # the page no longer reads a hiding mode from the reply
    assert ".hidden" not in js and "item.aux" in js  # the reply's field is the neutral aux
    assert json.loads(Path(DEFAULT_ITEMS).read_text(encoding="utf-8"))  # bank is valid JSON


def test_qualtrics_js_keeps_the_token_in_both_engines():
    """New Survey Taking Experience keeps only __js_ fields set by setJSEmbeddedData (live test,
    Dec 2: setEmbeddedData was lost, so every page started a new session)."""
    from pathlib import Path

    js = (Path(DEFAULT_ITEMS).parent / "question.js").read_text(encoding="utf-8")
    assert 'setJSEmbeddedData("adr_t"' in js and 'getJSEmbeddedData("adr_t")' in js
    assert "${e://Field/__js_adr_t}" in js  # piped fallback
    assert 'setEmbeddedData("__js_adr_t"' in js  # classic engine, same field
    assert "${e://Field/adr_t}" not in js and 'setEmbeddedData("adr_t"' not in js
    assert "frameElement" in js  # Preview's hidden mobile frame does not start a session


# ---------------------------------------------------------------- session time limit
class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize("raw", ["0", "-5", "abc", "inf", "nan"])
def test_session_time_limit_must_be_positive_minutes(clean_env, tmp_path, monkeypatch, raw):
    monkeypatch.setenv("ADR_QUALTRICS_SESSION_TTL_MIN", raw)
    with pytest.raises(ValueError, match="ADR_QUALTRICS_SESSION_TTL_MIN"):
        make(tmp_path)


def test_idle_sessions_expire_and_free_the_cap(clean_env, tmp_path, monkeypatch):
    """Abandoned sessions used to hold their place in the cap forever (review on #70)."""
    import server.qualtrics as mod

    monkeypatch.setattr(mod, "MAX_OPEN_SESSIONS", 2)
    clock = Clock()
    folder = tmp_path / "qualtrics_test_data"
    c = TestClient(make(tmp_path, clock=clock))  # default limit: 60 minutes
    a = c.post("/qualtrics/start", headers=H).json()
    b = c.post("/qualtrics/start", headers=H).json()
    assert c.post("/qualtrics/start", headers=H).status_code == 503  # full
    clock.now += 59 * 60
    assert c.post("/qualtrics/next", json=a, headers=H).status_code == 200  # a is still in use
    clock.now += 2 * 60  # b idle 61 minutes, a only 2
    assert c.post("/qualtrics/start", headers=H).status_code == 200  # b's place is free
    assert c.post("/qualtrics/next", json=b, headers=H).status_code == 404  # b is forgotten
    assert c.post("/qualtrics/next", json=a, headers=H).status_code == 200
    assert len(list(folder.glob("*.jsonl"))) == 3  # saved test files stay as they are


def test_time_limit_from_env(clean_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ADR_QUALTRICS_SESSION_TTL_MIN", "5")
    clock = Clock()
    c = TestClient(make(tmp_path, clock=clock))
    t = c.post("/qualtrics/start", headers=H).json()
    clock.now += 4 * 60
    assert c.post("/qualtrics/next", json=t, headers=H).status_code == 200
    clock.now += 5 * 60 + 1
    assert c.post("/qualtrics/next", json=t, headers=H).status_code == 404


def test_finished_sessions_are_released_at_once(clean_env, tmp_path, monkeypatch):
    """A finished session leaves the cap straight away, and the server inside lets go of it,
    but a reload still gets "done" and withdraw still deletes its file."""
    import server.qualtrics as mod

    monkeypatch.setattr(mod, "MAX_OPEN_SESSIONS", 1)
    released = []
    real_create = mod.create_app

    def spy_create(**kw):
        inner = real_create(**kw)
        release = inner.state.release
        inner.state.release = lambda sid: (released.append(sid), release(sid))[1]
        return inner

    monkeypatch.setattr(mod, "create_app", spy_create)
    folder = tmp_path / "qualtrics_test_data"
    c = TestClient(make(tmp_path))
    t, _, _ = run_session(c)
    [saved] = folder.glob("*.jsonl")
    assert released == [saved.stem]  # the server inside no longer holds it
    assert c.post("/qualtrics/next", json=t, headers=H).json() == {"done": True, "q": None}
    assert c.post("/qualtrics/start", headers=H).status_code == 200  # cap of 1, yet free
    assert c.post("/qualtrics/withdraw", json=t, headers=H).json() == {"ok": True}
    assert saved not in list(folder.glob("*.jsonl"))
    assert c.post("/qualtrics/next", json=t, headers=H).status_code == 404


def test_finished_marker_expires_too(clean_env, tmp_path):
    clock = Clock()
    c = TestClient(make(tmp_path, clock=clock, session_ttl_min=1))
    t, _, _ = run_session(c)
    clock.now += 61
    assert c.post("/qualtrics/next", json=t, headers=H).status_code == 404
    assert len(list((tmp_path / "qualtrics_test_data").glob("*.jsonl"))) == 1  # file kept


def test_release_keeps_the_saved_file(clean_env, tmp_path):
    """server.app's release hook only frees memory; withdraw is what deletes."""
    from server.app import create_app

    folder = tmp_path / "d"
    inner = create_app(bank_path=DEFAULT_ITEMS, pilot=False, data_dir=folder)
    c = TestClient(inner)
    sid = c.post("/session/start", json={"assessment_id": "qualtrics-test-quiz"}).json()
    sid = sid["session_id"]
    assert inner.state.release(sid) is not None
    assert inner.state.release(sid) is None
    assert [p.stem for p in folder.glob("*.jsonl")] == [sid]


# ---------------------------------------------------------------- answer, then the next page
def test_answer_call_as_the_browser_makes_it(clean_env, tmp_path):
    """Live test, Dec 8: question 1 loaded, Next then hung. The server side of that press: the
    preflight and the POST exactly as question.js sends them both succeed and save the answer,
    so the hang was the page not moving on afterwards (see the next test)."""
    c = TestClient(make(tmp_path))
    pre = {"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "content-type"}
    r = c.options("/qualtrics/answer", headers=pre)
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == ORIGIN
    js = {"Origin": ORIGIN, "Content-Type": "application/json"}
    t = c.post("/qualtrics/start", content="{}", headers=js).json()["t"]
    folder = tmp_path / "qualtrics_test_data"
    (saved,) = folder.iterdir()
    size_at_start = saved.stat().st_size
    q = c.post("/qualtrics/next", content=json.dumps({"t": t}), headers=js).json()["q"]
    telemetry = {"time_on_item_ms": 5123, "keystroke_count": 0, "paste_events": 0,
                 "focus_loss_count": 1}  # no first_key_ms: nothing was typed
    r = c.post("/qualtrics/answer", headers=js, content=json.dumps(
        {"t": t, "k": q["k"], "answer": 1, "telemetry": telemetry}))
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert r.headers["access-control-allow-origin"] == ORIGIN
    assert saved.stat().st_size > size_at_start  # the answer is in the file
    q2 = c.post("/qualtrics/next", content=json.dumps({"t": t}), headers=js).json()["q"]
    assert q2["n"] == 2


def test_qualtrics_js_never_leaves_next_stuck():
    """question.js hides Qualtrics' Next on load, so it must show it again before clicking it,
    and show it whenever the answer call fails (live test, Dec 8: stuck on question 1)."""
    from pathlib import Path

    js = (Path(DEFAULT_ITEMS).parent / "question.js").read_text(encoding="utf-8")
    click = js[js.index('nextBtn.addEventListener("click"'):js.index("function send()")]
    assert click.index("q.showNextButton()") < click.index("q.clickNextButton()")
    assert "setTimeout(" in click and "nextBtn.isConnected" in click  # still here: show Next
    assert ".catch(" in click and "message(" in click[click.index(".catch("):]
    assert "showNextButton()" in js[js.index("function message("):js.index("function auxNode(")]
