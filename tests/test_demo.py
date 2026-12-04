"""Live demo mode (ADR_DEMO=1, mentor request 3): presenter API, key, reset, and the demo folder.
The map is the SYNTHETIC demo map: invented numbers, tests only."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from scripts.make_demo_map import demo_map
from server.app import DEMO_GONE, _demo_port, check_demo_dir, create_app

KEY = "test-key"
H = {"X-Presenter-Key": KEY}


@pytest.fixture
def map_file(tmp_path):
    return demo_map().save(tmp_path / "demo_synthetic.json")


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("ADR_DEMO", "ADR_DEMO_KEY", "ADR_DEMO_DATA_DIR", "ADR_DATA_DIR", "ADR_PILOT",
                "ADR_DEBUG_STATE", "ADR_MAP", "ADR_DEMO_PORT"):
        monkeypatch.delenv(var, raising=False)


def demo_client(tmp_path, map_file, **kw):
    app = create_app(mechanisms=None, pick="router", demo=True, demo_key=KEY,
                     data_dir=tmp_path / "demo_data", map_path=map_file, **kw)
    return TestClient(app)


def answer_all(c, step):
    """Answer every question with the first option / a number / a short text."""
    while not step["finished"]:
        item = step["item"]
        kind = item["item_type"]
        ans = (0 if kind in ("mcq", "likert") else list(range(len(item["options"])))
               if kind == "ranking" else 3 if kind == "numeric" else "I think so.")
        tel = {"time_on_item_ms": 9000, "keystroke_count": 20}
        step = c.post(f"/session/{step['session_id']}/respond",
                      json={"token": item["token"], "answer": ans, "telemetry": tel}).json()
    return step


def test_presenter_api_needs_the_key(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    assert c.get("/presenter/api/sessions").status_code == 403
    assert c.get("/presenter/api/sessions", headers={"X-Presenter-Key": "nope"}).status_code == 403
    assert c.post("/presenter/api/reset").status_code == 403
    assert c.get("/presenter/api/sessions", headers=H).status_code == 200


def test_no_presenter_outside_demo_mode(clean_env):
    c = TestClient(create_app(mechanisms=None))
    r = c.get("/presenter/api/sessions", headers=H)
    assert r.status_code in (404, 405)
    # The panel's files name the checks, so a pilot or harness server never serves them.
    assert c.get("/presenter.html").status_code == 404
    assert c.get("/presenter.js").status_code == 404


def test_demo_serves_the_panel_files(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    assert "presenter.js" in c.get("/presenter.html").text
    assert c.get("/presenter.js").status_code == 200
    assert c.get("/").status_code == 200  # the respondent page is still there


def test_presenter_sees_score_checks_and_decision(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    step = c.post("/session/start", json={"assessment_id": "stub-quiz"}).json()
    sid = step["session_id"]
    # The respondent page still gets nothing secret.
    assert set(step) == {"session_id", "finished", "item"}
    assert "mechanism" not in step["item"] and "score" not in step["item"]
    listed = c.get("/presenter/api/sessions", headers=H).json()
    assert listed["map"]["version"] == "synthetic-demo"
    assert listed["thresholds"]["review"] > 0 > listed["thresholds"]["clear"]
    assert [s["session_id"] for s in listed["sessions"]] == [sid]
    d = c.get(f"/presenter/api/session/{sid}", headers=H).json()
    assert d["showing_now"]["check"] in ("decoy", "canary", "plain")
    answer_all(c, step)
    d = c.get(f"/presenter/api/session/{sid}", headers=H).json()
    assert d["finished"] and d["showing_now"] is None and d["steps"]
    assert d["steps"][-1]["score"] == pytest.approx(d["score"], abs=1e-2)
    assert d["status"] in ("active", "escalated", "review", "cleared")


def test_reset_clears_memory_and_the_demo_folder(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    other = tmp_path / "demo_data" / "notes.txt"
    other.parent.mkdir(exist_ok=True)
    other.write_text("keep me")
    for _ in range(2):
        c.post("/session/start", json={"assessment_id": "stub-quiz"})
    assert len(list((tmp_path / "demo_data").glob("*.jsonl"))) == 2
    r = c.post("/presenter/api/reset", headers=H).json()
    assert r == {"sessions_removed": 2, "files_removed": 2}
    assert c.get("/presenter/api/sessions", headers=H).json()["sessions"] == []
    assert not list((tmp_path / "demo_data").glob("*.jsonl"))
    assert other.read_text() == "keep me"  # only session files are removed


def test_demo_never_uses_adr_data_dir(clean_env, monkeypatch, tmp_path, map_file):
    real = tmp_path / "real"
    monkeypatch.setenv("ADR_DATA_DIR", str(real))
    monkeypatch.setenv("ADR_DEMO_DATA_DIR", str(tmp_path / "demo_data"))
    c = TestClient(create_app(mechanisms=None, pick="router", demo=True, demo_key=KEY,
                              map_path=map_file))
    c.post("/session/start", json={"assessment_id": "stub-quiz"})
    assert not real.exists()
    assert len(list((tmp_path / "demo_data").glob("*.jsonl"))) == 1


@pytest.mark.parametrize("bad", ["pilot_data", "pilot_data/demo", "dry_run_data"])
def test_demo_folder_inside_real_data_is_refused(clean_env, tmp_path, bad):
    with pytest.raises(ValueError, match="never touch real answers"):
        check_demo_dir(tmp_path / bad)


def test_demo_folder_equal_to_adr_data_dir_is_refused(clean_env, monkeypatch, tmp_path):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "x"))
    with pytest.raises(ValueError, match="own folder"):
        check_demo_dir(tmp_path / "x")


def test_demo_folder_inside_adr_data_dir_is_refused(clean_env, monkeypatch, tmp_path, map_file):
    real = tmp_path / "real"
    monkeypatch.setenv("ADR_DATA_DIR", str(real))
    with pytest.raises(ValueError, match="overlaps ADR_DATA_DIR"):
        check_demo_dir(real / "demo")
    with pytest.raises(ValueError, match="overlaps ADR_DATA_DIR"):
        create_app(mechanisms=None, demo=True, demo_key=KEY, data_dir=real / "demo",
                   map_path=map_file)


def test_demo_folder_around_adr_data_dir_is_refused(clean_env, monkeypatch, tmp_path, map_file):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "demo_data" / "real"))
    with pytest.raises(ValueError, match="overlaps ADR_DATA_DIR"):
        check_demo_dir(tmp_path / "demo_data")
    with pytest.raises(ValueError, match="overlaps ADR_DATA_DIR"):
        create_app(mechanisms=None, demo=True, demo_key=KEY, data_dir=tmp_path / "demo_data",
                   map_path=map_file)


def test_a_separate_folder_next_to_adr_data_dir_is_fine(clean_env, monkeypatch, tmp_path):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "real"))
    assert check_demo_dir(tmp_path / "real_demo") == (tmp_path / "real_demo").resolve()


SID = "0" * 32  # looks like a session id, so only the folder keeps it safe


def test_reset_never_deletes_outside_demo_data(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    demo = tmp_path / "demo_data"
    outside = [tmp_path / f"{SID}.jsonl", tmp_path / "real" / f"{SID}.jsonl",
               demo / "sub" / f"{SID}.jsonl"]  # a subfolder is not the demo folder either
    for f in outside:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("keep me")
    c.post("/session/start", json={"assessment_id": "stub-quiz"})
    r = c.post("/presenter/api/reset", headers=H).json()
    assert r["files_removed"] == 1
    assert not list(demo.glob("*.jsonl"))
    assert all(f.read_text() == "keep me" for f in outside)


def test_reset_refuses_if_adr_data_dir_now_overlaps(clean_env, monkeypatch, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    c.post("/session/start", json={"assessment_id": "stub-quiz"})
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "demo_data"))  # set after start-up
    assert c.post("/presenter/api/reset", headers=H).status_code == 409
    assert len(list((tmp_path / "demo_data").glob("*.jsonl"))) == 1  # nothing deleted
    assert len(c.get("/presenter/api/sessions", headers=H).json()["sessions"]) == 1


def test_demo_with_pilot_is_refused(clean_env, tmp_path):
    with pytest.raises(ValueError, match="ADR_DEMO=1 with ADR_PILOT=1"):
        create_app(mechanisms=None, demo=True, pilot=True, data_dir=tmp_path / "d")


def test_demo_with_debug_state_is_refused(clean_env, monkeypatch, tmp_path, map_file):
    # A leftover ADR_DEBUG_STATE=1 would open GET /session/{id} on the respondent side.
    monkeypatch.setenv("ADR_DEBUG_STATE", "1")
    with pytest.raises(ValueError, match="ADR_DEBUG_STATE"):
        create_app(mechanisms=None, demo=True, demo_key=KEY, data_dir=tmp_path / "d",
                   map_path=map_file)


@pytest.mark.parametrize("name", ["pilot_data", "dry_run_data"])
def test_demo_folder_around_protected_folders_is_refused(clean_env, monkeypatch, name):
    # The other direction: a folder that contains the repo's pilot_data/ or dry_run_data/,
    # such as the repo root or its parent.
    import server.app as app_mod

    monkeypatch.setattr(app_mod, "PROTECTED_DIRS", (name,))
    for around in (app_mod.ROOT, app_mod.ROOT.parent):
        with pytest.raises(ValueError, match=f"contains {name}/"):
            check_demo_dir(around)


def test_panel_labels_a_synthetic_map(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    assert "SYNTHETIC map: invented numbers" in c.get("/presenter.html").text
    assert 'id="synthetic"' in c.get("/presenter.html").text
    assert "/synthetic/i" in c.get("/presenter.js").text


def test_demo_from_environment(clean_env, monkeypatch, tmp_path, map_file):
    monkeypatch.setenv("ADR_DEMO", "1")
    monkeypatch.setenv("ADR_DEMO_KEY", KEY)
    monkeypatch.setenv("ADR_DEMO_DATA_DIR", str(tmp_path / "demo_data"))
    monkeypatch.setenv("ADR_MAP", str(map_file))
    monkeypatch.setenv("ADR_PICK", "router")
    c = TestClient(create_app(mechanisms=None))
    c.post("/session/start", json={"assessment_id": "stub-quiz"})
    assert len(c.get("/presenter/api/sessions", headers=H).json()["sessions"]) == 1


# ------------------------------------------------ dry-run fixes (decision history, final state)
FAST = {"time_on_item_ms": 1, "keystroke_count": 20}      # behaviour: too_fast
NORMAL = {"time_on_item_ms": 9000, "keystroke_count": 20}  # behaviour: normal


def answer(c, step, tel, text="I think so."):
    item = step["item"]
    kind = item["item_type"]
    ans = (0 if kind in ("mcq", "likert") else list(range(len(item["options"])))
           if kind == "ranking" else 3 if kind == "numeric" else text)
    return c.post(f"/session/{step['session_id']}/respond",
                  json={"token": item["token"], "answer": ans, "telemetry": tel})


def test_cleared_then_reopened_shows_in_the_history(clean_env, tmp_path, map_file):
    """Dry run, screenshot 14: under clear_policy "reopen" a too-fast last answer lifts a
    cleared session back above the clear line. The panel must show that, not just "active"."""
    c = demo_client(tmp_path, map_file)
    step = c.post("/session/start", json={"assessment_id": "stub-survey"}).json()
    sid = step["session_id"]
    for tel in (FAST, NORMAL, NORMAL, NORMAL, FAST):
        step = answer(c, step, tel).json()
    assert step["finished"]
    d = c.get(f"/presenter/api/session/{sid}", headers=H).json()
    assert d["status"] == "active"  # the router's policy is unchanged
    assert [(t["from"], t["to"]) for t in d["timeline"]] == [("active", "cleared"),
                                                             ("cleared", "active")]
    cleared_q, reopened_q = (t["question"] for t in d["timeline"])
    assert cleared_q < reopened_q == 5
    assert d["steps"][-1]["status"] == "active"
    assert any(s["status"] == "cleared" for s in d["steps"])
    # Finished between the lines: a final state, not "collecting evidence".
    assert d["finished"] and d["final"] == "undecided"
    listed = c.get("/presenter/api/sessions", headers=H).json()["sessions"][0]
    assert listed["final"] == "undecided"


def test_paused_session_has_final_review_and_history(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    step = c.post("/session/start", json={"assessment_id": "stub-survey"}).json()
    sid = step["session_id"]
    d = c.get(f"/presenter/api/session/{sid}", headers=H).json()
    assert d["final"] is None and d["timeline"] == []
    pasted = {"time_on_item_ms": 9000, "keystroke_count": 0, "paste_events": 1,
              "pasted_chars": 200}
    while not step["finished"]:  # copy the whole question, hidden line too, as an AI user does
        aux = step["item"]["aux"]
        text = step["item"]["stem"] + " " + (aux["text"] if aux else "") + " Done, pasted."
        step = answer(c, step, pasted, text=text).json()
    d = c.get(f"/presenter/api/session/{sid}", headers=H).json()
    assert d["status"] == "review" and d["final"] == "review"
    assert d["timeline"][-1]["to"] == "review"
    assert d["steps"][-1]["status"] == "review"


def test_open_page_after_reset_gets_a_friendly_message(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    step = c.post("/session/start", json={"assessment_id": "stub-survey"}).json()
    c.post("/presenter/api/reset", headers=H)
    r = answer(c, step, NORMAL)
    assert r.status_code == 404
    assert r.json()["detail"] == DEMO_GONE
    assert "reload" in DEMO_GONE.lower()


def test_outside_demo_unknown_session_is_unchanged(clean_env):
    c = TestClient(create_app(mechanisms=None))
    r = c.post("/session/" + "0" * 32 + "/respond",
               json={"token": "x", "answer": "a", "telemetry": NORMAL})
    assert r.status_code == 404 and r.json()["detail"] == "unknown session"


def test_escalate_line_is_sent_between_clear_and_pause(clean_env, tmp_path, map_file):
    c = demo_client(tmp_path, map_file)
    t = c.get("/presenter/api/sessions", headers=H).json()["thresholds"]
    assert t["clear"] < 0 < t["escalate"] < t["review"]


def test_demo_port_for_the_startup_line(clean_env, monkeypatch):
    monkeypatch.setattr("sys.argv", ["uvicorn", "server.app:app", "--port", "8123"])
    assert _demo_port() == 8123
    monkeypatch.setattr("sys.argv", ["uvicorn", "server.app:app", "--port=8124"])
    assert _demo_port() == 8124
    monkeypatch.setenv("ADR_DEMO_PORT", "8125")
    assert _demo_port() == 8125
    monkeypatch.delenv("ADR_DEMO_PORT")
    monkeypatch.setattr("sys.argv", ["uvicorn", "server.app:app"])
    assert _demo_port() == 8000


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("name,explicit", [("run_demo.sh", 'if [ -n "${ADR_MAP:-}" ]'),
                                           ("run_demo.ps1", "if ($Map) {")])
def test_demo_scripts_prefer_explicit_then_frozen_then_synthetic(name, explicit):
    """D2 (#68): an explicit map wins, then the frozen refit map if present, then the synthetic
    fallback (built if missing); the script prints which one it chose."""
    text = (SCRIPTS / name).read_text(encoding="utf-8")
    frozen = text.index("demo_frozen.json")
    synthetic = text.index("demo_synthetic.json", frozen)
    assert text.index(explicit) < text.index("frozen refit map") < text.index("SYNTHETIC fallback")
    assert frozen < synthetic < text.index("make_demo_map.py --output")
    assert "make_demo_map.py --output" in text.split("SYNTHETIC fallback", 1)[1]
    assert text.count("make_demo_map.py") == 1  # the synthetic map is only built in the fallback
    assert any(f"Map: ${m} (${c})" in text for m, c in [("ADR_MAP", "MAP_CHOICE"), ("Map", "mapChoice")])


def _shell(name):
    """The shell that runs this launcher, or None. On Windows, skip System32's bash (WSL)."""
    names = ["bash"] if name.endswith(".sh") else ["pwsh", "powershell"]
    for n in names:
        found = shutil.which(n)
        if found and not (n == "bash" and "system32" in found.lower()):
            return found
    if name.endswith(".ps1") and os.name == "nt":
        ps = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell",
                  "v1.0", "powershell.exe")
        if ps.exists():
            return str(ps)
    return None


def _run_launcher(name, missing, via_env):
    shell = _shell(name)
    if shell is None:
        pytest.skip(f"no shell to run {name}")
    script = str(SCRIPTS / name)
    env = {k: v for k, v in os.environ.items() if k not in ("ADR_MAP", "ADR_DEMO_KEY")}
    if name.endswith(".sh"):
        cmd = [shell, script]
        if via_env:
            env["ADR_MAP"] = missing.as_posix()
        else:
            cmd += ["--map", missing.as_posix()]
    else:
        cmd = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, "-Map", str(missing)]
    return subprocess.run(cmd, check=False, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("name,via_env", [("run_demo.sh", False), ("run_demo.sh", True),
                                          ("run_demo.ps1", False)])
def test_demo_scripts_refuse_a_missing_explicit_map(tmp_path, name, via_env):
    """#68 review: a map given explicitly that does not exist stops the launcher. It must not
    build synthetic numbers under the name given, and must not start the server."""
    missing = tmp_path / "real_map_not_built.json"
    run = _run_launcher(name, missing, via_env)
    assert run.returncode != 0
    assert "Map file not found" in run.stderr
    assert not missing.exists()
    assert "Presenter panel" not in run.stdout


@pytest.mark.parametrize("name,explicit", [("run_demo.sh", 'if [ -n "${ADR_ITEMS:-}" ]'),
                                           ("run_demo.ps1", "if ($Items) {")])
def test_demo_scripts_prefer_explicit_then_pilot_bank_then_stub(name, explicit):
    """Saturday demo: an explicit bank wins, then the pilot bank's questions if present (no
    participant responses), then the stub bank; the script prints which one it chose."""
    text = (SCRIPTS / name).read_text(encoding="utf-8")
    pilot = "PILOT_BANK=server/pilot_items.json" if name.endswith(".sh") else '$pilotBank = "server\\pilot_items.json"'
    assert text.index(pilot) < text.index(explicit) < text.index("pilot bank questions") < text.index("stub bank (")
    assert any(f"Questions: ${b} (${c})" in text
               for b, c in [("ADR_ITEMS", "BANK_CHOICE"), ("Items", "bankChoice")])
    assert "pilot_data" not in text


def test_presenter_panel_labels_the_live_page_a_prototype():
    html = (Path(__file__).resolve().parents[1] / "server/presenter/presenter.html").read_text()
    assert ("Prototype: scores decoy + canary + behaviour only, textbook threshold (A = 4.55). "
            "Evaluated results: see replay.") in html
    js = (Path(__file__).resolve().parents[1] / "server/presenter/presenter.js").read_text()
    # the version shown when the server runs another pause line names the same mechanisms
    assert "Prototype: scores decoy + canary + behaviour only, pause line ${thresholds.review}" in js
