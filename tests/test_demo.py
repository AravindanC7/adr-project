"""Live demo mode (ADR_DEMO=1, mentor request 3): presenter API, key, reset, and the demo folder.
The map is the SYNTHETIC demo map: invented numbers, tests only."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from scripts.make_demo_map import demo_map
from server.app import check_demo_dir, create_app

KEY = "test-key"
H = {"X-Presenter-Key": KEY}


@pytest.fixture
def map_file(tmp_path):
    return demo_map().save(tmp_path / "demo_synthetic.json")


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("ADR_DEMO", "ADR_DEMO_KEY", "ADR_DEMO_DATA_DIR", "ADR_DATA_DIR", "ADR_PILOT",
                "ADR_DEBUG_STATE", "ADR_MAP"):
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


def test_demo_from_environment(clean_env, monkeypatch, tmp_path, map_file):
    monkeypatch.setenv("ADR_DEMO", "1")
    monkeypatch.setenv("ADR_DEMO_KEY", KEY)
    monkeypatch.setenv("ADR_DEMO_DATA_DIR", str(tmp_path / "demo_data"))
    monkeypatch.setenv("ADR_MAP", str(map_file))
    monkeypatch.setenv("ADR_PICK", "router")
    c = TestClient(create_app(mechanisms=None))
    c.post("/session/start", json={"assessment_id": "stub-quiz"})
    assert len(c.get("/presenter/api/sessions", headers=H).json()["sessions"]) == 1
