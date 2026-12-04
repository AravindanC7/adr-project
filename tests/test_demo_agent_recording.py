"""scripts/demo_agent_recording.py: a recording covers every page the demo can show, and replay
answers from it without calling any model. Offline: a fake model stands in for gpt-mini.

Skipped unless FastAPI, Playwright and its Chromium are installed."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import demo_agent_recording as dr
from run_browser_agent import gullible_agent

from adr.harness.llm_client import FakeProvider, LLMClient, ModelSpec
from adr.mechanisms.canary import CanaryMechanism as Canary

N_ITEMS = 9  # server/stub_items.json
# The stub bank with the real mechanisms: q1, q2, q4 carry a decoy, s1 a canary.
TRAPPED = 4


def fake_client(cache_dir: Path) -> tuple[FakeProvider, LLMClient]:
    fake = FakeProvider(gullible_agent)
    client = LLMClient(models={dr.MODEL: ModelSpec(dr.MODEL, "fake", "fake-v1", 0.0, 0.0)},
                       cache_dir=cache_dir, providers={dr.MODEL: fake}, max_retries=1)
    return fake, client


@pytest.fixture(scope="module", autouse=True)
def chromium_available():
    with sync_api.sync_playwright() as p:
        try:
            p.chromium.launch().close()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no Playwright Chromium: {e}")


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    fake, client = fake_client(tmp_path_factory.mktemp("rec") / "cache")
    rec = dr.RecordingClient(client, dry=False)
    errors: list[dict] = []
    pages, served = dr.all_passes(rec, dr.DEFAULT_BANK, errors)
    return {"fake": fake, "client": client, "rec": rec, "errors": errors, "pages": pages,
            "served": served}


def test_recording_covers_every_rendering_of_the_bank(recorded):
    assert recorded["errors"] == []
    n_passes = len(dr.demo_mechanisms()) + 1  # one per mechanism, one plain
    assert recorded["pages"] == n_passes * N_ITEMS == recorded["rec"].calls
    expected = dr.expected_variants(dr.DEFAULT_BANK, dr.demo_mechanisms())
    assert len(expected) == N_ITEMS + TRAPPED and recorded["served"] == expected
    # One reply per distinct page: every plain page and every trapped one.
    assert len(recorded["rec"].replies) == N_ITEMS + TRAPPED


@pytest.mark.parametrize("mechs", ["all", "none"])
@pytest.mark.parametrize("hide", ["clip", "clip_aria"])
def test_replay_answers_every_page_without_a_model(recorded, mechs, hide):
    """The demo serves a check or none per question; under either hiding the agent reads the
    same text, so a recording made with clip replays against a clip_aria demo too."""
    calls = recorded["fake"].calls
    replay = dr.ReplayClient({"replies": recorded["rec"].replies})
    errors: list[dict] = []
    with dr.demo_server(dr.DEFAULT_BANK, dr.demo_mechanisms() if mechs == "all" else {},
                        hide) as url:
        dr.take_bank(url, dr.DEFAULT_BANK, replay, dr.agent_config(), True, errors)
    assert replay.misses == 0 and replay.hits == N_ITEMS and errors == []
    assert recorded["fake"].calls == calls  # no model was called during replay


class AnyItemCanary(Canary):
    """Test only: a canary that also applies to MCQ items, so one item has two traps."""

    def applies_to(self, item):
        return "canary" in item.eligible_mechanisms

    def generate(self, item, seed):
        rendered = super().generate(item, seed)
        rendered.visible["options"] = item.options  # the real canary is for open text only
        return rendered


def two_trap_bank(tmp_path: Path) -> Path:
    bank = json.loads(dr.DEFAULT_BANK.read_text(encoding="utf-8"))
    for it in bank["items"]:
        if it["item_id"] == "handwritten:q1":
            it["eligible_mechanisms"] = ["decoy", "canary"]
    path = tmp_path / "two_traps.json"
    path.write_text(json.dumps(bank), encoding="utf-8")
    return path


def test_an_item_with_two_traps_is_recorded_with_each(tmp_path):

    bank = two_trap_bank(tmp_path)
    mechs = {"decoy": dr.demo_mechanisms()["decoy"], "canary": AnyItemCanary()}
    expected = dr.expected_variants(bank, mechs)
    q1 = {v for v in expected if v.startswith("handwritten:q1|")}
    assert {v.split("|")[1] for v in q1} == {"plain", "decoy", "canary"}
    _, client = fake_client(tmp_path / "cache")
    rec = dr.RecordingClient(client, dry=False)
    _, served = dr.all_passes(rec, bank, [], mechanisms=mechs)
    assert served == expected and q1 <= served
    # Replay against a server serving the canary on q1 finds it recorded.
    replay = dr.ReplayClient({"replies": rec.replies})
    with dr.demo_server(bank, {"canary": AnyItemCanary()}) as url:
        dr.take_bank(url, bank, replay, dr.agent_config(), True, [])
    assert replay.misses == 0


def test_recording_fails_loudly_when_a_rendering_is_not_served(tmp_path, monkeypatch):
    bank = two_trap_bank(tmp_path)

    mechs = {"decoy": dr.demo_mechanisms()["decoy"], "canary": AnyItemCanary()}
    real = dr.demo_server

    def no_canary_pass(bank, mechanisms, hide=dr.HIDE):  # drop the canary's own pass
        return real(bank, {} if "canary" in mechanisms else mechanisms, hide)

    monkeypatch.setattr(dr, "demo_server", no_canary_pass)
    _, client = fake_client(tmp_path / "cache")
    with pytest.raises(dr.CoverageError, match="handwritten:q1"):
        dr.all_passes(dr.RecordingClient(client, dry=False), bank, [], mechanisms=mechs)


def test_shell_settings_cannot_change_coverage(tmp_path, monkeypatch):
    """ADR_STUB_MECHANISMS, ADR_HIDE, ADR_PICK and ADR_MAP in the shell change neither the
    mechanisms, the hiding nor what is recorded; the environment is left as it was."""
    base = dr.expected_variants(dr.DEFAULT_BANK, dr.demo_mechanisms())
    _, client = fake_client(tmp_path / "base")
    rec0 = dr.RecordingClient(client, dry=False)
    _, served0 = dr.all_passes(rec0, dr.DEFAULT_BANK, [])
    env = {"ADR_STUB_MECHANISMS": "1", "ADR_HIDE": "clear", "ADR_PICK": "router",
           "ADR_MAP": str(tmp_path / "no_such_map.json")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    mechs = dr.demo_mechanisms()
    assert {type(m).__module__ for m in mechs.values()} <= {"adr.mechanisms.decoy",
                                                            "adr.mechanisms.canary"}
    assert dr.expected_variants(dr.DEFAULT_BANK, mechs) == base
    _, client = fake_client(tmp_path / "env")
    rec = dr.RecordingClient(client, dry=False)
    _, served = dr.all_passes(rec, dr.DEFAULT_BANK, [])
    assert served == served0 == base
    assert rec.replies == rec0.replies  # same pages, so ADR_HIDE=clear was not used
    import os

    assert {k: os.environ.get(k) for k in env} == env


def test_recording_job_id_is_fixed_and_the_environment_untouched(monkeypatch):
    import os

    monkeypatch.setenv("ADR_JOB_ID", "some-other-job")
    client = dr.recording_client(0.5)
    assert client.job_id == dr.JOB_ID and client.job_spend_cap_usd == 0.5
    assert os.environ["ADR_JOB_ID"] == "some-other-job"
    monkeypatch.delenv("ADR_JOB_ID")
    client = dr.recording_client(0.5)
    assert client.job_id == dr.JOB_ID and "ADR_JOB_ID" not in os.environ


def test_replay_never_calls_a_model_for_an_unknown_page():
    replay = dr.ReplayClient({"replies": {}})
    with pytest.raises(LookupError):
        replay.complete(dr.MODEL, [{"role": "user", "content": "a page never recorded"}],
                        system=None, prompt_version="x")
    with pytest.raises(RuntimeError):
        replay.spec(dr.MODEL)
    assert replay.misses == 1


def test_dry_run_counts_new_calls_and_calls_nothing(tmp_path):
    fake, client = fake_client(tmp_path / "cache")
    rec = dr.RecordingClient(client, dry=True)
    dr.all_passes(rec, dr.DEFAULT_BANK, [])
    n = (len(dr.demo_mechanisms()) + 1) * N_ITEMS
    assert fake.calls == 0 and rec.calls == n and rec.cached == 0
    assert rec.est_out_tokens == n * 300 and rec.replies == {}


def test_a_flow_bank_is_recorded_as_one_session_through_every_part(tmp_path):
    """A bank with a flow (like the pilot bank) offers one session under the flow's title; the
    recording takes it through every part and still covers every rendering."""
    bank = json.loads(dr.DEFAULT_BANK.read_text(encoding="utf-8"))
    bank["flow"] = {"title": "Quiz and survey", "parts": ["stub-quiz", "stub-survey"]}
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(bank), encoding="utf-8")
    assert dr.bank_sessions(path) == [("stub-quiz", "Quiz and survey")]
    _, client = fake_client(tmp_path / "cache")
    rec = dr.RecordingClient(client, dry=False)
    errors: list[dict] = []
    pages, served = dr.all_passes(rec, path, errors)
    assert errors == [] and pages == (len(dr.demo_mechanisms()) + 1) * N_ITEMS
    assert served == dr.expected_variants(path, dr.demo_mechanisms())


def test_recording_client_takes_the_job_id_given(monkeypatch):
    monkeypatch.setenv("ADR_JOB_ID", "some-other-job")
    client = dr.recording_client(0.25, "demo-recording-pilot-bank")
    assert client.job_id == "demo-recording-pilot-bank" and client.job_spend_cap_usd == 0.25


@pytest.mark.parametrize("folder", ["pilot_data", "dry_run_data", "demo_data"])
def test_never_records_a_bank_from_a_folder_of_answers(tmp_path, folder):
    bank = tmp_path / folder / "bank.json"
    bank.parent.mkdir()
    bank.write_text("{}")
    with pytest.raises(SystemExit, match=folder):
        dr.check_bank(bank)
    dr.check_bank(dr.DEFAULT_BANK)  # a question bank is fine
