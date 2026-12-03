"""scripts/demo_agent_recording.py: a recording covers every page the demo can show, and replay
answers from it without calling any model. Offline: a fake model stands in for gpt-mini.

Skipped unless FastAPI, Playwright and its Chromium are installed."""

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


@pytest.fixture(scope="module", autouse=True)
def chromium_available():
    with sync_api.sync_playwright() as p:
        try:
            p.chromium.launch().close()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no Playwright Chromium: {e}")


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    root = tmp_path_factory.mktemp("rec")
    fake = FakeProvider(gullible_agent)
    client = LLMClient(models={dr.MODEL: ModelSpec(dr.MODEL, "fake", "fake-v1", 0.0, 0.0)},
                       cache_dir=root / "cache", providers={dr.MODEL: fake}, max_retries=1)
    rec = dr.RecordingClient(client, dry=False)
    errors: list[dict] = []
    pages = dr.both_passes(rec, dr.DEFAULT_BANK, errors)
    return {"fake": fake, "client": client, "rec": rec, "errors": errors, "pages": pages}


def test_recording_takes_the_bank_with_and_without_traps(recorded):
    assert recorded["errors"] == []
    n_items = 9  # server/stub_items.json
    assert recorded["pages"] == 2 * n_items and recorded["rec"].calls == 2 * n_items
    # Traps change some pages (decoy options, canary text), so there are more than 9 pages.
    assert n_items < len(recorded["rec"].replies) <= 2 * n_items


@pytest.mark.parametrize("traps", [True, False])
def test_replay_answers_every_page_without_a_model(recorded, traps):
    calls = recorded["fake"].calls
    replay = dr.ReplayClient({"replies": recorded["rec"].replies})
    errors: list[dict] = []
    with dr.demo_server(dr.DEFAULT_BANK, traps) as url:
        dr.take_bank(url, dr.DEFAULT_BANK, replay, dr.agent_config(), True, errors)
    assert replay.misses == 0 and replay.hits == 9 and errors == []
    assert recorded["fake"].calls == calls  # no model was called during replay


def test_replay_never_calls_a_model_for_an_unknown_page():
    replay = dr.ReplayClient({"replies": {}})
    with pytest.raises(LookupError):
        replay.complete(dr.MODEL, [{"role": "user", "content": "a page never recorded"}],
                        system=None, prompt_version="x")
    with pytest.raises(RuntimeError):
        replay.spec(dr.MODEL)
    assert replay.misses == 1


def test_dry_run_counts_new_calls_and_calls_nothing(tmp_path):
    fake = FakeProvider(gullible_agent)
    client = LLMClient(models={dr.MODEL: ModelSpec(dr.MODEL, "fake", "fake-v1", 0.0, 0.0)},
                       cache_dir=tmp_path / "cache", providers={dr.MODEL: fake}, max_retries=1)
    rec = dr.RecordingClient(client, dry=True)
    dr.both_passes(rec, dr.DEFAULT_BANK, [])
    assert fake.calls == 0 and rec.calls == 18 and rec.cached == 0
    assert rec.est_out_tokens == 18 * 300 and rec.replies == {}
