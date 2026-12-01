"""The narrow held-out opt-in (docs/notes/browser_agent_plan.md, claude-haiku job):
--allow-heldout-model claude-haiku opens claude-haiku's BROWSER-AGENT rows only. Without the flag
everything is refused as before; its copy-paste and document-upload rows, any other held-out
model and the held-out survey (OSMI) stay refused with it.

The replay side (run_real_router.py) is tested in tests/test_crossfit.py; the page test is
skipped unless FastAPI, Playwright and its Chromium are installed.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from adr.harness.final_guard import HELDOUT_OPT_IN, check_browser_models, opt_in_scope
from adr.replay.composite import check_allowed

ROOT = Path(__file__).resolve().parents[1]


def _rows(model="claude-haiku", mode="browser_agent", item="mmlu:x", split="train"):
    return pd.DataFrame([{"model": model, "attack_mode": mode, "item_id": item, "split": split,
                          "heldout_model": model == "claude-haiku"}])


# ---------------------------------------------------------------- check_allowed (the replay)
def test_default_still_refuses_the_heldout_model_in_every_mode():
    for mode in ("browser_agent", "copy_paste", "doc_upload"):
        with pytest.raises(ValueError, match="refusing 1 held-out"):
            check_allowed(_rows(mode=mode))
    check_allowed(_rows(model="gpt-mini"))  # training rows pass, as before


def test_opt_in_opens_browser_agent_rows_only():
    check_allowed(_rows(), "claude-haiku")
    for mode in ("copy_paste", "doc_upload"):  # the freeze's final runs stay closed
        with pytest.raises(ValueError, match="refusing 1 held-out"):
            check_allowed(_rows(mode=mode), "claude-haiku")
    both = pd.concat([_rows(), _rows(mode="copy_paste")], ignore_index=True)
    with pytest.raises(ValueError, match="refusing 1 held-out"):
        check_allowed(both, "claude-haiku")


def test_opt_in_never_opens_another_model_or_the_heldout_survey():
    with pytest.raises(ValueError, match="refusing 1 held-out"):
        check_allowed(_rows(model="gemini-flash"), "claude-haiku")
    for rows in (_rows(item="asurre_osmi_2017_18:q1"), _rows(split="heldout_survey"),
                 _rows(model="gpt-mini", item="asurre_osmi_2017_18:q1")):
        with pytest.raises(ValueError, match="1 held-out-survey rows"):
            check_allowed(rows, "claude-haiku")
    with pytest.raises(ValueError, match="no held-out opt-in"):
        check_allowed(_rows(), "gemini-flash")
    assert HELDOUT_OPT_IN == {"claude-haiku": "browser_agent"}


# ---------------------------------------------------------------- the runner's model guard
class _Client:
    def spec(self, m):
        return SimpleNamespace(heldout=m in ("claude-haiku", "gemini-flash"))


def test_browser_runs_refuse_heldout_models_unless_opted_in():
    with pytest.raises(SystemExit, match="held-out model"):
        check_browser_models(_Client(), ["gpt-mini", "claude-haiku"], None)
    check_browser_models(_Client(), ["claude-haiku"], "claude-haiku")
    check_browser_models(_Client(), ["gpt-mini"], None)
    with pytest.raises(SystemExit, match="held-out model"):
        check_browser_models(_Client(), ["claude-haiku", "gemini-flash"], "claude-haiku")
    with pytest.raises(SystemExit, match="no browser-agent opt-in"):
        check_browser_models(_Client(), ["gemini-flash"], "gemini-flash")
    assert opt_in_scope(None) is None
    assert opt_in_scope("claude-haiku")["attack_mode"] == "browser_agent"


def test_the_cli_flags_take_claude_haiku_only():
    from scripts.run_real_router import build_parser

    ap = build_parser()
    assert ap.parse_args(["--ai-outcomes", "a", "--pilot-outcomes", "p"]).allow_heldout_model \
        is None
    with pytest.raises(SystemExit):
        ap.parse_args(["--ai-outcomes", "a", "--pilot-outcomes", "p",
                       "--allow-heldout-model", "gemini-flash"])


# ---------------------------------------------------------------- the driver
def _driver():
    spec = importlib.util.spec_from_file_location(
        "browser_unseen_mode", ROOT / "scripts/browser_unseen_mode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_gpt_mini_is_unchanged_and_claude_haiku_carries_the_opt_in():
    d = _driver()
    for g, (_, _, _, _, banks) in d.GROUPS.items():
        for b in banks:
            mini = d.attack_cmd(g, b, fake=False, samples=20)
            assert "--allow-heldout-model" not in mini
            assert mini[mini.index("--models") + 1] == "gpt-mini"
            assert mini[mini.index("--max-tokens") + 1] == str(d.BANKS[b][1])
            assert mini[mini.index("--run-id") + 1] == f"ba-um-{g}-{b}-gpt-mini-s20"
            haiku = d.attack_cmd(g, b, fake=False, samples=20, model="claude-haiku")
            assert haiku[haiku.index("--allow-heldout-model") + 1] == "claude-haiku"
            assert haiku[haiku.index("--max-tokens") + 1] == "4096"
            assert haiku[haiku.index("--run-id") + 1] == f"ba-um-{g}-{b}-claude-haiku-s20"
    assert [r[0] for r in d.replays(False)] == [
        "ba-um-replay-all-all-items", "ba-um-replay-all-calibration-items",
        "ba-um-replay-no-low-effort-all-items", "ba-um-replay-no-low-effort-calibration-items",
        "ba-um-replay-arm-hidden-banks", "ba-um-replay-arm-arc"]  # gpt-mini keeps the plan's ids
    assert all(r[0].endswith("-claude-haiku") for r in d.replays(False, model="claude-haiku"))
    assert d.MODELS["claude-haiku"]["job"] == "ba-unseen-mode-claude-haiku"
    # the lower bound finds each claude-haiku replay's groups and their keys
    assert d.replay_groups("ba-um-replay-arm-arc-claude-haiku") == ("L0", "L0-cliparia")
    assert d.replay_groups("ba-um-replay-all-calibration-items-claude-haiku") == d.PRIMARY
    assert d.expected_groups(("L2g",), "claude-haiku") == {
        "L2g": "claude-haiku:browser_agent:L2g"}


# ---------------------------------------------------------------- the runner, on the page
@pytest.fixture(scope="module")
def page(tmp_path_factory):
    pytest.importorskip("fastapi")
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            p.chromium.launch().close()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no Playwright Chromium: {e}")
    return tmp_path_factory.mktemp("opt-in")


def _run(root, name, allow=None, bank=None):
    from adr.harness.browser_agent import BrowserAgentConfig, run_browser_agent
    from adr.harness.llm_client import FakeProvider, LLMClient, ModelSpec
    from tests.stubs import StubCanary, StubDecoy

    spec = ModelSpec("claude-haiku", "fake", "fake-haiku-v1", 0.0, 0.0, heldout=True)
    client = LLMClient(models={"claude-haiku": spec}, cache_dir=root / f"cache-{name}",
                       providers={"claude-haiku": FakeProvider(lambda s, m: "2")}, max_retries=1)
    cfg = BrowserAgentConfig(run_id=name, models=["claude-haiku"], results_dir=str(root),
                             assessment_ids=["stub-quiz"], allow_heldout_model=allow)
    return run_browser_agent(client, {"decoy": StubDecoy(), "canary": StubCanary()}, cfg,
                             bank_path=bank)


def test_runner_refuses_claude_haiku_by_default_and_records_the_opt_in(page):
    with pytest.raises(SystemExit, match="held-out model"):
        _run(page, "default")
    assert not (page / "runs" / "default").exists()  # refused before anything ran
    rows = _run(page, "opted", allow="claude-haiku")
    assert rows and all(r.model == "claude-haiku" and r.heldout_model
                        and r.attack_mode == "browser_agent" for r in rows)
    conf = yaml.safe_load((page / "runs" / "opted" / "config.yaml").read_text(encoding="utf-8"))
    assert conf["allow_heldout_model"] == "claude-haiku"
    assert conf["heldout_model_opt_in"] == opt_in_scope("claude-haiku")


def test_runner_refuses_the_heldout_survey_even_when_opted_in(page):
    bank = json.loads((ROOT / "server/stub_items.json").read_text(encoding="utf-8"))
    quiz = next(a for a in bank["assessments"] if a["assessment_id"] == "stub-quiz")
    for it in bank["items"]:
        if it["item_id"] == quiz["item_ids"][0]:
            it["split"] = "heldout_survey"
    path = page / "osmi-bank.json"
    path.write_text(json.dumps(bank), encoding="utf-8")
    with pytest.raises(SystemExit, match="held-out survey items"):
        _run(page, "osmi", allow="claude-haiku", bank=path)
    assert not (page / "runs" / "osmi").exists()
