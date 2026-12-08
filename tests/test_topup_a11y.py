"""The claude-haiku a11y top-up opt-in (plan amendment 7): scripts/browser_unseen_mode.py
attack --topup-a11y starts the three runs the first job left, under their own job id and cap,
and nothing else; the normal path is unchanged."""

import importlib.util
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

TOPUP_JOB = "ba-unseen-mode-claude-haiku-a11y-topup"
THREE = {"ba-um-L0-a11y-quiz-mmlu-200-claude-haiku-s20",
         "ba-um-L2-a11y-quiz-arc-200-claude-haiku-s20",
         "ba-um-L2-a11y-quiz-mmlu-200-claude-haiku-s20"}


def _driver():
    spec = importlib.util.spec_from_file_location(
        "browser_unseen_mode", Path(__file__).resolve().parents[1] / "scripts/browser_unseen_mode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(**kw):
    base = {"fake": False, "samples": 20, "groups": None, "banks": None, "dry_run": False,
            "model": "claude-haiku", "parallel": False, "topup_a11y": True}
    base.update(kw)
    return type("A", (), base)()


@pytest.fixture
def d(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for k in ("ADR_JOB_ID", "ADR_JOB_SPEND_CAP_USD"):
        monkeypatch.delenv(k, raising=False)
    mod = _driver()
    monkeypatch.setattr(mod, "done_already", lambda rid, samples: False)
    return mod


def _dry_run_ids(d, capsys, **kw):
    assert d.cmd_attack(_args(dry_run=True, **kw)) == 0
    return {line.split("--run-id ")[1].split()[0] for line in capsys.readouterr().out.splitlines()
            if line.startswith("DRY: ")}


# ---------------------------------------------------------------- the normal path is unchanged
@pytest.mark.parametrize("model", ["claude-haiku", "gpt-mini"])
def test_without_the_flag_the_topup_job_id_is_refused(d, monkeypatch, capsys, model):
    monkeypatch.setenv("ADR_JOB_ID", TOPUP_JOB)
    monkeypatch.setenv("ADR_JOB_SPEND_CAP_USD", "6.50")
    assert d.cmd_attack(_args(topup_a11y=False, model=model)) == 1
    assert f"STOP: paid runs need ADR_JOB_ID={d.MODELS[model]['job']}" in capsys.readouterr().out


def test_without_the_flag_a_dry_run_still_lists_every_group(d, capsys):
    ids = _dry_run_ids(d, capsys, topup_a11y=False)
    assert len(ids) == 28 and THREE < ids


# ---------------------------------------------------------------- the flag: exactly three runs
def test_the_flag_lists_exactly_the_three_runs(d, capsys):
    assert _dry_run_ids(d, capsys) == THREE


def test_the_flag_never_lists_the_finished_l0_a11y_arc_run(d, capsys):
    ids = _dry_run_ids(d, capsys, groups=["L0-a11y"], banks=["quiz-arc-200"])
    assert ids == set()  # L0-a11y quiz-arc-200 passed on 2026-12-07; it is not a top-up run


@pytest.mark.parametrize("kw, why", [
    ({"groups": ["L0-a11y", "L2-a11y", "L2"]}, "runs only groups"),
    ({"groups": ["L0-a11y-cliparia"]}, "runs only groups"),
    ({"banks": ["quiz-mmlu-200", "survey-gss"]}, "runs only banks"),
    ({"model": "gpt-mini"}, "is for claude-haiku only"),
    ({"samples": 2}, "samples 0-19 only"),
    ({"fake": True}, "no fake mode"),
])
def test_an_extra_run_model_or_setting_is_refused(d, capsys, kw, why):
    assert d.cmd_attack(_args(dry_run=True, **kw)) == 1
    assert why in capsys.readouterr().out


@pytest.mark.parametrize("job, cap", [
    ("ba-unseen-mode-claude-haiku", "6.50"),        # the first job's id: refused
    (TOPUP_JOB, "9.80"),                            # another cap: refused
    (TOPUP_JOB, None),
    (None, "6.50"),
])
def test_the_flag_needs_its_own_job_id_and_cap(d, monkeypatch, capsys, job, cap):
    for k, v in (("ADR_JOB_ID", job), ("ADR_JOB_SPEND_CAP_USD", cap)):
        if v is not None:
            monkeypatch.setenv(k, v)
    assert d.cmd_attack(_args()) == 1
    assert f"--topup-a11y needs ADR_JOB_ID={TOPUP_JOB} and ADR_JOB_SPEND_CAP_USD=6.50" in \
        capsys.readouterr().out


def test_a_paid_topup_starts_the_two_bank_chains_in_parallel(d, monkeypatch, tmp_path):
    monkeypatch.setenv("ADR_JOB_ID", TOPUP_JOB)
    monkeypatch.setenv("ADR_JOB_SPEND_CAP_USD", "6.50")
    banks = tmp_path / "banks"
    banks.mkdir()
    for b in ("quiz-arc-200", "quiz-mmlu-200"):
        (banks / f"{b}.json").write_text(json.dumps({"assessments": [{"id": b}]}), encoding="utf-8")
    monkeypatch.setattr(d, "SERVER_BANKS", banks)
    seen = []
    monkeypatch.setattr(d, "bank_chain", lambda bank, hide, a: seen.append((bank, hide)) or None)
    assert d.cmd_attack(_args(parallel=True)) == 0
    assert sorted(seen) == [("quiz-arc-200", "clip"), ("quiz-mmlu-200", "clip")]


# ---------------------------------------------------------------- watch: the first resumed session
def _cache_entry(cache, i, sample, system=None, version="ba-v1+a11y", when=None):
    sub = cache / f"{i:02x}"
    sub.mkdir(parents=True, exist_ok=True)
    f = sub / f"{i:064x}.json"
    f.write_text(json.dumps({
        "model": "claude-haiku",
        "request": {"system": system, "prompt_version": version, "sample_idx": sample},
        "created_at": (when or datetime.now(timezone.utc)).isoformat()}), encoding="utf-8")
    if when is not None:
        t = when.timestamp()
        os.utime(f, (t, t))


def test_watch_counts_paid_l0_a11y_calls_per_sample_and_stops_on_the_first_resumed_one(d, tmp_path):
    cache = tmp_path / "cache"
    since = datetime.now(timezone.utc)
    time.sleep(0.01)
    old = datetime(2026, 12, 5, tzinfo=timezone.utc)
    for i in range(30):
        _cache_entry(cache, 1000 + i, 0, when=old)                  # before the start: ignored
    for i in range(10):
        _cache_entry(cache, 2000 + i, 0, system="L2 prompt")          # L2-a11y: ignored
    for i in range(5):
        _cache_entry(cache, 3000 + i, 12)                             # a new sample: counted
    (cache / "_spend_ledger.jsonl").write_text(
        json.dumps({"job": TOPUP_JOB, "usd": 0.81}) + "\n"
        + json.dumps({"job": "ba-unseen-mode-claude-haiku", "usd": 9.8}) + "\n", encoding="utf-8")
    w = d.topup_watch(cache, since.isoformat())
    assert w["l0_a11y_paid_by_sample"] == {12: 5} and w["paid_first_resumed"] == 0
    assert w["job_spend_usd"] == 0.81 and w["job_paid_calls"] == 1 and not w["stop"]
    for i in range(21):
        _cache_entry(cache, 4000 + i, 0)                              # sample 0 paid again
    w = d.topup_watch(cache, since.isoformat())
    assert w["paid_first_resumed"] == 21 and w["stop"]
