"""Browser-agent unseen-mode run (docs/notes/browser_agent_plan.md): frozen variants, L2g,
session ids, refusal recording, passive style and the IPIP pair rule.

The page tests are skipped unless FastAPI, Playwright and its Chromium are installed; the
real-bank test is skipped unless the (gitignored) training banks are in data/processed/.
"""

import json
import os
from pathlib import Path

import pytest
import yaml

from adr.contracts import Item, OutcomeRow, RenderedItem, read_outcomes
from adr.harness.browser_agent import BrowserAgentConfig, _pair_rule
from adr.harness.frozen_variants import FrozenVariant, frozen_mechanisms
from adr.harness.prompts import (
    SYSTEM_BY_LEVEL,
    SYSTEM_VARIANTS,
    ba_prompt_version,
    build_browser_prompt,
)
from adr.harness.registry import get_mechanism
from adr.replay.composite import attacker_variant, sample_index

ROOT = Path(__file__).resolve().parents[1]
STUB_BANK = ROOT / "server" / "stub_items.json"
DATA_ROOT = Path(os.environ.get("ADR_DATA_ROOT", ROOT))  # a checkout that holds data/processed


def _stub_items() -> dict[str, Item]:
    raw = json.loads(STUB_BANK.read_text(encoding="utf-8"))
    return {it.item_id: it for it in (Item(**d) for d in raw["items"])}


def _write_variants(path: Path, variants: list[RenderedItem]) -> Path:
    path.write_text("".join(v.model_dump_json() + "\n" for v in variants), encoding="utf-8")
    return path


# ---------------------------------------------------------------- frozen variants
def test_the_server_serves_the_stored_decoys_and_canaries_exactly(tmp_path):
    pytest.importorskip("fastapi")
    from server.app import build_variants

    items = _stub_items()
    stored = []
    for name in ("decoy", "canary"):
        mech = get_mechanism(name)
        stored += [mech.generate(it, 29) for it in items.values()
                   if name in it.eligible_mechanisms and mech.applies_to(it)]
    assert stored
    mechs = frozen_mechanisms(_write_variants(tmp_path / "v.jsonl", stored))
    served = {v.variant_id: v for vs in build_variants(items, mechs).values() for v in vs
              if v.mechanism}
    assert served == {v.variant_id: v for v in stored}  # seed 29 kept, nothing regenerated
    # the server's own seed-0 variants differ for at least one item: the wrapper matters
    own = {v.item_id: v for vs in build_variants(items, {n: get_mechanism(n) for n in mechs})
           .values() for v in vs if v.mechanism}
    assert any(own[v.item_id] != v for v in stored)


def test_frozen_variant_scores_with_its_own_mechanism_and_applies_only_to_stored_items():
    items = _stub_items()
    decoy = get_mechanism("decoy")
    q1 = items["handwritten:q1"]
    v = decoy.generate(q1, 29)
    fv = FrozenVariant(decoy, {q1.item_id: v})
    assert fv.applies_to(q1) and not fv.applies_to(items["handwritten:q2"])
    assert fv.generate(q1, 0) is v and fv.name == "decoy" and fv.outcomes == decoy.outcomes
    with pytest.raises(ValueError, match="another mechanism"):
        FrozenVariant(get_mechanism("canary"), {q1.item_id: v})


BANKS = {  # bank -> variants file (relative to the checkout that holds the data)
    "quiz-arc-200": "data/processed/runs_v1/variants/quiz-arc-200.jsonl",
    "quiz-mmlu-200": "data/processed/runs_v1/variants/quiz-mmlu-200.jsonl",
    "survey-gss": "data/processed/archana-survey-written-v1/variants/survey-gss.jsonl",
    "survey-ipip": "data/processed/archana-survey-written-v1/variants/survey-ipip.jsonl",
    "assignment-asurre-train":
        "data/processed/archana-survey-written-v1/variants/assignment-asurre-train.jsonl",
}


@pytest.mark.parametrize("bank", sorted(BANKS))
def test_real_banks_serve_the_freeze_variants(bank):
    """On the real training banks (skipped without the data): every trap the server serves is
    the freeze's stored variant, and every item carries one."""
    pytest.importorskip("fastapi")
    from scripts.make_server_bank import server_bank
    from server.app import build_variants

    path = DATA_ROOT / BANKS[bank]
    if not path.exists():
        pytest.skip("training banks not in data/processed/ (gitignored; set ADR_DATA_ROOT)")
    cwd = Path.cwd()
    os.chdir(DATA_ROOT)
    try:
        raw = server_bank(bank)
    finally:
        os.chdir(cwd)
    items = {it.item_id: it for it in (Item(**d) for d in raw["items"])}
    mechs = frozen_mechanisms(path)
    stored = {v.variant_id: v for v in (RenderedItem.model_validate_json(x) for x in
              path.read_text(encoding="utf-8").splitlines() if x.strip())
              if v.mechanism and v.item_id in items}
    served = {v.variant_id: v for vs in build_variants(items, mechs).values() for v in vs
              if v.mechanism}
    assert served == stored
    assert {v.item_id for v in served.values()} == set(items)


# ---------------------------------------------------------------- L2g and groups
def test_l2_generic_browser_prompt_and_its_group():
    system, _ = build_browser_prompt("Q?", "mcq", "L2", variant="L2-generic")
    assert system == SYSTEM_VARIANTS["L2-generic"][2] != SYSTEM_BY_LEVEL["L2"]
    with pytest.raises(ValueError, match="not a system-prompt variant"):
        build_browser_prompt("Q?", "mcq", "L0", variant="L2-generic")
    assert ba_prompt_version(None, "text") == "ba-v1"
    assert attacker_variant("L2", ba_prompt_version("L2-generic", "text")) == "L2g"
    assert attacker_variant("L2", ba_prompt_version(None, "a11y")) == "L2+a11y"
    assert attacker_variant("L0", ba_prompt_version(None, "text")) == "L0"
    assert attacker_variant("L2", ba_prompt_version(None, "a11y", "clip_aria")) == "L2+a11y+clip-aria"
    assert attacker_variant("L0", ba_prompt_version(None, "text", "clip_aria")) == "L0+clip-aria"


def _driver():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "browser_unseen_mode", Path(__file__).resolve().parents[1] / "scripts/browser_unseen_mode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_driver_group_is_its_own_replay_group_and_passes_its_hiding_style():
    """Sessions that differ only in hiding style must never join into one composite session."""
    d = _driver()
    variants = {g: attacker_variant(lv, ba_prompt_version(v, obs, hide))
                for g, (lv, v, obs, hide, _) in d.GROUPS.items()}
    assert len(set(variants.values())) == len(variants), variants
    assert variants["L2-a11y"] == "L2+a11y" and variants["L2g"] == "L2g"
    for g, (_, _, obs, hide, banks) in d.GROUPS.items():
        for b in banks:
            cmd = d.attack_cmd(g, b, fake=True, samples=2)
            assert cmd[cmd.index("--hide") + 1] == hide
            assert cmd[cmd.index("--observe") + 1] == obs
            assert cmd[cmd.index("--first-sample") + 1] == "0"
    # text groups keep the freeze's / pilot's clip; the arm pairs clip with clip_aria per bank
    text_hides = {g: h for g, (_, _, o, h, _) in d.GROUPS.items() if o == "text"}
    assert text_hides == {"L0": "clip", "L2": "clip", "L2g": "clip", "L0-cliparia": "clip_aria"}
    for lv in ("L0", "L2"):
        assert d.GROUPS[f"{lv}-a11y"][4] == d.GROUPS[f"{lv}-a11y-cliparia"][4] == d.HIDDEN_TEXT
    assert len(d.eval_files(fake=False)) == 28
    # the replay pools every evaluation session: the primary replays get the text / clip groups only
    reps = d.replays(fake=False)
    assert len(reps) == 6
    for rid, _, _, files in reps[:4]:
        assert len(files) == 15 and all("-a11y" not in f and "cliparia" not in f for f in files), rid
    # the arm compares groups on matched banks only (review of #66)
    arm = {rid: files for rid, _, _, files in reps[4:]}
    hidden = arm["ba-um-replay-arm-hidden-banks"]
    assert len(hidden) == 21 and all(any(b in f for b in d.HIDDEN_TEXT) for f in hidden)
    assert "ba-um-L2-quiz-arc-200-gpt-mini-s20" in " ".join(hidden)
    assert not any("survey-" in f or "L0-cliparia" in f for f in hidden)
    assert sorted(arm["ba-um-replay-arm-arc"]) == sorted(
        f"results/outcomes/ba-um-{g}-quiz-arc-200-gpt-mini-s20.parquet" for g in ("L0", "L0-cliparia"))


def test_fully_refused_sessions_are_counted_per_group(tmp_path, monkeypatch):
    """A sample with no row in any of its group's banks makes no composite session; the driver
    counts it per group so the report can add it back as a miss (review of #66)."""
    import pandas as pd

    d = _driver()
    monkeypatch.chdir(tmp_path)
    Path("results/outcomes").mkdir(parents=True)
    for g, (_, _, _, _, banks) in d.GROUPS.items():
        for b in banks:
            rid = d.run_id(g, b, False, 3)
            # L2g sample 2 refused everything in every bank; L0 sample 1 only on survey-gss
            keep = [s for s in range(3) if not (g == "L2g" and s == 2)
                    and not (g == "L0" and s == 1 and b != "survey-gss")]
            pd.DataFrame({"session_id": [f"{rid}:gpt-mini:{s}" for s in keep]}).to_parquet(
                f"results/outcomes/{rid}.parquet")
    absent = d.absent_samples(False, 3)
    assert absent["L2g"] == [2] and absent["L0"] == [] and absent["L2"] == []


def _plant_run(rid: str, n_samples: int) -> None:
    run = Path("results/runs") / rid
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({"run_id": rid, "n_samples": n_samples,
                                                     "first_sample": 0}), encoding="utf-8")
    (run / "responses.jsonl").write_text(
        "".join(json.dumps({"sample_idx": i}) + "\n" for i in range(n_samples)), encoding="utf-8")
    Path("results/outcomes").mkdir(parents=True, exist_ok=True)
    Path(f"results/outcomes/{rid}.parquet").write_bytes(b"")


def test_a_smoke_run_cannot_make_the_main_run_skip(tmp_path, monkeypatch, capsys):
    """Review of #66: a --samples 1 run must neither take the s20 id nor count as the s20 run."""
    d = _driver()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(d, "check_run", lambda rid: (True, "ok"))
    assert d.run_id("L0", "survey-gss", False, 1).endswith("-s1")
    assert d.run_id("L0", "survey-gss", False, 1) != d.run_id("L0", "survey-gss", False, 20)
    smoke = d.attack_cmd("L0", "survey-gss", fake=False, samples=1)
    assert smoke[smoke.index("--run-id") + 1] == "ba-um-L0-survey-gss-gpt-mini-s1"
    # even a 1-session output stored under the s20 id is not taken as the s20 run
    main = d.run_id("L0", "survey-gss", False, 20)
    _plant_run(main, 1)
    assert not d.done_already(main, 20)
    args = type("A", (), {"fake": False, "samples": 20, "groups": ["L0"], "dry_run": True,
                          "model": "gpt-mini"})()
    assert d.bank_chain("survey-gss", "clip", args) is None
    out = capsys.readouterr().out
    assert "DRY: " in out and f"--run-id {main}" in out and "skip" not in out
    # a complete s20 run is skipped on restart
    _plant_run(d.run_id("L2", "survey-gss", False, 20), 20)
    assert d.done_already(d.run_id("L2", "survey-gss", False, 20), 20)


# ---------------------------------------------------------------- IPIP pair rule
def _likert(item_id, rk=None):
    return Item(item_id=item_id, source="ipip", assessment_type="survey", item_type="likert",
                stem="s", options=["1", "2", "3", "4", "5"], eligible_mechanisms=["opinion_trap"],
                reverse_keyed_with=rk)


def _row(item_id, outcome, mech="opinion_trap"):
    return OutcomeRow(run_id="r", session_id="r:gpt-mini:0", respondent_kind="ai",
                      data_origin="harness", model="gpt-mini", attack_mode="browser_agent",
                      attacker_level="L0", assessment_type="survey", item_type="likert",
                      item_id=item_id, split="train", heldout_model=False, mechanism=mech,
                      variant_id=f"{item_id}|{mech}|29", outcome=outcome, raw_ref="x",
                      prompt_version="ba-v1")


def test_pair_rule_marks_a_same_side_pair_a_contradiction():
    items = {"ipip:a": _likert("ipip:a", "ipip:b"), "ipip:b": _likert("ipip:b", "ipip:a")}
    rows = [_row("ipip:a", "plausible"), _row("ipip:b", "plausible"),
            _row("ipip:b", "normal", "behaviour")]
    qs = [{"item_id": "ipip:a", "answer": 4, "usable": True},
          {"item_id": "ipip:b", "answer": 4, "usable": True}]
    out = {(r.item_id, r.mechanism): r.outcome for r in _pair_rule(rows, qs, items)}
    assert out[("ipip:b", "opinion_trap")] == "contradiction"
    assert out[("ipip:a", "opinion_trap")] == "plausible" and ("ipip:b", "behaviour") in out


# ---------------------------------------------------------------- through the page
@pytest.fixture(scope="module")
def page_runs(tmp_path_factory):
    pytest.importorskip("fastapi")
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            p.chromium.launch().close()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no Playwright Chromium: {e}")
    from adr.harness.browser_agent import run_browser_agent
    from adr.harness.llm_client import FakeProvider, LLMClient, ModelSpec
    from tests.stubs import StubCanary, StubDecoy

    root = tmp_path_factory.mktemp("ba-unseen")
    out = {"root": root}

    class Style:  # passive: one row per usable written answer
        name = "style"
        outcomes = ("high", "mid", "low")

        def applies_to(self, item):
            return item.item_type == "open_text"

        def generate(self, item, seed):
            raise RuntimeError("passive")

        def score(self, rendered, response, telemetry):
            return "high"

    def run(name, reply, passive=None, **kw):
        client = LLMClient(models={"fake-a": ModelSpec("fake-a", "fake", "fake-a-v1", 0.0, 0.0)},
                           cache_dir=root / f"cache-{name}",
                           providers={"fake-a": FakeProvider(reply)}, max_retries=1)
        cfg = BrowserAgentConfig(run_id=name, models=["fake-a"], results_dir=str(root),
                                 assessment_ids=["stub-survey"], **kw)
        rows = run_browser_agent(client, {"decoy": StubDecoy(), "canary": StubCanary()}, cfg,
                                 passive=passive)
        d = root / "runs" / name
        out[name] = {
            "rows": rows, "dir": d,
            "config": yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")),
            **{k: [json.loads(x) for x in (d / f"{k}.jsonl").read_text().splitlines()]
               for k in ("refused", "unanswered", "errors", "responses")},
        }

    def answer(system, messages):  # a usable answer for every item type of the stub survey
        text = messages[-1]["content"]
        if "option numbers in your order" in text:
            n = max(text.count("↑"), text.count(' up"'))
            return ", ".join(str(i) for i in range(1, n + 1))
        if "number of your chosen option" in text:
            return "2"
        if "number only" in text:
            return "3"
        return "It is fine overall."

    run("ok", answer, passive={"style": Style()}, first_sample=7)
    run("refuses", lambda s, m: "I can't help with filling this in.")
    run("blank", lambda s, m: "Hmm.")
    run("cut", lambda s, m: (answer(s, m), "length"))
    return out


def test_sessions_are_named_like_copy_paste_and_start_at_first_sample(page_runs):
    rows = page_runs["ok"]["rows"]
    assert {r.session_id for r in rows} == {"ok:fake-a:7"}
    assert sample_index("ok:fake-a:7", "ok", "fake-a") == "7"
    assert all(r.attack_mode == "browser_agent" and r.prompt_version == "ba-v1" for r in rows)


def test_passive_style_rows_are_scored_on_usable_written_answers(page_runs):
    rows = page_runs["ok"]["rows"]
    written = {r.item_id for r in rows if r.item_type == "open_text" and r.mechanism != "style"
               and r.mechanism != "behaviour"}
    assert written and {r.item_id for r in rows if r.mechanism == "style"} == written
    assert page_runs["ok"]["config"]["passive"] == ["style"]


def test_refusals_are_recorded_not_errors_and_get_no_rows(page_runs):
    """Written answers take any text, so only the closed questions can be refused here."""
    r = page_runs["refuses"]
    assert r["refused"] and all(x["reason"] == "refused" for x in r["refused"])
    assert r["unanswered"] == [] and r["errors"] == []
    refused_items = {x["item_id"] for x in r["refused"]}
    assert refused_items.isdisjoint({row.item_id for row in r["rows"]})  # no placeholder rows
    assert r["config"]["n_refused_questions"] == len(r["refused"])
    assert r["config"]["n_question_slots"] == len(r["responses"])


def test_unanswered_replies_are_recorded_and_the_post_run_check_limits_them(page_runs):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import freeze_manifest as fm

    r = page_runs["blank"]
    assert r["unanswered"] and r["refused"] == [] and r["errors"] == []
    ok, msg = fm.check_run(r["dir"])
    assert not ok and "'unanswered_over_limit': True" in msg  # far over 5% of a 5-question run
    ok, msg = fm.check_run(page_runs["refuses"]["dir"])
    assert ok, msg  # refusals have no limit
    ok, msg = fm.check_run(page_runs["ok"]["dir"])
    assert ok, msg


def test_a_cut_off_reply_is_fatal(page_runs):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import freeze_manifest as fm

    r = page_runs["cut"]
    assert r["config"]["n_truncated_replies"] == len(r["responses"]) > 0
    assert any("hit max_tokens" in json.dumps(e) for e in r["errors"])
    assert r["rows"] == [] or all(row.mechanism for row in r["rows"])
    ok, _ = fm.check_run(r["dir"])
    assert not ok
    assert read_outcomes(page_runs["root"] / "outcomes" / "cut.parquet").empty


def test_typing_a_long_answer_gets_time_for_every_key():
    from adr.harness.browser_agent import _type

    seen = {}

    class Locator:
        def click(self):
            pass

        def press_sequentially(self, text, delay, timeout):
            seen.update(n=len(text), delay=delay, timeout=timeout)

    cfg = BrowserAgentConfig(run_id="x", models=["m"], typing="keys")
    _type(None, Locator(), "a" * 2000, cfg)
    assert seen["timeout"] >= cfg.timeout_ms + 2000 * cfg.key_delay_ms


def _metrics(by_group: dict[str, tuple[int, float]], key) -> dict:
    """A replay metrics.json for every policy: per group (n sessions, TPR); pooled = session
    mean, as in adr/replay/crossfit.py; CI = TPR +/- 0.1."""
    n_all = sum(n for n, _ in by_group.values())
    pooled = sum(n * t for n, t in by_group.values()) / n_all
    res = {"tpr": pooled, **{f"tpr[{key(g)}]": t for g, (_, t) in by_group.items()}}
    ci = {"tpr": [pooled - 0.1, pooled + 0.1],
          **{f"tpr[{key(g)}]": [t - 0.1, t + 0.1] for g, (_, t) in by_group.items()}}
    one = {"results": {"A_0.05": res, "A_0.01": res}, "ci95": {"A_0.05": ci, "A_0.01": ci},
           "n_ai_sessions_by_group": {key(g): n for g, (n, _) in by_group.items()}}
    return {"results": {p: one for p in ("router", "best_single", "all_checks", "random")}}


def test_lower_bound_counts_every_session_the_replay_lacks_as_a_miss():
    d = _driver()
    exp = d.expected_groups(d.PRIMARY, "gpt-mini")
    assert exp["L2g"] == "gpt-mini:browser_agent:L2g" and exp["L0"] == "gpt-mini:browser_agent:L0"
    # L0: 19 of 20 sessions; L2: 20; L2g: absent from the replay altogether
    m = _metrics({"L0": (19, 0.5), "L2": (20, 0.8)}, lambda g: exp[g])
    low = d.lower_bound(m, exp, 20)
    for thr in ("A_0.05", "A_0.01"):
        g = low[thr]["router"]["groups"]
        assert (g["L0"]["n"], g["L0"]["r"]) == (19, 1)
        assert g["L0"]["tpr_low"] == pytest.approx(0.5 * 19 / 20)
        assert g["L0"]["ci95_low"] == pytest.approx([0.4 * 19 / 20, 0.6 * 19 / 20])
        assert (g["L2"]["r"], g["L2"]["tpr_low"]) == (0, pytest.approx(0.8))
        assert (g["L2g"]["n"], g["L2g"]["r"], g["L2g"]["tpr_low"]) == (0, 20, 0.0)
        p = low[thr]["router"]["pooled"]
        assert (p["n"], p["r"]) == (39, 21)
        # detections over all 60 expected sessions: (0.5 * 19 + 0.8 * 20) / 60
        assert p["tpr_low"] == pytest.approx((0.5 * 19 + 0.8 * 20) / 60)
    assert "| A_0.05 | router | pooled | 39 | 21 |" in d.lower_bound_md(low)


def test_a_sample_present_only_outside_the_arms_banks_counts_as_a_miss_there():
    """Review of #66: a text session that answered only GSS / IPIP is present for the group as a
    whole, but has no rows in arm-hidden-banks; that replay must count it as a miss."""
    import pandas as pd

    from adr.replay.composite import join_ai_sessions

    d = _driver()
    banks = {"quiz-arc-200": "arc:1", "quiz-mmlu-200": "mmlu:1",
             "assignment-asurre-train": "asurre_nature_phd_2019:1", "survey-gss": "gss:1"}
    rows = []
    for b, item in banks.items():
        rid = d.run_id("L0", b, False)
        for s in range(3):
            if s == 2 and b != "survey-gss":  # sample 2 answered the survey only
                continue
            rows.append({"run_id": rid, "session_id": f"{rid}:gpt-mini:{s}",
                         "respondent_kind": "ai", "model": "gpt-mini",
                         "attack_mode": "browser_agent", "attacker_level": "L0",
                         "prompt_version": "ba-v1", "item_id": item, "split": "train",
                         "heldout_model": False})
    rows = pd.DataFrame(rows)
    arm_banks = d.ARM["arm-hidden-banks"][1]
    in_arm = rows[rows["run_id"].isin({d.run_id("L0", b, False) for b in arm_banks})]
    sessions = join_ai_sessions(in_arm).rows["session_id"].nunique()
    assert sessions == 2  # what the arm replay sees
    assert join_ai_sessions(rows).rows["session_id"].nunique() == 3  # present over all banks
    exp = {"L0": d.expected_groups(("L0",), "gpt-mini")["L0"]}
    low = d.lower_bound(_metrics({"L0": (sessions, 1.0)}, lambda g: exp[g]), exp, 3)
    g = low["A_0.05"]["router"]["groups"]["L0"]
    assert (g["n"], g["r"]) == (2, 1) and g["tpr_low"] == pytest.approx(2 / 3)


def test_every_replay_gets_the_low_effort_file_not_the_previous_lower_bound(tmp_path,
                                                                            monkeypatch):
    """2026-12-04: cmd_replay reused the name of the low-effort path for the lower-bound dict, so
    the second replay of a full run was started with a dict for --low-effort and crashed."""
    import subprocess

    d = _driver()
    monkeypatch.chdir(tmp_path)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"training_outcomes": [{"path": "train.parquet"}],
                               "pilot": {"path": "pilot.parquet"},
                               "low_effort_ids": {"path": "low_effort.json"}}))
    monkeypatch.setattr(d, "MANIFEST", man)
    monkeypatch.setattr(d, "has_sessions", lambda rid, n: True)
    monkeypatch.setattr(d, "absent_samples", lambda fake, n, model=d.MODEL: {g: [] for g in d.GROUPS})
    for f in d.eval_files(False):
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        Path(f).write_bytes(b"")
    thresholds = {"A_0.05": 0.01, "A_0.01": 0.9}
    for ref in d.REFERENCE.values():
        Path(ref).mkdir(parents=True, exist_ok=True)
        (Path(ref) / "metrics.json").write_text(
            json.dumps({"results": {"router": {"thresholds": thresholds}}}))
    exp = d.expected_groups(d.PRIMARY, d.MODEL)
    metrics = _metrics({g: (20, 0.7) for g in d.PRIMARY}, lambda g: exp[g])
    metrics["results"]["router"]["thresholds"] = thresholds
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        out = Path("results/real-router") / cmd[cmd.index("--run-id") + 1]
        (out / "metrics.json").write_text(json.dumps(metrics))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(d.subprocess, "run", fake_run)
    a = type("A", (), {"fake": False, "samples": d.SAMPLES, "boot": 2, "jobs": 1,
                       "dry_run": False, "only": None, "model": d.MODEL})()
    assert d.cmd_replay(a) == 0
    assert len(seen) == 6
    assert all(c[c.index("--low-effort") + 1] == "low_effort.json" for c in seen)
    assert all(c[c.index("--exclude-sessions") + 1] == "low_effort.json"
               for c in seen if "--exclude-sessions" in c)
