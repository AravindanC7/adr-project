"""ADR_DEMO_ROUTER_RUN: the demo routes with the frozen calibrated router of a stored run, read
from its config.yaml and checked against its thresholds.csv, never typed by hand."""

import csv
import math
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from adr.router.core import RouterConfig
from scripts.make_demo_map import demo_map
from server.app import create_app, load_frozen_router_config

ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = ROOT / "results" / "real-router" / "rq2-l012-floor750-reopen-all"
KEY = "test-key"
H = {"X-Presenter-Key": KEY}
NOMINAL_A = math.log(0.95 / 0.01)
NOMINAL_B = math.log(0.05 / 0.99)

# The shape scripts/run_real_router.py writes (values as in a calibration run: the pause line is
# overridden, the cap and escalation fractions are rescaled so they stay 0.65 and 0.5 of the
# nominal A in nats).
A05, A01 = 0.007765147024854091, 0.9510538411707332


def deploy(a: float) -> dict:
    return {"alpha": 0.01, "beta": 0.05, "prior_log_odds": 0.0,
            "escalate_frac": 0.5 * NOMINAL_A / a, "lambda_burden": 0.5, "lambda_fp": 0.05,
            "escalated_burden_scale": 0.25, "mech_cap_frac": 0.65 * NOMINAL_A / a,
            "mech_group_caps": None, "objective": "kl", "tie_eps": 0.01, "allow_reorder": True,
            "attack_mode": None, "upper": a, "lower": None, "clear": True,
            "clear_policy": "reopen"}


SCORED = ["canary", "decoy"]  # what the live server scores today (plus behaviour)
CALIBRATED = ["canary", "decoy", "opinion_trap", "style"]  # what #51 calibrated with


def write_run(root: Path, run_id="rq2-test-calibration", csv_a05=A05, mechanisms=SCORED,
              **cfg_extra) -> Path:
    run = root / run_id
    run.mkdir(parents=True)
    cfg = {"run_id": run_id, "mode": "real_router_crossfit", "mechanisms": list(mechanisms),
           "router_thresholds": {"A_0.05": A05, "A_0.01": A01},
           "router_deploy_config": {"A_0.05": deploy(A05), "A_0.01": deploy(A01)}, **cfg_extra}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with (run / "thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "threshold", "A", "tpr"])
        w.writerow(["router", "A_0.05", repr(csv_a05), "0.79"])
        w.writerow(["router", "A_0.01", repr(A01), "0.79"])
        w.writerow(["best_single", "A_0.05", "1.9", "0.78"])
    return run


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("ADR_DEMO", "ADR_DEMO_KEY", "ADR_DEMO_DATA_DIR", "ADR_DATA_DIR", "ADR_PILOT",
                "ADR_DEBUG_STATE", "ADR_MAP", "ADR_DEMO_PORT", "ADR_DEMO_ROUTER_RUN",
                "ADR_DEMO_THRESHOLD"):
        monkeypatch.delenv(var, raising=False)


def presenter(tmp_path, **kw) -> dict:
    fmap = demo_map().save(tmp_path / "demo_synthetic.json")
    app = create_app(mechanisms=None, pick="router", demo=True, demo_key=KEY,
                     data_dir=tmp_path / "demo_data", map_path=fmap, **kw)
    return TestClient(app).get("/presenter/api/sessions", headers=H).json()


def demo_router(tmp_path, **kw) -> dict:
    return presenter(tmp_path, **kw)["router"]


def stored(run: Path, threshold: str) -> tuple[float, float]:
    """A from thresholds.csv's router row; B as the stored run had it (its `lower`, or the
    nominal B from its own alpha and beta when `lower` is null). thresholds.csv has no B."""
    with (run / "thresholds.csv").open(newline="") as f:
        a = next(float(r["A"]) for r in csv.DictReader(f)
                 if r["policy"] == "router" and r["threshold"] == threshold)
    d = yaml.safe_load((run / "config.yaml").read_text())["router_deploy_config"][threshold]
    b = d["lower"] if d["lower"] is not None else math.log(d["beta"] / (1 - d["alpha"]))
    return a, b


@pytest.mark.parametrize("threshold", ["A_0.05", "A_0.01"])
def test_server_a_and_b_are_the_stored_runs_exactly(clean_env, tmp_path, threshold):
    run = write_run(tmp_path / "runs")
    r = demo_router(tmp_path, router_run=run, router_threshold=threshold)
    a, b = stored(run, threshold)
    assert r["A"] == a and r["B"] == b  # exact, not rounded
    assert r["threshold"] == threshold and r["run_id"] == "rq2-test-calibration"
    # The cap stays 0.65 of the NOMINAL A in nats, as in the calibration (not 0.65 x A_0.05).
    assert r["cap"] == pytest.approx(0.65 * NOMINAL_A, rel=1e-12)


def test_a_0_05_is_the_default_and_the_env_var_switches_it_on(clean_env, tmp_path, monkeypatch):
    run = write_run(tmp_path / "runs")
    monkeypatch.setenv("ADR_DEMO_ROUTER_RUN", str(run))
    r = demo_router(tmp_path)
    assert r["threshold"] == "A_0.05" and r["A"] == A05


def test_off_by_default_nominal_wald(clean_env, tmp_path):
    r = demo_router(tmp_path)
    assert r["threshold"] == "nominal Wald A"
    assert r["A"] == pytest.approx(NOMINAL_A) and r["B"] == pytest.approx(NOMINAL_B)


@pytest.mark.parametrize("threshold", ["A_0.05", "A_0.01"])
def test_frozen_router_has_no_escalate_line(clean_env, tmp_path, threshold):
    """Pause (0.008 / 0.951) is below the escalate line (2.277) and is checked first, so
    escalation can't happen: the panel gets escalate None (shown as n/a) and the run in use."""
    run = write_run(tmp_path / "runs")
    p = presenter(tmp_path, router_run=run, router_threshold=threshold)
    assert p["thresholds"]["escalate"] is None
    assert p["thresholds"]["review"] == round(stored(run, threshold)[0], 3)
    assert p["router"]["run_id"] == "rq2-test-calibration"


def test_nominal_router_keeps_its_escalate_line(clean_env, tmp_path):
    p = presenter(tmp_path)
    assert p["thresholds"]["escalate"] == round(0.5 * NOMINAL_A, 3) == 2.277
    assert p["router"]["threshold"] == "nominal Wald A" and "run_id" not in p["router"]


def test_presenter_panel_names_the_router_and_hides_an_impossible_escalate_line():
    js = (ROOT / "server/presenter/presenter.js").read_text(encoding="utf-8")
    assert "all.router" in js and "frozen router ${r.run_id} at ${r.threshold}" in js
    assert '"escalate n/a"' in js
    assert '$("mark-escalate").hidden = thresholds.escalate === null;' in js


def test_only_in_demo_mode(clean_env, tmp_path):
    run = write_run(tmp_path / "runs")
    with pytest.raises(ValueError, match="needs ADR_DEMO=1"):
        create_app(mechanisms=None, pick="router", data_dir=None, router_run=run)


def test_refuses_files_that_disagree(clean_env, tmp_path):
    run = write_run(tmp_path / "runs", csv_a05=0.00776514702485409)
    with pytest.raises(ValueError, match="is not thresholds.csv"):
        load_frozen_router_config(run, "A_0.05")


@pytest.mark.parametrize("run_id", ["freeze-final-all", "rq2-heldout-model"])
def test_refuses_held_out_or_final_runs(clean_env, tmp_path, run_id):
    run = write_run(tmp_path / "runs", run_id=run_id)
    with pytest.raises(ValueError, match="held-out / final"):
        load_frozen_router_config(run, "A_0.05")


def test_refuses_unknown_threshold_and_missing_files(clean_env, tmp_path):
    run = write_run(tmp_path / "runs")
    with pytest.raises(ValueError, match="ADR_DEMO_THRESHOLD"):
        load_frozen_router_config(run, "A_max")
    with pytest.raises(ValueError, match="config.yaml and thresholds.csv"):
        load_frozen_router_config(tmp_path / "nowhere", "A_0.05")


def test_later_router_fields_keep_their_defaults(clean_env, tmp_path):
    """The stored run predates neg_floor_frac and clear_requires_style_human; their defaults are
    the behaviour it had (floor at B, no style condition on clearing)."""
    cfg, _ = load_frozen_router_config(write_run(tmp_path / "runs"), "A_0.05")
    assert cfg.neg_floor_frac == RouterConfig().neg_floor_frac == 1.0
    assert cfg.clear_requires_style_human is False and cfg.clear_policy == "reopen"


def test_refuses_a_run_calibrated_with_mechanisms_the_server_does_not_score(clean_env, tmp_path):
    run = write_run(tmp_path / "runs", mechanisms=CALIBRATED)
    with pytest.raises(ValueError, match=r"doesn't score \['opinion_trap', 'style'\]"):
        demo_router(tmp_path, router_run=run)


def test_refuses_a_run_that_does_not_list_its_mechanisms(clean_env, tmp_path):
    run = write_run(tmp_path / "runs", mechanisms=[])
    with pytest.raises(ValueError, match="doesn't list the mechanisms"):
        load_frozen_router_config(run, "A_0.05")


@pytest.mark.skipif(not REAL_RUN.is_dir(), reason="the #51 calibration run is not on this machine")
@pytest.mark.parametrize("threshold", ["A_0.05", "A_0.01"])
def test_the_real_calibration_run(clean_env, tmp_path, threshold):
    """The stored values load exactly; and today's live server, which scores decoys and canaries
    only, refuses to route with them (intended), naming what it doesn't score."""
    cfg, info = load_frozen_router_config(REAL_RUN, threshold)
    a, b = stored(REAL_RUN, threshold)
    assert cfg.upper == info["A"] == a and cfg.lower is None and b == NOMINAL_B
    assert info["mechanisms"] == CALIBRATED
    with pytest.raises(ValueError, match=r"doesn't score \['opinion_trap', 'style'\]"):
        demo_router(tmp_path, router_run=REAL_RUN, router_threshold=threshold)
