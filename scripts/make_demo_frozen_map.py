"""Demo map (team decision D2, live demo #68): the failure map refit with the frozen procedure on
the TRAINING data only. Exploratory, after the freeze (tag freeze-2026-11-26d). No model calls.

The freeze never saved one map: it fits one map per fold, in-process. For the demo we refit one
map with the same procedure on the same inputs as the calibration run #51
(rq2-l012-floor750-reopen-all):
- AI rows: gpt-mini's runs on the five training banks (levels L0, L2, L2g; copy-paste and
  document upload), read from that run's config.yaml, joined into composite sessions as there;
- only the map-fitting items: the 70% training split (calibration_frac 0.3, split_seed 0), so
  the calibration items stay out of the map exactly as in every fold map;
- human rows: all 44 pilot sessions (floor750), so this is NOT one of the per-fold maps;
- the strict builder (adr/map build_failure_map) with the cross-fit maps' settings
  (n_bootstrap 200, seed 34) and the router's map guard (check_router_map).

No claude-haiku row, no OSMI row and no other held-out row may go in. `check_training_only`
refuses them before the map is built (besides adr/replay/composite.check_allowed). The version
says what the map is, "demo: refit on training data, frozen procedure", and the server's own
held-out guard (server/app.load_failure_map) must accept it unchanged.

    python scripts/make_demo_frozen_map.py                # writes results/failure_map/demo_frozen.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from adr.map import build_failure_map
from adr.replay.composite import (
    FORBIDDEN_SOURCES,
    add_attacker_variant,
    check_allowed,
    join_ai_sessions,
    source_of,
)
from adr.replay.quick_map import decided_heldout_model, split_rows
from adr.router.map_guard import check_router_map

VERSION = "demo: refit on training data, frozen procedure"
NOTE = (
    "Refit on training data, frozen procedure (exploratory, after freeze-2026-11-26d): gpt-mini "
    "on the five training banks (map-fitting items only, calibration_frac 0.3, split_seed 0) "
    "and all 44 pilot sessions; strict builder, n_bootstrap 200, seed 34. Not one of the "
    "freeze's per-fold maps. No held-out model and no held-out survey rows. For the live demo."
)
REFERENCE_RUN = ROOT / "results" / "real-router" / "rq2-l012-floor750-reopen-all"
OUT = ROOT / "results" / "failure_map" / "demo_frozen.json"
TRAINING_MODELS = frozenset({"gpt-mini"})
N_BOOTSTRAP, SEED = 200, 34  # adr/replay/crossfit.all_maps


def check_training_only(ai: pd.DataFrame) -> None:
    """Raise ValueError if any AI row is not training data: a model other than the training model
    gpt-mini (the held-out claude-haiku above all), a row flagged held-out, the held-out survey
    (OSMI) or any split other than train, or a run id of the final evaluation."""
    problems = []
    heldout = decided_heldout_model()
    models = set(ai["model"].dropna())
    if heldout in models:
        problems.append(f"held-out model {heldout} rows")
    if models - TRAINING_MODELS:
        problems.append(f"models other than {sorted(TRAINING_MODELS)}: {sorted(models)}")
    if "heldout_model" in ai and ai["heldout_model"].fillna(False).astype(bool).any():
        problems.append("rows with heldout_model = True")
    sources = set(ai["item_id"].map(source_of))
    if sources & FORBIDDEN_SOURCES:
        problems.append(f"held-out survey rows ({sorted(sources & FORBIDDEN_SOURCES)})")
    if "split" in ai and not ai["split"].eq("train").all():
        problems.append(f"splits other than train: {sorted(set(ai['split']) - {'train'})}")
    if ai["run_id"].astype(str).str.contains("final").any():
        problems.append("final-evaluation run ids")
    if problems:
        raise ValueError("demo map: refusing non-training rows: " + "; ".join(problems))


def reference_inputs(run_dir: Path) -> tuple[list[str], list[str]]:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if cfg.get("final"):
        raise ValueError(f"{run_dir} is a final-evaluation run; the demo map uses #51's inputs")
    return list(cfg["ai_outcomes"]), list(cfg["pilot_outcomes"])


def build(ai_files: list[str], pilot_files: list[str]):
    from run_real_router import read_rows, usable_mechanisms

    ai = read_rows(ai_files)
    ai = ai[ai["respondent_kind"].eq("ai")].reset_index(drop=True)
    check_allowed(ai)
    check_training_only(ai)
    ai = add_attacker_variant(ai)
    ai = join_ai_sessions(ai).rows
    rows = read_rows(pilot_files)
    human = rows[rows["respondent_kind"].eq("human") & rows["data_origin"].eq("pilot")]
    mechanisms = usable_mechanisms(ai, human)
    ai = ai[ai["mechanism"].isna() | ai["mechanism"].isin(mechanisms)]
    human = human[human["mechanism"].isna() | human["mechanism"].isin(mechanisms)]
    train = split_rows(ai, 0.3, 0).train
    check_training_only(train)  # again, on exactly the rows that go into the map
    frame = pd.concat([train, human], ignore_index=True)
    fmap = build_failure_map(frame, version=VERSION, n_bootstrap=N_BOOTSTRAP, seed=SEED,
                             note=NOTE)
    check_router_map(fmap)
    return fmap, {"ai_rows": len(train), "human_sessions": human["session_id"].nunique(),
                  "mechanisms": mechanisms}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-run", type=Path, default=REFERENCE_RUN,
                    help="the calibration run whose inputs are used (default: #51's)")
    ap.add_argument("--output", type=Path, default=OUT)
    a = ap.parse_args()
    ai_files, pilot_files = reference_inputs(a.reference_run)
    fmap, info = build(ai_files, pilot_files)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(a.output)
    from server.app import load_failure_map

    load_failure_map(a.output)  # the server's own guard, unchanged: must accept it as it is
    print(f"wrote {a.output}: {len(fmap.cells)} cells, {info['ai_rows']} training AI rows, "
          f"{info['human_sessions']} pilot sessions, mechanisms {', '.join(info['mechanisms'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
