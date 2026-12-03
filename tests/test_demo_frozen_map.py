"""scripts/make_demo_frozen_map.py: the demo map is refit on training rows only, and the server's
own held-out guard accepts it as it is."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import make_demo_frozen_map as dm
from test_crossfit import ai_frame, human_frame

from adr.contracts import OutcomeRow
from adr.contracts.outcome import write_outcomes


def test_training_rows_pass():
    dm.check_training_only(ai_frame())


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"model": "claude-haiku"}, "held-out model claude-haiku"),
        ({"model": "gemini-flash"}, "models other than"),
        ({"heldout_model": True}, "heldout_model = True"),
        ({"item_id": "asurre_osmi_2017_18:q1"}, "held-out survey"),
        ({"split": "heldout_survey"}, "splits other than train"),
        ({"run_id": "v1-final-cp-L0-quiz-arc-200-gpt-mini-s20"}, "final-evaluation run ids"),
    ],
)
def test_any_held_out_row_is_refused(change, match):
    ai = ai_frame()
    for col, value in change.items():
        ai.loc[ai.index[0], col] = value
    with pytest.raises(ValueError, match=match):
        dm.check_training_only(ai)


def _write(tmp_path, ai):
    write_outcomes([OutcomeRow(**r) for r in ai.to_dict("records")], tmp_path / "ai.parquet")
    write_outcomes([OutcomeRow(**r) for r in human_frame().to_dict("records")],
                   tmp_path / "pilot.parquet")
    return [str(tmp_path / "ai.parquet")], [str(tmp_path / "pilot.parquet")]


def test_built_map_is_training_only_and_the_server_accepts_it(tmp_path):
    from server.app import HELDOUT_MARKERS, load_failure_map

    fmap, info = dm.build(*_write(tmp_path, ai_frame()))
    assert fmap.version == dm.VERSION and "refit on training data, frozen procedure" in fmap.version
    assert not any(m in fmap.version.lower() for m in HELDOUT_MARKERS)  # by content, not by name
    assert info["human_sessions"] == human_frame()["session_id"].nunique()
    path = fmap.save(tmp_path / "demo_frozen.json")
    got, meta = load_failure_map(path)  # the server's guard, unchanged
    assert got.version == dm.VERSION and meta["version"] == dm.VERSION


def test_a_held_out_row_in_the_inputs_stops_the_build(tmp_path):
    ai = ai_frame()
    ai.loc[ai.index[0], "model"] = "claude-haiku"
    with pytest.raises(ValueError, match="held-out"):
        dm.build(*_write(tmp_path, ai))
    assert not (tmp_path / "demo_frozen.json").exists()
