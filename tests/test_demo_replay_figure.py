"""scripts/demo_replay_figure.py reads stored replay outputs only, at the frozen A_0.05."""

import csv

import pytest

from scripts.demo_replay_figure import POLICIES, THRESHOLD, read_rows

COLS = ["tpr", "honest_pause_rate"]


def write(run, rows):
    run.mkdir(parents=True)
    head = ["policy", "threshold", "n_sessions", "n_ai_sessions",
            *[f"{c}{s}" for c in COLS for s in ("", "_lo", "_hi")]]
    with (run / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for policy, threshold, v in rows:
            w.writerow([policy, threshold, 44, 120, *[v] * 6])


def test_reads_the_headline_threshold_only(tmp_path):
    run = tmp_path / "run"
    write(run, [(p, t, 0.9 if t == THRESHOLD else 0.1) for p in [*POLICIES, "random"]
                for t in ("A_0.05", "A_0.01", "A_max")])
    rows = read_rows(run)
    assert THRESHOLD == "A_0.05" and set(rows) == set(POLICIES)
    assert all(r["tpr"] == 0.9 and r["n_sessions"] == 44 for r in rows.values())


def test_refuses_missing_outputs_instead_of_running_anything(tmp_path):
    with pytest.raises(SystemExit, match="only reads stored replay outputs"):
        read_rows(tmp_path / "nowhere")
    run = tmp_path / "partial"
    write(run, [("router", "A_0.05", 0.9)])
    with pytest.raises(SystemExit, match="no A_0.05 rows"):
        read_rows(run)
