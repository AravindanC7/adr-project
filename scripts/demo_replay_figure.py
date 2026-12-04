"""Demo slide: the frozen router in replay on the held-out unseen-model sessions, at A_0.05.

Reads the stored replay outputs (comparison.csv) of the freeze runs and draws one figure. It makes
no new runs and no model calls, and it shows aggregate rates only (no session ids, no answers).

The live demo page is a prototype (decoys and canaries only, textbook threshold); the evaluated
numbers are these replay numbers. The figure is a demo asset: it goes to the shared drive, not
into the repo (the default output, demo_data/, is gitignored).

    python scripts/demo_replay_figure.py
    python scripts/demo_replay_figure.py --output demo_data/frozen_router_replay.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {  # co-primary replays of the freeze, read in this order
    "all items": ROOT / "results/real-router/freeze-2026-11-26d-unseen-model-all",
    "no low-effort humans": ROOT / "results/real-router/freeze-2026-11-26d-unseen-model-no-low-effort",
}
THRESHOLD = "A_0.05"  # the headline threshold, frozen at calibration
POLICIES = {"router": "Router (frozen)", "best_single": "Best single check",
            "all_checks": "All checks on every item"}
PANELS = {"tpr": "AI sessions paused (detection rate)",
          "honest_pause_rate": "Honest sessions paused (false flags)"}
MARKERS = ("o", "D")


def read_rows(run: Path, threshold: str = THRESHOLD) -> dict[str, dict[str, float]]:
    """policy -> {metric, metric_lo, metric_hi, n_sessions, n_ai_sessions} for one threshold."""
    path = run / "comparison.csv"
    if not path.is_file():
        raise SystemExit(f"{path} not found: this figure only reads stored replay outputs")
    out: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["threshold"] == threshold and r["policy"] in POLICIES:
                keys = [f"{m}{s}" for m in PANELS for s in ("", "_lo", "_hi")]
                out[r["policy"]] = {k: float(r[k]) for k in [*keys, "n_sessions", "n_ai_sessions"]}
    missing = set(POLICIES) - set(out)
    if missing:
        raise SystemExit(f"{path}: no {threshold} rows for {sorted(missing)}")
    return out


def draw(data: dict[str, dict[str, dict[str, float]]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#1d2330", "#6b7280"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    policies = list(POLICIES)
    for ax, (metric, title) in zip(axes, PANELS.items(), strict=True):
        for j, (label, rows) in enumerate(data.items()):
            offset = (j - (len(data) - 1) / 2) * 0.22
            for i, p in enumerate(policies):
                r = rows[p]
                y = len(policies) - 1 - i + offset
                v, lo, hi = r[metric], r[f"{metric}_lo"], r[f"{metric}_hi"]
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=MARKERS[j], ms=8, lw=2,
                            color=ink, mfc=ink if j == 0 else "white", mew=2, capsize=0,
                            label=label if (i == 0 and metric == "tpr") else None)
                ax.annotate(f"{v:.0%}", (hi, y), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=ink)
        ax.set_title(title, fontsize=11, loc="left", color=ink)
        ax.set_xlim(-0.03, 1.12)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_yticks(range(len(policies)), [POLICIES[p] for p in reversed(policies)],
                       color=ink, fontsize=10)
    sizes = "; ".join(f"{label}: {int(rows['router']['n_ai_sessions'])} AI, "
                      f"{int(rows['router']['n_sessions'])} honest sessions"
                      for label, rows in data.items())
    fig.suptitle("Evaluated system, in replay: held-out unseen model (claude-haiku), frozen "
                 f"threshold {THRESHOLD}", x=0.01, ha="left", fontsize=12, color=ink)
    fig.legend(loc="upper right", frameon=False, fontsize=9, ncol=len(data))
    fig.text(0.01, 0.01,
             f"Replay of stored sessions, freeze 2026-11-26d ({sizes}). Bars: 95% bootstrap "
             "CIs.\nThresholds frozen at calibration, not tuned here. These are the evaluated "
             "numbers; the live demo page is a prototype.", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"wrote {output}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=ROOT / "demo_data" / "frozen_router_replay.png")
    args = ap.parse_args()
    draw({label: read_rows(run) for label, run in RUNS.items()}, args.output)


if __name__ == "__main__":
    main()
