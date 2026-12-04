"""Run the mentor-requested router ablations on frozen outcome rows.

This is a convenience wrapper around ``scripts/run_real_router.py``.  It adds only replay
settings: no model client is imported or called.  User-supplied runner arguments (input files,
bank, seeds, folds, output directory and so on) pass through unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_real_router

MECHANISMS = "decoy,opinion_trap,canary,style,behaviour"
REFERENCE_ALL = "results/real-router/rq2-l012-floor750-reopen-all"
REFERENCE_NO_LOW_EFFORT = (
    "results/real-router/rq2-l012-floor750-reopen-no-low-effort"
)


def _supplied(argv: list[str], flag: str) -> bool:
    """Accept both ``--flag value`` and argparse's ``--flag=value`` spelling."""
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def suite_args(argv: list[str]) -> list[str]:
    """Add the full suite unless the caller explicitly supplied that option."""
    if _supplied(argv, "--final"):
        raise SystemExit(
            "mentor ablations are calibration-split only: --final is refused so the frozen "
            "Claude/OSMI evaluation is never rerun or tuned on"
        )
    # argparse accepts unambiguous abbreviations by default, so a spelling such as ``--fin``
    # must be refused too.  Parsing here uses exactly the runner's command line contract.
    parsed = run_real_router.build_parser().parse_args(argv)
    if parsed.final:
        raise SystemExit(
            "mentor ablations are calibration-split only: --final is refused so the frozen "
            "Claude/OSMI evaluation is never rerun or tuned on"
        )
    out = list(argv)
    defaults = {
        "--cap-variant": ["per_mech", "no_cap"],
        "--ablations": ["all"],
        "--drop-mechanisms": [MECHANISMS],
        "--keep-only-mechanisms": [MECHANISMS],
    }
    for flag, values in defaults.items():
        if not _supplied(out, flag):
            out.extend([flag, *values])
    if not _supplied(out, "--frozen-reference"):
        reference = REFERENCE_NO_LOW_EFFORT if parsed.exclude_sessions else REFERENCE_ALL
        out.extend(["--frozen-reference", reference])
    return out


def main() -> None:
    sys.argv = [str(Path(__file__).with_name("run_real_router.py")), *suite_args(sys.argv[1:])]
    run_real_router.main()


if __name__ == "__main__":
    main()
