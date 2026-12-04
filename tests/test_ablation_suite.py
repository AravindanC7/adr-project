"""The mentor-requested suite is replay-only and leaves the frozen defaults unchanged."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ablation_suite
import run_real_router

from adr.router.core import RouterConfig


def test_frozen_defaults_are_unchanged():
    args = run_real_router.build_parser().parse_args(
        ["--ai-outcomes", "ai.parquet", "--pilot-outcomes", "pilot.parquet"]
    )
    assert args.cap_variant == ["per_mech"]
    assert args.ablations == []
    assert args.drop_mechanisms is None
    assert args.keep_only_mechanisms is None
    assert RouterConfig().mech_cap_frac == 0.65
    assert RouterConfig().clear is True


def test_suite_covers_every_requested_configuration():
    configs = run_real_router.CONFIG_ABLATIONS
    assert configs["cap_0_50"][1] == {"mech_cap_frac": 0.50}
    assert configs["cap_0_80"][1] == {"mech_cap_frac": 0.80}
    assert configs["no_cap"][1] == {"mech_cap_frac": None}
    assert configs["no_clearing"][1] == {"clear": False}
    assert configs["two_check_clearing"][1] == {"neg_floor_frac": 0.65}
    assert configs["no_burden_penalty"][1] == {"lambda_burden": 0.0}
    assert configs["no_fp_penalty"][1] == {"lambda_fp": 0.0}
    assert configs["no_penalties"][1] == {"lambda_burden": 0.0, "lambda_fp": 0.0}


def test_wrapper_adds_suite_flags_without_overriding_explicit_choices():
    got = ablation_suite.suite_args(["--ai-outcomes", "a", "--pilot-outcomes", "p"])
    assert got[4:] == [
        "--cap-variant", "per_mech", "no_cap", "--ablations", "all",
        "--drop-mechanisms", ablation_suite.MECHANISMS,
        "--keep-only-mechanisms", ablation_suite.MECHANISMS,
        "--frozen-reference", ablation_suite.REFERENCE_ALL,
    ]

    explicit = [
        "--ai-outcomes", "a", "--pilot-outcomes", "p", "--ablations", "cap_0_50",
        "--drop-mechanisms", "decoy",
    ]
    got = ablation_suite.suite_args(explicit)
    assert got.count("--ablations") == 1 and got.count("--drop-mechanisms") == 1
    assert "cap_0_50" in got and "decoy" in got

    equals = ablation_suite.suite_args(
        ["--ai-outcomes", "a", "--pilot-outcomes", "p", "--ablations=cap_0_80"]
    )
    assert equals.count("--ablations") == 0
    assert "--ablations=cap_0_80" in equals and "all" not in equals


def test_wrapper_refuses_heldout_final_evaluation():
    for spelling in ("--final", "--final=true", "--fin"):
        with pytest.raises(SystemExit, match="calibration-split only"):
            ablation_suite.suite_args(
                ["--ai-outcomes", "a", "--pilot-outcomes", "p", spelling]
            )


def test_script_refuses_final_in_a_subprocess():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ablation_suite.py"), "--final"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "calibration-split only" in result.stderr


def test_wrapper_selects_the_matching_no_low_effort_reference():
    got = ablation_suite.suite_args(
        [
            "--ai-outcomes",
            "a",
            "--pilot-outcomes",
            "p",
            "--exclude-sessions",
            "pilot_data/low_effort_ids.txt",
        ]
    )
    i = got.index("--frozen-reference")
    assert got[i + 1] == ablation_suite.REFERENCE_NO_LOW_EFFORT
