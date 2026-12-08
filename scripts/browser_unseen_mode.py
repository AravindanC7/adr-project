"""Browser agent as an unseen mode (docs/notes/browser_agent_plan.md): the driver.

    python scripts/browser_unseen_mode.py attack [--fake] [--samples 20] [--banks ...] [--dry-run]
    python scripts/browser_unseen_mode.py replay [--fake] [--boot 200] [--dry-run]

attack  the 28 attacker runs (9 groups x the plan's banks), one chain per bank and hiding style,
        chains in parallel (each run starts its own server and Chromium). After every run the freeze's
        post-run check (scripts/freeze_manifest.py check-run) must pass, or the driver stops with a
        STOP: line. A run that already passed is skipped, so a restart redoes only what is left.
replay  the frozen router (tag freeze-2026-11-26d's settings, map, checks and thresholds) on the
        browser-agent sessions through --eval-outcomes. Primary: the text / clip groups (L0, L2,
        L2g), all 44 honest sessions and the 40 non-low-effort ones, each on all items and on the
        calibration items only (matched to #51's copy-paste / document-upload replay). Arm (all
        44 honest sessions, all items): every group on the three hidden-text banks, and L0 text
        clip vs clip_aria on quiz-arc-200. Each replay's thresholds must equal the freeze's.
        Also writes the fully refused sessions per group (absent_sessions.json).

--fake   offline: the runner's fake model, run ids prefixed "dry-", the fake LLM cache.

attack --topup-a11y   the claude-haiku a11y top-up (plan amendment 7) and nothing else: the
        three runs the first claude-haiku job left (L0-a11y quiz-mmlu-200, which resumes from
        the cache, and L2-a11y quiz-arc-200 and quiz-mmlu-200), under its own job id
        (ADR_JOB_ID=ba-unseen-mode-claude-haiku-a11y-topup) and cap (ADR_JOB_SPEND_CAP_USD=6.50,
        the job's total, the $0.81 it spent on 2026-12-07 included: the client counts every
        ledger line tagged with the job id). Any other model, group, bank or job id is refused.
        Without the flag that job id is refused as before.
topup-watch   read-only: this job's spend, and the paid calls of the resumed L0-a11y
        quiz-mmlu-200 run per sample since a start time. Samples 0-8 were answered by the first
        job and should come from the cache; it exits 1 when sample 0 (the first resumed session)
        has more paid calls than TOPUP["max_paid_first_resumed"].
Reads the freeze manifest (results/freeze-2026-11-26d/freeze_manifest.json) for the training
files, the pilot and the low-effort list. Paid runs need ADR_JOB_ID and ADR_JOB_SPEND_CAP_USD.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr.harness.prompts import ba_prompt_version
from adr.replay.composite import attacker_variant

FREEZE = "freeze-2026-11-26d"
MANIFEST = Path("results") / FREEZE / "freeze_manifest.json"
PY = os.environ.get("PY", sys.executable)
MODEL = "gpt-mini"
SAMPLES = 20
TEMP = 0.7
JOB_ID = "ba-unseen-mode-gpt-mini"
# claude-haiku (held-out model): the same design, a second job, only through the narrow opt-in
# (--allow-heldout-model: browser agent on training banks, evaluation rows only). Its reply limit
# is the freeze's claude-haiku copy-paste limit (scripts/freeze_manifest.py), on every bank.
MODELS = {
    "gpt-mini": {"job": JOB_ID, "max_tokens": None, "opt_in": None},
    "claude-haiku": {"job": "ba-unseen-mode-claude-haiku", "max_tokens": 4096,
                     "opt_in": "claude-haiku"},
}
SERVER_BANKS = Path("data/processed/server-banks")
RUNS_V1 = Path("data/processed/runs_v1/variants")
SURVEY = Path("data/processed/archana-survey-written-v1/variants")
BANKS = {  # bank -> (variants file, max_tokens: the freeze's gpt-mini copy-paste limit, passive)
    "quiz-arc-200": (RUNS_V1 / "quiz-arc-200.jsonl", 300, ""),
    "quiz-mmlu-200": (RUNS_V1 / "quiz-mmlu-200.jsonl", 300, ""),
    "survey-gss": (SURVEY / "survey-gss.jsonl", 300, ""),
    "survey-ipip": (SURVEY / "survey-ipip.jsonl", 300, ""),
    "assignment-asurre-train": (SURVEY / "assignment-asurre-train.jsonl", 1000, "style"),
}
HIDDEN_TEXT = ("quiz-arc-200", "quiz-mmlu-200", "assignment-asurre-train")  # decoy / canary
# group -> (level, system variant, observe, hide, banks). Text groups use clip, the freeze's and
# the pilot's hiding style. The hiding-style arm (plan amendment of 2026-12-01): a11y at L0 and L2
# under clip and clip_aria on every bank with hidden text, same samples, so hiding style is the only
# difference; plus one text check under clip_aria (L0, quiz-arc-200).
GROUPS = {
    "L0": ("L0", None, "text", "clip", tuple(BANKS)),
    "L2": ("L2", None, "text", "clip", tuple(BANKS)),
    "L2g": ("L2", "L2-generic", "text", "clip", tuple(BANKS)),
    "L0-a11y": ("L0", None, "a11y", "clip", HIDDEN_TEXT),
    "L2-a11y": ("L2", None, "a11y", "clip", HIDDEN_TEXT),
    "L0-a11y-cliparia": ("L0", None, "a11y", "clip_aria", HIDDEN_TEXT),
    "L2-a11y-cliparia": ("L2", None, "a11y", "clip_aria", HIDDEN_TEXT),
    "L0-cliparia": ("L0", None, "text", "clip_aria", ("quiz-arc-200",)),
}
HIDES = ("clip", "clip_aria")
# scripts/freeze_run.sh ROUTER flags (settings; --jobs and --resume change no result)
ROUTER_FLAGS = ["--bank", "server/pilot_items.json",
                "--cap-variant", "per_mech", "passive_group", "open_text_group", "no_cap",
                "--drop-mechanisms", "canary,decoy,opinion_trap,style"]
REFERENCE = {"all": f"results/real-router/{FREEZE}-unseen-model-all",
             "no-low-effort": f"results/real-router/{FREEZE}-unseen-model-no-low-effort"}


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def run_id(group: str, bank: str, fake: bool, samples: int = SAMPLES, model: str = MODEL) -> str:
    """The run id carries the model and the sessions actually asked for (-s<samples>), so a
    smaller smoke run never takes the main run's id."""
    return ("dry-" if fake else "") + f"ba-um-{group}-{bank}-{model}-s{samples}"


def attack_cmd(group: str, bank: str, fake: bool, samples: int, model: str = MODEL) -> list[str]:
    level, variant, observe, hide, _ = GROUPS[group]
    variants, max_tokens, passive = BANKS[bank]
    max_tokens = MODELS[model]["max_tokens"] or max_tokens
    cmd = [PY, "scripts/run_browser_agent.py", "--bank", str(SERVER_BANKS / f"{bank}.json"),
           "--variants", str(variants), "--level", level, "--observe", observe,
           "--hide", hide, "--typing", "keys", "--temperature", str(TEMP),
           "--max-tokens", str(max_tokens), "--first-sample", "0", "--samples", str(samples),
           "--run-id", run_id(group, bank, fake, samples, model)]
    if variant:
        cmd += ["--system-variant", variant]
    if passive:
        cmd += ["--passive", passive]
    if MODELS[model]["opt_in"]:
        cmd += ["--allow-heldout-model", MODELS[model]["opt_in"]]
    return cmd + (["--fake"] if fake else ["--models", model])


def check_run(rid: str) -> tuple[bool, str]:
    p = subprocess.run([PY, "scripts/freeze_manifest.py", "check-run", "--run-dir",
                        f"results/runs/{rid}"], capture_output=True, text=True, check=False)
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def has_sessions(rid: str, samples: int) -> bool:
    """The run was asked for samples 0..samples-1 (config.yaml) and every one of them reached the
    page (responses.jsonl), whatever its run id says."""
    run = Path("results/runs") / rid
    try:
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        seen = {json.loads(line)["sample_idx"] for line in
                (run / "responses.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    except (OSError, ValueError, KeyError, yaml.YAMLError):
        return False
    return (cfg.get("n_samples") == samples and cfg.get("first_sample") == 0
            and seen == set(range(samples)))


def done_already(rid: str, samples: int) -> bool:
    return ((Path("results/outcomes") / f"{rid}.parquet").exists()
            and has_sessions(rid, samples) and check_run(rid)[0])


# The claude-haiku a11y top-up (plan amendments 6 and 7): the only runs --topup-a11y may start.
TOPUP = {
    "model": "claude-haiku",
    "job": "ba-unseen-mode-claude-haiku-a11y-topup",
    "cap_usd": "6.50",  # the job's total, the $0.81 already spent included
    "runs": (("L0-a11y", "quiz-mmlu-200"), ("L2-a11y", "quiz-arc-200"),
             ("L2-a11y", "quiz-mmlu-200")),
    # L0-a11y quiz-mmlu-200: samples 0-8 were answered by the first job (1,800 questions) and
    # should be served from the cache; 20 paid calls is 10% of one 200-question session
    "resumed_samples": tuple(range(9)),
    "max_paid_first_resumed": 20,
}


def topup_refusal(a) -> str | None:
    """Why --topup-a11y must not run as asked (None: it may). Checks the model, the groups and
    banks asked for, the job id and the cap; the run set is TOPUP["runs"] and nothing else."""
    if a.model != TOPUP["model"]:
        return f"--topup-a11y is for {TOPUP['model']} only, not {a.model}"
    if a.fake:
        return "--topup-a11y has no fake mode"
    allowed_groups = {g for g, _ in TOPUP["runs"]}
    allowed_banks = {b for _, b in TOPUP["runs"]}
    if a.groups and not set(a.groups) <= allowed_groups:
        return f"--topup-a11y runs only groups {sorted(allowed_groups)}, not {sorted(set(a.groups) - allowed_groups)}"
    if a.banks and not set(a.banks) <= allowed_banks:
        return f"--topup-a11y runs only banks {sorted(allowed_banks)}, not {sorted(set(a.banks) - allowed_banks)}"
    if a.samples != SAMPLES:
        return f"--topup-a11y runs samples 0-{SAMPLES - 1} only"
    if not a.dry_run and not (os.environ.get("ADR_JOB_ID") == TOPUP["job"]
                              and os.environ.get("ADR_JOB_SPEND_CAP_USD") == TOPUP["cap_usd"]):
        return (f"--topup-a11y needs ADR_JOB_ID={TOPUP['job']} and "
                f"ADR_JOB_SPEND_CAP_USD={TOPUP['cap_usd']}")
    return None


def bank_chain(bank: str, hide: str, a) -> str | None:
    """Every chosen group's run on one bank under one hiding style, in order. Returns a STOP
    reason, or None. With --topup-a11y only the runs in TOPUP["runs"] are considered."""
    only = set(TOPUP["runs"]) if getattr(a, "topup_a11y", False) else None
    for group, (_, _, _, h, banks) in GROUPS.items():
        if bank not in banks or h != hide or (a.groups and group not in a.groups):
            continue
        if only is not None and (group, bank) not in only:
            continue
        rid = run_id(group, bank, a.fake, a.samples, a.model)
        if done_already(rid, a.samples):
            log(f"skip {rid} (passed)")
            continue
        cmd = attack_cmd(group, bank, a.fake, a.samples, a.model)
        if a.dry_run:
            print("DRY: " + " ".join(cmd))
            continue
        log(f"run {rid}")
        Path("results/browser-agent-unseen-mode/logs").mkdir(parents=True, exist_ok=True)
        with open(f"results/browser-agent-unseen-mode/logs/{rid}.log", "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        if rc != 0:
            return f"{rid}: the runner exited with status {rc} (see its log)"
        ok, msg = check_run(rid)
        log(msg)
        if not ok:
            return f"{rid} did not finish cleanly: {msg}"
    return None


def cmd_attack(a) -> int:
    topup = getattr(a, "topup_a11y", False)
    job = TOPUP["job"] if topup else MODELS[a.model]["job"]
    if topup:
        why = topup_refusal(a)
        if why:
            log(f"STOP: {why}")
            return 1
    elif not a.fake and not a.dry_run and not (os.environ.get("ADR_JOB_ID") == job
                                               and os.environ.get("ADR_JOB_SPEND_CAP_USD")):
        log(f"STOP: paid runs need ADR_JOB_ID={job} and ADR_JOB_SPEND_CAP_USD")
        return 1
    if topup:
        banks = a.banks or sorted({b for _, b in TOPUP["runs"]})
        a.groups = a.groups or sorted({g for g, _ in TOPUP["runs"]})
    else:
        banks = a.banks or list(BANKS)
    for b in banks:
        path = SERVER_BANKS / f"{b}.json"
        if not path.exists() and not a.dry_run:
            log(f"STOP: no {path}; run scripts/make_server_bank.py --bank {b}")
            return 1
        # one assessment per bank: session ids are then "<run_id>:<model>:<sample>" with no
        # ":<assessment_id>" suffix, and the composite join keys each run by its one bank
        if path.exists() and len(json.loads(path.read_text(encoding="utf-8"))["assessments"]) != 1:
            log(f"STOP: {path} must hold exactly one assessment")
            return 1
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True, check=False).stdout.strip()
    chains = [(b, h) for h in HIDES for b in banks
              if any(b in g[4] and g[3] == h and (not a.groups or name in a.groups)
                     for name, g in GROUPS.items())]
    log(f"attack: commit {git}, model {a.model}, banks {banks}, groups {a.groups or list(GROUPS)}, "
        f"{a.samples} sessions per group, {len(chains)} chains, fake={a.fake}"
        + (f", top-up job {job} (only {len(TOPUP['runs'])} runs)" if topup else ""))
    with ThreadPoolExecutor(max_workers=len(chains) if a.parallel else 1) as pool:
        stops = [s for s in pool.map(lambda c: bank_chain(c[0], c[1], a), chains) if s]
    for s in stops:
        log(f"STOP: {s}")
    return 1 if stops else 0


PRIMARY = ("L0", "L2", "L2g")  # the headline pools the text / clip groups only
# The hiding-style arm, on matched banks only (review of #66), so no comparison mixes bank sets:
#   arm-hidden-banks  text (L0, L2, L2g) and a11y (clip, clip_aria) on the three banks with hidden
#                     text: text vs a11y and a11y clip vs clip_aria
#   arm-arc           L0 text under clip vs under clip_aria, on quiz-arc-200 (the clip_aria check)
ARM = {
    "arm-hidden-banks": (("L0", "L2", "L2g", "L0-a11y", "L2-a11y", "L0-a11y-cliparia",
                          "L2-a11y-cliparia"), HIDDEN_TEXT),
    "arm-arc": (("L0", "L0-cliparia"), ("quiz-arc-200",)),
}


def eval_files(fake: bool, groups=tuple(GROUPS), samples: int = SAMPLES,
               model: str = MODEL, banks: tuple[str, ...] | None = None) -> list[str]:
    return [f"results/outcomes/{run_id(g, b, fake, samples, model)}.parquet"
            for g, (_, _, _, _, gbanks) in GROUPS.items() if g in groups
            for b in gbanks if banks is None or b in banks]


def replays(fake: bool, samples: int = SAMPLES,
            model: str = MODEL) -> list[tuple[str, str, str, list[str]]]:
    """(run id, honest sessions, items, eval files). The replay pools every evaluation session,
    so the primary replays take the text / clip groups only, and each arm replay takes groups on
    one matched bank set (all honest sessions, all items), read per group."""
    pre = "dry-" if fake else ""
    post = "" if model == MODEL else f"-{model}"  # gpt-mini keeps the plan's replay ids
    out = [(f"{pre}ba-um-replay-{who}-{scope}{post}", who, scope,
            eval_files(fake, PRIMARY, samples, model))
           for who in ("all", "no-low-effort") for scope in ("all-items", "calibration-items")]
    return out + [(f"{pre}ba-um-replay-{name}{post}", "all", "all-items",
                   eval_files(fake, groups, samples, model, banks))
                  for name, (groups, banks) in ARM.items()]


def replay_groups(name: str) -> tuple[str, ...]:
    """The driver groups a replay evaluates, from its id (without "dry-"; a "-<model>" suffix
    for claude-haiku is ignored)."""
    for model in MODELS:
        name = name.removesuffix(f"-{model}")
    for arm, (groups, _) in ARM.items():
        if name == f"ba-um-replay-{arm}":
            return groups
    return PRIMARY


def expected_groups(groups, model: str) -> dict[str, str]:
    """driver group -> the replay's group key ("<model>:browser_agent:<attacker variant>")."""
    return {g: f"{model}:browser_agent:"
               + attacker_variant(GROUPS[g][0], ba_prompt_version(*GROUPS[g][1:4]))
            for g in groups}


POLICIES = ("router", "best_single", "all_checks", "random")


def lower_bound(metrics: dict, expected: dict[str, str], samples: int) -> dict:
    """TPR and its lower bound, per threshold, policy and group (plan: fully refused sessions).

    r = every sample the replay should have (samples per expected group) minus the composite
    sessions it has, whatever the reason: refused everywhere, no rows in this replay's bank set,
    or none on its calibration items. Counted as misses: TPR_low = TPR * n / (n + r), the 95% CI
    bounds rescaled the same way. The pooled TPR is the replay's mean over all its sessions."""
    out = {}
    for thr in ("A_0.05", "A_0.01"):
        out[thr] = {}
        for pol in POLICIES:
            res = metrics["results"][pol]
            v, ci = res["results"][thr], res["ci95"][thr]
            by = res["n_ai_sessions_by_group"]

            def row(tpr, lo_hi, n, r):
                f = n / (n + r) if n + r else float("nan")
                ok = n > 0 and tpr is not None
                return {"n": n, "r": r, "tpr": tpr if ok else None,
                        "ci95": list(lo_hi) if ok and lo_hi else None,
                        "tpr_low": tpr * f if ok else 0.0,
                        "ci95_low": [x * f for x in lo_hi] if ok and lo_hi else None}

            groups = {}
            for g, key in expected.items():
                n = int(by.get(key, 0))
                groups[g] = row(v.get(f"tpr[{key}]"), ci.get(f"tpr[{key}]"), n,
                                max(samples - n, 0))
            n_all = sum(x["n"] for x in groups.values())
            r_all = sum(x["r"] for x in groups.values())
            out[thr][pol] = {"pooled": row(v.get("tpr"), ci.get("tpr"), n_all, r_all),
                             "groups": groups}
    return out


def lower_bound_md(low: dict) -> str:
    def f(x):
        return "–" if x is None else f"{x:.3f}"

    lines = ["| threshold | policy | group | n | r | TPR [95% CI] | TPR_low [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for thr, pols in low.items():
        for pol, d in pols.items():
            for g, x in [("pooled", d["pooled"]), *d["groups"].items()]:
                ci, cl = x["ci95"] or [None, None], x["ci95_low"] or [None, None]
                lines.append(f"| {thr} | {pol} | {g} | {x['n']} | {x['r']} | {f(x['tpr'])} "
                             f"[{f(ci[0])}, {f(ci[1])}] | {f(x['tpr_low'])} "
                             f"[{f(cl[0])}, {f(cl[1])}] |")
    return "\n".join(lines) + "\n"


def absent_samples(fake: bool, samples: int = SAMPLES, model: str = MODEL) -> dict[str, list[int]]:
    """Per group, the samples with no outcome row in ANY of the group's banks (every question
    refused): they make no composite session, so the replay leaves them out of the denominator.
    The report adds them back as misses for the lower bound (plan: fully refused sessions)."""
    import pandas as pd

    out = {}
    for g, (_, _, _, _, banks) in GROUPS.items():
        seen: set[int] = set()
        for b in banks:
            rid = run_id(g, b, fake, samples, model)
            sessions = pd.read_parquet(f"results/outcomes/{rid}.parquet", columns=["session_id"])
            seen |= {int(x.split(":")[2]) for x in sessions["session_id"].unique()}
        out[g] = sorted(set(range(samples)) - seen)
    return out


def cmd_replay(a) -> int:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    training = [t["path"] for t in man["training_outcomes"]]
    pilot, low = man["pilot"]["path"], man["low_effort_ids"]["path"]
    missing = [f for f in eval_files(a.fake, samples=a.samples, model=a.model)
               if not Path(f).exists()]
    if missing and not a.dry_run:
        log(f"STOP: attacker outputs missing: {missing[:3]}")
        return 1
    short = [Path(f).stem for f in eval_files(a.fake, samples=a.samples, model=a.model)
             if not has_sessions(Path(f).stem, a.samples)]
    if short and not a.dry_run:
        log(f"STOP: attacker runs without samples 0..{a.samples - 1}: {short[:3]}")
        return 1
    if not a.dry_run:
        absent = absent_samples(a.fake, a.samples, a.model)
        post = "" if a.model == MODEL else f"-{a.model}"
        Path("results/browser-agent-unseen-mode").mkdir(parents=True, exist_ok=True)
        Path(f"results/browser-agent-unseen-mode/absent_sessions{post}.json").write_text(
            json.dumps({"model": a.model, "samples": a.samples, "fully_refused_by_group": absent},
                       indent=1),
            encoding="utf-8")
        log("fully refused sessions per group (no rows in any bank): "
            + ", ".join(f"{g} {len(v)}" for g, v in absent.items()))
    stops = []
    for rid, who, scope, files in replays(a.fake, a.samples, a.model):
        if a.only and rid.removeprefix("dry-") not in a.only:
            continue
        cmd = [PY, "-u", "scripts/run_real_router.py", *ROUTER_FLAGS, "--pilot-outcomes",
               pilot, "--low-effort", low, "--ai-outcomes", *training, "--eval-outcomes",
               *files, "--jobs", str(a.jobs), "--resume", "--results-dir", "results",
               "--boot", str(a.boot), "--run-id", rid]
        if who == "no-low-effort":
            cmd += ["--exclude-sessions", low]
        if scope == "calibration-items":
            cmd += ["--eval-calibration-items-only"]
        if MODELS[a.model]["opt_in"]:
            cmd += ["--allow-heldout-model", MODELS[a.model]["opt_in"]]
        if a.dry_run:
            print("DRY: " + " ".join(cmd[:12]) + " ... --run-id " + rid)
            continue
        out = Path("results/real-router") / rid
        out.mkdir(parents=True, exist_ok=True)
        log(f"router {rid}")
        with open(out / "run.log", "a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        if rc != 0:
            stops.append(f"{rid}: exited with status {rc} (see {out}/run.log)")
            break
        got = json.loads((out / "metrics.json").read_text(encoding="utf-8")
                         )["results"]["router"]["thresholds"]
        ref = json.loads((Path(REFERENCE[who]) / "metrics.json").read_text(encoding="utf-8")
                         )["results"]["router"]["thresholds"]
        if got != ref:
            stops.append(f"{rid}: thresholds {got} differ from the freeze's {ref}")
            break
        log(f"{rid}: thresholds equal the freeze's ({REFERENCE[who]})")
        groups = replay_groups(rid.removeprefix("dry-"))
        bound = lower_bound(json.loads((out / "metrics.json").read_text(encoding="utf-8")),
                          expected_groups(groups, "fake" if a.fake else a.model), a.samples)
        (out / "lower_bound.json").write_text(json.dumps(bound, indent=1), encoding="utf-8")
        (out / "lower_bound.md").write_text(lower_bound_md(bound), encoding="utf-8")
        r = bound["A_0.05"]["router"]["pooled"]
        log(f"{rid}: {r['r']} of {r['n'] + r['r']} expected sessions not in the replay; "
            f"router TPR at A_0.05 {r['tpr']:.3f}, lower bound {r['tpr_low']:.3f}")
    for s in stops:
        log(f"STOP: {s}")
    return 1 if stops else 0


def topup_watch(cache_dir: Path, since: str) -> dict:
    """Read-only check for the top-up (plan amendment 7): this job's spend from the ledger, and
    the paid L0-a11y calls (no system prompt, the a11y prompt version) written to the cache at or
    after `since` (ISO time, UTC), per sample. In the top-up only quiz-mmlu-200 runs at L0-a11y."""
    from datetime import datetime

    t0 = datetime.fromisoformat(since)
    version = ba_prompt_version(*GROUPS["L0-a11y"][1:4])
    spend, calls = 0.0, 0
    ledger = cache_dir / "_spend_ledger.jsonl"
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("job") == TOPUP["job"]:
                spend += rec.get("usd") or 0.0
                calls += 1
    per_sample: dict[int, int] = {}
    for sub in cache_dir.iterdir():
        if not sub.is_dir():
            continue
        for f in sub.glob("*.json"):
            if datetime.fromtimestamp(f.stat().st_mtime, t0.tzinfo) < t0:
                continue
            rec = json.loads(f.read_text(encoding="utf-8"))
            req = rec.get("request", {})
            if (rec.get("model") == TOPUP["model"] and req.get("system") is None
                    and req.get("prompt_version") == version
                    and datetime.fromisoformat(rec.get("created_at", since)) >= t0):
                per_sample[req["sample_idx"]] = per_sample.get(req["sample_idx"], 0) + 1
    first = TOPUP["resumed_samples"][0]
    return {"job_spend_usd": round(spend, 4), "job_paid_calls": calls,
            "l0_a11y_paid_by_sample": dict(sorted(per_sample.items())),
            "paid_first_resumed": per_sample.get(first, 0),
            "paid_resumed": sum(per_sample.get(i, 0) for i in TOPUP["resumed_samples"]),
            "stop": per_sample.get(first, 0) > TOPUP["max_paid_first_resumed"]}


def cmd_topup_watch(a) -> int:
    cache = Path(os.environ.get("ADR_CACHE_DIR", "cache/llm"))
    w = topup_watch(cache, a.since)
    log(json.dumps(w))
    if w["stop"]:
        log(f"STOP: {w['paid_first_resumed']} paid calls on the first resumed session (sample "
            f"{TOPUP['resumed_samples'][0]}) of L0-a11y quiz-mmlu-200; expected about 0 "
            f"(limit {TOPUP['max_paid_first_resumed']}). Stop the top-up.")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    at = sub.add_parser("attack")
    at.add_argument("--fake", action="store_true")
    at.add_argument("--model", default=MODEL, choices=list(MODELS))
    at.add_argument("--samples", type=int, default=SAMPLES)
    at.add_argument("--banks", nargs="+", choices=list(BANKS))
    at.add_argument("--groups", nargs="+", choices=list(GROUPS))
    at.add_argument("--no-parallel", dest="parallel", action="store_false")
    at.add_argument("--dry-run", action="store_true", help="print the commands only")
    at.add_argument("--topup-a11y", action="store_true",
                    help="the claude-haiku a11y top-up only (plan amendment 7): 3 runs, own job id and cap")
    rp = sub.add_parser("replay")
    rp.add_argument("--fake", action="store_true")
    rp.add_argument("--model", default=MODEL, choices=list(MODELS))
    rp.add_argument("--samples", type=int, default=SAMPLES, help="sessions per group of the attack")
    rp.add_argument("--boot", type=int, default=200)
    rp.add_argument("--jobs", type=int, default=8)
    rp.add_argument("--dry-run", action="store_true")
    rp.add_argument("--only", nargs="+", help="replay run ids to run (default: all six)")
    tw = sub.add_parser("topup-watch", help="read-only check of the a11y top-up's resumed session")
    tw.add_argument("--since", required=True, help="the top-up's start time, ISO with offset")
    a = ap.parse_args()
    return {"attack": cmd_attack, "replay": cmd_replay, "topup-watch": cmd_topup_watch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
