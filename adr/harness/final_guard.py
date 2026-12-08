"""The held-out guard for attacker runs (docs/CONTRIBUTING.md section 8). Owner: Arav.

The held-out model (claude-haiku, `heldout: true` in configs/models.yaml) and the held-out survey
(OSMI, split `heldout_survey`) are used ONLY in the final evaluation, once. Every attacker driver
calls `check_final` before its first API call:

  * without --final: refuse any held-out model, held-out-split item or OSMI item;
  * with --final: the run id must contain "final", so final outputs can never be mistaken for, or
    overwrite, a training run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

HELDOUT_SOURCE = "asurre_osmi_2017_18"
# The one explicit exception (browser-agent unseen-mode run, docs/notes/browser_agent_plan.md):
# with --allow-heldout-model, the held-out model may run as a BROWSER AGENT on the training banks,
# and those rows may be evaluation rows of the replay. Its copy-paste and document-upload rows (the
# freeze's final runs) stay refused, and so does the held-out survey, for every model.
HELDOUT_OPT_IN = {"claude-haiku": "browser_agent"}  # model -> the only attack mode it opens


def check_browser_models(client, models: Iterable[str], allow_heldout_model: str | None) -> None:
    """Browser-agent runs: refuse every held-out model except the opted-in one."""
    if allow_heldout_model is not None and HELDOUT_OPT_IN.get(allow_heldout_model) != "browser_agent":
        raise SystemExit(f"no browser-agent opt-in for {allow_heldout_model!r} "
                         f"(only {sorted(HELDOUT_OPT_IN)})")
    held = [m for m in models if client.spec(m).heldout and m != allow_heldout_model]
    if held:
        raise SystemExit(f"{held} is the held-out model: not in browser-agent runs without "
                         "--allow-heldout-model (docs/notes/browser_agent_plan.md)")


def opt_in_scope(allow_heldout_model: str | None) -> dict | None:
    """The opt-in and its scope, as recorded in run configs and replay metrics."""
    if allow_heldout_model is None:
        return None
    return {"model": allow_heldout_model, "attack_mode": HELDOUT_OPT_IN[allow_heldout_model],
            "banks": "training banks only; the held-out survey (OSMI) is refused",
            "replay": "--eval-outcomes only: evaluation sessions, never the map, checks or "
                      "thresholds"}


def heldout_items(items: Mapping, item_ids: Iterable[str]) -> list[str]:
    """Item ids that belong to the held-out survey (by source or by split)."""
    return [
        i for i in item_ids if items[i].source == HELDOUT_SOURCE or items[i].split != "train"
    ]


def check_final(
    client, models: Iterable[str], items: Mapping, item_ids: Iterable[str], final: bool, run_id: str
) -> None:
    """Raise SystemExit unless this run may touch what it is about to touch."""
    held_models = [m for m in models if client.spec(m).heldout]
    held_items = heldout_items(items, item_ids)
    if not final and (held_models or held_items):
        what = []
        if held_models:
            what.append(f"held-out model(s) {held_models}")
        if held_items:
            what.append(f"{len(held_items)} held-out survey item(s)")
        raise SystemExit(
            f"refusing {' and '.join(what)} without --final: the held-out model and survey run "
            "only in the final evaluation (docs/CONTRIBUTING.md section 8)"
        )
    if final and "final" not in run_id:
        raise SystemExit(f"--final runs need a run id containing 'final' (got {run_id!r})")
