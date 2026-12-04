"""Serve the exact variants a run was frozen with (browser-agent unseen-mode run). Owner: Arav.

The server (server/app.py build_variants) builds trap variants itself with generate(item, seed=0).
The freeze's banks were generated with another seed (29), so the server's decoys and canaries
would differ from the ones the copy-paste and document-upload attackers saw. FrozenVariant wraps
a mechanism so that, for the items in a variants file, the server gets the stored variant back
unchanged (same visible text, hidden text, decoy option and canary token, same variant_id), and
scoring is the mechanism's own. The server code is not changed.

Opinion traps change nothing visible; their stored variants carry the human answer distribution
in `hidden`, which is all their score() reads, so no distribution store is needed here.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from adr.contracts import Item, Mechanism, RenderedItem, Response, Telemetry


class FrozenVariant:
    """A mechanism that serves stored variants: applies only to items that have one."""

    def __init__(self, base: Mechanism, variants: Mapping[str, RenderedItem]) -> None:
        wrong = [v.variant_id for v in variants.values() if v.mechanism != base.name]
        if wrong:
            raise ValueError(f"{base.name}: stored variants of another mechanism: {wrong[:3]}")
        self.base = base
        self.name = base.name
        self.outcomes = base.outcomes
        self._variants = dict(variants)

    def applies_to(self, item: Item) -> bool:
        return item.item_id in self._variants

    def generate(self, item: Item, seed: int) -> RenderedItem:
        del seed  # the stored variant, whatever the server's seed
        return self._variants[item.item_id]

    def score(self, rendered: RenderedItem, response: Response, telemetry: Telemetry | None) -> str:
        return self.base.score(rendered, response, telemetry)


def read_variants(path: str | Path) -> list[RenderedItem]:
    return [RenderedItem.model_validate_json(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def frozen_mechanisms(path: str | Path) -> dict[str, FrozenVariant]:
    """One FrozenVariant per mechanism in a variants file (plain variants are skipped: the server
    adds its own plain variant, the same for every item). At most one stored variant per item and
    mechanism, as in the freeze's banks."""
    from adr.harness.registry import get_mechanism

    by_mech: dict[str, dict[str, RenderedItem]] = {}
    for v in read_variants(path):
        if v.mechanism is None:
            continue
        per = by_mech.setdefault(v.mechanism, {})
        if v.item_id in per:
            raise ValueError(f"{path}: two {v.mechanism} variants for {v.item_id}")
        per[v.item_id] = v
    return {name: FrozenVariant(get_mechanism(name), vs) for name, vs in sorted(by_mech.items())}
