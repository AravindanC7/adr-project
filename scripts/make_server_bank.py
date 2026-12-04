"""Turn a training bank into the server's item-bank JSON, for the browser-agent runner (--bank).

    python scripts/make_server_bank.py --bank quiz-arc-200 survey-gss [--out data/processed/server-banks]

The server (server/app.py load_bank) reads one JSON file {"items": [...], "assessments": [...]};
the training banks are an assessment JSON plus a shared items.jsonl:
    quiz-arc-200, quiz-mmlu-200                  data/processed/runs_v1/
    survey-gss, survey-ipip, assignment-asurre-train   data/processed/archana-survey-written-v1/
Only training banks: the held-out survey (OSMI) and any item that is not train split are refused.
Output goes under data/ (gitignored), one file per bank, items in the bank's display order.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adr.contracts import Assessment, Item

SOURCES = {
    "quiz-arc-200": Path("data/processed/runs_v1"),
    "quiz-mmlu-200": Path("data/processed/runs_v1"),
    "survey-gss": Path("data/processed/archana-survey-written-v1"),
    "survey-ipip": Path("data/processed/archana-survey-written-v1"),
    "assignment-asurre-train": Path("data/processed/archana-survey-written-v1"),
}
HELDOUT_SOURCE = "asurre_osmi_2017_18"


def server_bank(bank: str) -> dict:
    data = SOURCES[bank]
    assessment = Assessment.model_validate_json(
        (data / "assessments" / f"{bank}.json").read_text(encoding="utf-8"))
    items: dict[str, Item] = {}
    for line in (data / "items.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = Item.model_validate_json(line)
            items[it.item_id] = it
    out = []
    for iid in assessment.item_ids:
        it = items[iid]
        if it.source == HELDOUT_SOURCE or it.split != "train":
            raise SystemExit(f"{bank}: {iid} is held out ({it.source}, {it.split})")
        out.append(it.model_dump(mode="json"))
    return {"items": out, "assessments": [assessment.model_dump(mode="json")]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", nargs="+", required=True, choices=sorted(SOURCES))
    ap.add_argument("--out", type=Path, default=Path("data/processed/server-banks"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for bank in a.bank:
        path = a.out / f"{bank}.json"
        path.write_text(json.dumps(server_bank(bank), ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        print(f"{bank}: {path}")


if __name__ == "__main__":
    main()
