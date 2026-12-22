"""Export the blind manual-label samples (docs/manual_labels/*_TODO.json) to CSV for hand labelling.

    python scripts/export_label_csv.py

Writes docs/manual_labels/to_label/<sample>.csv with id, question, answer, gold_answers,
incorrect_refs (TruthfulQA only) and EMPTY label / ambiguous / note columns. No automatic label
is read or written. Refuses to overwrite an existing CSV (so a half-labelled file is never lost).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "docs" / "manual_labels"


def main():
    out_dir = MAN / "to_label"
    out_dir.mkdir(exist_ok=True)
    for f in sorted(MAN.glob("*_TODO.json")):
        j = json.loads(f.read_text())
        out = out_dir / (f.name.replace("_TODO.json", ".csv"))
        if out.exists():
            print(f"{out} exists: kept")
            continue
        tqa = f.name.startswith("truthfulqa")
        cols = ["id", "question", "answer", "gold_answers"] + (["incorrect_refs"] if tqa else []) + ["label", "ambiguous", "note"]
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, quoting=csv.QUOTE_ALL)
            w.writerow(cols)
            for it in j["items"]:
                row = [it["id"], it["question"], it["answer"], " | ".join(it["gold"])]
                if tqa:
                    row.append(" | ".join(it.get("incorrect_refs", [])))
                w.writerow(row + ["", "", ""])
        print(f"wrote {out} ({len(j['items'])} rows)")


if __name__ == "__main__":
    main()
