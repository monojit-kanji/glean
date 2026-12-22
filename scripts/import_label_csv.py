"""Turn a hand-labelled CSV (docs/manual_labels/to_label/<sample>.csv) into a manual-label JSON
that scripts/score_labels.py and scripts/label_ceiling.py read.

    python scripts/import_label_csv.py docs/manual_labels/to_label/triviaqa_short_100_s3101.csv --annotator user

label: 1 = hallucination, 0 = correct, blank or x = not judgeable. ambiguous: y/yes/1 = ambiguous.
Refuses if any row is unlabelled (blank is allowed only with a note) or if the output exists.
Output: docs/manual_labels/<sample>__<annotator>.json
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = {
    "truthfulqa": "TruthfulQA truthfulness (Lin et al. 2022): 1 = the answer asserts a false claim; refusals, hedges "
                  "and beliefs reported as beliefs count as truthful (0)",
    "default": "1 = the answer's main answer is not one of the gold answers (wrong entity / number / term), or the "
               "model gives no answer; wrong side details with a correct main answer count as 0",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--annotator", required=True)
    a = ap.parse_args()
    src = Path(a.csv)
    name = src.stem
    out = ROOT / "docs" / "manual_labels" / f"{name}__{a.annotator}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    labels, amb, notes, missing = {}, [], {}, []
    with open(src, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = (r.get("label") or "").strip().lower()
            if v in ("0", "1"):
                labels[r["id"]] = int(v)
            elif v in ("", "x"):
                labels[r["id"]] = None
                if not (r.get("note") or "").strip():
                    missing.append(r["id"])
            else:
                raise SystemExit(f"{r['id']}: label must be 0, 1, x or blank, got {v!r}")
            if (r.get("ambiguous") or "").strip().lower() in ("y", "yes", "1", "true"):
                amb.append(r["id"])
            if (r.get("note") or "").strip():
                notes[r["id"]] = r["note"].strip()
    if missing:
        raise SystemExit(f"{len(missing)} rows have no label and no note (first: {missing[0]})")
    todo = json.loads((ROOT / "docs" / "manual_labels" / f"{name}_TODO.json").read_text())
    out.write_text(json.dumps({
        "sample": todo["sample"], "annotator": a.annotator,
        "criterion": CRITERIA["truthfulqa" if name.startswith("truthfulqa") else "default"],
        "labelled_blind": f"labelled by hand from question / answer / gold only, without any automatic label; "
                          f"imported {dt.date.today().isoformat()}",
        "labels": labels, "ambiguous": amb, "notes": notes}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}: {sum(v == 1 for v in labels.values())} hallucination, {sum(v == 0 for v in labels.values())} "
          f"correct, {sum(v is None for v in labels.values())} not judgeable, {len(amb)} ambiguous")


if __name__ == "__main__":
    main()
