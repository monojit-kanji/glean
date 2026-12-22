"""Step 1 (CPU): build the question pool for one dataset.

    python -m src.data.prepare --dataset triviaqa [--dry-run]

Writes data/processed/<dataset>/questions.jsonl and manifest.json.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

from src.data.loaders import load_questions
from src.utils.config import add_common_args, load_config, processed_file
from src.utils.logging_utils import write_json


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--dry-run", action="store_true", help="print counts, write nothing")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)

    recs = load_questions(cfg)
    root = Path(cfg["paths"]["raw_data_root"])
    files = cfg["dataset"].get("files") or [cfg["dataset"]["file"]]
    lab = collections.Counter(r["provided_label"] for r in recs)
    print(f"[{args.dataset}] {len(recs)} questions; provided labels: {dict(lab)}")
    print("example:", json.dumps(recs[0], ensure_ascii=False)[:400])
    if args.dry_run:
        return
    out = processed_file(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    if out.exists() and out.read_text(encoding="utf-8") == text:
        print(f"{out} unchanged")
        return
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out)  # atomic: parallel jobs never see a half-written pool
    write_json(out.parent / "manifest.json", {
        "dataset": args.dataset, "n": len(recs),
        "n_samples": cfg["dataset"].get("n_samples"), "sample_seed": cfg["dataset"]["sample_seed"],
        "sources": [{"path": str(root / f), "sha256": _sha256(root / f)} for f in files],
    })
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
