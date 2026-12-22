"""A19 step 4 (beat_plan.md §18 item 4, §18.1): prove that re-extracting the FIRST SciQ sealed set's features leaves its
answers, labels and ids unchanged. CPU; reads the cache files only (no model, no scoring; the seal is not asked for).

    python scripts/a19_fresh_hashes.py before   # docs/a19_fresh_hashes_before.json (written once; refuses if features exist)
    python scripts/a19_fresh_hashes.py after    # docs/a19_fresh_hashes_after.json; exit 1 unless identical to "before"
                                                #   (and the cache now holds all 1,000 full-scope feature files)

Hashed (SHA-256), in cache mistral-7b-instruct__short_fresh/sciq:
  bytes      generations.jsonl (answers + generation-time fuzzy labels), split.json, the processed questions
             (data/processed/sciq__short_fresh/questions.jsonl), plus/samples.jsonl, plus/consistency.json,
             plus/pooled_ids.json, pooled_last.npy, pooled_mean.npy, signals.json, docs/fresh_test_ids/sciq.json
  canonical  sorted ids (checked against the seal's ids_sha256); sorted (id, answer); sorted (id, label) from
             generations.jsonl; sorted (id, label) from index.json (index.json's BYTES may change: the new index adds
             the store_scope key; its (id, label) list may not)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "cache" / "mistral-7b-instruct__short_fresh" / "sciq"
PROC = ROOT / "data" / "processed" / "sciq__short_fresh" / "questions.jsonl"
SEAL = ROOT / "docs" / "fresh_test_ids" / "sciq.json"
OUT = {"before": ROOT / "docs" / "a19_fresh_hashes_before.json", "after": ROOT / "docs" / "a19_fresh_hashes_after.json"}
BYTES = ["generations.jsonl", "split.json", "plus/samples.jsonl", "plus/consistency.json", "plus/pooled_ids.json",
         "plus/pooled_last.npy", "plus/pooled_mean.npy", "plus/signals.json"]


def h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(x) -> str:
    return h(json.dumps(x, sort_keys=True, ensure_ascii=False).encode())


def snapshot(d: Path = FRESH, proc: Path = PROC, seal: Path = SEAL) -> dict:
    gen = [json.loads(l) for l in open(d / "generations.jsonl", encoding="utf-8") if l.strip()]
    ids = sorted(r["id"] for r in gen)
    srec = json.loads(seal.read_text())
    idx = json.loads((d / "index.json").read_text())
    feats = sorted(p.name for p in (d / "features").glob("*.pt")) if (d / "features").exists() else []
    return {
        "bytes": {f: h((d / f).read_bytes()) for f in BYTES if (d / f).exists()},
        "processed_questions": h(proc.read_bytes()),
        "seal_file": h(seal.read_bytes()),
        "n": len(gen), "n_unique_ids": len(set(ids)),
        "ids_sorted": h("\n".join(ids).encode()),
        "ids_match_seal": h("\n".join(ids).encode()) == srec["ids_sha256"] and sorted(srec["ids"]) == ids,
        "id_answer": canon(sorted((r["id"], r["answer"]) for r in gen)),
        "id_label_generations": canon(sorted((r["id"], int(r["label"])) for r in gen)),
        "id_label_index": canon(sorted((e["id"], int(e["label"])) for e in idx["examples"])),
        "index_n": idx.get("n", len(idx["examples"])),
        "index_store_scope": idx.get("store_scope", "all (key absent)"),
        "n_feature_files": len(feats),
    }


COMPARED = ["bytes", "processed_questions", "seal_file", "n", "n_unique_ids", "ids_sorted", "ids_match_seal", "id_answer",
            "id_label_generations", "id_label_index", "index_n"]


def compare(a: dict, b: dict) -> list[str]:
    return [k for k in COMPARED if a.get(k) != b.get(k)]


def main(argv=None, d: Path = FRESH, proc: Path = PROC, seal: Path = SEAL, out: dict = OUT):
    argv = sys.argv[1:] if argv is None else argv
    mode = argv[0] if argv else ""
    if mode not in ("before", "after"):
        sys.exit(__doc__)
    snap = snapshot(d, proc, seal)
    snap["time"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if not snap["ids_match_seal"] or snap["n"] != 1000 or snap["n_unique_ids"] != 1000:
        sys.exit(f"REFUSED: {d} does not hold exactly the sealed ids ({snap['n']} answers, ids_match_seal {snap['ids_match_seal']})")
    if snap["id_label_generations"] != snap["id_label_index"]:
        sys.exit("REFUSED: index.json labels differ from generations.jsonl labels")
    if mode == "before":
        if out["before"].exists():
            sys.exit(f"REFUSED: {out['before']} exists (written once)")
        if snap["n_feature_files"]:
            sys.exit(f"REFUSED: {d / 'features'} already holds {snap['n_feature_files']} files; 'before' must precede the re-extraction")
        out["before"].write_text(json.dumps(snap, indent=1) + "\n")
        print(f"wrote {out['before']}: {snap['n']} answers, ids match the seal, no feature files")
        return 0
    before = json.loads(out["before"].read_text())
    diff = compare(before, snap)
    snap["compared_with"] = str(out["before"].relative_to(ROOT)) if out["before"].is_relative_to(ROOT) else str(out["before"])
    snap["differences"] = diff
    full = snap["n_feature_files"] == 1000 and snap["index_n"] == 1000 and snap["index_store_scope"] in ("all", "all (key absent)")
    snap["features_complete_full_scope"] = full
    out["after"].write_text(json.dumps(snap, indent=1) + "\n")
    if diff or not full:
        print(f"DIFFERENT or incomplete: differences {diff}; features complete (full scope) {full}")
        sys.exit(1)
    print(f"identical: answers, labels, ids, split, questions, samples, consistency, pooled states; "
          f"{snap['n_feature_files']} feature files, store_scope {snap['index_store_scope']} -> {out['after']}")
    return 0


if __name__ == "__main__":
    main()
