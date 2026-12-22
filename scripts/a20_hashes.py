"""A20 (beat_plan.md §19.6): prove that the existing A17 answers and labels are unchanged before and after A20 (CPU).

    python scripts/a20_hashes.py before   # writes docs/a20_a17_hashes_before.json once (refuses to overwrite)
    python scripts/a20_hashes.py check    # compares with "before"; writes nothing; exit 1 on any difference
    python scripts/a20_hashes.py after    # compares, writes docs/a20_a17_hashes_after.json ("differences": [...]); exit 1 on any

Hashed (bytes, unless noted): the A17 master cache <preset>__short_a17/sciq and its views short_a17_5k / short_a17_7k5
(generations.jsonl, index.json, split.json, labels/*.json), the master's processed questions, the A17 pool file; a canonical
hash of every master (id, question, answer, label); the feature listings (names, sizes, symlink targets; not contents).
"after" also checks, once the fresh_a20 cache exists, that its rows equal the master's rows for the sealed ids (A20 never
generated new answers for fresh_a20) and that its ids equal the seal.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "cache"
M = C / "mistral-7b-instruct__short_a17" / "sciq"
VIEWS = [C / f"mistral-7b-instruct__short_a17_{s}" / "sciq" for s in ("5k", "7k5")]
PROC = ROOT / "data" / "processed" / "sciq__short_a17" / "questions.jsonl"
POOL = ROOT / "data" / "plus" / "sciq_a17_ids.json"
FRESH = C / "mistral-7b-instruct__short_fresh_a20" / "sciq"
SEAL = ROOT / "docs" / "fresh_test_ids" / "sciq_fresh_a20.json"
BEFORE, AFTER = ROOT / "docs" / "a20_a17_hashes_before.json", ROOT / "docs" / "a20_a17_hashes_after.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p: Path) -> dict:
    with open(p, encoding="utf-8") as fh:
        return {r["id"]: r for r in map(json.loads, filter(str.strip, fh))}


def listing(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.glob("*.pt")):
        h.update(f"{p.name}\t{p.lstat().st_size}\t{p.resolve() if p.is_symlink() else ''}\n".encode())
    return h.hexdigest()


def snapshot(m: Path = M, views=VIEWS, proc: Path = PROC, pool: Path = POOL) -> dict:
    s = {}
    for d in [m, *views]:
        k = d.parent.name
        for f in ["generations.jsonl", "index.json", "split.json", *sorted(f"labels/{x.name}" for x in (d / "labels").glob("*.json"))]:
            s[f"{k}/{f}"] = sha(d / f)
        s[f"{k}/features (listing)"] = listing(d / "features")
    s["processed questions"] = sha(proc)
    s["A17 pool file"] = sha(pool)
    g = rows(m / "generations.jsonl")
    s["master (id, question, answer, label) canonical"] = hashlib.sha256(json.dumps(
        [[i, g[i]["question"], g[i]["answer"], int(g[i]["label"])] for i in sorted(g)], ensure_ascii=False).encode()).hexdigest()
    s["master n answers"] = len(g)
    return s


def fresh_check(m: Path = M, fresh: Path = FRESH, seal: Path = SEAL) -> dict | None:
    if not (fresh / "generations.jsonl").exists():
        return None
    ids = json.loads(seal.read_text())["ids"]
    f, g = rows(fresh / "generations.jsonl"), rows(m / "generations.jsonl")
    lab = json.loads((fresh / "labels" / "fuzzy.json").read_text())["labels"]
    return {"n": len(f), "ids_equal_seal": sorted(f) == sorted(ids) and json.loads((fresh / "split.json").read_text())["test"] == ids,
            "rows_equal_master": all(f[i] == g[i] for i in ids),
            "labels_equal_master": all(int(lab[i]) == int(g[i]["label"]) for i in ids)}


def main(argv=None, before: Path = BEFORE, after: Path = AFTER, **kw) -> int:
    mode = (argv if argv is not None else sys.argv[1:])[0]
    snap_kw = {k: v for k, v in kw.items() if k in ("m", "views", "proc", "pool")}
    now = snapshot(**snap_kw)
    if mode == "before":
        if before.exists():
            sys.exit(f"{before} exists: written once")
        before.write_text(json.dumps(now, indent=1) + "\n")
        print(f"wrote {before.name}: {len(now)} entries, master {now['master n answers']} answers")
        return 0
    old = json.loads(before.read_text())
    diff = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    if mode == "check":
        print("A17 answers/labels unchanged" if not diff else f"CHANGED: {diff}")
        return 1 if diff else 0
    fc = fresh_check(kw.get("m", M), kw.get("fresh", FRESH), kw.get("seal", SEAL))
    ok = not diff and (fc is None or (fc["ids_equal_seal"] and fc["rows_equal_master"] and fc["labels_equal_master"]))
    after.write_text(json.dumps({"differences": diff, "fresh_a20_vs_master": fc, "ok": ok, "now": now}, indent=1) + "\n")
    print(f"wrote {after.name}: differences {diff}; fresh_a20 vs master {fc}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
