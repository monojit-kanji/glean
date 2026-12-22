"""§22.1 (2026-11-22): draw the 3,800 NEW TriviaQA training questions that grow the §20 training set (1,200) to 5,000 for every
LLM (CPU, ids and question texts only; no answer, label or feature is read).

    python scripts/make_mllm5k_pool.py            # writes data/plus/triviaqa_mllm5k_ids.json once; refuses to overwrite
    python scripts/make_mllm5k_pool.py --check    # re-derive and compare with the written file (writes nothing)

Source: the TriviaQA rc dev files (the §20 pool's source). Excluded, by id AND by normalised question text
(make_fresh_pools.norm_q; texts looked up in the dev and the rc train files):
  * everything make_mllm_pools.excluded_ids excludes (earlier TriviaQA seals fresh / fresh2 / fresh3, every
    cache/*/triviaqa/split.json test list, the extra-test pool);
  * the §20 sealed test docs/fresh_test_ids/triviaqa_mllm.json: its ids are read for EXCLUSION only (sha-checked); they are
    never printed, never loaded as questions, and no access-log line is written (nothing is opened);
  * the A16 validation block (data/plus/triviaqa_a16_ids.json "val");
  * the §20 pool's train and val blocks (data/plus/triviaqa_mllm_ids.json);
  * duplicate texts among the candidates (the first by id is kept).
Draw: make_fresh_pools.draw(triviaqa, candidates, 3800, seed 3105) (sorted by id); fewer than 3,800 candidates -> refused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import make_fresh_pools as MF  # noqa: E402
import make_mllm_pools as MM  # noqa: E402
from src.data.loaders import LOADERS  # noqa: E402
from src.utils.config import load_config  # noqa: E402

N_ADD, SEED, BLOCK = 3800, 3105, "add3800"
POOL_OUT = ROOT / "data" / "plus" / "triviaqa_mllm5k_ids.json"


def sha(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def exclusions(cfg: dict, root: Path = ROOT) -> tuple[set, dict, dict]:
    """(excluded ids, reasons with counts, the §20 pool record)."""
    excl, why = MM.excluded_ids("triviaqa", cfg, root)
    seal = json.loads((root / "docs" / "fresh_test_ids" / "triviaqa_mllm.json").read_text())
    if sha(seal["ids"]) != seal["ids_sha256"]:
        raise ValueError("triviaqa_mllm.json: ids do not match their sha256")
    a16 = json.loads((root / "data" / "plus" / "triviaqa_a16_ids.json").read_text())
    p20 = json.loads((root / "data" / "plus" / "triviaqa_mllm_ids.json").read_text())
    if p20["sealed_test_ids_sha256"] != seal["ids_sha256"]:
        raise ValueError("the §20 pool and its seal disagree")
    for name, ids in (("§20 sealed test (ids for exclusion only)", seal["ids"]), ("A16 val block", a16["blocks"]["val"]),
                      ("§20 train block", p20["blocks"]["train"]), ("§20 val block", p20["blocks"]["val"])):
        excl |= set(ids); why[name] = len(ids)
    return excl, why, p20


def derive(cfg: dict | None = None, root: Path = ROOT) -> dict:
    cfg = cfg or load_config(None, "triviaqa")
    excl, why, p20 = exclusions(cfg, root)
    dev = MF.candidates("triviaqa", cfg)                           # rc dev files, as the §20 pool
    a16 = json.loads((root / "data" / "plus" / "triviaqa_a16_ids.json").read_text())
    rawroot = Path(cfg["paths"]["raw_data_root"])
    train = LOADERS["triviaqa"](rawroot, {**cfg, "dataset": {**cfg["dataset"], "files": a16["source_files"]}})
    text = {r["id"]: MF.norm_q(r["question"]) for r in train}
    text.update({r["id"]: MF.norm_q(r["question"]) for r in dev})
    bad_q = {text[i] for i in excl if i in text}
    unresolved = len([i for i in excl if i not in text])
    cand, seen = [], set()
    for r in sorted(dev, key=lambda r: r["id"]):
        q = MF.norm_q(r["question"])
        if r["id"] not in excl and q not in bad_q and q not in seen:
            seen.add(q); cand.append(r)
    if len(cand) < N_ADD:
        raise SystemExit(f"REFUSED: only {len(cand)} candidates after the exclusions (< {N_ADD})")
    drawn = MF.draw("triviaqa", cand, N_ADD, SEED)
    ids = [r["id"] for r in drawn]
    assert len(set(ids)) == N_ADD and not set(ids) & excl
    assert not {MF.norm_q(r["question"]) for r in drawn} & bad_q
    return {"ids": ids, "excl": excl, "why": why, "p20": p20, "n_cand": len(cand), "unresolved": unresolved,
            "bad_q": bad_q, "drawn": drawn}


def record(d: dict, today: str | None = None) -> dict:
    today = today or dt.date.today().isoformat()
    p20 = d["p20"]
    return {"dataset": "triviaqa", "purpose": "§22: 3,800 NEW TriviaQA training questions; §20 train (1,200) + these = the 5k "
            "training set of every LLM; the §20 validation set (300) is unchanged", "created": today, "seed": SEED,
            "source_files": list(p20["source_files"]), "n": {BLOCK: N_ADD}, "blocks": {BLOCK: sorted(d["ids"])},
            "ids_sha256": sha(sorted(d["ids"])), "mllm20_pool_ids_sha256": p20["ids_sha256"],
            "mllm20_train_sha256": sha(sorted(p20["blocks"]["train"])), "mllm20_val_sha256": sha(sorted(p20["blocks"]["val"])),
            "excluded_ids_sha256": sha(sorted(d["excl"])), "n_excluded_ids": len(d["excl"]), "excluded": d["why"],
            "n_excluded_ids_without_text": d["unresolved"], "n_candidates_after_exclusion": d["n_cand"]}


def main(argv=None, out: Path = POOL_OUT) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    d = derive()
    rec = record(d)
    if a.check:
        old = json.loads(Path(out).read_text())
        ok = old["blocks"] == rec["blocks"] and old["ids_sha256"] == rec["ids_sha256"]
        print("triviaqa_mllm5k_ids.json", "matches" if ok else "DOES NOT match", f"(excluded set {rec['excluded_ids_sha256'][:16]}, "
              f"written with {old['excluded_ids_sha256'][:16]})")
        return 0 if ok else 1
    if Path(out).exists():
        sys.exit(f"{out} exists: drawn once, never redrawn (use --check)")
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {out}: {N_ADD} ids (sha16 {rec['ids_sha256'][:16]}); {d['n_cand']} candidates after excluding "
          f"{len(d['excl'])} ids ({d['unresolved']} without a text in the rc files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
