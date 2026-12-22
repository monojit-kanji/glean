"""§28 Part A (2026-11-29; docs/beat_plan.md §28.A): Llama-2-13B SQuAD, sealed. NEW module. The run itself is the UNCHANGED §25b code
(src.plus.cwse13b, configs/experiments/cwse13b.yaml, run_cwse13b.pbs, via run_cwse13b_squad.pbs); this module only adds the smoke
questions (new scratch tag), the seal / confirmation checks and the deadline.

    python -m src.plus.cwse13b_squad smoke_prep       # scratch tag cwse13b28_smoke: the 20 longest-prompt SQuAD DEV questions
    python -m src.plus.cwse13b_squad sealcheck        # seal squad_cwse13b = squad_cwse (ids, sha256); §25b.3 UNSEAL line; opened before?
    python -m src.plus.cwse13b_squad cwse_value       # the confirmed CWSE 13B SQuAD value (exit 1 if not confirmed in §28)
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import src.plus.cwse13b as C13
from src.utils.config import PROJECT_ROOT

DS, SMOKE_TAG, FSET = "squad", "cwse13b28_smoke", "cwse13b"
SEAL_DIR = PROJECT_ROOT / "docs" / "fresh_test_ids"
PLAN = PROJECT_ROOT / "docs" / "beat_plan.md"
DEADLINE = dt.datetime(2026, 12, 2, 23, 59, 59, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30)))
CWSE_RECORDED = 0.754                       # §25b.1 / §28.A (to be confirmed by the user)
CONFIRM_RE = re.compile(r"^CWSE13B_SQUAD_CONFIRMED\s+(0\.\d{3})\s*$", re.M)   # the line appended to §28 after the user's confirmation


def smoke_prep(n: int = 20, proc_dir: Path | None = None, cache_dir: Path | None = None) -> list[str]:
    """The cwse13b.smoke_prep selection (the n SQuAD DEV train-pool questions with the LONGEST passages) into the NEW scratch tag;
    refuses if the scratch files exist (no deletion: the user deletes them)."""
    from src.data.loaders import load_questions
    from src.utils.config import dataset_cache_dir, processed_file
    c = C13.cfg_of(DS, SMOKE_TAG)
    qf = Path(proc_dir) / f"{DS}__{SMOKE_TAG}" / "questions.jsonl" if proc_dir else processed_file(c)
    d = Path(cache_dir) / DS if cache_dir else dataset_cache_dir(c)
    for p in (qf.parent, d):
        if p.exists():
            raise SystemExit(f"{p} exists (an earlier smoke test): the user deletes it first (rm -rf \"{p.resolve()}\")")
    recs = load_questions(c)
    tr = set(C13.dev_blocks(DS)[0])
    recs = sorted((r for r in recs if r["id"] in tr), key=lambda r: (-len(r["context"] or "") - len(r["question"]), r["id"]))[:n]
    qf.parent.mkdir(parents=True)
    qf.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    d.mkdir(parents=True)
    ids = sorted(r["id"] for r in recs)
    (d / "split.json").write_text(json.dumps({"train": ids[: n - 5], "val": ids[n - 5:], "test": [], "smoke": True}))
    return ids


def seal_opened(log: Path | None = None) -> bool:
    log = Path(log or SEAL_DIR / "access_log.jsonl")
    return any((r := json.loads(l)).get("dataset") == DS and r.get("fresh_set") == FSET for l in open(log) if l.strip())


def seal_check(plan: Path = PLAN, seal_dir: Path = SEAL_DIR) -> dict:
    import src.plus.cwse as W
    s, src = (json.loads((Path(seal_dir) / f).read_text()) for f in (f"{DS}_cwse13b.json", f"{DS}_cwse.json"))
    ok = s["ids"] == src["ids"] and s["ids_sha256"] == src["ids_sha256"] == W.sha(s["ids"])
    unseal = bool(re.search(rf"^UNSEAL {DS}_cwse13b {s['ids_sha256'][:16]}$", Path(plan).read_text(), re.M))
    return {"seal_equals_squad_cwse": ok, "unseal_line": unseal, "n": len(s["ids"]), "sha16": s["ids_sha256"][:16],
            "opened_before": seal_opened(Path(seal_dir) / "access_log.jsonl")}


def cwse_value(plan: Path = PLAN):
    """The value confirmed by the user (last CWSE13B_SQUAD_CONFIRMED line in docs/beat_plan.md), or None."""
    m = CONFIRM_RE.findall(Path(plan).read_text())
    return float(m[-1]) if m else None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("smoke_prep", "sealcheck", "cwse_value"):
        raise SystemExit(__doc__)
    if argv[0] == "smoke_prep":
        print(len(smoke_prep()), "smoke questions (scratch tag", SMOKE_TAG + ")")
    elif argv[0] == "sealcheck":
        r = seal_check()
        print(json.dumps(r))
        if not (r["seal_equals_squad_cwse"] and r["unseal_line"]):
            raise SystemExit("seal check FAILED")
    else:
        v = cwse_value()
        print(v if v is not None else f"NOT CONFIRMED (recorded {CWSE_RECORDED}); append the line 'CWSE13B_SQUAD_CONFIRMED 0.xxx' to §28")
        if v is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
