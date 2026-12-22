"""A18(a) (2026-11-20): zero-shot run folders. TriviaQA's G40k checkpoints are applied to TruthfulQA and SciQ AS THEY ARE:
each seed folder holds symlinks to G40k's seed folder (best.pt, done.json), so the standard scoring stages (eval_val,
eval_test with FOLDS for TruthfulQA, eval_fresh for SciQ) score them with the same code, thresholds and seal checks as
every other run. Nothing is trained or changed. CPU; refuses to overwrite.

    python scripts/a18_zero_shot_runs.py truthfulqa    # outputs/<llm>/truthfulqa/a18_zs_g40k_f{0..4}/seed{0..4}/
    python scripts/a18_zero_shot_runs.py sciq          # outputs/<llm>/sciq/a18_zs_g40k/seed{0..4}/
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "mistral-7b-instruct"
SRC = O / "triviaqa" / "a16_g40k"
SEEDS = [0, 1, 2, 3, 4]
RUN = "a18_zs_g40k"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else ""
    if ds not in ("truthfulqa", "sciq"):
        sys.exit(__doc__)
    for s in SEEDS:
        if not (SRC / f"seed{s}" / "done.json").exists() or not (SRC / f"seed{s}" / "best.pt").exists():
            sys.exit(f"REFUSED: {SRC}/seed{s} is not a finished run")
    runs = [O / ds / f"{RUN}_f{k}" for k in range(5)] if ds == "truthfulqa" else [O / ds / RUN]
    have = [r for r in runs if r.exists()]
    if have:
        sys.exit(f"REFUSED: {have[0]} exists (zero-shot folders are made once)")
    prov = {"amendment": "A18(a) zero-shot", "source_run": str(SRC.relative_to(ROOT)) if SRC.is_relative_to(ROOT) else str(SRC),
            "best_pt_sha256": {s: sha(SRC / f"seed{s}" / "best.pt") for s in SEEDS},
            "note": "TriviaQA G40k checkpoints applied as they are; nothing trained on this dataset"}
    for r in runs:
        for s in SEEDS:
            d = r / f"seed{s}"
            d.mkdir(parents=True)
            for f in ("best.pt", "done.json"):
                (d / f).symlink_to(SRC / f"seed{s}" / f)
        (r / "a18_zero_shot.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(f"made {len(runs)} zero-shot run folder(s) for {ds}: {[r.name for r in runs]} (5 seeds each, symlinks to {SRC})")


if __name__ == "__main__":
    main()
