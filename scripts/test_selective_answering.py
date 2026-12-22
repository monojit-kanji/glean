"""§29 tests (CPU, synthetic only): python scripts/test_selective_answering.py"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import final_tables_mllm as FT  # noqa: E402
import selective_answering as SA  # noqa: E402

fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


y = np.array([0, 0, 1, 1])
r = SA.risk_coverage(y, np.array([0.1, 0.2, 0.3, 0.4]))
check("known AURC, perfect ranking: (0 + 0 + 1/3 + 2/4) / 4 = 0.208333", abs(r["aurc"] - (1 / 3 + 1 / 2) / 4) < 1e-12)
r2 = SA.risk_coverage(y, np.array([0.4, 0.3, 0.2, 0.1]))
check("known AURC, reversed ranking: (1 + 1 + 2/3 + 2/4) / 4 = 0.791667", abs(r2["aurc"] - (1 + 1 + 2 / 3 + 1 / 2) / 4) < 1e-12)
check("accuracy at 100% = 1 - hallucination rate (both rankings)", r["acc"][1.0] == 0.5 and r2["acc"][1.0] == 0.5)
check("accuracy at 50% (k = 2): perfect 1.0, reversed 0.0", r["acc"][0.5] == 1.0 and r2["acc"][0.5] == 0.0)
check("k = floor(c·n + 0.5): n 10 -> 10/9/8/7/5; n 3, 50% -> 2; n 5, 50% -> 3; n 1 -> 1",
      [SA.k_of(c, 10) for c in SA.COVS] == [10, 9, 8, 7, 5] and SA.k_of(0.5, 3) == 2 and SA.k_of(0.5, 5) == 3 and SA.k_of(0.5, 1) == 1)
y10 = np.array([0] * 7 + [1] * 3)
r10 = SA.risk_coverage(y10, np.arange(10) / 10)
check("n 10, 3 hallucinations ranked last: acc 70/77.8/87.5/100/100 at 100/90/80/70/50%",
      np.allclose([r10["acc"][c] for c in SA.COVS], [0.7, 7 / 9, 7 / 8, 1.0, 1.0]))
rt = SA.risk_coverage(np.array([1, 0, 0, 0]), np.zeros(4))
check("ties keep the given order (stable): all scores equal -> first answer first (risk(1) = 1)", abs(rt["aurc"] - (1 + 1 / 2 + 1 / 3 + 1 / 4) / 4) < 1e-12)
check("the score direction: a higher score = less likely correct (answered last): AURC (0 + 1/2)/2 = 0.25 vs reversed (1 + 1/2)/2 = 0.75",
      SA.risk_coverage(np.array([1, 0]), np.array([0.9, 0.1]))["aurc"] == 0.25
      and SA.risk_coverage(np.array([1, 0]), np.array([0.1, 0.9]))["aurc"] == 0.75)
g = SA.group_stat([(y, np.array([0.1, 0.2, 0.3, 0.4])), (y, np.array([0.4, 0.3, 0.2, 0.1]))])
check("groups (TruthfulQA folds): the mean of the per-fold values", abs(g["aurc"] - (r["aurc"] + r2["aurc"]) / 2) < 1e-12 and g["acc"][0.5] == 0.5)
rng = np.random.default_rng(3)
yy = (rng.random(200) < 0.3).astype(int)
good, bad = yy + 0.5 * rng.random(200), rng.random(200)
D = FT.draws([200])
a = SA.analyse({"G": [(yy, good)], "SAPLMA": [(yy, bad)]}, D)
d = a["G_minus_SAPLMA"]
check("bootstrap: informative G vs random SAPLMA -> Δ AURC < 0 with CI below 0, Δ acc@80 > 0 with CI above 0",
      d["aurc"] < 0 and d["aurc_ci95"][1] < 0 and d["acc80"] > 0 and d["acc80_ci95"][0] > 0)
a2 = SA.analyse({"G": [(yy, bad)], "SAPLMA": [(yy, bad)]}, D)
check("bootstrap: identical scores -> Δ = 0 and CI [0, 0]", a2["G_minus_SAPLMA"]["aurc"] == 0 and a2["G_minus_SAPLMA"]["aurc_ci95"] == [0.0, 0.0])
check("draws: final_tables_mllm.draws, 1,000 draws, reproducible (same hash twice)", len(D) == 1000 and FT.draws_sha(D) == FT.draws_sha(FT.draws([200])))
sig = {"a": {"mean_logprob": -0.1}, "b": {"mean_logprob": None}, "c": {"mean_logprob": -2.0}}
check("certainty-only: −mean_logprob, a missing value = the largest score", list(SA._cert(sig, ["a", "b", "c"])) == [0.1, 2.0, 2.0])
with tempfile.TemporaryDirectory() as td:
    f = Path(td) / "acc.jsonl"; f.write_text("x\n" * 3)
    old = SA.ACCESS; SA.ACCESS = f
    try:
        SA.run(docs=Path(td)); check("run: REFUSES when the access log does not hold 245 lines", False)
    except SystemExit as e:
        check("run: REFUSES when the access log does not hold 245 lines", "245" in str(e))
    finally:
        SA.ACCESS = old
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
