"""§30 tests (CPU; synthetic tensors + read-only checks of the real reference configs): python scripts/test_la2sweep.py"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.models.tracklgd import tracklgd_loss  # noqa: E402
from src.plus import la2sweep as S  # noqa: E402

fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


# ---------------- Step 1: the loss as implemented (synthetic ω; two graphs, L = 4 layers, N_valid = 3 and 5, padded to 5)
L, Nmax = 4, 5
nm = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
om = torch.zeros(2, L, Nmax)
om[0, :, :3] = 1.0 / (L * 3)                     # uniform over its 12 layer-node pairs
om[1, 2, 4] = 1.0                                # one-hot
logits = torch.tensor([[2.0, -1.0], [0.0, 1.0]]); y = torch.tensor([0, 1])
ce = torch.nn.functional.cross_entropy(logits, y)
H0 = math.log(12)                                # uniform graph: H = ln(L·N_valid); one-hot graph: H ≈ 0
loss, c, h = tracklgd_loss({"logits": logits, "omega": om}, y, lam=1.0, norm="none", node_mask=nm)
check("norm none: H = mean over graphs of −Σ ω ln ω over (layer, node) pairs = (ln 12 + 0)/2; loss = CE + 1·H",
      abs(h.item() - H0 / 2) < 1e-5 and abs(loss.item() - (ce.item() + H0 / 2)) < 1e-5)
loss, c, h = tracklgd_loss({"logits": logits, "omega": om}, y, lam=1.0, norm="log_nodes", node_mask=nm)
check("log_nodes: each graph's H / ln(L · N_valid) (= ln 12 for the uniform graph -> 1.0; one-hot -> 0): mean 0.5",
      abs(h.item() - 0.5) < 1e-5)
check("log_nodes divides by ln(L·N_valid), NOT ln(N_valid): ln(12)/ln(3) would give a mean of 1.13", abs(h.item() - (H0 / math.log(3)) / 2) > 0.1)
loss, c, h = tracklgd_loss({"logits": logits, "omega": om}, y, lam=0.0, norm="none", node_mask=nm)
check("λ 0: loss = CE exactly (H still logged)", abs(loss.item() - ce.item()) < 1e-7 and h.item() > 0)
loss, c, h = tracklgd_loss({"logits": logits, "omega": om}, y, lam=0.01, norm="none", node_mask=nm)
check("λ 0.01: loss = CE + 0.01·H", abs(loss.item() - (ce.item() + 0.01 * H0 / 2)) < 1e-6)
one = torch.zeros(1, 1, 4); one[0, 0, 0] = 1.0
loss, c, h = tracklgd_loss({"logits": logits[:1], "omega": one}, y[:1], lam=1.0, norm="log_nodes", node_mask=torch.tensor([[1, 0, 0, 0]], dtype=torch.bool))
check("log_nodes: a 1-pair graph is divided by ln 2 (clamp), no division by 0", torch.isfinite(loss).item())

# ---------------- diagnostics on known ω
g = S.graph_stats(torch.full((4, 3), 1 / 12), 3)
check("graph_stats uniform: H_norm 1, layer H 1, token H 1, top-1 mass 1/12",
      abs(g["H_norm"] - 1) < 1e-6 and abs(g["layer_H_norm"] - 1) < 1e-6 and abs(g["token_H_norm"] - 1) < 1e-6 and abs(g["top1_mass"] - 1 / 12) < 1e-6)
o = torch.zeros(4, 5); o[2, 4] = 1.0
g = S.graph_stats(o, 5)
check("graph_stats one-hot at layer 2, last node: H_norm 0, top layer 2, top token relpos 1.0",
      g["H_norm"] < 1e-9 and g["top_layer"] == 2 and g["top_token_relpos"] == 1.0 and g["top_layer_mass"] == 1.0)
o = torch.zeros(4, 5); o[:, 0] = 0.25
g = S.graph_stats(o, 5)
check("graph_stats spread over layers, one token: layer H 1, token H 0", abs(g["layer_H_norm"] - 1) < 1e-9 and g["token_H_norm"] < 1e-9)

# ---------------- conditions, overrides, guard
check("5 conditions: λ 0 / 0.001 / 0.01 / 0.1 (norm none) and λ 1 log_nodes",
      S.CONDS == {"lam0": (0.0, "none"), "lam0p001": (0.001, "none"), "lam0p01": (0.01, "none"), "lam0p1": (0.1, "none"), "ln1": (1.0, "log_nodes")})
ov = S.overrides("llama2-7b-chat", "sciq", "r", "lam0p01")
check("overrides: own root, run name, λ, norm; R adds no token_scope (default all), G adds answer",
      "paths.output_dir=outputs_la2_20261211" in ov and "train.run_name=la2_r_lam0p01" in ov and "train.entropy_lambda=0.01" in ov
      and not any("token_scope" in x for x in ov) and "graph.token_scope=answer" in S.overrides("llama2-7b-chat", "sciq", "g", "ln1"))
ok = True
for llm in S.LLMS:
    for ds in S.DATASETS:
        for gr in S.GRAPHS:
            for c in S.CONDS:
                try:
                    cfg = S.guard(llm, ds, gr, c)
                    ok &= cfg["train"]["entropy_lambda"] == S.CONDS[c][0] and cfg["train"]["entropy_norm"] == S.CONDS[c][1]
                except SystemExit:
                    ok = False
check("guard: all 60 real conditions pass, each resolving its own λ / norm", ok)
for bad in (("llama2-7b-chat", "truthfulqa", "g", "lam0"), ("llama2-7b-chat", "sciq", "x", "lam0"), ("llama2-7b-chat", "sciq", "g", "lam5")):
    try:
        S.check_ids(*bad); check(f"guard refuses {bad}", False)
    except SystemExit:
        check(f"guard refuses {bad}", True)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    src = S.ref_dir("llama2-7b-chat", "sciq", "g") / "seed0" / "config.json"
    for what, edit in (("a different lr in the reference", lambda c: c["train"].__setitem__("lr", 2e-4)),
                       ("a reference that is not λ 1", lambda c: c["train"].__setitem__("entropy_lambda", 0.5)),
                       ("a different top_k (other features)", lambda c: c["features"].__setitem__("top_k", 5)),
                       ("a different preset's OWN llm block", lambda c: c["llm"].__setitem__("hidden_size", 1))):
        d = td / "llama2-7b-chat" / "sciq" / "mllm_g" / "seed0"; d.mkdir(parents=True, exist_ok=True)
        c = json.loads(src.read_text()); edit(c); (d / "config.json").write_text(json.dumps(c))
        try:
            S.guard("llama2-7b-chat", "sciq", "g", "lam0", outputs=td); check(f"guard REFUSES {what}", False)
        except SystemExit as e:
            check(f"guard REFUSES {what}", "REFUSED" in str(e))
    c = json.loads(src.read_text()); (d / "config.json").write_text(json.dumps(c))
    check("guard: the unchanged reference copy passes (only the preset-catalogue entry of another preset is ignored)",
          S.guard("llama2-7b-chat", "sciq", "g", "lam0", outputs=td)["train"]["entropy_lambda"] == 0.0)
    check("status: nothing done in an empty root", not S.done("llama2-7b-chat", "sciq", "g", root=td))

# ---------------- job script and waiter (static + DRY)
pbs = (ROOT / "run_la2sweep.pbs").read_text()
code = [l for l in pbs.splitlines() if not l.lstrip().startswith("#")]
check("run_la2sweep.pbs: only `la2sweep run ... train|eval_val` and `la2sweep diag`; no fresh / sealed / test / other module",
      all(("python -m" not in l) or ("src.plus.la2sweep" in l) for l in code)
      and not any(w in l for l in code for w in ("fresh_set", "--fresh", "fresh_linear", "--splits", "eval_test", "sealed")))
p = subprocess.run(["bash", str(ROOT / "run_la2sweep.pbs")], env={**__import__("os").environ, "DRY": "1", "LLM": "mistral-7b-instruct",
                   "DATASET": "triviaqa", "GRAPH": "r"}, capture_output=True, text=True, cwd=ROOT)
check("run_la2sweep.pbs DRY=1: 5 guard OK lines, exit 0", p.returncode == 0 and p.stdout.count("guard OK") == 5)
w = (ROOT / "scripts" / "la2sweep_waiter.sh").read_text()
wc = [l for l in w.splitlines() if not l.lstrip().startswith("#")]
check("waiter: shared lock (blocking), instance lock, queue-empty start, G before R, deadline 2026-12-15 23:59:59 IST, walltime G 3 h / R 8 h",
      'exec 7>> "$LOGDIR/.cwse13b_waiter.lock"' in w and "flock 7;" in w and ".la2sweep_instance.lock" in w and "wait_queue_empty" in w
      and "for gr in g r; do" in w and "2026-12-15 23:59:59 +0530" in w and "WT_G=03:00:00; WT_R=08:00:00" in w)
check("waiter: submits only run_la2sweep.pbs; a failed cell is logged and the next cell runs; access-log change STOPS",
      [l.strip() for l in wc if '"$QSUB"' in l] == ['id=$("$QSUB" -l "walltime=$wt" -v "LLM=$P,DATASET=$ds,GRAPH=$gr" "$PJ") || die "qsub failed for $name"']
      and "FAILED (not OOM" in w and '[ "$N1" = "$N0" ] || die' in w)

# ---------------- decision rule
import la2sweep_table as T  # noqa: E402
mk = lambda b, wo: {"delta": 0.01, "better": b, "worse": wo}  # noqa: E731
R = {f"x{i} G": {c: mk(i < 4, False) for c in S.CONDS} for i in range(6)}
R.update({f"x{i} R": {c: mk(True, False) for c in S.CONDS} for i in range(6)})
check("decision: better in 4 of 6 G cells and worse in none -> consistent evidence", all(d["consistent_validation_evidence"] for d in T.decide(R).values()))
R["x5 G"] = {c: mk(False, True) for c in S.CONDS}
check("decision: one G cell worse -> no", not any(d["consistent_validation_evidence"] for d in T.decide(R).values()))
R2 = {f"x{i} G": {c: mk(True, False) for c in S.CONDS} for i in range(5)}
check("decision: only 5 of 6 G cells run -> no (all 6 required)", not any(d["consistent_validation_evidence"] for d in T.decide(R2).values()))
# ---------------- fixes (2026-12-11 23:10): resource records appended, no-op rerun skipped, status labels (temp root; stubbed training)
def mk_seeds(d: Path, k: int):
    for s in range(5):
        (d / f"seed{s}").mkdir(parents=True, exist_ok=True)
        f = d / f"seed{s}" / "done.json"
        if s < k:
            f.write_text("{}")
        elif f.exists():
            f.unlink()


def mk_summary(d: Path, ds: str, n: int):
    e = d / "eval" / ds; e.mkdir(parents=True, exist_ok=True)
    (e / "summary_val.json").write_text(json.dumps({"val_auroc": {"mean": 0.8, "std": 0.01, "values": [0.8] * n}}))


orig_rd, orig_rm = S._run_dir, S._runmod
calls = []
with tempfile.TemporaryDirectory() as td:
    td = Path(td); d = td / "la2_g_lam0"
    S._run_dir = lambda cfg: d                                            # noqa: E731
    S._runmod = lambda mod: calls.append(mod)                             # noqa: E731
    try:
        # (5) append: an OLD-format single record is kept as the first record; each real invocation appends one
        mk_seeds(d, 3)
        old = {"stage": "train", "wall_s": 123.4, "peak_allocated_gib": 3.21}
        (d / "resources_train.json").write_text(json.dumps(old))
        S.run("llama2-7b-chat", "sciq", "g", "lam0", "train")
        S.run("llama2-7b-chat", "sciq", "g", "lam0", "train")
        R1 = S.read_records(d / "resources_train.json")
        check("records APPENDED: old single record kept first and unchanged; 2 new records (ok, seeds 3 -> 3, timestamped, job)",
              len(R1) == 3 and R1[0] == old and all(r["status"] == "ok" and r["seeds_done_before"] == 3 and "time" in r and "job" in r
                                                    for r in R1[1:]) and calls == ["src.train", "src.train"])
        # (1) a rerun with 5 completed seeds skips training and leaves the records byte-identical
        mk_seeds(d, 5)
        before = (d / "resources_train.json").read_bytes()
        S.run("llama2-7b-chat", "sciq", "g", "lam0", "train")
        check("5/5 seeds done: rerun SKIPS training (module not called) and the resource file is byte-identical (peak 3.21 GiB kept)",
              calls == ["src.train", "src.train"] and (d / "resources_train.json").read_bytes() == before
              and T.peak_gib(d) == 3.21)
        # eval_val is not skipped by the train rule and appends its own file
        S.run("llama2-7b-chat", "sciq", "g", "lam0", "eval_val")
        check("eval_val invocation appends to resources_eval_val.json, resources_train.json untouched",
              len(S.read_records(d / "resources_eval_val.json")) == 1 and (d / "resources_train.json").read_bytes() == before)
        # (4) complete
        mk_summary(d, "sciq", 5)
        check("status: 5 seeds + summary_val with 5 values -> complete", T.status_of(d, "sciq")["status"] == "complete")
        check("status: a real reference run (read-only) -> complete",
              T.status_of(S.ref_dir("llama2-7b-chat", "sciq", "g"), "sciq")["status"] == "complete")
        # (2) incomplete k/5
        (d / "eval" / "sciq" / "summary_val.json").unlink()
        ok = True
        for k in (1, 3, 4):
            mk_seeds(d, k)
            ok &= T.status_of(d, "sciq")["status"] == f"incomplete ({k}/5 seeds)"
        check("status: 1, 3, 4 completed seeds -> incomplete (1/5), (3/5), (4/5)", ok)
        mk_seeds(d, 5)
        check("status: 5 seeds trained but not evaluated -> incomplete (5/5 seeds, not evaluated)",
              T.status_of(d, "sciq")["status"] == "incomplete (5/5 seeds, not evaluated)")
        check("status: no run folder -> not run", T.status_of(td / "absent", "sciq")["status"] == "not run")
        # (3) failed: the module raises; the record says failed, the error is re-raised, the status is failed
        mk_seeds(d, 2)

        def boom(mod):
            raise RuntimeError("CUDA out of memory (simulated)")
        S._runmod = boom
        try:
            S.run("llama2-7b-chat", "sciq", "g", "lam0", "train"); raised = False
        except RuntimeError:
            raised = True
        R2 = S.read_records(d / "resources_train.json")
        st = T.status_of(d, "sciq")
        check("failed invocation: error re-raised, a 'failed' record APPENDED (earlier 3 kept), status failed (2 seeds kept)",
              raised and len(R2) == 4 and R2[:3] == R1 and R2[-1]["status"] == "failed" and "simulated" in R2[-1]["error"]
              and st["status"] == "failed" and st["seeds_done"] == 2)
        S._runmod = lambda mod: (_ for _ in ()).throw(SystemExit(1))      # noqa: E731
        try:
            S.run("llama2-7b-chat", "sciq", "g", "lam0", "train")
        except SystemExit:
            pass
        check("SystemExit(1) is recorded as failed too", S.read_records(d / "resources_train.json")[-1]["status"] == "failed")
        S._runmod = lambda mod: None                                      # noqa: E731
        mk_seeds(d, 5); mk_summary(d, "sciq", 5)
        check("a failed condition that is later finished -> complete (completion wins over an old failure)",
              T.status_of(d, "sciq")["status"] == "complete")
        check("peak memory = the max over all appended records (3.21)", T.peak_gib(d) == 3.21)
    finally:
        S._run_dir, S._runmod = orig_rd, orig_rm
check("run_la2sweep.pbs requests ncpus=4 (GPU 1, mem 32gb, walltime 8 h unchanged)",
      "#PBS -l select=1:ncpus=4:ngpus=1:mem=32gb" in pbs and "#PBS -l walltime=08:00:00" in pbs)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
