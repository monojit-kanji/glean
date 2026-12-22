"""§28 Part B tests (CPU). python scripts/test_svamp28.py  -- the number_eq rule on hand-picked cases, the old rule's contrast, and
relabel() on a synthetic cache (writes nothing outside a temp dir)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plus.cwse import svamp_label  # noqa: E402  (old rule)
import src.plus.svamp28 as S  # noqa: E402

CASES = [  # answer, gold, number_eq label, old-rule label
    ("20 - 5 = 15", 15, 0, 1),
    ("$76 - $25 = $51", 51, 0, 1),
    ("1,000 + 250 = 1,250", 1250, 0, 1),
    ("The answer is 42.", 42, 0, 0),
    ("x = 3 + 4 = 7 apples", 7, 0, 1),
    ("5 + 3 =", 8, 1, 1),                  # no number after the last '=' -> hallucination
    ("I don't know", 3, 1, 1),
    ("-3", -3, 0, 0),
    ("2.5 = 2.50", 2.5, 0, 0),
    ("14 x 11 = 154", 155, 1, 1),
    ("12 / 4 = 3 = 3.0", 3, 0, 1),
    ("Faye has 14 x 11 = 154 pencils.", 154, 0, 1),
    ("1,250", 1250, 0, 0),
    ("39 = 61 - 22", 39, 1, 0),           # the rule takes the number after the LAST '=' (fixed in §28.B)
]
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += not ok


for a, g, new, old in CASES:
    check(f"number_eq {a!r} gold {g} -> {new}", S.number_eq_label(a, g) == new)
    check(f"old rule  {a!r} gold {g} -> {old}", svamp_label(a, g) == old)

with tempfile.TemporaryDirectory() as td:
    td = Path(td); cache, proc, docs = td / "cache", td / "proc", td / "docs"; docs.mkdir()
    for llm, (preset, dev, sealed) in S.LLMS.items():
        for tag, blocks in ((dev, {"train": 40, "val": 10}), (sealed, {"test": 60})):
            d = cache / f"{preset}__{tag}" / "svamp"; (d / "labels").mkdir(parents=True)
            ids = [f"q{k:03d}" for k in range(sum(blocks.values()))]
            ans = {i: (f"{k} + 1 = {k + 1}" if k % 3 == 0 else str(k + 1)) for k, i in enumerate(ids)}
            gold = {i: k + 1 for k, i in enumerate(ids)}
            (d / "generations.jsonl").write_text("".join(json.dumps({"id": i, "answer": ans[i]}) + "\n" for i in ids))
            (d / "labels" / "number.json").write_text(json.dumps({"labels": {i: svamp_label(ans[i], gold[i]) for i in ids}}))
            sp, k = {}, 0
            for b, n in blocks.items():
                sp[b] = ids[k:k + n]; k += n
            (d / "split.json").write_text(json.dumps({"train": [], "val": [], "test": [], **sp}))
            q = proc / f"svamp__{tag}"; q.mkdir(parents=True)
            (q / "questions.jsonl").write_text("".join(json.dumps({"id": i, "gold_answers": [str(gold[i])]}) + "\n" for i in ids))
    old_before = {p: p.read_bytes() for p in cache.rglob("number.json")}
    r = S.relabel(write=True, cache=cache, proc=proc, docs=docs)
    s = r["runs"]["13B cwse13b"]["per_split"]
    check("synthetic: every '=' answer flips 1 -> 0, nothing else changes (train 14/40, val 3/10)",
          s["train"]["changed"] == s["train"]["1->0"] == 14 and s["val"]["changed"] == 3 and s["train"]["0->1"] == 0)
    check("synthetic: test 20/60 changed", r["runs"]["13B cwse13b_sealed"]["per_split"]["test"]["changed"] == 20)
    check("old number.json files byte-identical", all(p.read_bytes() == b for p, b in old_before.items()))
    check("number_eq.json written per cache (4)", len(list(cache.rglob("number_eq.json"))) == 4)
    rows = list(csv.DictReader(open(docs / "svamp_blind50.csv")))
    check("blind CSV: 50 rows, columns id/answer/gold only (no label)", len(rows) == 50 and list(rows[0]) == ["id", "answer", "gold"])
    check("blind CSV ids are 13B test ids", {x["id"] for x in rows} <= set(json.loads((cache / "llama2-13b-chat__cwse13b_sealed/svamp/split.json").read_text())["test"]))
    check("20 examples, all changed", len(r["examples20"]) == 20 and all(e["old"] != e["new"] for e in r["examples20"]))
    r2 = S.relabel(write=True, cache=cache, proc=proc, docs=docs)
    check("rerun is idempotent (same labels, same CSV)", r2["blind50_ids"] == r["blind50_ids"])

    # ---------------- §28.13 blind check (synthetic cache; the real docs/svamp_blind50.csv is never written)
    bf = docs / "svamp_blind50.csv"
    try:
        S.blindcheck(bf, cache, proc, out=None); check("blindcheck: refuses while the column `correct` is missing", False)
    except SystemExit:
        check("blindcheck: refuses while the column `correct` is missing", True)
    lab = json.loads((cache / "llama2-13b-chat__cwse13b_sealed/svamp/labels/number_eq.json").read_text())["labels"]
    base = list(csv.DictReader(open(bf)))

    def with_correct(flip=0, blank=0, edit=False, values=("1", "0")):
        f = docs / "blind_t.csv"
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "answer", "gold", "correct"]); w.writeheader()
            for k, row in enumerate(base):
                c = values[0] if lab[row["id"]] == 0 else values[1]
                if k < flip:
                    c = values[1] if c == values[0] else values[0]
                elif k < flip + blank:
                    c = ""
                w.writerow({**row, "correct": c, **({"answer": row["answer"] + " x"} if edit and k == 0 else {})})
        return f
    b = S.blindcheck(with_correct(0), cache, proc, out=None)
    check("blindcheck: full agreement 50/50 -> PASS", b["agree"] == 50 and b["passed"])
    b = S.blindcheck(with_correct(5), cache, proc, out=None)
    check("blindcheck: 45/50 -> PASS (threshold >= 45)", b["agree"] == 45 and b["passed"] and len(b["disagreements"]) == 5)
    b = S.blindcheck(with_correct(6), cache, proc, out=None)
    check("blindcheck: 44/50 -> FAIL, the 6 disagreeing rows listed", b["agree"] == 44 and not b["passed"] and len(b["disagreements"]) == 6)
    b = S.blindcheck(with_correct(4, blank=2), cache, proc, out=None)
    check("blindcheck: an empty value counts as a disagreement (4 flipped + 2 blank -> 44, FAIL)", b["agree"] == 44 and not b["passed"])
    b = S.blindcheck(with_correct(0, values=("yes", "no")), cache, proc, out=None)
    check("blindcheck: yes/no accepted", b["agree"] == 50)
    try:
        S.blindcheck(with_correct(0, edit=True), cache, proc, out=None); check("blindcheck: an edited answer is refused", False)
    except SystemExit:
        check("blindcheck: an edited answer is refused", True)
    outdir = td / "outputs"
    check("status: no number_eq training yet -> not done", not S.training_done_eq("13B", outdir) and not S.training_done_eq("7B", outdir))

# ---------------- §28.13 guard (reads the real dev split.json / number_eq.json only; runs nothing)
import subprocess  # noqa: E402


def refused(llm, mod, args):
    try:
        S.guard_run(llm, mod, args)
        return False
    except SystemExit as e:
        return "REFUSED" in str(e)


def B(llm):
    return ["--dataset", "svamp", "--config", S.CFGS[llm], "--override", f"llm.preset={S.LLMS[llm][0]}", "labels.set=number_eq"]


for llm in ("13B", "7B"):
    rp, rg = S.RUNS[llm]["src.plus.probes"], S.RUNS[llm]["src.train"]
    ok = True
    for mod, a in (("src.plus.probes", B(llm) + [f"train.run_name={rp}", "--methods", "saplma", "linear_last", "linear_mean"]),
                   ("src.train", B(llm) + [f"train.run_name={rg}"]), ("src.evaluate", B(llm) + [f"train.run_name={rg}", "--splits", "val"])):
        try:
            S.guard_run(llm, mod, a)
        except SystemExit:
            ok = False
    check(f"guard {llm}: the three job commands are accepted", ok)
    bad = {
        "dataset.fresh_set override": ("src.train", B(llm) + [f"train.run_name={rg}", f"dataset.fresh_set={'cwse13b' if llm == '13B' else 'cwse7r'}"]),
        "--fresh": ("src.evaluate", B(llm) + [f"train.run_name={rg}", "--fresh"]),
        "module src.plus.fresh_linear": ("src.plus.fresh_linear", B(llm) + [f"train.run_name={rp}"]),
        "module src.features.generate": ("src.features.generate", B(llm) + [f"train.run_name={rg}"]),
        "src.evaluate without --splits": ("src.evaluate", B(llm) + [f"train.run_name={rg}"]),
        "src.evaluate --splits val test": ("src.evaluate", B(llm) + [f"train.run_name={rg}", "--splits", "val", "test"]),
        "src.evaluate --splits test": ("src.evaluate", B(llm) + [f"train.run_name={rg}", "--splits", "test"]),
        "cache_tag override (sealed cache)": ("src.train", B(llm) + [f"train.run_name={rg}", f"cache_tag={S.LLMS[llm][2]}"]),
        "labels.set=number (old rule)": ("src.train", [x.replace("number_eq", "number") for x in B(llm)] + [f"train.run_name={rg}"]),
        "old run name": ("src.train", B(llm) + [f"train.run_name={rg.replace('_eq', '')}"]),
        "probes under the G run name": ("src.plus.probes", B(llm) + [f"train.run_name={rg}"]),
        "a paths.* override": ("src.train", B(llm) + [f"train.run_name={rg}", "paths.cache_dir=/tmp"]),
        "a dataset.split override": ("src.train", B(llm) + [f"train.run_name={rg}", "dataset.split.mode=all_test"]),
        "other dataset": ("src.train", [x.replace("svamp", "squad") for x in B(llm)] + [f"train.run_name={rg}"]),
        "the other LLM's config": ("src.train", [x.replace(S.CFGS[llm], S.CFGS["7B" if llm == "13B" else "13B"]) for x in B(llm)] + [f"train.run_name={rg}"]),
    }
    for what, (mod, a) in bad.items():
        check(f"guard {llm}: REFUSES {what}", refused(llm, mod, a))
check("guard: REFUSES LLM 70B", refused("70B", "src.train", B("13B")))

pbs = (ROOT / "run_svamp28.pbs").read_text()
env = {**__import__("os").environ, "PBS_JOBID": "t"}
for st in ("score", "sealed_gen", "dev_gen", "probes score"):
    p = subprocess.run(["bash", str(ROOT / "run_svamp28.pbs")], env={**env, "LLM": "13B", "STAGES": st}, capture_output=True, text=True)
    check(f"run_svamp28.pbs: STAGES={st!r} refused before anything runs (exit 2)", p.returncode == 2 and "REFUSED" in p.stderr)
p = subprocess.run(["bash", str(ROOT / "run_svamp28.pbs")], env={**env, "LLM": "70B"}, capture_output=True, text=True)
check("run_svamp28.pbs: LLM=70B refused", p.returncode == 2)
check("run_svamp28.pbs: every python step goes through `src.plus.svamp28 run|guardcheck`; no fresh / score / sealed command",
      "src.plus.svamp28 run" in pbs and "src.plus.cwse13b run" not in pbs and "src.plus.cwse7r run" not in pbs
      and not any(w in l for l in pbs.splitlines() if not l.lstrip().startswith("#") for w in ("fresh_set", "--fresh", "fresh_linear", "sealed_gen)")))
wt = (ROOT / "scripts" / "svamp28_waiter.sh").read_text()
code = [l for l in wt.splitlines() if not l.lstrip().startswith("#")]
check("waiter: shared lock logs/.cwse13b_waiter.lock (blocking), own instance lock, queue-empty start",
      'exec 7>> "$LOGDIR/.cwse13b_waiter.lock"' in wt and "flock 7;" in wt and ".svamp28_instance.lock" in wt and "wait_queue_empty" in wt)
check("waiter: submits only run_svamp28.pbs with STAGES=probes train, 13B before 7B, walltime 2 h",
      [l.strip() for l in code if '"$QSUB"' in l] == ['id=$("$QSUB" -l "walltime=$WT" -v "LLM=$llm,STAGES=probes train" "$PJ") || die "qsub failed for $name"']
      and "PJ=run_svamp28.pbs" in wt and "for llm in 13B 7B; do" in wt and "WT=02:00:00" in wt)
check("waiter: disk gate 5.5 GiB, access-log check, OOM retry 3 x 15 min",
      'MIN_FREE_GIB="${SVAMP28_MIN_FREE_GIB:-5.5}"' in wt and '[ "$N1" = "$N0" ] || die' in wt and "OOM_RETRIES=3" in wt and ":-900}" in wt)
check("waiter: no fresh / score / sealed / blindcheck command in its code",
      not any(w in l for l in code for w in ("fresh_set", "--fresh", "fresh_linear", "STAGES=score", "sealed_gen", "svamp28 blindcheck\"")))
plan = (ROOT / "docs" / "beat_plan.md").read_text()
seals = ROOT / "docs" / "fresh_test_ids"
check("Part B seals: exactly the two §28.14 copies, each with ONE UNSEAL line in §28.7 (written after the blind check PASSED)",
      (seals / "svamp_cwse13b_eq28.json").exists() and (seals / "svamp_cwse7r_eq28.json").exists()
      and plan.count("\nUNSEAL svamp_cwse13b_eq28 d0a2411fe88e2ae1\n") == 1 and plan.count("\nUNSEAL svamp_cwse7r_eq28 d0a2411fe88e2ae1\n") == 1
      and all(S.make_seals(check=True).values()))
check("§28.13 recorded once in docs/beat_plan.md with the >= 45/50 threshold",
      plan.count("### 28.13 ") == 1 and "agreement >= 45 of 50" in plan and S.AGREE_MIN == 45 and S.N_BLIND == 50)

# ================= §28.14: scoring guard, eq fresh sets, score job / waiter, post-hoc table (nothing is opened or scored here)
def refused_s(llm, mod, args):
    try:
        S.guard_score(llm, mod, args)
        return False
    except SystemExit as e:
        return "REFUSED" in str(e)


def BS(llm):
    return ["--dataset", "svamp", "--config", S.CFGS[llm], "--override", f"llm.preset={S.LLMS[llm][0]}", "labels.set=number_eq",
            f"dataset.fresh_set={S.EQ[llm]}"]


for llm in ("13B", "7B"):
    rg = S.RUNS[llm]["src.train"]
    ev, fl = BS(llm) + [f"train.run_name={rg}", "--fresh"], BS(llm) + ["--spec", S.SPEC[llm]]
    ok = True
    for mod, a in (("src.evaluate", ev), ("src.plus.fresh_linear", fl)):
        try:
            S.guard_score(llm, mod, a)
        except SystemExit:
            ok = False
    check(f"score guard {llm}: the two job commands are accepted (blind check PASS, training done)", ok)
    other = S.EQ["7B" if llm == "13B" else "13B"]
    bad = {
        "the OLD fresh set (cwse13b / cwse7r)": ("src.evaluate", [x.replace(S.EQ[llm], S.LLMS[llm][1]) for x in ev]),
        "the other LLM's eq fresh set": ("src.evaluate", [x.replace(S.EQ[llm], other) for x in ev]),
        "labels.set=number": ("src.evaluate", [x.replace("labels.set=number_eq", "labels.set=number") for x in ev]),
        "the OLD G run": ("src.evaluate", [x.replace(f"={rg}", "=" + rg.replace("_eq", "")) for x in ev]),
        "evaluate without --fresh": ("src.evaluate", ev[:-1]),
        "evaluate --splits val test": ("src.evaluate", ev[:-1] + ["--splits", "val", "test"]),
        "the OLD probes spec": ("src.plus.fresh_linear", [x.replace("_eq/", "/") for x in fl]),
        "a second spec": ("src.plus.fresh_linear", fl + ["cwse_probes/plus_probes:saplma"]),
        "a cache_tag override": ("src.evaluate", ev + [f"cache_tag={S.LLMS[llm][2]}"]),
        "a paths override": ("src.plus.fresh_linear", fl + ["paths.output_dir=/tmp"]),
        "module src.train": ("src.train", ev),
        "module src.data.prepare": ("src.data.prepare", ev),
    }
    for what, (mod, a) in bad.items():
        check(f"score guard {llm}: REFUSES {what}", refused_s(llm, mod, a))

# the guard refuses when the blind check fails (synthetic CSV with 6 rows flipped -> 44/50)
real = list(csv.DictReader(open(ROOT / "docs" / "svamp_blind50.csv")))
with tempfile.TemporaryDirectory() as td2:
    f = Path(td2) / "b.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "answer", "gold", "correct"]); w.writeheader()
        lab13 = json.loads((S.CACHE / "llama2-13b-chat__cwse13b_sealed/svamp/labels/number_eq.json").read_text())["labels"]
        for k, r in enumerate(real):
            c = 1 - lab13[r["id"]]
            w.writerow({**r, "correct": str(1 - c if k < 6 else c)})
    try:
        S.guard_score("13B", "src.evaluate", BS("13B") + ["train.run_name=cwse_g_eq", "--fresh"], csv_file=f)
        check("score guard: REFUSES when the blind check fails (44/50)", False)
    except SystemExit as e:
        check("score guard: REFUSES when the blind check fails (44/50)", "did not pass" in str(e))

# eq fresh sets in a child process (registration patches module globals)
code = ("import src.plus.svamp28 as S, src.plus.protocol as P, src.utils.config as C, json\n"
        "S.register_eq28('13B'); S.register_eq28('7B')\n"
        "from src.utils.config import load_config, fresh_overrides\n"
        "r = {}\n"
        "for llm in ('13B', '7B'):\n"
        "    ov = [f'llm.preset={S.LLMS[llm][0]}', 'labels.set=number_eq', f'dataset.fresh_set={S.EQ[llm]}']\n"
        "    cfg = load_config(str(S.PROJECT_ROOT / S.CFGS[llm]), 'svamp', ov)\n"
        "    r[llm] = {'fo': fresh_overrides(cfg), 'key': P._seal_key('svamp', S.EQ[llm]), 'unsealed': P.unsealed('svamp', S.EQ[llm])}\n"
        "    try:\n"
        "        fresh_overrides(load_config(str(S.PROJECT_ROOT / S.CFGS[llm]), 'svamp', ov[:1] + ['labels.set=number', ov[2]])); r[llm]['old_ok'] = True\n"
        "    except ValueError:\n"
        "        r[llm]['old_ok'] = False\n"
        "    r[llm]['old_set_key'] = P._seal_key('svamp', S.LLMS[llm][1])\n"
        "print(json.dumps(r))\n")
p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**env, "PYTHONPATH": str(ROOT)})
try:
    r = json.loads(p.stdout.strip().splitlines()[-1])
    for llm in ("13B", "7B"):
        x = r[llm]
        check(f"eq fresh set {llm}: test data = the saved sealed cache {S.LLMS[llm][2]}, all_test, protocol null; key svamp_{S.EQ[llm]}; "
              "UNSEAL present; labels.set=number refused; the old fresh set unchanged",
              f"cache_tag={S.LLMS[llm][2]}" in x["fo"] and "dataset.split.mode=all_test" in x["fo"] and "protocol=null" in x["fo"]
              and x["key"] == f"svamp_{S.EQ[llm]}" and x["unsealed"] and not x["old_ok"] and x["old_set_key"] == f"svamp_{S.LLMS[llm][1]}")
except Exception as e:  # noqa: BLE001
    check(f"eq fresh sets (child process): {e} {p.stderr[-500:]}", False)

ps = (ROOT / "run_svamp28_score.pbs").read_text()
p = subprocess.run(["bash", str(ROOT / "run_svamp28_score.pbs")], env={**env, "LLM": "70B"}, capture_output=True, text=True)
check("run_svamp28_score.pbs: LLM=70B refused", p.returncode == 2)
pcode = [l for l in ps.splitlines() if not l.lstrip().startswith("#")]
check("run_svamp28_score.pbs: every python step via `svamp28 score|scorecheck`; G --fresh + fresh_linear eq spec; skip if scored; no generation",
      "src.plus.svamp28 score" in ps and not any(w in l for l in pcode for w in ("cwse13b run", "cwse7r run", "src.features", "src.data.prepare", "src.train"))
      and '--spec "$RP/plus_probes:saplma+linear_last+linear_mean"' in ps and '"train.run_name=$RG" --fresh' in ps and "already scored" in ps)
ws = (ROOT / "scripts" / "svamp28_score_waiter.sh").read_text()
wcode = [l for l in ws.splitlines() if not l.lstrip().startswith("#")]
check("score waiter: shared lock (blocking), own instance lock, blind check + seals --check + UNSEAL count + status before anything",
      'exec 7>> "$LOGDIR/.cwse13b_waiter.lock"' in ws and "flock 7;" in ws and ".svamp28_score_instance.lock" in ws
      and "svamp28 blindcheck" in ws and "seals --check" in ws and "UNSEAL $s" in ws and "svamp28 status" in ws)
check("score waiter: submits only run_svamp28_score.pbs (-v LLM=...), 13B before 7B, 1 h; partial output STOPS; table at the end",
      [l.strip() for l in wcode if '"$QSUB"' in l] == ['id=$("$QSUB" -l "walltime=$WT" -v "LLM=$llm" "$PJ") || die "qsub failed for $name"']
      and "PJ=run_svamp28_score.pbs" in ws and "for llm in 13B 7B; do" in ws and "WT=01:00:00" in ws and "a partial scoring" in ws
      and "python scripts/svamp28_table.py" in ws)

# post-hoc table on a SYNTHETIC tree (no real prediction file is read)
sys.path.insert(0, str(ROOT / "scripts"))
import svamp28_table as TB  # noqa: E402
import final_tables_mllm as FT  # noqa: E402
with tempfile.TemporaryDirectory() as td3:
    td3 = Path(td3); cache, proc, docs, out = td3 / "cache", td3 / "proc", td3 / "docs", td3 / "outputs"; docs.mkdir()
    for llm, (preset, dev, sealed) in S.LLMS.items():
        for tag, blocks in ((dev, {"train": 40, "val": 10}), (sealed, {"test": 60})):
            d = cache / f"{preset}__{tag}" / "svamp"; (d / "labels").mkdir(parents=True); (d / "plus").mkdir()
            ids = [f"q{k:03d}" for k in range(sum(blocks.values()))]
            ans = {i: (f"{k} + 1 = {k + 1}" if k % 3 == 0 else (str(k + 1) if k % 4 else "7")) for k, i in enumerate(ids)}
            gold = {i: k + 1 for k, i in enumerate(ids)}
            (d / "generations.jsonl").write_text("".join(json.dumps({"id": i, "answer": ans[i]}) + "\n" for i in ids))
            (d / "labels" / "number.json").write_text(json.dumps({"labels": {i: svamp_label(ans[i], gold[i]) for i in ids}}))
            (d / "labels" / "number_eq.json").write_text(json.dumps({"labels": {i: S.number_eq_label(ans[i], gold[i]) for i in ids}}))
            (d / "plus" / "signals.json").write_text(json.dumps({"signals": {i: {"mean_logprob": -0.1 * (k % 7), "n_answer": 1 + k % 5} for k, i in enumerate(ids)}}))
            sp, k = {}, 0
            for b, n in blocks.items():
                sp[b] = ids[k:k + n]; k += n
            (d / "split.json").write_text(json.dumps({"train": [], "val": [], "test": [], **sp}))
            q = proc / f"svamp__{tag}"; q.mkdir(parents=True)
            (q / "questions.jsonl").write_text("".join(json.dumps({"id": i, "gold_answers": [str(gold[i])]}) + "\n" for i in ids))
        c = TB.LL[llm]
        sd = cache / f"{preset}__{sealed}" / "svamp"
        tids = json.loads((sd / "split.json").read_text())["test"]
        rng = np.random.default_rng(1)
        for g, pr, fs, lf in ((c["g"], c["p"], c["fs"], "number"), (c["g"] + "_eq", c["p"] + "_eq", c["eq"], "number_eq")):
            y = np.array([json.loads((sd / "labels" / f"{lf}.json").read_text())["labels"][i] for i in tids])
            e = out / preset / "svamp" / g / "eval" / f"svamp_{fs}"; e.mkdir(parents=True)
            Pg = np.array([0.4 * y + rng.random(len(y)) for _ in range(5)])
            for s in range(5):
                with open(e / f"seed{s}_predictions.csv", "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["id", "label", "p"]); w.writerows([[i, int(yy), float(pp)] for i, yy, pp in zip(tids, y, Pg[s])])
            (e / "summary.json").write_text(json.dumps({"test_auroc": {"mean": FT.stat_auc([(y, Pg)])}}))
            v = out / preset / "svamp" / g / "eval" / "svamp"; v.mkdir(parents=True)
            (v / "summary_val.json").write_text(json.dumps({"val_auroc": {"mean": 0.8, "std": 0.01}}))
            pb = out / preset / "svamp" / pr / "plus_probes" / fs; pb.mkdir(parents=True)
            Pp = {k: np.array([0.2 * y + rng.random(len(y)) for _ in range(5)]) for k in ("saplma", "linear_last", "linear_mean")}
            with open(pb / "test_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["id", "label"] + [f"{k}_seed{s}" for k in Pp for s in range(5)])
                w.writerows([[i, int(y[j])] + [float(Pp[k][s][j]) for k in Pp for s in range(5)] for j, i in enumerate(tids[::-1][::-1])])
            (pb / "summary_test.json").write_text(json.dumps({"methods": {k: {"test_auroc": {"mean": FT.stat_auc([(y, Pp[k])])}} for k in Pp}}))
    import io, contextlib  # noqa: E401,E402
    with contextlib.redirect_stdout(io.StringIO()):
        res = TB.main(out=out, cache=cache, proc=proc, docs=docs)
    md = (docs / "svamp_posthoc.md").read_text()
    js = json.loads((docs / "svamp_posthoc.json").read_text())
    check("table (synthetic): md + json written; the post-hoc label in both; 3 configurations x 5 methods per LLM; CWSE 0.879 / 0.843 shown",
          TB.LABEL in md and js["label"] == TB.LABEL and all(len(res[l]["configs"]) == 3 for l in ("13B", "7B"))
          and all(set(res[l]["configs"][k]["methods"]) == set(TB.METHODS) for l in ("13B", "7B") for k in res[l]["configs"])
          and "CWSE reported 0.879" in md and "CWSE reported 0.843" in md)
    r13 = res["13B"]["configs"]
    check("table (synthetic): old-models rows use the SAME predictions under the two label sets (G differs; hallucination rates = the label files)",
          r13["old_models_old_labels"]["methods"]["G"]["auroc"] != r13["old_models_eq_labels"]["methods"]["G"]["auroc"]
          and r13["old_models_eq_labels"]["hallucination_rate"] == r13["eq_models_eq_labels"]["hallucination_rate"]
          and r13["old_models_old_labels"]["hallucination_rate"] > r13["eq_models_eq_labels"]["hallucination_rate"])
    check("table (synthetic): SVAMP CWSE-style (all answers) equals the seed-mean AUROC",
          all(abs(m["cwse_style_auroc"] - m["auroc"]) < 1e-12 for k in r13 for m in r13[k]["methods"].values()))
    check("table (synthetic): label changes per split for the dev and sealed caches",
          set(res["13B"]["label_changes"]) == {"cwse13b", "cwse13b_sealed"} and res["13B"]["label_changes"]["cwse13b_sealed"]["test"]["changed"] > 0)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
