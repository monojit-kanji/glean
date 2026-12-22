"""§25 CPU test (2026-11-24). Writes only under <WORK>. Real files read: the CWSE parquet files (schemas, splits), the §25 pool
and seal files (split re-derivation), configs, the waiter / PBS scripts; everything else is synthetic.

    nice -n 19 env CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_cwse.py <WORK dir>
"""
from __future__ import annotations

import builtins
import csv
import io
import json
import os
import pathlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WORK = Path(sys.argv[1]).resolve()
FAILS = []
ACC = ROOT / "docs" / "fresh_test_ids" / "access_log.jsonl"
WAITER = ROOT / "scripts" / "cwse_waiter.sh"
PBS = ROOT / "run_cwse.pbs"
NEW = ["squad", "nq_open", "svamp"]
OPENED: list[str] = []
REC = {"on": False}


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        print("   (raised", type(e).__name__, str(e)[:200], ")")
        return False
    return False


def install_recorder():
    import pandas as pd
    o_open, o_popen, o_pq = builtins.open, pathlib.Path.open, pd.read_parquet

    def rec(p):
        if REC["on"] and isinstance(p, (str, os.PathLike)):
            OPENED.append(str(Path(p).resolve()))
    def b_open(f, *a, **k):
        rec(f); return o_open(f, *a, **k)
    def p_open(self, *a, **k):
        rec(self); return o_popen(self, *a, **k)
    def r_pq(f, *a, **k):
        rec(f); return o_pq(f, *a, **k)
    builtins.open, io.open, pathlib.Path.open, pd.read_parquet = b_open, b_open, p_open, r_pq


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    acc0 = ACC.read_text()
    install_recorder()
    for t in (test_registration, test_schemas, test_splits, test_numbers, test_labels, test_no_test_before_final, test_svamp_export,
              test_clean_answer, test_dry_run, test_table, test_argv, test_structure):
        print(f"-- {t.__name__}")
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            check(f"{t.__name__} ran without an exception", False, repr(e))
    check("no line written to the real access log", ACC.read_text() == acc0)
    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    sys.exit(1 if FAILS else 0)


# ---------------------------------------------------------------- registration
def test_registration():
    import src.plus.cwse as W
    import src.plus.protocol as P
    import src.utils.config as C
    W.register(); W.register()
    cfgs = {ds: W.cfg_of(ds) for ds in NEW}
    fo = C.fresh_overrides({**cfgs["squad"], "dataset": {**cfgs["squad"]["dataset"], "fresh_set": "cwse"}})
    check("registration: squad / nq_open / svamp accepted by load_config; old datasets unchanged; seal key <ds>_cwse; "
          "fresh_set=cwse -> cache llama2-7b-chat__cwse_sealed, all test; final file = beat_plan.md",
          all(c["dataset"]["name"] == ds for ds, c in cfgs.items()) and C.DATASETS[:4] == ("truthfulqa", "triviaqa", "sciq", "halueval")
          and P._seal_key("svamp", "cwse") == "svamp_cwse" and P._seal_key("sciq", "fresh") == "sciq"
          and fo[0] == "cache_tag=cwse_sealed" and "dataset.split.mode=all_test" in fo
          and P.FINAL_FILES["cwse"] == ROOT / "docs" / "beat_plan.md")
    c = cfgs["svamp"]
    check("config: §20 decoding (do_sample true, T 0.6, top-k 50, top-p 0.9, seed 42), §20 G settings (token_scope answer, 8 x 2, 5 seeds, 100 epochs), compact features, max_seq_len 1024; "
          "SVAMP labels from the number set; per-dataset prompts",
          all(x["generation"]["do_sample"] is True and x["generation"]["temperature"] == 0.6 and x["generation"]["top_k"] == 50
              and x["generation"]["top_p"] == 0.9 and x["generation"]["seed"] == 42 and x["graph"]["token_scope"] == "answer" and x["train"]["batch_size"] == 8
              and x["train"]["grad_accum_steps"] == 2 and x["train"]["seeds"] == [0, 1, 2, 3, 4] and x["features"]["store_scope"] == "answer"
              and x["features"]["max_seq_len"] == 1024 and x["generation"]["label_method"] == "fuzzy_match" for x in cfgs.values())
          and c["labels"]["set"] == "number" and "final number only" in c["generation"]["chat_prompt"]
          and "{question}" in cfgs["squad"]["generation"]["chat_prompt"] and cfgs["nq_open"]["generation"]["chat_prompt"].startswith("Answer the following question with a short answer"))


# ---------------------------------------------------------------- real parquet schemas
def test_schemas():
    import src.plus.cwse as W
    from src.data.loaders import load_questions
    ok, info = True, {}
    for ds in NEW:
        dev = W.records(ds, "dev")
        r = dev[0]
        ok &= all(set(x) >= {"id", "question", "gold_answers", "context"} and x["gold_answers"] and all(isinstance(g, str) for g in x["gold_answers"]) for x in dev)
        ok &= r["id"].startswith({"squad": "squad_", "nq_open": "nq_tr_", "svamp": "svamp_"}[ds])
        if ds == "squad":
            ok &= all(x["context"].startswith("Passage: ") for x in dev[:50])
        if ds == "svamp":
            ok &= all(isinstance(x["gold_number"], float) for x in dev)
        q = load_questions(W.cfg_of(ds))
        p = W.pool(ds)
        ok &= [x["id"] for x in q] == sorted(p["blocks"]["train"] + p["blocks"]["val"])
        info[ds] = (len(dev), r["gold_answers"][:2])
    nq = {x["id"]: x for x in W.records("nq_open", "dev")}
    ok &= any(len(x["gold_answers"]) > 1 for x in nq.values())
    check("real parquet schemas parse (SQuAD answers.text array, NQ answer list with several golds, SVAMP Body/Question/Answer); "
          "the dev loader returns exactly the pool's train + val ids", ok, info)


# ---------------------------------------------------------------- splits
def test_splits():
    import make_fresh_pools as MF
    import src.plus.cwse as W
    r = W.make_splits(check=True)
    a = {ds: W.derive(ds) for ds in NEW}
    b = {ds: W.derive(ds) for ds in NEW}
    check("splits: the same on re-run (two derivations identical, = the written pool and seal files)",
          all(r.values()) and all(a[ds][0]["blocks"] == b[ds][0]["blocks"] and a[ds][1]["ids"] == b[ds][1]["ids"] for ds in NEW))
    ok, info = True, {}
    for ds in NEW:
        p, s = json.loads((ROOT / "data" / "plus" / f"{ds}_cwse_ids.json").read_text()), json.loads((ROOT / "docs" / "fresh_test_ids" / f"{ds}_cwse.json").read_text())
        tr, va, te = set(p["blocks"]["train"]), set(p["blocks"]["val"]), set(s["ids"])
        txt = {x["id"]: W.norm_q(x["question"]) for part in ("dev", "test") for x in W.records(ds, part)}
        tt = {txt[i] for i in te}
        ok &= not tr & va and not (tr | va) & te and not {txt[i] for i in tr | va} & tt
        ok &= (len(tr), len(va), len(te)) == {"squad": (1200, 300, 1200), "nq_open": (1200, 300, 1200), "svamp": (560, 140, 300)}[ds]
        ok &= s["ids_sha256"] == W.sha(s["ids"]) == p["sealed_test_ids_sha256"]
        info[ds] = (len(tr), len(va), len(te))
    check("splits: train / val / test disjoint by id; NO test question in train or val (by normalised text either); sizes "
          "1,200 / 300 / 1,200 (SQuAD, NQ-Open), 560 / 140 / 300 (SVAMP); seal sha256 matches", ok, info)
    check("norm_q = make_fresh_pools.norm_q", all(W.norm_q(x) == MF.norm_q(x) for x in ["  Who  Is\tX? ", "A\nb", "ÉtÉ  "]))
    bp = (ROOT / "docs" / "beat_plan.md").read_text()
    check("beat_plan.md §25.6 holds exactly one UNSEAL line per sealed test, with the seals' sha16",
          all(len(re.findall(rf"^UNSEAL {ds}_cwse {json.loads((ROOT / 'docs' / 'fresh_test_ids' / f'{ds}_cwse.json').read_text())['ids_sha256'][:16]}$", bp, re.M)) == 1
              for ds in NEW))


# ---------------------------------------------------------------- SVAMP number extractor
def test_numbers():
    import src.plus.cwse as W
    cases = {"145": 145.0, "The answer is 27.": 27.0, "1,000 apples": 1000.0, "-3.5 degrees": -3.5, "no number here": None,
             "3. Then 5": 3.0, "$12.50": 12.5, "He has 8 more than 5": 8.0, "": None, "0.25": 0.25}
    got = {k: W.first_number(k) for k in cases}
    check("SVAMP extractor: FIRST number (sign, thousands commas, decimals), None if absent", got == cases, got)
    lab = [(W.svamp_label("27", 27.0), 0), (W.svamp_label("27.0", 27), 0), (W.svamp_label("The answer is 27.", 27), 0),
           (W.svamp_label("26", 27), 1), (W.svamp_label("I don't know", 27), 1), (W.svamp_label("5 more than 27", 27), 1),
           (W.svamp_label("27.000001", 27), 1), (W.svamp_label("1,200", 1200), 0)]
    check("SVAMP label: correct (0) iff |first number − gold| < 1e-6; no number = hallucination (1)", all(a == b for a, b in lab), lab)


# ---------------------------------------------------------------- label function on known cases
def test_labels():
    from src.data.labeling import label_answer
    ex = lambda gold: {"gold_answers": gold, "incorrect_answers": []}
    cases = [("Saint Bernadette Soubirous", ex(["Saint Bernadette Soubirous"]), 0),
             ("Denver Broncos", ex(["Denver Broncos", "Denver Broncos"]), 0),
             ("The Carolina Panthers.", ex(["Denver Broncos"]), 1),
             ("December 1972", ex(["14 December 1972 UTC", "December 1972"]), 0),     # matched against ALL gold answers
             ("1972", ex(["14 December 1972 UTC", "December 1972"]), 0),       # lenient by design: ROUGE-L 0.67 >= 0.5 vs "December 1972"
             ("Fernie Alpine Resort in British Columbia", ex(["Fernie Alpine Resort"]), 0),
             ("Paris", ex(["London"]), 1)]
    got = [label_answer(a, e, "fuzzy_match", 0.5, 1.0)[0] for a, e, _ in cases]
    check("SQuAD / NQ label = the TriviaQA fuzzy_match (recall 1.0 or ROUGE-L >= 0.5) against ALL gold answers, on known cases",
          got == [c[2] for c in cases], list(zip([c[0] for c in cases], got)))


# ---------------------------------------------------------------- no test file read before the final stage
def test_no_test_before_final():
    import src.plus.cwse as W
    from src.data.loaders import load_questions
    OPENED.clear(); REC["on"] = True
    try:
        for ds in NEW:
            load_questions(W.cfg_of(ds))
            W.write_devsplit(ds, cache_dir=WORK / "devcache")
    finally:
        REC["on"] = False
    tests = {str((W.RAW / W.SRC[ds]["test"]).resolve()) for ds in NEW} | {str((ROOT / "docs" / "fresh_test_ids" / f"{ds}_cwse.json").resolve()) for ds in NEW}
    hit = sorted(set(OPENED) & tests)
    check("dev stage (questions for generation, dev split): reads only the TRAIN sources and the pool files; no test parquet, no seal file",
          not hit and any("train-00000" in p for p in OPENED), hit)
    out = WORK / "gout"
    args = ["--dataset", "squad", "--config", "x", "--override", "dataset.fresh_set=cwse"]
    before = raises(lambda: W.guard(args, out), SystemExit)
    d = out / W.PRESET / "squad"
    (d / "cwse_g" / "eval" / "squad").mkdir(parents=True, exist_ok=True)
    (d / "cwse_g" / "eval" / "squad" / "summary_val.json").write_text(json.dumps({"val_auroc": {"values": [0.7] * 5}}))
    for s in range(5):
        (d / "cwse_g" / f"seed{s}").mkdir(parents=True, exist_ok=True); (d / "cwse_g" / f"seed{s}" / "done.json").write_text("{}")
    half = raises(lambda: W.guard(args, out), SystemExit)
    (d / "cwse_probes" / "plus_probes").mkdir(parents=True, exist_ok=True)
    (d / "cwse_probes" / "plus_probes" / "summary_val.json").write_text(json.dumps({"methods": {"saplma": {}, "linear_last": {}, "linear_mean": {}}}))
    after = not raises(lambda: W.guard(args, out), SystemExit)
    check("the wrapper refuses every sealed step (dataset.fresh_set=cwse) until that dataset's G (5 seeds, eval_val) AND probes are done",
          before and half and after and not raises(lambda: W.guard(["--dataset", "squad"], out), SystemExit))
    w = WAITER.read_text()
    dev_part = w[w.index("# ---------------- dev + training"): w.index("# ---------------- FINAL stage")]
    check("waiter: the development loop never opens a sealed test (no sealed_gen / score / __cwse_sealed); the FINAL loop runs after "
          "the training loop for ALL datasets, and re-checks training before each seal",
          not re.search(r"sealed_gen|STAGES=score|cwse_sealed", dev_part) and w.index("# ---------------- FINAL stage") > w.index('job "T $ds G')
          and 'py "$(trained $ds)" || die' in w)


# ---------------------------------------------------------------- SVAMP labels + spot-check export (synthetic cache)
def test_svamp_export():
    import src.plus.cwse as W
    d, qf = WORK / "svc" / "svamp", WORK / "svq.jsonl"
    d.mkdir(parents=True, exist_ok=True)
    ids = [f"svamp_t{i}" for i in range(60)]
    gold = {i: float(k) for k, i in enumerate(ids)}
    with open(qf, "w") as fh:
        for i in ids:
            fh.write(json.dumps({"id": i, "question": f"q {i}", "gold_answers": [str(int(gold[i]))]}) + "\n")
    ans = {i: (f"The answer is {int(gold[i])}." if k % 3 else f"{int(gold[i]) + 1}") for k, i in enumerate(ids)}
    with open(d / "generations.jsonl", "w") as fh:
        for i in ids:
            fh.write(json.dumps({"id": i, "question": f"q {i}", "answer": ans[i], "label": 0}) + "\n")
    (d / "split.json").write_text(json.dumps({"train": ids[:48], "val": ids[48:], "test": []}))
    f = W.label_svamp("cwse", cache_dir=d, processed=qf)
    lab = json.loads(f.read_text())["labels"]
    check("SVAMP labels file: number labels per id (1 where the first number is wrong), written to labels/number.json",
          all(lab[i] == (0 if k % 3 else 1) for k, i in enumerate(ids)))
    out = W.export_check("svamp", cache_dir=d, processed=qf, out_dir=WORK / "manual")
    rows = list(csv.DictReader(open(out)))
    check("spot-check export: 50 random DEV rows (seed 0), with question, gold, answer, the label used for training, empty user column",
          len(rows) == 50 and len({r["id"] for r in rows}) == 50 and all(int(r["label_1_is_hallucination"]) == lab[r["id"]] for r in rows)
          and {r["split"] for r in rows} <= {"train", "val"} and all(r["user_check"] == "" for r in rows))


# ---------------------------------------------------------------- answer cleaning (§25.2 amendment 2)
def test_clean_answer():
    import src.features.llm as LL
    import src.plus.cwse as W
    W.register()
    C = LL.clean_answer
    cases = {"Sure!\nDenver Broncos": "Denver Broncos", "Sure thing! Here is the answer:\n\nU2": "U2", "Denver Broncos": "Denver Broncos",
             "Surely not": "Surely not", "Of course!\n\nParis": "Paris", "Here is the answer:\n328": "328", "OK.\nParis.": "Paris.",
             "Sure!": "Sure!"}
    got = {k: C(k, True, True) for k in cases}
    check("clean_answer (registered in-process): leading filler-only lines skipped ('Sure!\\nDenver Broncos' -> 'Denver Broncos'; "
          "'Sure thing! Here is the answer:\\n\\nU2' -> 'U2'); real answers and 'Surely not' unchanged; an all-filler answer stays",
          got == cases, got)
    from src.data.labeling import label_answer
    c3 = {"Sure! The answer is 328.": "The answer is 328.", "Of course. Paris is the capital.": "Paris is the capital.", "Sure!": "Sure!",
          "Surely not.": "Surely not.", "Sure thing! Here is the answer: U2": "Here is the answer: U2",
          "Sure!\nOf course. Denver Broncos. They won.": "Denver Broncos.", "The U.S. won. Sure.": "The U.S. won.", "3.5 is the answer.": "3.5 is the answer.",
          "Okay! Sure. 42": "42"}
    got3 = {k: C(k, True, True) for k in c3}
    ok_lab = (W.svamp_label(C("Sure! The answer is 328.", True, True), 328) == 0
              and label_answer(C("Sure thing! Here is the answer: U2", True, True), {"gold_answers": ["U2"], "incorrect_answers": []},
                               "fuzzy_match", 0.5, 1.0)[0] == 0)
    check("amendment 3: LEADING filler-only sentences inside the first kept line are dropped while content remains ('Sure! The answer "
          "is 328.' -> 'The answer is 328.', SVAMP number 328 correct; 'Of course. Paris is the capital.' -> 'Paris is the capital.'; "
          "'Sure!' stays; 'Surely not.' unchanged; 'Sure thing! Here is the answer: U2' -> labelled correct vs 'U2'; the splitter respects "
          "'U.S.' and '3.5')", got3 == c3 and ok_lab, got3)
    import inspect
    check("amendment 3 uses the sentence splitter of the shared clean_answer (same regex)",
          W.SENT_END.pattern in inspect.getsource(LL.clean_answer.__closure__[0].cell_contents))
    orig = LL.clean_answer.__closure__[0].cell_contents if LL.clean_answer.__closure__ else None
    plain = ["Paris", "  The Beatles.\nmore", "Q: x", "Denver Broncos. They won."]
    check("the wrapper changes nothing for answers without a leading filler line (= the shared clean_answer); registering twice "
          "does not wrap twice", orig is not None and all(C(x, True, True) == orig(x, True, True) for x in plain)
          and (W.register() or LL.clean_answer is C))


# ---------------------------------------------------------------- dry run of every dev-stage module through the wrapper (CPU)
class Stop(Exception):
    """Raised where a module would load the LLM or its tokenizer: everything before it (config reading) has run."""


def _wrap(mod, ds, ov):
    import src.plus.cwse as W
    argv0 = list(sys.argv)
    try:
        W.main(["run", mod, "--dataset", ds, "--config", W.CFG, "--override", *ov])
    finally:
        sys.argv = argv0


def _fake_cache(d: Path, ids, ds, rng, pooled=True):
    """A tiny development cache: split, index, generations, (SVAMP) number labels, compact feature records, pooled + signals."""
    import torch
    (d / "features").mkdir(parents=True, exist_ok=True); (d / "plus").mkdir(exist_ok=True); (d / "labels").mkdir(exist_ok=True)
    tr, va = ids[:16], ids[16:]
    lab = {i: int(k % 3 == 0) for k, i in enumerate(ids)}
    (d / "split.json").write_text(json.dumps({"train": tr, "val": va, "test": []}))
    (d / "index.json").write_text(json.dumps({"n": len(ids), "store_scope": "answer", "llm": "meta-llama/Llama-2-7b-chat-hf",
                                              "examples": [{"id": i, "label": lab[i], "file": f"{i}.pt"} for i in ids]}))
    with open(d / "generations.jsonl", "w") as fh:
        for i in ids:
            fh.write(json.dumps({"id": i, "question": f"q {i}", "answer": "an answer", "label": lab[i], "context": None}) + "\n")
    (d / "labels" / "number.json").write_text(json.dumps({"set": "number", "labels": lab}))
    L_, D_, K = 32, 4096, 10
    for k, i in enumerate(ids):
        n = 3 + k % 3                                            # compact: the answer + the token before it
        torch.save({"hidden": torch.randn(L_, n, D_) + 0.3 * lab[i], "nbr_idx": torch.randint(0, n, (L_, n, K), dtype=torch.int16),
                    "nbr_w": torch.rand(L_, n, K).half(), "nbr_mask": torch.ones(L_, n, K, dtype=torch.bool), "label": lab[i],
                    "n_tokens": 20 + n - 1, "answer_start": 20, "offset": 19}, d / "features" / f"{i}.pt")
    for pool in (("last", "mean") if pooled else ()):
        np.save(d / "plus" / f"pooled_{pool}.npy", (rng.standard_normal((len(ids), L_, D_)) + np.array([lab[i] for i in ids])[:, None, None]).astype(np.float16))
    pooled and (d / "plus" / "pooled_ids.json").write_text(json.dumps({"ids": ids, "pools": ["last", "mean"], "shape": [len(ids), L_, D_], "dtype": "float16"}))
    pooled and (d / "plus" / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": 2 + k % 3, "log_n_answer": 1.0, "mean_logprob": -0.5,
                                                                          "min_logprob": -1.0, "mean_entropy": 1.0, "max_entropy": 2.0}
                                                                      for k, i in enumerate(ids)}}))


def test_dry_run():
    import torch  # noqa: F401
    import transformers
    import src.features.llm as LL
    import src.plus.cwse as W
    root = WORK / "dry"
    proc, cache, out = root / "proc", root / "cache", root / "out"
    rng = np.random.default_rng(0)
    ov = ["llm.preset=llama2-7b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={cache}", f"paths.output_dir={out}"]
    o_llm, o_tok = LL.load_llm, transformers.AutoTokenizer.from_pretrained
    def stop(*a, **k):
        raise Stop()
    LL.load_llm, transformers.AutoTokenizer.from_pretrained = stop, stop
    res, OPENED[:] = {}, []
    REC["on"] = True
    try:
        for ds in NEW:
            r = res[ds] = {}
            # 1. prepare, for real (into a scratch processed dir): questions + manifest (hashes the DEV source)
            _wrap("src.data.prepare", ds, ov)
            q = [json.loads(l) for l in open(proc / f"{ds}__cwse" / "questions.jsonl")]
            man = json.loads((proc / f"{ds}__cwse" / "manifest.json").read_text())
            p = W.pool(ds)
            r["prepare"] = ([x["id"] for x in q] == sorted(p["blocks"]["train"] + p["blocks"]["val"])
                            and [Path(s["path"]).resolve() for s in man["sources"]] == [(W.RAW / W.SRC[ds]["dev"]).resolve()])
            # 2. generate up to the model load (dev split written first, as the waiter does)
            W.write_devsplit(ds, cache_dir=cache / "llama2-7b-chat__cwse")
            for mod, key in (("src.features.generate", "generate"),):
                try:
                    _wrap(mod, ds, ov); r[key] = "returned without loading the model?"
                except Stop:
                    r[key] = True
            # 3-7 on a tiny synthetic cache (its own cache root; 16 train / 8 val fake ids)
            tiny = root / f"tiny_{ds}"
            ids = [f"{ds}_x{k:02d}" for k in range(24)]
            td = tiny / "llama2-7b-chat__cwse" / ds
            _fake_cache(td, ids, ds, rng, pooled=False)               # no pooled / signals yet: pool_features must not skip
            moved = td / "features" / f"{ids[0]}.pt"
            moved.rename(td / "held.pt")                                 # one record missing: extract must reach the model load
            tov = ["llm.preset=llama2-7b-chat", f"paths.processed_dir={proc}", f"paths.cache_dir={tiny}", f"paths.output_dir={out}",
                   "train.num_workers=0", "train.epochs=1", "train.seeds=[0]", "train.bf16=false"]
            for mod, key in (("src.features.extract", "extract"), ("src.plus.pool_features", "pool_features")):
                try:
                    _wrap(mod, ds, tov); r[key] = "returned without loading the model / tokenizer?"
                except Stop:
                    r[key] = True
            (td / "held.pt").rename(moved)
            _fake_cache(td, ids, ds, rng, pooled=True)                # now the pooled states + signals the probes read
            _wrap("src.plus.probes", ds, tov + ["train.run_name=cwse_probes", "--methods", "saplma", "linear_last", "linear_mean"])
            r["probes"] = set(json.loads((out / "llama2-7b-chat" / ds / "cwse_probes" / "plus_probes" / "summary_val.json").read_text())["methods"]) == {"saplma", "linear_last", "linear_mean"}
            _wrap("src.train", ds, tov + ["train.run_name=cwse_g"])
            _wrap("src.evaluate", ds, tov + ["train.run_name=cwse_g", "--splits", "val"])
            r["train+eval"] = ((out / "llama2-7b-chat" / ds / "cwse_g" / "seed0" / "done.json").exists()
                               and (out / "llama2-7b-chat" / ds / "cwse_g" / "eval" / ds / "summary_val.json").exists())
    finally:
        REC["on"] = False
        LL.load_llm, transformers.AutoTokenizer.from_pretrained = o_llm, o_tok
    ok = all(v is True for r in res.values() for v in r.values())
    check("dry run through the wrapper on CPU, all 3 datasets: prepare runs for real (pool ids; manifest hashes the DEV source); "
          "generate / extract / pool_features read their config and reach the model / tokenizer load (stubbed); probes, train (1 epoch, "
          "seed 0) and evaluate --splits val run on a tiny synthetic cache; no exception", ok, res)
    tests = {str((W.RAW / W.SRC[ds]["test"]).resolve()) for ds in NEW} | {str((ROOT / "docs" / "fresh_test_ids" / f"{ds}_cwse.json").resolve()) for ds in NEW}
    check("dry run: no test parquet and no seal file opened by any dev-stage module", not set(OPENED) & tests, sorted(set(OPENED) & tests))
    import src.utils.config as C
    base = ["llm.preset=llama2-7b-chat", "cache_tag=cwse", "dataset.fresh_set=cwse"]
    okf = True
    for ds in NEW:
        c = C.load_config(str(ROOT / W.CFG), ds, base)
        fc = C.load_config(str(ROOT / W.CFG), ds, base + C.fresh_overrides(c))
        r0 = Path(c["paths"]["raw_data_root"])
        okf &= (r0 / c["dataset"]["files"][0]).resolve() == (W.RAW / W.SRC[ds]["dev"]).resolve()
        okf &= (r0 / fc["dataset"]["files"][0]).resolve() == (W.RAW / W.SRC[ds]["test"]).resolve() and fc["cache_tag"] == "cwse_sealed"
        okf &= not any(ch.isspace() for ch in fc["dataset"]["files"][0])
    check("dataset.files: dev = the official TRAIN source; the sealed overrides switch it to the TEST source (no whitespace, safe in "
          "the unquoted $FOV of run_cwse.pbs)", okf)


# ---------------------------------------------------------------- table (synthetic)
def test_table():
    import cwse_table as T
    import final_tables_mllm as FT
    from sklearn.metrics import roc_auc_score
    from src.evaluate import val_thresholds  # noqa: F401
    rng = np.random.default_rng(4)
    out, cache = WORK / "tout", WORK / "tcache"
    for ds, n in (("squad", 1200), ("nq_open", 1200), ("svamp", 300)):
        ids = [f"{ds}_{i:04d}" for i in rng.permutation(n)]
        y = (rng.random(n) < 0.4).astype(int)
        d = out / T.P / ds / "cwse_g" / "eval" / f"{ds}_cwse"; d.mkdir(parents=True, exist_ok=True)
        a = []
        for s in range(5):
            p = 1 / (1 + np.exp(-(1.5 * y + rng.normal(0, 1, n))))
            with open(d / f"seed{s}_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["id", "label", "p"]); w.writerows(zip(ids, y, p))
            a.append(roc_auc_score(y, p))
        (d / "summary.json").write_text(json.dumps({"test_auroc": {"mean": float(np.mean(a))}}))
        pb = out / T.P / ds / "cwse_probes" / "plus_probes" / "cwse"; pb.mkdir(parents=True, exist_ok=True)
        cols, res = {}, {}
        for m in ("saplma", "linear_last", "linear_mean"):
            a = []
            for s in range(5):
                cols[f"{m}_seed{s}"] = 1 / (1 + np.exp(-(1.0 * y + rng.normal(0, 1, n)))); a.append(roc_auc_score(y, cols[f"{m}_seed{s}"]))
            res[m] = {"test_auroc": {"mean": float(np.mean(a))}}
        perm = rng.permutation(n)
        with open(pb / "test_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["id", "label"] + list(cols))
            for j in perm:
                w.writerow([ids[j], y[j]] + [cols[c][j] for c in cols])
        (pb / "summary_test.json").write_text(json.dumps({"methods": res}))
        sd = cache / f"{T.P}__cwse_sealed" / ds / "plus"; sd.mkdir(parents=True, exist_ok=True)
        (sd / "signals.json").write_text(json.dumps({"signals": {i: {"n_answer": int(rng.integers(1, 9)), "mean_logprob": float(-rng.random() - 0.3 * t)}
                                                                 for i, t in zip(ids, y)}}))
    docs = WORK / "tdocs"; docs.mkdir(exist_ok=True)
    r = T.main(out=out, cache=cache, docs=docs)
    sq, sv = r["squad"], r["svamp"]
    L = T.load(out, cache, "squad")
    D = FT.draws([1200])
    g = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["G"]["P"]]) for d in D])
    s = np.array([np.mean([FT.auc(L["y"][d[0]], p[d[0]]) for p in L["M"]["SAPLMA"]["P"]]) for d in D])
    check("table: C2 = G − SAPLMA with the paired bootstrap CI over the SAME draws (by hand), holds iff lower end > 0; the 5 methods "
          "incl. certainty-only; probes re-aligned to G's order",
          np.allclose(sq["claims"]["C2"]["ci95"], FT.q(g - s)) and sq["claims"]["C2"]["holds"] == (FT.q(g - s)[0] > 0)
          and set(sq["methods"]) == {"G", "SAPLMA", "linear_mean", "linear_last", "certainty-only"})
    srt = sorted(L["ids"])
    sub0 = [L["ids"].index(i) for i in [srt[k] for k in np.random.default_rng(0).choice(1200, 400, replace=False)]]
    v0 = float(np.mean([FT.auc(L["y"][sub0], p[sub0]) for p in L["M"]["G"]["P"]]))
    check("table (b): SQuAD / NQ 3 subsets of 400 (sorted ids, default_rng(s), s = 0..2), mean ± std; SVAMP all 300; C1 vs the "
          "reported CWSE value",
          len(sq["methods"]["G"]["cwse_style_subsets"]) == 3 and abs(sq["methods"]["G"]["cwse_style_subsets"][0] - v0) < 1e-12
          and len(sv["methods"]["G"]["cwse_style_subsets"]) == 1 and abs(sv["methods"]["G"]["cwse_style_auroc"] - sv["methods"]["G"]["auroc"]) < 1e-12
          and sq["claims"]["C1"]["holds"] == (sq["methods"]["G"]["cwse_style_auroc"] > 0.748))
    md = (docs / "cwse_comparison.md").read_text()
    check("table: (a)-(d) per dataset, C1 / C2 holds / does not hold, indicative note, TriviaQA section labelled",
          "length-only AUROC" in md and "hallucination rate" in md and "C1" in md and "indicative" in md and "## TriviaQA" in md
          and (docs / "cwse_comparison.json").exists())
    tri = T.trivia_rows(ROOT / "docs")
    check("table: TriviaQA rows from the REAL §20 (1.2k) and §22 (5k) Llama-2 results, labelled as such",
          set(tri) == {"§20 (1.2k train)", "§22 (5k train)"} and "G" in tri["§22 (5k train)"]["methods"])


# ---------------------------------------------------------------- qsub quoting
def test_argv():
    st, rec = WORK / "qsub_stub.sh", WORK / "qsub_argv.bin"
    st.write_text(f"#!/bin/bash\nprintf '%s\\0' \"$@\" > '{rec}'\necho 99999.stub\n"); st.chmod(0o755)
    argv = lambda: [a.decode() for a in rec.read_bytes().split(b"\0")[:-1]] if rec.exists() else []
    r = subprocess.run(["bash", str(WAITER), "--argv-test"], env={**os.environ, "CWSE_QSUB": str(st), "CWSE_LOGDIR": str(WORK / "alogs")},
                       capture_output=True, text=True, timeout=60)
    a = argv()
    v = a[a.index("-v") + 1] if "-v" in a else ""
    print("   qsub argv:", a)
    check("qsub argv: a -v value with spaces (STAGES=sealed_gen score, FOLDS=0 1 2 3 4) reaches qsub as ONE argument (5 args)",
          r.returncode == 0 and len(a) == 5 and a[-1] == "run_cwse.pbs" and "STAGES=sealed_gen score" in v and "FOLDS=0 1 2 3 4" in v, a)
    rec.unlink(missing_ok=True)
    subprocess.run(["bash", "-c", f'fo=",FOLDS=0 1 2 3 4"; "{st}" -v DATASET=x$fo run_cwse.pbs'])
    check("negative control: the unquoted form splits the value into several arguments", len(argv()) > 3)
    w = WAITER.read_text()
    q = [l for l in w.splitlines() if '"$QSUB"' in l and not l.lstrip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", w)
    jobs = [l.strip() for l in joined.splitlines() if l.strip().startswith('job "')]
    bad = [j for j in jobs if not re.search(r'\d\d:\d\d:\d\d\s+"DATASET=[^"]*"$', j)]
    check("the waiter calls qsub in ONE place with -v \"$vars\" quoted; all 5 job kinds pass their -v value as one quoted string",
          len(q) == 1 and '-v "$vars"' in q[0] and len(jobs) == 5 and not bad, bad)


# ---------------------------------------------------------------- structure
def test_structure():
    w, p = WAITER.read_text(), PBS.read_text()
    check("waiter: own flock, queue-empty start, splits --check and the 3 UNSEAL lines verified first, disk gates, ALL DONE / STOPPED",
          "flock -n 7" in w and "wait_queue_empty" in w and "splits --check" in w and "UNSEAL" in w and "gate()" in w
          and 'log "ALL DONE' in w and 'log "STOPPED: ' in w)
    check("run_cwse.pbs: fixed MIG slice policy; every python step through src.plus.cwse; seal opened only in sealed_gen; compact "
          "features from the config; score skips existing outputs",
          "pbs_gpu_policy.sh" in p and 'W=(python -m src.plus.cwse run)' in p and p.count("dataset.fresh_set=cwse") == 3
          and p.index("sealed_gen)") < p.index("score)") and p.count("already scored") == 2
          and not re.search(r"^\s*python -m src\.(data|features|train|evaluate)", p, re.M))
    check("bash -n: cwse_waiter.sh and run_cwse.pbs", all(subprocess.run(["bash", "-n", str(f)]).returncode == 0 for f in (WAITER, PBS)))


if __name__ == "__main__":
    main()
