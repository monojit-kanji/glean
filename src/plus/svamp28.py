"""§28 Part B (2026-11-29; docs/beat_plan.md §28.B): SVAMP label correction, POST-HOC ("post-hoc; test results under the old rule were
already seen"). NEW module; nothing behind a reported result is changed: the old labels/number.json files stay as they are.

Rule "number_eq" (fixed in §28.B before any relabelling): on the stored (cleaned) answer, (1) remove commas between digits; (2) if the
answer contains "=", the prediction is the first number after the LAST "="; otherwise the first number; (3) label 0 if a prediction exists
and |pred - gold| < 1e-6, else 1 (hallucination). Gold = the first gold answer of data/processed/svamp__<tag>/questions.jsonl.

    python -m src.plus.svamp28 relabel        # CPU: labels/number_eq.json for the 13B / 7B dev + sealed SVAMP caches; prints the changes;
                                              #   docs/svamp_blind50.csv (50 random 13B TEST answers: id, answer, gold; no labels)
    python -m src.plus.svamp28 relabel --check   # recompute and compare with the written files; writes nothing

§28.13 (2026-11-30, user's instruction): training on number_eq starts BEFORE the blind check; ANY test scoring is held until it passes.
    python -m src.plus.svamp28 run 13B|7B <module> <args...>         # guarded: training / validation only, then src.plus.cwse13b|cwse7r run
    python -m src.plus.svamp28 guardcheck 13B|7B <module> <args...>  # the same guard + config resolution; runs nothing (dry run)
    python -m src.plus.svamp28 status 13B|7B                         # exit 0 if that LLM's number_eq training is complete
    python -m src.plus.svamp28 blindcheck                            # docs/svamp_blind50.csv column `correct` vs number_eq; PASS >= 45/50

§28.14 (2026-11-30; blind check PASSED 48/50): the test is scored ONCE per configuration.
    python -m src.plus.svamp28 seals [--check]                       # svamp_cwse13b_eq28.json / svamp_cwse7r_eq28.json (copies of svamp_cwse.json)
    python -m src.plus.svamp28 score 13B|7B <module> <args...>       # guarded: src.evaluate --fresh / src.plus.fresh_linear on the eq fresh set
    python -m src.plus.svamp28 scorecheck 13B|7B <module> <args...>  # the same guard + fresh cache / labels / UNSEAL state; opens nothing
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT

RULE = "number_eq"
NUM = re.compile(r"-?\d+(?:\.\d+)?")
COMMA = re.compile(r"(?<=\d),(?=\d)")
CACHE = PROJECT_ROOT / "cache"
PROC = PROJECT_ROOT / "data" / "processed"
DOCS = PROJECT_ROOT / "docs"
# LLM -> (preset, dev tag, sealed tag)
LLMS = {"13B": ("llama2-13b-chat", "cwse13b", "cwse13b_sealed"), "7B": ("llama2-7b-chat", "cwse7r", "cwse7r_sealed")}


def number_eq_pred(answer: str):
    t = COMMA.sub("", str(answer))
    if "=" in t:
        t = t.rsplit("=", 1)[1]
    m = NUM.search(t)
    return float(m.group(0)) if m else None


def number_eq_label(answer: str, gold: float) -> int:
    p = number_eq_pred(answer)
    return int(p is None or not abs(p - float(gold)) < 1e-6)


def _jsonl(f: Path) -> list[dict]:
    return [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]


def load_tag(preset: str, tag: str, cache: Path = CACHE, proc: Path = PROC) -> dict:
    d = cache / f"{preset}__{tag}" / "svamp"
    gold = {r["id"]: float(r["gold_answers"][0]) for r in _jsonl(proc / f"svamp__{tag}" / "questions.jsonl")}
    gen = {g["id"]: g["answer"] for g in _jsonl(d / "generations.jsonl")}
    old = {k: int(v) for k, v in json.loads((d / "labels" / "number.json").read_text())["labels"].items()}
    if not (set(gen) == set(gold) == set(old)):
        raise ValueError(f"{d}: answers, questions and old labels hold different ids")
    split = json.loads((d / "split.json").read_text())
    return {"dir": d, "gold": gold, "gen": gen, "old": old, "split": split}


def relabel_tag(preset: str, tag: str, write: bool = True, cache: Path = CACHE, proc: Path = PROC) -> dict:
    T = load_tag(preset, tag, cache, proc)
    new = {i: number_eq_label(a, T["gold"][i]) for i, a in sorted(T["gen"].items())}
    pred = {i: number_eq_pred(a) for i, a in sorted(T["gen"].items())}
    f = T["dir"] / "labels" / f"{RULE}.json"
    rec = {"set": RULE, "method": "svamp_number_eq (§28.B, post-hoc)", "n": len(new), "labels": new, "number_eq_pred": pred}
    if write:
        if f.exists():
            if json.loads(f.read_text())["labels"] != new:
                raise SystemExit(f"{f} exists with other labels: written once")
        else:
            f.write_text(json.dumps(rec))
    blocks = {k: v for k, v in T["split"].items() if isinstance(v, list) and v}
    per = {}
    for b, ids in blocks.items():
        ch = [i for i in ids if new[i] != T["old"][i]]
        per[b] = {"n": len(ids), "changed": len(ch), "0->1": sum(T["old"][i] == 0 for i in ch), "1->0": sum(T["old"][i] == 1 for i in ch),
                  "halluc_old": sum(T["old"][i] for i in ids), "halluc_new": sum(new[i] for i in ids)}
    return {"file": str(f.relative_to(PROJECT_ROOT)) if f.is_relative_to(PROJECT_ROOT) else str(f), "per_split": per, "T": T, "new": new}


def relabel(write: bool = True, cache: Path = CACHE, proc: Path = PROC, docs: Path = DOCS, seed: int = 0) -> dict:
    out, changed = {}, []
    for llm, (preset, dev, sealed) in LLMS.items():
        for tag in (dev, sealed):
            r = relabel_tag(preset, tag, write, cache, proc)
            out[f"{llm} {tag}"] = r
            T = r["T"]
            for i in sorted(T["gen"]):
                if r["new"][i] != T["old"][i]:
                    blk = next((b for b, v in T["split"].items() if isinstance(v, list) and i in v), "?")
                    changed.append({"llm": llm, "tag": tag, "split": blk, "id": i, "answer": T["gen"][i], "old": T["old"][i],
                                    "new": r["new"][i], "gold": T["gold"][i]})
    rng = np.random.default_rng(seed)
    pick = [changed[k] for k in sorted(rng.choice(len(changed), min(20, len(changed)), replace=False))] if changed else []
    T13 = out["13B cwse13b_sealed"]["T"]
    ids = sorted(T13["gen"])
    blind = [ids[k] for k in sorted(np.random.default_rng(seed).choice(len(ids), 50, replace=False))]
    if write:
        f = docs / "svamp_blind50.csv"
        rows = [{"id": i, "answer": T13["gen"][i], "gold": f"{T13['gold'][i]:g}"} for i in blind]
        if f.exists():
            with open(f, newline="", encoding="utf-8") as fh:
                if list(csv.DictReader(fh)) != rows:
                    raise SystemExit(f"{f} exists with other rows: written once")
        else:
            with open(f, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["id", "answer", "gold"]); w.writeheader(); w.writerows(rows)
    return {"runs": {k: {"file": v["file"], "per_split": v["per_split"]} for k, v in out.items()}, "n_changed": len(changed),
            "examples20": pick, "blind50_ids": blind}


# ---------------------------------------------------------------- §28.13: guarded training (validation only) and the blind check
WRAP = {"13B": "src.plus.cwse13b", "7B": "src.plus.cwse7r"}
CFGS = {"13B": "configs/experiments/cwse13b.yaml", "7B": "configs/experiments/cwse7r.yaml"}
RUNS = {"13B": {"src.plus.probes": "cwse_probes_eq", "src.train": "cwse_g_eq", "src.evaluate": "cwse_g_eq"},
        "7B": {"src.plus.probes": "cwse7r_probes_eq", "src.train": "cwse7r_g_eq", "src.evaluate": "cwse7r_g_eq"}}
OVR_KEYS = ("llm.preset", "labels.set", "train.run_name")
AGREE_MIN, N_BLIND = 45, 50                                         # §28.13 acceptance, fixed before the user's check exists
OUTPUTS = PROJECT_ROOT / "outputs"


def guard_run(llm: str, mod: str, args: list[str], cache: Path = CACHE) -> None:
    """§28.13: refuse anything but number_eq TRAINING / VALIDATION on the dev cache (the SVAMP test is never opened or scored)."""
    def no(msg):
        raise SystemExit(f"REFUSED (§28.13, test held until the blind check): {msg}")
    if llm not in LLMS:
        no(f"LLM {llm!r} (13B or 7B)")
    if mod not in RUNS[llm]:
        no(f"module {mod} (only {', '.join(RUNS[llm])})")
    if any("fresh" in a.lower() for a in args):
        no("a 'fresh' argument (sealed test)")
    if "--dataset" not in args or args[args.index("--dataset") + 1] != "svamp" or args.count("--dataset") != 1:
        no("--dataset must be svamp")
    if "--config" not in args or args[args.index("--config") + 1] != CFGS[llm] or args.count("--config") != 1:
        no(f"--config must be {CFGS[llm]}")
    ovr = [a for a in args if "=" in a]
    bad = [a for a in ovr if a.split("=", 1)[0] not in OVR_KEYS]
    if bad:
        no(f"override(s) {bad} (allowed keys: {', '.join(OVR_KEYS)})")
    want = {"llm.preset": LLMS[llm][0], "labels.set": RULE, "train.run_name": RUNS[llm][mod]}
    for k, v in want.items():
        got = [a.split("=", 1)[1] for a in ovr if a.split("=", 1)[0] == k]
        if got != [v]:
            no(f"{k} must be given once as {v} (got {got})")
    if mod == "src.evaluate":
        k = args.index("--splits") if "--splits" in args else -1
        if k < 0 or args.count("--splits") != 1 or args[k + 1:k + 3][:1] != ["val"] or (len(args) > k + 2 and not args[k + 2].startswith("--")):
            no("src.evaluate needs exactly --splits val")
    elif "--splits" in args:
        no("--splits is for src.evaluate only")
    d = cache / f"{LLMS[llm][0]}__{LLMS[llm][1]}" / "svamp"
    sp = json.loads((d / "split.json").read_text())
    if sp.get("test") or not sp.get("train") or not sp.get("val"):
        no(f"{d}/split.json: the dev split must have train and val and an EMPTY test")
    if not (d / "labels" / f"{RULE}.json").exists():
        no(f"{d}/labels/{RULE}.json missing")


def resolve(llm: str, args: list[str]) -> dict:
    """The label file and run folder the guarded step would use (dry run; loads the config only)."""
    import importlib
    from src.utils.config import label_set_file, load_config, run_dir
    importlib.import_module(WRAP[llm]).register()
    k = args.index("--override")
    ovr = [a for a in args[k + 1:] if "=" in a]
    cfg = load_config(str(PROJECT_ROOT / CFGS[llm]), "svamp", ovr)
    return {"label_file": label_set_file(cfg), "run_dir": run_dir(cfg), "cache_tag": cfg.get("cache_tag"),
            "seeds": cfg["train"].get("seeds"), "fresh_set": cfg["dataset"].get("fresh_set")}


def run(llm: str, mod: str, args: list[str]) -> None:
    import importlib
    guard_run(llm, mod, args)
    importlib.import_module(WRAP[llm]).main(["run", mod, *args])


def training_done_eq(llm: str, out: Path | None = None) -> bool:
    o = Path(out or OUTPUTS) / LLMS[llm][0] / "svamp"
    g, p = RUNS[llm]["src.train"], RUNS[llm]["src.plus.probes"]
    try:
        v = json.loads((o / g / "eval" / "svamp" / "summary_val.json").read_text())["val_auroc"]["values"]
        m = json.loads((o / p / "plus_probes" / "summary_val.json").read_text())["methods"]
    except (FileNotFoundError, KeyError):
        return False
    return len(v) == 5 and all(np.isfinite(v)) and {"saplma", "linear_last", "linear_mean"} <= set(m) \
        and all((o / g / f"seed{s}" / "done.json").exists() for s in range(5))


def _yes_no(v):
    s = str(v if v is not None else "").strip().lower()
    return 1 if s in ("1", "true", "yes", "y") else 0 if s in ("0", "false", "no", "n") else None


def blindcheck(csv_file: Path = DOCS / "svamp_blind50.csv", cache: Path = CACHE, proc: Path = PROC, out: Path | None = DOCS / "svamp_blindcheck.json") -> dict:
    """§28.13 acceptance: the user's `correct` (1 = correct) vs number_eq (label 0 = correct) on the 50 blind rows; PASS iff >= 45 agree."""
    with open(csv_file, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        cols, rows = list(rd.fieldnames or []), list(rd)
    if "correct" not in cols:
        raise SystemExit(f"{csv_file}: no column `correct` yet; nothing compared (§28.13)")
    preset, _, sealed = LLMS["13B"]
    T = load_tag(preset, sealed, cache, proc)
    ids = sorted(T["gen"])
    blind = [ids[k] for k in sorted(np.random.default_rng(0).choice(len(ids), N_BLIND, replace=False))]
    if [r["id"] for r in rows] != blind:
        raise SystemExit(f"{csv_file}: the ids are not the 50 exported rows in their order")
    for r in rows:
        if r["answer"] != T["gen"][r["id"]] or r["gold"] != f"{T['gold'][r['id']]:g}":
            raise SystemExit(f"{csv_file}: row {r['id']}: answer / gold differ from the export")
    lab = json.loads((T["dir"] / "labels" / f"{RULE}.json").read_text())["labels"]
    res = []
    for r in rows:
        u = _yes_no(r["correct"])
        ne = int(lab[r["id"]])
        res.append({"id": r["id"], "answer": r["answer"], "gold": r["gold"], "user_correct": r["correct"],
                    "number_eq_label": ne, "number_eq_pred": number_eq_pred(r["answer"]),
                    "agree": u is not None and u == 1 - ne})
    n = sum(x["agree"] for x in res)
    rec = {"rule": RULE, "threshold": f">= {AGREE_MIN}/{N_BLIND}", "agree": n, "n": len(res), "passed": n >= AGREE_MIN,
           "disagreements": [x for x in res if not x["agree"]], "rows": res,
           "note": "§28.13; label 0 = correct; user `correct` 1 = correct; an empty or unknown value counts as a disagreement"}
    if out is not None:
        Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ---------------------------------------------------------------- §28.14: seals, fresh sets cwse13b_eq28 / cwse7r_eq28, guarded scoring
EQ = {"13B": "cwse13b_eq28", "7B": "cwse7r_eq28"}
SEAL_DIR = DOCS / "fresh_test_ids"
PLAN = DOCS / "beat_plan.md"
SEAL_SRC = "svamp_cwse.json"
SPEC = {llm: f"{RUNS[llm]['src.plus.probes']}/plus_probes:saplma+linear_last+linear_mean" for llm in LLMS}


def _sha(ids):
    import hashlib
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def make_seals(check: bool = False, seal_dir: Path = SEAL_DIR) -> dict:
    """docs/fresh_test_ids/svamp_<cwse13b|cwse7r>_eq28.json = copies of svamp_cwse.json (same ids, same sha256); written once."""
    src = json.loads((Path(seal_dir) / SEAL_SRC).read_text())
    if _sha(src["ids"]) != src["ids_sha256"]:
        raise SystemExit(f"{SEAL_SRC} was edited")
    out = {}
    for llm, fs in EQ.items():
        f = Path(seal_dir) / f"svamp_{fs}.json"
        rec = {"dataset": "svamp", "set": fs, "purpose": f"§28.B / §28.14 POST-HOC number_eq scoring of the {llm} SVAMP sealed test (the "
               f"saved answers of cache __{LLMS[llm][2]}); post-hoc (number_eq relabelling; test results under the first-number rule were "
               "already seen); opened only via its UNSEAL line in docs/beat_plan.md §28.7", "copied_from": SEAL_SRC, "n": len(src["ids"]),
               "source_files": src.get("source_files"), "ids_sha256": src["ids_sha256"], "ids": src["ids"]}
        if check:
            old = json.loads(f.read_text()) if f.exists() else {}
            out[fs] = old.get("ids") == src["ids"] and old.get("ids_sha256") == src["ids_sha256"]
            continue
        if f.exists():
            raise SystemExit(f"{f.name} exists: written once (use --check)")
        f.write_text(json.dumps(rec, indent=1) + "\n")
        out[fs] = {"n": rec["n"], "sha16": rec["ids_sha256"][:16]}
    return out


def register_eq28(llm: str, plan: Path = PLAN) -> None:
    """In THIS process: the fresh set EQ[llm] (svamp only) = the saved sealed cache of that LLM, opened by `UNSEAL svamp_<set> <sha16>`
    in docs/beat_plan.md. Its test data come from the LLM's own fresh_overrides (cache __<sealed tag>); labels stay labels.set=number_eq."""
    import importlib
    import src.plus.protocol as P
    import src.utils.config as C
    W = importlib.import_module(WRAP[llm])
    W.register()
    fs = EQ[llm]
    if fs in P.FINAL_FILES:
        return
    P.FINAL_FILES[fs] = Path(plan)
    orig_key, orig_fo = P._seal_key, C.fresh_overrides

    def _seal_key(dataset, fresh_set):
        if fresh_set == fs:
            if dataset != "svamp":
                raise ValueError(f"fresh set {fs} exists for svamp only")
            return f"svamp_{fs}"
        return orig_key(dataset, fresh_set)

    def fresh_overrides(cfg):
        if cfg["dataset"].get("fresh_set") == fs:
            if cfg["dataset"]["name"] != "svamp" or (cfg.get("labels") or {}).get("set") != RULE:
                raise ValueError(f"fresh set {fs}: svamp with labels.set={RULE} only")
            return orig_fo({**cfg, "dataset": {**cfg["dataset"], "fresh_set": W.FSET}})
        return orig_fo(cfg)

    P._seal_key, C.fresh_overrides = _seal_key, fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides


def guard_score(llm: str, mod: str, args: list[str], csv_file: Path = DOCS / "svamp_blind50.csv") -> None:
    """§28.14: scoring of the eq fresh set only, after the blind check PASSED and that LLM's number_eq training is done."""
    def no(msg):
        raise SystemExit(f"REFUSED (§28.14): {msg}")
    if llm not in LLMS:
        no(f"LLM {llm!r} (13B or 7B)")
    if mod not in ("src.evaluate", "src.plus.fresh_linear"):
        no(f"module {mod} (only src.evaluate --fresh and src.plus.fresh_linear)")
    if "--dataset" not in args or args.count("--dataset") != 1 or args[args.index("--dataset") + 1] != "svamp":
        no("--dataset must be svamp")
    if "--config" not in args or args.count("--config") != 1 or args[args.index("--config") + 1] != CFGS[llm]:
        no(f"--config must be {CFGS[llm]}")
    ovr = [a for a in args if "=" in a]
    keys = ("llm.preset", "labels.set", "dataset.fresh_set") + (("train.run_name",) if mod == "src.evaluate" else ())
    bad = [a for a in ovr if a.split("=", 1)[0] not in keys]
    if bad:
        no(f"override(s) {bad} (allowed keys: {', '.join(keys)})")
    want = {"llm.preset": LLMS[llm][0], "labels.set": RULE, "dataset.fresh_set": EQ[llm]}
    if mod == "src.evaluate":
        want["train.run_name"] = RUNS[llm]["src.train"]
    for k, v in want.items():
        got = [a.split("=", 1)[1] for a in ovr if a.split("=", 1)[0] == k]
        if got != [v]:
            no(f"{k} must be given once as {v} (got {got})")
    flags = [a for a in args if a.startswith("--")]
    allowed = {"--dataset", "--config", "--override"} | ({"--fresh"} if mod == "src.evaluate" else {"--spec"})
    if set(flags) - allowed or len(flags) != len(set(flags)) or set(flags) != allowed:
        no(f"flags {flags} (exactly {sorted(allowed)})")
    if mod == "src.plus.fresh_linear":
        k = args.index("--spec")
        if args[k + 1:k + 2] != [SPEC[llm]] or (len(args) > k + 2 and not args[k + 2].startswith("--")):
            no(f"--spec must be exactly {SPEC[llm]}")
    b = blindcheck(csv_file, out=None)
    if not b["passed"]:
        no(f"the blind check did not pass ({b['agree']}/{b['n']})")
    if not training_done_eq(llm):
        no(f"{llm} number_eq training is not complete")


def score_plan(llm: str, args: list[str]) -> dict:
    """Dry run (no seal opened, nothing scored): the fresh cache, its label file, the seal / UNSEAL state and the output folder."""
    register_eq28(llm)                     # BEFORE importing fresh_overrides (the patched function is bound at import)
    import src.plus.protocol as P
    from src.utils.config import dataset_cache_dir, fresh_overrides, label_set_file, load_config
    k = args.index("--override")
    ovr = [a for a in args[k + 1:] if "=" in a]
    cfg = load_config(str(PROJECT_ROOT / CFGS[llm]), "svamp", ovr)
    fcfg = load_config(str(PROJECT_ROOT / CFGS[llm]), "svamp", ovr + fresh_overrides(cfg))
    rec = P.seal_record("svamp", EQ[llm])
    tids = json.loads((dataset_cache_dir(fcfg) / "split.json").read_text())["test"]
    return {"fresh_cache": dataset_cache_dir(fcfg), "label_file": label_set_file(fcfg), "unsealed": P.unsealed("svamp", EQ[llm]),
            "seal_ids_match_cache": sorted(tids) == sorted(rec["ids"]), "n": len(tids), "sha16": rec["ids_sha256"][:16]}


def score(llm: str, mod: str, args: list[str]) -> None:
    import importlib
    guard_score(llm, mod, args)
    register_eq28(llm)
    importlib.import_module(WRAP[llm]).main(["run", mod, *args])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("score", "scorecheck"):
        if len(argv) < 3:
            raise SystemExit(__doc__)
        llm, mod, rest = argv[1], argv[2], argv[3:]
        if argv[0] == "score":
            return score(llm, mod, rest)
        guard_score(llm, mod, rest)
        r = score_plan(llm, rest)
        rel = lambda p: str(Path(p).relative_to(PROJECT_ROOT))  # noqa: E731
        ok = r["unsealed"] and r["seal_ids_match_cache"] and str(r["label_file"]).endswith(f"/labels/{RULE}.json") and Path(r["label_file"]).exists()
        print(f"scorecheck {'OK' if ok else 'NOT READY'} {llm} {mod}: fresh set {EQ[llm]} (sha16 {r['sha16']}; UNSEAL line "
              f"{'present' if r['unsealed'] else 'MISSING'}); test cache {rel(r['fresh_cache'])} ({r['n']} ids, = seal: "
              f"{r['seal_ids_match_cache']}); labels {rel(r['label_file'])}; nothing opened")
        raise SystemExit(0 if ok else 1)
    if argv and argv[0] == "seals":
        r = make_seals("--check" in argv)
        print(json.dumps(r))
        if "--check" in argv and not all(r.values()):
            raise SystemExit("seals DO NOT match svamp_cwse.json")
        return
    if argv and argv[0] in ("run", "guardcheck"):
        if len(argv) < 3:
            raise SystemExit(__doc__)
        llm, mod, rest = argv[1], argv[2], argv[3:]
        if argv[0] == "run":
            return run(llm, mod, rest)
        guard_run(llm, mod, rest)
        r = resolve(llm, rest)
        if r["fresh_set"] or not str(r["label_file"]).endswith(f"/svamp/labels/{RULE}.json") or not Path(r["label_file"]).exists():
            raise SystemExit(f"REFUSED (§28.13): resolved config {r}")
        rel = lambda p: str(Path(p).relative_to(PROJECT_ROOT))  # noqa: E731
        print(f"guard OK {llm} {mod}: labels {rel(r['label_file'])}; run {rel(r['run_dir'])} "
              f"({'exists' if Path(r['run_dir']).exists() else 'new'}); cache_tag {r['cache_tag']}; seeds {r['seeds']}")
        return
    if argv and argv[0] == "status":
        ok = training_done_eq(argv[1])
        print(f"{argv[1]} number_eq training: {'done' if ok else 'not done'}")
        raise SystemExit(0 if ok else 1)
    if argv and argv[0] == "blindcheck":
        r = blindcheck()
        print(f"§28.13 blind check (post-hoc (number_eq relabelling; test results under the first-number rule were already seen)): "
              f"number_eq agrees with the user on {r['agree']}/{r['n']} -> {'PASS' if r['passed'] else 'FAIL'} (threshold {r['threshold']})")
        for x in r["disagreements"]:
            print(f"  DISAGREE {x['id']}: user correct={x['user_correct']!r} number_eq label={x['number_eq_label']} "
                  f"(pred {x['number_eq_pred']}) gold {x['gold']} | {x['answer']!r}")
        print("wrote docs/svamp_blindcheck.json")
        raise SystemExit(0 if r["passed"] else 3)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["relabel"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        for llm, (preset, dev, sealed) in LLMS.items():
            for tag in (dev, sealed):
                r = relabel_tag(preset, tag, write=False)
                f = PROJECT_ROOT / r["file"]
                ok = f.exists() and json.loads(f.read_text())["labels"] == r["new"]
                print(f"{llm} {tag}: {r['file']} {'matches' if ok else 'DOES NOT MATCH'}")
        return
    r = relabel(write=True)
    print("§28.B number_eq relabelling (post-hoc; test results under the old rule were already seen). Old labels/number.json unchanged.\n")
    print("| LLM / cache | split | n | changed | 0->1 | 1->0 | hallucinations old -> new |\n|---|---|---|---|---|---|---|")
    for k, v in r["runs"].items():
        for b, s in v["per_split"].items():
            print(f"| {k} | {b} | {s['n']} | {s['changed']} | {s['0->1']} | {s['1->0']} | {s['halluc_old']} -> {s['halluc_new']} |")
    print(f"\n20 random changed cases (of {r['n_changed']}; default_rng(0)):")
    for e in r["examples20"]:
        print(f"  {e['llm']} {e['split']:5s} {e['id']:16s} old {e['old']} -> new {e['new']} | gold {e['gold']:g} | {e['answer']!r}")
    print("\nwrote labels/number_eq.json per cache; docs/svamp_blind50.csv (50 random 13B test answers; id, answer, gold; no labels)")


if __name__ == "__main__":
    main()
