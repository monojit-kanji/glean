"""§31.1a (docs/beat_plan.md): protection and verification of the §31-A re-extraction of the 3,800 Mistral answer-only records
into cache/mistral-7b-instruct__mllm5kadd/triviaqa/features/. CPU only; NEW module; writes only under outputs_e3_20261223/armA/.

    python -m src.plus.e3_verify protect      # BEFORE the job: sha256 of the protected files; refuses if any feature file exists
    python -m src.plus.e3_verify check        # AFTER the job: protected files unchanged; index.json identical in content
    python -m src.plus.e3_verify verify       # AFTER the job: pooled_last / pooled_mean / signals recomputed from the new records
                                              # vs the stored arrays (§31.1a.4 rule); exit 0 = PASS or PASS-with-note, 1 = STOP
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.utils.config import PROJECT_ROOT

CACHE = PROJECT_ROOT / "cache" / "mistral-7b-instruct__mllm5kadd" / "triviaqa"
OUT = PROJECT_ROOT / "outputs_e3_20261223" / "armA" / "reextract"
PROTECTED = ["index.json", "generations.jsonl", "split.json", "plus/pooled_last.npy", "plus/pooled_mean.npy",
             "plus/pooled_ids.json", "plus/signals.json"]
# the values recorded in §31.1a.3 (2026-12-22), first 16 hex
REGISTERED = {"index.json": "435faacef57bcdb2", "generations.jsonl": "bda191b9f72e8d2a", "split.json": "dba824f4443c6d63",
              "plus/pooled_last.npy": "ba21bfd108ff671b", "plus/pooled_ids.json": "dbc149d75d7ecd8b",
              "plus/signals.json": "73bf3734a20acac9"}
N = 3800
# §22 / §31.1a.1 configuration of this cache (the extraction job's overrides)
OVERRIDES = ["llm.preset=mistral-7b-instruct", "cache_tag=mllm5kadd", "features.store_scope=answer", "generation.batch_size=64",
             "features.min_free_disk_gb=5", "llm.offload_gpu_gib=8", "llm.offload_skip_if_free_gib=1000"]
TOL_REL, TOL_FLOOR = 2.0 ** -7, 2.0 ** -6     # §31.1a.4: |new - stored| <= 2^-7 * max(|stored|, 2^-6)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _no(msg):
    raise SystemExit(f"REFUSED (§31.1a): {msg}")


def protect(cache: Path = CACHE, out: Path = OUT) -> dict:
    fd = cache / "features"
    if fd.exists() and any(fd.iterdir()):
        _no(f"{fd} already holds files: protect must run before the extraction")
    h = {f: sha(cache / f) for f in PROTECTED}
    bad = {f: (h[f][:16], v) for f, v in REGISTERED.items() if cache == CACHE and h[f][:16] != v}
    if bad:
        _no(f"protected files differ from the values registered in §31.1a.3: {bad}")
    out.mkdir(parents=True, exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "sha256": h}
    (out / "protect_before.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def _index_content(p: Path) -> dict:
    d = json.loads(p.read_text())
    return {k: d[k] for k in ("n", "top_k", "llm", "store_dtype", "store_scope", "examples")}


def check(cache: Path = CACHE, out: Path = OUT, index_before: Path | None = None) -> dict:
    before = json.loads((out / "protect_before.json").read_text())["sha256"]
    after = {f: sha(cache / f) for f in PROTECTED}
    changed = [f for f in PROTECTED if after[f] != before[f]]
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "sha256_after": after, "changed": changed}
    bad = [f for f in changed if f != "index.json"]
    if "index.json" in changed:   # the extractor rewrites it: content must be identical (same ids, labels, files, n, scope)
        ref = _index_content(index_before) if index_before else None
        res["index_json"] = "rewritten; content compared with the backup" if ref else "rewritten; no backup given"
        if ref is None or _index_content(cache / "index.json") != ref:
            bad.append("index.json (content)")
    nfiles = len(list((cache / "features").glob("*.pt")))
    res["n_feature_files"] = nfiles
    if nfiles != N:
        bad.append(f"features: {nfiles} files (want {N})")
    res["result"] = "OK" if not bad else "STOP"
    res["problems"] = bad
    (out / "check_after.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def compare(new: np.ndarray, old: np.ndarray) -> dict:
    """Elementwise comparison of two float16 arrays of one shape: bit identity and the §31.1a.4 tolerance."""
    a, b = new.astype(np.float32), old.astype(np.float32)
    d = np.abs(a - b)
    lim = TOL_REL * np.maximum(np.abs(b), TOL_FLOOR)
    same = (new.view(np.uint16) == old.view(np.uint16))
    rel = d / np.maximum(np.abs(b), TOL_FLOOR)
    return {"n": int(d.size), "bit_identical": bool(same.all()), "frac_bit_identical": float(same.mean()),
            "max_abs": float(d.max()), "max_rel": float(rel.max()), "within_tol": bool((d <= lim).all()),
            "n_outside_tol": int((d > lim).sum())}


def verify(cache: Path = CACHE, out: Path = OUT, cfg: dict | None = None, limit: int | None = None,
           expect_compact: bool = True) -> dict:
    """expect_compact=False only for the dry run of this code on a FULL-record cache (offset 0)."""
    import torch
    from transformers import AutoTokenizer
    from src.features.extract import build_sequences
    from src.plus.pool_features import answer_signals, load_lm_head, logit_softcap
    from src.utils.config import load_config, setup_hf_env
    torch.set_num_threads(4)
    cfg = cfg or load_config(str(PROJECT_ROOT / "configs/experiments/mllm.yaml"), "triviaqa", OVERRIDES)
    setup_hf_env(cfg)
    ids = json.loads((cache / "plus" / "pooled_ids.json").read_text())["ids"][:limit]
    index = {e["id"]: e for e in json.loads((cache / "index.json").read_text())["examples"]}
    with open(cache / "generations.jsonl", encoding="utf-8") as f:
        gens = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    old_last = np.load(cache / "plus" / "pooled_last.npy", mmap_mode="r")
    old_mean = np.load(cache / "plus" / "pooled_mean.npy", mmap_mode="r")
    old_sig = json.loads((cache / "plus" / "signals.json").read_text())["signals"]
    llm = cfg["llm"]
    tok = AutoTokenizer.from_pretrained(llm.get("local_path") or llm["repo_id"], local_files_only=True,
                                        **({} if llm.get("local_path") else {"revision": llm.get("revision", "main")}))
    W, cap = load_lm_head(cfg, torch.device("cpu")), logit_softcap(cfg)
    L, D = old_last.shape[1:]
    new_last = np.zeros((len(ids), L, D), np.float16)
    new_mean = np.zeros((len(ids), L, D), np.float16)
    per_answer, sig_diff, struct = [], {k: 0.0 for k in ("mean_logprob", "min_logprob", "mean_entropy", "max_entropy")}, []
    t0 = time.time()
    for j, i in enumerate(ids):
        d = torch.load(cache / "features" / index[i]["file"], map_location="cpu", weights_only=True)
        (_, tids, ans_start), = build_sequences(tok, cfg, [gens[i]])
        off = int(d.get("offset", 0))
        h = d["hidden"]
        ok = (len(tids) == int(d["n_tokens"]) and ans_start == int(d["answer_start"])
              and off == (max(ans_start - 1, 0) if expect_compact else 0)
              and h.shape[1] == len(tids) - off and tuple(h.shape[0::2]) == (L, D) and h.dtype == torch.bfloat16)
        if not ok:
            struct.append(i)
        a_start = ans_start - off
        a = h[:, a_start:] if a_start < h.shape[1] else h[:, -1:]
        new_last[j] = h[:, -1].float().numpy().astype(np.float16)            # exactly as src/plus/pool_features.py
        new_mean[j] = a.float().mean(1).numpy().astype(np.float16)
        s = answer_signals(h[-1], tids[off:], a_start, W, cap)
        for k in sig_diff:
            x, y = s.get(k), old_sig[i].get(k)
            if (x is None) != (y is None):
                sig_diff[k] = float("inf")
            elif x is not None:
                sig_diff[k] = max(sig_diff[k], abs(x - y))
        per_answer.append({"id": i, "last_max_abs": float(np.abs(new_last[j].astype(np.float32) - old_last[j].astype(np.float32)).max()),
                           "mean_max_abs": float(np.abs(new_mean[j].astype(np.float32) - old_mean[j].astype(np.float32)).max())})
        if j % 200 == 0:
            print(f"[e3_verify] {j + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    n = len(ids)
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "n": n, "pooled_last": compare(new_last, np.asarray(old_last[:n])),
           "pooled_mean": compare(new_mean, np.asarray(old_mean[:n])), "signals_max_abs_diff": sig_diff,
           "n_structure_mismatch": len(struct), "structure_mismatch_ids": struct[:20],
           "n_answers_not_identical_last": sum(r["last_max_abs"] > 0 for r in per_answer),
           "tolerance": f"|new - stored| <= 2^-7 * max(|stored|, 2^-6) elementwise (§31.1a.4)"}
    pl, pm = res["pooled_last"], res["pooled_mean"]
    if struct or (limit is None and n != N):
        res["result"] = "STOP"
    elif pl["bit_identical"] and pm["bit_identical"]:
        res["result"] = "PASS (bit-identical)"
    elif pl["within_tol"] and pm["within_tol"]:
        res["result"] = "PASS with note (not bit-identical; within the bf16 tolerance)"
    else:
        res["result"] = "STOP"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verify.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "verify_per_answer.json").write_text(json.dumps(per_answer) + "\n")
    return res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("protect", "check", "verify"):
        raise SystemExit(__doc__)
    if argv[0] == "protect":
        r = protect()
        import shutil
        shutil.copy2(CACHE / "index.json", OUT / "index_before.json")    # backup for the content comparison
        print(json.dumps(r, indent=1))
    elif argv[0] == "check":
        r = check(index_before=OUT / "index_before.json")
        print(json.dumps(r, indent=1))
        raise SystemExit(0 if r["result"] == "OK" else 1)
    else:
        r = verify()
        print(json.dumps({k: v for k, v in r.items() if k != "structure_mismatch_ids"}, indent=1))
        raise SystemExit(0 if r["result"].startswith("PASS") else 1)


if __name__ == "__main__":
    main()
