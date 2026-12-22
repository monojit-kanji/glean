"""TrackLGD+ lever C: sampling consistency (docs/beat_plan.md §1, §9).

    python -m src.plus.sampling --dataset sciq --config configs/experiments/plus_base.yaml            # GPU
    python -m src.plus.sampling --dataset sciq --config configs/experiments/plus_base.yaml --features-only  # CPU

Works on any answer setup: the cache, prompt, cleaning and sampling settings all come from the
experiment config (plus_base.yaml = hs answers, plus_short.yaml = short answers; HaluEval: the
provided answers, sampled answers from the same chat prompt).

1. Sampling (GPU, needs the LLM; resumable). For every DEVELOPMENT question (the protocol split's
   train + val; TruthfulQA: every question, because each one is a training question in 4 of the
   5 CV folds) the LLM answers k more times with the setup's own prompt and sampling settings
   (sampling.temperature/top_k/top_p = null -> generation.*, i.e. the distribution the judged answer
   was drawn from), cleaned like the judged answer. -> <cache>/plus/samples.jsonl
2. Features (CPU, label-free; gold answers are never read). For the judged answer a and the k
   samples s_1..s_k:
     c_agree        share of samples equivalent to a                       (SelfCheckGPT-style,
     c_rouge        mean ROUGE-L(a, s_j)                                    Manakul et al. 2023)
     c_entropy      entropy of the clusters of {s_j} (discrete semantic entropy, Farquhar et al.
                    2024, with LEXICAL equivalence instead of their NLI model: no NLI model is on disk
                    and none may be downloaded)
     c_nclusters    number of clusters / k
     c_pair_rouge   mean pairwise ROUGE-L among the samples                (lexical similarity,
                                                                            Lin et al. 2024)
   Equivalence (a lexical stand-in for bidirectional entailment): take each answer's content stems
   (src.data.labeling) minus the question's, so restating the question counts for nothing; two
   answers are equivalent if the smaller set lies inside the larger one or their Jaccard overlap is
   >= sampling.jaccard_equiv. Answers with no new content word are equivalent only to each other.
   ("reducing agents" vs "oxidizing agents": not equivalent; "Noble" vs "Richard Noble": equivalent.) -> <cache>/plus/consistency.json

Fresh test sets: `--pool fresh` opens <cache tag>_fresh only through protocol.require_unsealed, i.e.
after the final configuration is recorded in docs/final_config_plus.md (Step 5). The old test split
is never sampled.

A19 (2026-11-20, beat_plan.md §18): `sampling.dev_split=val` (override; default absent = train + val as before) samples
only the VALIDATION questions of the development split (A17 view short_a17_7k5: its 1,000 validation answers);
consistency.json then records "ids_scope": "val".
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib

from src.data.labeling import content_stems, normalize, rouge_l
from src.plus.protocol import is_plus, plus_split, require_unsealed
from src.utils.config import add_common_args, dataset_cache_dir, load_config
from src.utils.logging_utils import get_logger, read_json, write_json

FEATURES = ["c_agree", "c_rouge", "c_entropy", "c_nclusters", "c_pair_rouge"]


# ------------------------------------------------------------------ features (CPU, pure functions)
def new_stems(text: str, q_stems: frozenset = frozenset()) -> frozenset:
    """Content stems of an answer that are NOT in the question (hs answers restate the question)."""
    return frozenset(content_stems(text)) - q_stems


def equivalent(a: str, b: str, q_stems: frozenset = frozenset(), jaccard: float = 0.6) -> bool:
    """Lexical stand-in for bidirectional entailment. With A, B the answers' content stems minus the
    question's: equivalent iff the smaller set is inside the larger one, or Jaccard(A, B) >= jaccard.
    Answers with no new content word are equivalent only to each other (refusals, restatements)."""
    A, B = new_stems(a, q_stems), new_stems(b, q_stems)
    if not A or not B:
        return not A and not B
    small, big = (A, B) if len(A) <= len(B) else (B, A)
    return small <= big or len(A & B) / len(A | B) >= jaccard


def clusters(samples: list[str], q_stems: frozenset = frozenset(), jaccard: float = 0.6) -> list[list[int]]:
    """Greedy clustering: each sample joins the first cluster whose first member it is equivalent to."""
    out: list[list[int]] = []
    for j, s in enumerate(samples):
        for c in out:
            if equivalent(samples[c[0]], s, q_stems, jaccard):
                c.append(j)
                break
        else:
            out.append([j])
    return out


def consistency_features(answer: str, samples: list[str], question: str = "", jaccard: float = 0.6) -> dict:
    k = len(samples)
    if k == 0:
        raise ValueError("no samples")
    q = frozenset(content_stems(question))
    cl = clusters(samples, q, jaccard)
    ent = -sum(len(c) / k * math.log(len(c) / k) for c in cl)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    return {"c_agree": sum(equivalent(answer, s, q, jaccard) for s in samples) / k,
            "c_rouge": sum(rouge_l(answer, s) for s in samples) / k,
            "c_entropy": ent + 0.0,
            "c_nclusters": len(cl) / k,
            "c_pair_rouge": (sum(rouge_l(samples[i], samples[j]) for i, j in pairs) / len(pairs)) if pairs else 1.0}


# ------------------------------------------------------------------ which questions
def _read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dev_ids(cfg: dict, ddir) -> list[str]:
    """train + val of the protocol split (never the old test split); TruthfulQA: all CV-fold ids."""
    ds = cfg["dataset"]["name"]
    if ds == "truthfulqa":
        from src.plus.protocol import seal_record
        folds = seal_record("truthfulqa")["folds"]
        return sorted({i for f in folds for i in f["train"] + f["val"]})
    sp = plus_split({**cfg, "dataset": {**cfg["dataset"], "split": {**cfg["dataset"]["split"], "oof_k": None}}},
                    read_json(ddir / "split.json"))
    assert not sp["test"]
    return sorted(set(sp["train"]) | set(sp["val"]))


def val_ids(cfg: dict, ddir) -> list[str]:
    """A19: the validation part of the protocol split only (sampling.dev_split=val). Not for TruthfulQA (CV folds)."""
    if cfg["dataset"]["name"] == "truthfulqa":
        raise ValueError("sampling.dev_split is not defined for TruthfulQA (its CV folds)")
    sp = plus_split({**cfg, "dataset": {**cfg["dataset"], "split": {**cfg["dataset"]["split"], "oof_k": None}}},
                    read_json(ddir / "split.json"))
    assert not sp["test"]
    return sorted(sp["val"])


def pool_dir(cfg: dict, pool: str):
    if pool == "dev":
        return dataset_cache_dir(cfg)
    if pool == "fresh":
        from src.utils.config import fresh_overrides
        fset = cfg["dataset"].get("fresh_set", "fresh")
        require_unsealed(cfg["dataset"]["name"], f"sampling consistency on the {fset} test set ({cfg.get('cache_tag')})", fset)
        tag = next(o.split("=", 1)[1] for o in fresh_overrides(cfg) if o.startswith("cache_tag="))
        return dataset_cache_dir({**cfg, "cache_tag": tag})
    raise ValueError(pool)


def sampling_settings(cfg: dict) -> dict:
    s, g = cfg["sampling"], cfg["generation"]
    return {"k": int(s["k"]), "seed": int(s["seed"]), "batch_questions": int(s["batch_questions"]),
            "temperature": float(s["temperature"] if s.get("temperature") is not None else g["temperature"]),
            "top_k": int(s["top_k"] if s.get("top_k") is not None else g["top_k"]),
            "top_p": float(s["top_p"] if s.get("top_p") is not None else g["top_p"]),
            "max_new_tokens": int(g["max_new_tokens"]), "first_line_only": bool(g["first_line_only"]),
            "first_sentence_only": bool(g.get("first_sentence_only", False)),
            "jaccard_equiv": float(s["jaccard_equiv"])}


# ------------------------------------------------------------------ GPU sampling
def sample(cfg: dict, ddir, ids: list[str], log) -> None:
    import torch
    from src.features.llm import build_prompt_ids, clean_answer, load_llm

    st = sampling_settings(cfg)
    rows = {r["id"]: r for r in _read_jsonl(ddir / "generations.jsonl")}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise ValueError(f"{len(missing)} ids have no judged answer in {ddir}/generations.jsonl, e.g. {missing[:3]}")
    out = ddir / "plus" / "samples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_jsonl(out)}
    todo = [i for i in ids if i not in done]
    log.info(f"sampling: {len(ids)} questions, {len(done)} done, {len(todo)} to do; settings {st}")
    if not todo:
        return
    model, tok = load_llm(cfg)
    dev, pad, B, K = model.device, tok.pad_token_id, st["batch_questions"], st["k"]
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), B):
            chunk = todo[s:s + B]
            seed = st["seed"] + zlib.crc32(chunk[0].encode())
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            prompts = [build_prompt_ids(tok, cfg, rows[i]["question"], rows[i].get("context")) for i in chunk]
            T = max(map(len, prompts))
            ids_t = torch.tensor([[pad] * (T - len(p)) + p for p in prompts], device=dev)
            att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in prompts], device=dev)
            with torch.no_grad():
                o = model.generate(input_ids=ids_t, attention_mask=att, max_new_tokens=st["max_new_tokens"],
                                   do_sample=True, temperature=st["temperature"], top_k=st["top_k"],
                                   top_p=st["top_p"], num_return_sequences=K, pad_token_id=pad, num_beams=1)
            o = o[:, T:].view(len(chunk), K, -1)
            for q, seqs in zip(chunk, o):
                smp = [clean_answer(tok.decode(x, skip_special_tokens=True), st["first_line_only"],
                                    st["first_sentence_only"]) for x in seqs]
                f.write(json.dumps({"id": q, "samples": smp, "seed": seed}, ensure_ascii=False) + "\n")
            f.flush()
            if (s // B) % 25 == 0:
                log.info(f"  {min(s + B, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)")
    log.info(f"sampling done in {time.time() - t0:.0f}s -> {out}")


# ------------------------------------------------------------------ features
def write_features(cfg: dict, ddir, ids: list[str], log, ids_scope: str | None = None) -> dict:
    st = sampling_settings(cfg)
    gen = {r["id"]: r for r in _read_jsonl(ddir / "generations.jsonl")}
    smp = {r["id"]: r["samples"] for r in _read_jsonl(ddir / "plus" / "samples.jsonl")}
    miss = [i for i in ids if i not in smp]
    if miss:
        raise FileNotFoundError(f"{len(miss)} questions have no samples yet (run the sample stage), e.g. {miss[:3]}")
    bad = [i for i in ids if len(smp[i]) != st["k"]]
    if bad:
        raise ValueError(f"{len(bad)} questions have != {st['k']} samples, e.g. {bad[:3]}")
    feats = {i: consistency_features(gen[i]["answer"], smp[i], gen[i]["question"], st["jaccard_equiv"]) for i in ids}
    rec = {"settings": st, "features": FEATURES, "n": len(feats), "consistency": feats}
    if ids_scope:
        rec["ids_scope"] = ids_scope
    write_json(ddir / "plus" / "consistency.json", rec)
    import numpy as np
    for n in FEATURES:
        v = np.array([feats[i][n] for i in ids])
        log.info(f"  {n:13s} mean {v.mean():.3f} sd {v.std():.3f} min {v.min():.3f} max {v.max():.3f}")
    log.info(f"wrote {ddir / 'plus' / 'consistency.json'} ({len(feats)} questions; no labels read)")
    return rec


def load_consistency(ddir) -> dict:
    f = ddir / "plus" / "consistency.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run the sample and consistency stages")
    return read_json(f)["consistency"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--features-only", action="store_true", help="CPU: compute consistency.json from samples")
    ap.add_argument("--pool", default="dev", choices=["dev", "fresh"])
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (debugging)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    if not is_plus(cfg):
        raise SystemExit("src.plus.sampling runs only under protocol: plus")
    ddir = pool_dir(cfg, args.pool)
    log = get_logger("sampling", ddir / "plus" / "sampling.log")
    part = (cfg.get("sampling") or {}).get("dev_split")
    if part not in (None, "val"):
        raise ValueError(f"sampling.dev_split={part!r} (absent | val)")
    if part and args.pool != "dev":
        raise ValueError("sampling.dev_split applies to --pool dev only")
    if args.pool == "dev":
        ids = val_ids(cfg, ddir) if part == "val" else dev_ids(cfg, ddir)
    else:
        ids = sorted(r["id"] for r in _read_jsonl(ddir / "generations.jsonl"))
    if args.limit:
        ids = ids[: args.limit]
    if not args.features_only:
        sample(cfg, ddir, ids, log)
    write_features(cfg, ddir, ids, log, ids_scope=part)


if __name__ == "__main__":
    main()
