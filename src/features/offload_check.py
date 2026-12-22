"""A16c (2026-11-18), GPU: check that the CPU-offload load (llm.offload_gpu_gib) gives EXACTLY the stored all-GPU
answers and features, and measure its speed. Reads the A15 pool5k cache (answers of 2026-11-16, made on this slice
with the same software, one uninterrupted run: generation batch b = questions[16b:16b+16], extraction chunk c =
sorted ids[8c:8c+8]); writes nothing there. Opens no test or fresh set.

    python -m src.features.offload_check --dataset triviaqa --config configs/experiments/plus_short.yaml \
        --override llm.offload_gpu_gib=8                                   # PBS stage offload_check (GPU)
    python -m src.features.offload_check ... --plan                       # CPU: inputs and tokenisation only

1. generation: seed as generate.py does, load with offload (forced), then the first N_GEN batches exactly as
   generate.py ran them (same seed sequence, same left padding, same sampling settings) -> each answer and label
   must equal the stored one.
2. features: the first N_EXT extraction chunks that hold a still-stored validation file, the whole chunk run as
   extract.py ran it (same right padding) -> hidden states, top-k edges, weights and masks must be bit-identical
   (torch.equal) to the stored file (compacted first if the stored file is compact).
Any difference -> exit 5 (the PBS job stops before the next stage). Also reports GPU memory and the time per batch /
chunk, with the projected time of chain W's W1 generation and W2 extraction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from src.utils.config import add_common_args, dataset_cache_dir, load_config, pool5k_overrides, processed_file

N_GEN, N_EXT = 4, 6
KEYS = ("hidden", "nbr_idx", "nbr_w", "nbr_mask")
SCALARS = ("label", "n_tokens", "answer_start", "offset")


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def inputs(args):
    cfg = load_config(args.config, args.dataset, args.override)
    if not cfg["llm"].get("offload_gpu_gib"):
        sys.exit("offload_check: set llm.offload_gpu_gib (the option being checked)")
    pcfg = load_config(args.config, args.dataset, list(args.override or []) + pool5k_overrides(cfg)
                       + ["features.store_scope=all"])
    ddir = dataset_cache_dir(pcfg)
    qs = _jsonl(processed_file(pcfg))
    gens = {r["id"]: r for r in _jsonl(ddir / "generations.jsonl")}
    if [q["id"] for q in qs] != [r["id"] for r in _jsonl(ddir / "generations.jsonl")]:
        sys.exit("offload_check: pool5k generations are not in question order (resumed run?); cannot replay batches")
    bs = pcfg["generation"]["batch_size"]
    gen_batches = [qs[s:s + bs] for s in range(0, N_GEN * bs, bs)]
    ex = [gens[i] for i in sorted(gens)]
    fb = pcfg["features"]["batch_size"]
    fdir = ddir / "features"
    chunks = []
    for s in range(0, len(ex), fb):
        have = [e["id"] for e in ex[s:s + fb] if (fdir / f"{e['id']}.pt").exists()]
        if have:
            chunks.append((s, have))
        if len(chunks) == N_EXT:
            break
    return cfg, pcfg, ddir, qs, gens, gen_batches, ex, chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--plan", action="store_true", help="CPU only: check the inputs and the tokenisation, no model")
    ap.add_argument("--report", default=None, help="JSON report path (default logs/a16c_offload_check_<job>.json)")
    args = ap.parse_args()
    cfg, pcfg, ddir, qs, gens, gen_batches, ex, chunks = inputs(args)

    import torch

    from src.features.extract import build_sequences, compact_record, forward_features

    fb = pcfg["features"]["batch_size"]
    fdir = ddir / "features"
    print(f"offload_check: pool5k {ddir}; {len(gen_batches)} generation batches ({sum(map(len, gen_batches))} answers); "
          f"{len(chunks)} extraction chunks with {sum(len(h) for _, h in chunks)} stored files", flush=True)

    if args.plan:
        from transformers import AutoTokenizer

        from src.utils.config import setup_hf_env
        setup_hf_env(pcfg)
        tok = AutoTokenizer.from_pretrained(pcfg["llm"]["repo_id"], local_files_only=True,
                                            revision=pcfg["llm"].get("revision", "main"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        bad = 0
        for s, have in chunks:
            for (e, ids, a0) in build_sequences(tok, pcfg, ex[s:s + fb]):
                if e["id"] in have:
                    r = torch.load(fdir / f"{e['id']}.pt", map_location="cpu", weights_only=True)
                    ok = r["n_tokens"] == len(ids) and r["answer_start"] == a0 and r["label"] == int(e["label"])
                    bad += not ok
        print(f"plan: sequences rebuilt for {sum(len(h) for _, h in chunks)} stored files: "
              f"{'all match n_tokens / answer_start / label' if not bad else f'{bad} DIFFER'}")
        sys.exit(5 if bad else 0)

    from src.data.labeling import default_method, label_answer
    from src.features.llm import build_prompt_ids, clean_answer, load_llm
    from src.utils.seed import seed_everything

    gen = pcfg["generation"]
    method = default_method(args.dataset) if gen["label_method"] == "auto" else gen["label_method"]
    free0, total = torch.cuda.mem_get_info()
    seed_everything(gen["seed"], deterministic=False)            # as generate.py: seed, then load, then batches
    t = time.time()
    model, tok = load_llm(pcfg, force_offload=True)
    t_load = time.time() - t
    if not model.a16c_placement["n_offloaded"]:
        sys.exit("offload_check: nothing was offloaded; this checks nothing")
    dev, pad = model.device, tok.pad_token_id
    rep = {"placement": model.a16c_placement, "free_gib_before": free0 / 2**30, "total_gib": total / 2**30,
           "load_s": t_load, "gen": [], "ext": []}
    diffs = []
    for chunk in gen_batches:                                    # == generate.py's loop body
        prompts = [build_prompt_ids(tok, pcfg, q["question"], q.get("context")) for q in chunk]
        T = max(map(len, prompts))
        ids = torch.tensor([[pad] * (T - len(p)) + p for p in prompts], device=dev)
        att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in prompts], device=dev)
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            outs = model.generate(
                input_ids=ids, attention_mask=att, max_new_tokens=gen["max_new_tokens"],
                do_sample=gen["do_sample"], temperature=gen["temperature"] if gen["do_sample"] else None,
                top_k=gen["top_k"] if gen["do_sample"] else None,
                top_p=gen["top_p"] if gen["do_sample"] else None, pad_token_id=pad,
                num_beams=int(gen.get("num_beams") or 1))
        torch.cuda.synchronize()
        rep["gen"].append({"s": time.time() - t, "steps": int(outs.shape[1] - T)})
        for q, o in zip(chunk, outs[:, T:]):
            ans = clean_answer(tok.decode(o, skip_special_tokens=True), gen["first_line_only"],
                               gen.get("first_sentence_only", False))
            lab, _ = label_answer(ans, q, method, gen["rouge_threshold"], gen["fuzzy_recall"])
            old = gens[q["id"]]
            if ans != old["answer"] or lab != old["label"]:
                diffs.append({"id": q["id"], "what": "answer", "stored": old["answer"], "offload": ans})
        print(f"  generation batch: {rep['gen'][-1]['s']:.1f}s, {rep['gen'][-1]['steps']} steps", flush=True)

    n_files = 0
    for s, have in chunks:                                       # == extract.py's chunk (right padding, same T)
        seqs = build_sequences(tok, pcfg, ex[s:s + fb])
        torch.cuda.synchronize(); t = time.time()
        recs = forward_features(model, tok, pcfg, seqs)
        torch.cuda.synchronize()
        rep["ext"].append({"s": time.time() - t, "T": max(len(x[1]) for x in seqs)})
        for (e, _, _), rec in zip(seqs, recs):
            if e["id"] not in have:
                continue
            old = torch.load(fdir / f"{e['id']}.pt", map_location="cpu", weights_only=True)
            if "offset" in old:
                rec = compact_record(rec)
            n_files += 1
            bad = [k for k in KEYS if not torch.equal(rec[k], old[k])]
            bad += [k for k in SCALARS if (k in old or k in rec) and rec.get(k) != old.get(k)]
            if bad:
                diffs.append({"id": e["id"], "what": "features", "keys": bad,
                              "max_abs_hidden": float((rec["hidden"].float() - old["hidden"].float()).abs().max())
                              if rec["hidden"].shape == old["hidden"].shape else None})
        print(f"  extraction chunk: {rep['ext'][-1]['s']:.2f}s (T={rep['ext'][-1]['T']})", flush=True)

    g = [x["s"] for x in rep["gen"][1:]] or [x["s"] for x in rep["gen"]]   # first batch includes warm-up
    e = [x["s"] for x in rep["ext"][1:]] or [x["s"] for x in rep["ext"]]
    rep.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
               peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
               free_gib_after=torch.cuda.mem_get_info()[0] / 2**30,
               s_per_gen_batch=sum(g) / len(g), s_per_ext_chunk=sum(e) / len(e),
               allgpu_s_per_gen_batch=582 / 313, allgpu_s_per_ext_chunk=191 / 625,   # pool5k logs, 2026-11-16
               n_answers_checked=sum(map(len, gen_batches)), n_feature_files_checked=n_files, differences=diffs)
    bs = gen["batch_size"]
    rep["projected_h"] = {"W1_generation_22000": -(-22000 // bs) * rep["s_per_gen_batch"] / 3600,
                          "W2_extraction_12000": -(-12000 // fb) * rep["s_per_ext_chunk"] / 3600,
                          "X1_extraction_10000": -(-10000 // fb) * rep["s_per_ext_chunk"] / 3600}
    out = args.report or f"logs/a16c_offload_check_{os.environ.get('PBS_JOBID', 'local').split('.')[0]}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(f"offload_check: {rep['n_answers_checked']} answers and {n_files} feature files compared; "
          f"{len(diffs)} differences. GPU peak allocated {rep['peak_allocated_gib']:.2f} GiB (reserved "
          f"{rep['peak_reserved_gib']:.2f}); {rep['s_per_gen_batch']:.1f}s per generation batch (all-GPU 1.9s), "
          f"{rep['s_per_ext_chunk']:.2f}s per extraction chunk (all-GPU 0.31s); projected hours "
          + ", ".join(f"{k} {v:.1f}" for k, v in rep["projected_h"].items()) + f"; report {out}", flush=True)
    if diffs:
        print("OFFLOAD CHECK FAILED: offloaded results differ from the stored all-GPU results; not continuing. "
              f"First: {diffs[:3]}", file=sys.stderr)
        sys.exit(5)


if __name__ == "__main__":
    main()
