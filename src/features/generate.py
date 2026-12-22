"""Step 2 (GPU): the LLM answers each question; answers are labelled; a split is made.

    python -m src.features.generate --dataset triviaqa

Writes cache/<llm>/<dataset>/generations.jsonl (resumable, one line per question) and
split.json (train/val/test ids, stratified by label). For HaluEval with
generation.answer_source=provided no LLM is loaded: the dataset's own answers are used.
"""
from __future__ import annotations

import argparse
import json
import time

from src.data.labeling import default_method, label_answer
from src.data.splits import make_split
from src.utils.config import (add_common_args, dataset_cache_dir, default_cache_dir, load_config,
                              processed_file)
from src.utils.logging_utils import get_logger, read_json, write_json


def _read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    out_dir = dataset_cache_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("generate", out_dir / "generate.log")
    gen = cfg["generation"]
    method = default_method(args.dataset) if gen["label_method"] == "auto" else gen["label_method"]

    qpath = processed_file(cfg)
    if not qpath.exists():
        raise FileNotFoundError(f"{qpath} missing: run `python -m src.data.prepare --dataset {args.dataset}`")
    questions = _read_jsonl(qpath)
    gpath = out_dir / "generations.jsonl"
    done = {r["id"] for r in _read_jsonl(gpath)}
    todo = [q for q in questions if q["id"] not in done]
    log.info(f"{args.dataset}: {len(questions)} questions, {len(done)} already done, {len(todo)} to do; "
             f"answer_source={gen['answer_source']} label_method={method}")

    if todo and gen["answer_source"] == "provided":
        if args.dataset != "halueval":
            raise ValueError("answer_source=provided is only available for HaluEval")
        with open(gpath, "a", encoding="utf-8") as f:
            for q in todo:
                f.write(json.dumps({"id": q["id"], "question": q["question"], "answer": q["provided_answer"],
                                    "label": int(q["provided_label"]), "label_info": {"source": "provided"},
                                    "context": q.get("context")}, ensure_ascii=False) + "\n")
    elif todo:
        import torch
        from src.features.llm import build_prompt_ids, clean_answer, load_llm
        from src.utils.seed import seed_everything

        seed_everything(gen["seed"], deterministic=False)
        model, tok = load_llm(cfg)
        dev = model.device
        bs = gen["batch_size"]
        t0 = time.time()
        with open(gpath, "a", encoding="utf-8") as f:
            for s in range(0, len(todo), bs):
                chunk = todo[s:s + bs]
                prompts = [build_prompt_ids(tok, cfg, q["question"], q.get("context")) for q in chunk]
                T = max(map(len, prompts))
                pad = tok.pad_token_id
                ids = torch.tensor([[pad] * (T - len(p)) + p for p in prompts], device=dev)  # left pad
                att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in prompts], device=dev)
                with torch.no_grad():
                    outs = model.generate(
                        input_ids=ids, attention_mask=att, max_new_tokens=gen["max_new_tokens"],
                        do_sample=gen["do_sample"], temperature=gen["temperature"] if gen["do_sample"] else None,
                        top_k=gen["top_k"] if gen["do_sample"] else None,
                        top_p=gen["top_p"] if gen["do_sample"] else None, pad_token_id=pad,
                        num_beams=int(gen.get("num_beams") or 1),
                        # §20 (2026-11-22): explicit, so a model's generation_config.json default (Qwen2: 1.05) cannot
                        # change decoding; 1.0 is what Mistral (no such default) always used
                        repetition_penalty=1.0)
                for q, o in zip(chunk, outs[:, T:]):
                    ans = clean_answer(tok.decode(o, skip_special_tokens=True), gen["first_line_only"],
                                       gen.get("first_sentence_only", False))
                    lab, info = label_answer(ans, q, method, gen["rouge_threshold"], gen["fuzzy_recall"])
                    f.write(json.dumps({"id": q["id"], "question": q["question"], "answer": ans, "label": lab,
                                        "label_info": info, "context": q.get("context")},
                                       ensure_ascii=False) + "\n")
                f.flush()
                log.info(f"  {min(s + bs, len(todo))}/{len(todo)} generated ({time.time() - t0:.0f}s)")

    rows = {r["id"]: r for r in _read_jsonl(gpath)}  # dedupe in case of a resumed partial batch
    ids = sorted(rows)
    labels = [rows[i]["label"] for i in ids]
    log.info(f"labels: hallucination={sum(labels)} fact={len(labels) - sum(labels)}")
    spath = out_dir / "split.json"
    if spath.exists():
        log.info(f"{spath} exists, keeping it (delete it to re-split)")
    else:
        base = default_cache_dir(cfg) / "split.json"
        if cfg["dataset"]["split"].get("reuse_default_split") and base.exists() and base.resolve() != spath.resolve():
            # same train/val/test questions as the baseline run -> directly comparable test sets
            old = read_json(base)
            lab = dict(zip(ids, labels))
            split = {k: [i for i in old[k] if i in lab] for k in ("train", "val", "test")}
            split["label_counts"] = {k: {"hallucination": sum(lab[i] for i in split[k]),
                                         "fact": sum(1 - lab[i] for i in split[k])} for k in ("train", "val", "test")}
            split["reused_from"] = str(base)
            log.info(f"reusing split ids from {base}")
        else:
            split = make_split(ids, labels, cfg["dataset"]["split"])
        write_json(spath, split)
        log.info(f"split sizes: " + ", ".join(f"{k}={len(split[k])}" for k in ("train", "val", "test"))
                 + f"; label counts {split['label_counts']}")


if __name__ == "__main__":
    main()
