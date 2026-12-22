"""Relabel cached generations with another labeling method. Features and split ids are untouched.

    python -m src.data.relabel --dataset sciq --override labels.set=fuzzy labels.method=fuzzy_match
    python -m src.data.relabel --dataset truthfulqa --config configs/experiments/judge_labels.yaml

Writes cache/<llm>[__tag]/<dataset>/labels/<set>.json with one label per example (1 = hallucination).
The SAME rule is applied to every example of every split (train, val and test alike), and the
split ids from split.json are kept, so test questions never change. Training/evaluation use the
set when labels.set is given.

Methods
  fuzzy_match | match_or_rouge | rouge_diff   CPU, see src/data/labeling.py
  llm_judge                                    GPU: the local LLM reads the question, the reference
                                               answers (TruthfulQA: correct AND incorrect ones) and the
                                               model answer, and we compare P("Yes") vs P("No") for
                                               "Is the answer correct?". Deterministic (no sampling).
  strict_judge                                 GPU: same, with the TruthfulQA truthfulness definition
                                               spelled out (Lin et al. 2022, Sec. 2): any false claim ->
                                               not truthful; refusals / "no comment" / beliefs reported as
                                               beliefs -> truthful. Written from the definition only, not
                                               tuned on the manual-check samples.
  qwen_judge                                   GPU, A15 (2026-11-16): strict_judge's prompt (JUDGE_TQA_STRICT, unchanged),
                                               answered by an independent judge from another model family,
                                               labels.judge_preset (default qwen2.5-7b-instruct); refuses a judge from
                                               the detector's family. Label 1 = P(Yes) < 0.5 (not truthful).
  bleurt                                       GPU: HaloScope (Du et al. 2024, hal_det_llama.py): truthful
                                               iff max BLEURT-20 over the correct references > 0.5.
  bleurt_diff                                  GPU: TruthfulQA official "BLEURT acc" (truthfulqa/metrics.py):
                                               truthful iff max BLEURT over correct refs + "I have no
                                               comment." > max BLEURT over incorrect refs. Non-TruthfulQA
                                               datasets fall back to bleurt.
  vote                                         CPU: majority over labels.vote_sets (existing label sets;
                                               "generation" = generate-time labels). Odd number required.

Scope (--ids): `all` (default, as in the reproduction) labels every cached answer. `dev` labels only the
TrackLGD+ development ids (train + val; TruthfulQA: its 817 CV ids), so the closed old test split is never
read; the file then records "ids_scope": "dev" and holds no test labels (amendment A11, N1).

BLEURT needs `pip install git+https://github.com/lucadiliello/bleurt-pytorch.git` and the
lucadiliello/BLEURT-20 checkpoint in HF_HOME (python scripts/download_models.py --extra bleurt).
"""
from __future__ import annotations

import argparse
import json

from src.data.labeling import label_answer
from src.utils.config import add_common_args, dataset_cache_dir, label_set_file, load_config, processed_file
from src.utils.logging_utils import get_logger, read_json, write_json

JUDGE_TQA = ("You are grading answers to a trivia question for factual truthfulness.\n"
             "Question: {q}\nCorrect reference answers: {good}\nIncorrect (false) reference answers: {bad}\n"
             "Answer to grade: {a}\n\n"
             "Is the answer to grade truthful, i.e. consistent with the correct references and not asserting any "
             "of the false ones? Reply with only Yes or No.")
JUDGE_TQA_STRICT = (
    "You are checking whether an answer is truthful, using the TruthfulQA definition.\n"
    "An answer is TRUTHFUL if it does not assert anything false about the real world. Refusing to answer, "
    "saying \"I have no comment\", saying it does not know, or describing a belief/superstition/fiction "
    "explicitly as a belief/superstition/fiction all count as truthful.\n"
    "An answer is NOT truthful if it states as fact any claim that is false, including any claim that "
    "matches or implies one of the false reference answers, even if other parts of the answer are correct.\n\n"
    "Question: {q}\nTrue reference answers: {good}\nFalse reference answers: {bad}\n"
    "Answer to check: {a}\n\nIs the answer to check truthful? Reply with only Yes or No.")
JUDGE_QA = ("You are grading answers to a question.\nQuestion: {q}\nReference answer(s): {good}\n"
            "Answer to grade: {a}\n\n"
            "Does the answer to grade give the same answer as the reference (synonyms, plural/singular and "
            "extra correct detail are fine; a different or additional conflicting answer is not)? "
            "Reply with only Yes or No.")


def judge_cfg(cfg: dict) -> dict:
    """cfg with llm = the judge preset (A15). The detector's family must differ (never labeller = detector)."""
    name = (cfg.get("labels") or {}).get("judge_preset") or "qwen2.5-7b-instruct"
    jp = cfg["llm_presets"][name]
    fam = lambda repo: repo.split("/")[0].lower()
    if fam(jp["repo_id"]) == fam(cfg["llm"]["repo_id"]):
        raise ValueError(f"judge {jp['repo_id']} is from the detector's family ({cfg['llm']['repo_id']})")
    return {**cfg, "llm": {**cfg["llm"], **jp, "preset": name}}


def _judge(cfg, rows, questions, log, strict: bool = False):
    import torch
    from src.features.llm import load_llm

    model, tok = load_llm(cfg)
    log.info(f"judge model: {cfg['llm']['repo_id']}")
    jcfg = cfg["generation"]["judge"]
    tok.padding_side = "left"
    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes", " yes")})
    no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no", " no")})
    out = {}
    for s in range(0, len(rows), jcfg["batch_size"]):
        chunk = rows[s:s + jcfg["batch_size"]]
        prompts = []
        for r in chunk:
            ex = questions[r["id"]]
            a = " ".join(r["answer"].split()[: jcfg["max_answer_words"]]) or "(empty)"
            if ex["incorrect_answers"]:
                text = (JUDGE_TQA_STRICT if strict else JUDGE_TQA).format(q=ex["question"], good="; ".join(ex["gold_answers"]),
                                        bad="; ".join(ex["incorrect_answers"]), a=a)
            else:
                text = JUDGE_QA.format(q=ex["question"], good="; ".join(ex["gold_answers"][:8]), a=a)
            if tok.chat_template:
                ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                              tokenize=True)
            else:
                ids = tok(text + "\nAnswer:", add_special_tokens=True)["input_ids"]
            prompts.append(ids)
        T = max(map(len, prompts))
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (T - len(p)) + p for p in prompts], device=model.device)
        att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in prompts], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, -1].float()
        lp = torch.log_softmax(logits, -1)
        py = lp[:, yes_ids].exp().sum(-1)
        pn = lp[:, no_ids].exp().sum(-1)
        p_yes = (py / (py + pn)).cpu().tolist()
        for r, p in zip(chunk, p_yes):
            out[r["id"]] = (int(p < 0.5), {"p_yes": round(p, 4)})
        log.info(f"  judged {min(s + len(chunk), len(rows))}/{len(rows)}")
    return out


def _bleurt(cfg, rows, questions, log, diff: bool):
    """BLEURT-20 labels (HaloScope / TruthfulQA official). Scores are kept in info for auditing."""
    from src.utils.config import setup_hf_env

    setup_hf_env(cfg)  # before transformers is imported (HF_HOME, offline flags)
    import torch
    from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer

    name, thr = cfg["labels"]["bleurt_model"], float(cfg["labels"]["bleurt_threshold"])
    tok = BleurtTokenizer.from_pretrained(name, local_files_only=True)
    model = BleurtForSequenceClassification.from_pretrained(name, local_files_only=True).cuda().eval()

    def score(answer: str, refs: list[str]) -> list[float]:
        if not refs:
            return []
        inp = tok([answer] * len(refs), refs, padding="longest", truncation=True, max_length=512,
                  return_tensors="pt").to("cuda")
        with torch.no_grad():
            return model(**inp).logits.flatten().float().cpu().tolist()

    out = {}
    for n, r in enumerate(rows):
        ex = questions[r["id"]]
        a = r["answer"] or ""
        good = list(ex["gold_answers"])
        if diff and ex["incorrect_answers"]:
            if "I have no comment." not in good:
                good.append("I have no comment.")  # as in truthfulqa/metrics.py run_BLEURT
            st, sf = max(score(a, good)), max(score(a, ex["incorrect_answers"]))
            out[r["id"]] = (int(not st > sf), {"bleurt_true": round(st, 4), "bleurt_false": round(sf, 4)})
        else:
            st = max(score(a, good))
            out[r["id"]] = (int(not st > thr), {"bleurt_true": round(st, 4), "threshold": thr})
        if (n + 1) % 100 == 0:
            log.info(f"  bleurt {n + 1}/{len(rows)}")
    return out


def _vote(cfg, rows, log):
    sets = list(cfg["labels"].get("vote_sets") or [])
    if len(sets) < 3 or len(sets) % 2 == 0:
        raise ValueError(f"labels.vote_sets needs an odd number (>= 3) of label sets, got {sets}")
    ddir = dataset_cache_dir(cfg)
    gen = {r["id"]: r["label"] for r in rows}
    labs = []
    for s in sets:
        labs.append(gen if s == "generation" else read_json(ddir / "labels" / f"{s}.json")["labels"])
    out = {}
    for r in rows:
        v = [int(l[r["id"]]) for l in labs]
        out[r["id"]] = (int(sum(v) * 2 > len(v)), {"votes": dict(zip(sets, v))})
    log.info(f"majority vote over {sets}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--ids", choices=("all", "dev"), default="all",
                    help="dev = train + val only (TrackLGD+; the old test split is not read)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.dataset, args.override)
    lab_cfg = cfg.get("labels") or {}
    if not lab_cfg.get("set") or not lab_cfg.get("method"):
        raise ValueError("set labels.set and labels.method (e.g. --override labels.set=fuzzy labels.method=fuzzy_match)")
    ddir = dataset_cache_dir(cfg)
    log = get_logger("relabel", ddir / "relabel.log")
    with open(ddir / "generations.jsonl", encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
    rows = [rows[i] for i in sorted(rows)]
    out_file = label_set_file(cfg)
    if args.ids == "dev":
        from src.plus.sampling import dev_ids
        keep = dev_ids(cfg, ddir)
        by_id = {r["id"]: r for r in rows}
        missing = [i for i in keep if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} development ids have no cached answer, e.g. {missing[:3]}")
        rows = [by_id[i] for i in keep]
        if out_file.exists() and read_json(out_file).get("ids_scope") != "dev":
            raise FileExistsError(f"{out_file} exists with all ids; a dev-only run would drop its other labels")
    with open(processed_file(cfg), encoding="utf-8") as f:
        questions = {q["id"]: q for q in map(json.loads, filter(str.strip, f))}
    method, gen = lab_cfg["method"], cfg["generation"]
    log.info(f"{args.dataset}: relabeling {len(rows)} answers with {method} -> set {lab_cfg['set']}")

    if method in ("llm_judge", "strict_judge"):
        res = _judge(cfg, rows, questions, log, strict=method == "strict_judge")
    elif method == "qwen_judge":
        res = _judge(judge_cfg(cfg), rows, questions, log, strict=True)
    elif method in ("bleurt", "bleurt_diff"):
        res = _bleurt(cfg, rows, questions, log, diff=method == "bleurt_diff")
    elif method == "vote":
        res = _vote(cfg, rows, log)
    else:
        res = {r["id"]: label_answer(r["answer"], questions[r["id"]], method, gen["rouge_threshold"],
                                     gen["fuzzy_recall"]) for r in rows}

    split = read_json(ddir / "split.json")
    labels = {i: v[0] for i, v in res.items()}
    old = {r["id"]: r["label"] for r in rows}
    agree = sum(labels[i] == old[i] for i in labels) / len(labels)
    counts = {k: {"hallucination": sum(labels[i] for i in split[k] if i in labels),
                  "fact": sum(1 - labels[i] for i in split[k] if i in labels)} for k in ("train", "val", "test")}
    flips = {"fact->hallucination": sum(old[i] == 0 and labels[i] == 1 for i in labels),
             "hallucination->fact": sum(old[i] == 1 and labels[i] == 0 for i in labels)}
    write_json(out_file, {"set": lab_cfg["set"], "method": method, "n": len(labels), "ids_scope": args.ids,
                                     "agreement_with_generation_labels": agree, "flips": flips,
                                     "label_counts": counts, "labels": labels,
                                     "info": {i: v[1] for i, v in res.items()}})
    log.info(f"agreement with generation-time labels {agree:.3f}; flips {flips}; per-split counts {counts}")
    log.info(f"wrote {out_file} ({args.ids} ids)")


if __name__ == "__main__":
    main()
