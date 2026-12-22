"""LLM/tokenizer loading from the local cache only, plus prompt construction."""
from __future__ import annotations

from src.utils.config import setup_hf_env


def placement(llm: dict, device: str = "cuda", force_offload: bool = False) -> tuple[dict, str]:
    """A16c (2026-11-18): where the weights live. Default: all on `device`. With llm.offload_gpu_gib = X, accelerate
    CPU offload: device_map="auto", max_memory {0: X GiB, cpu: llm.offload_cpu_gib}; the layers that do not fit are
    HELD in CPU RAM and copied to the GPU, unchanged (bf16 -> bf16), right before each forward, where they run; nothing
    is computed on the CPU. If the slice has llm.offload_skip_if_free_gib free at load time, everything is put on the
    GPU as usual (faster; same numbers), unless force_offload (src.features.offload_check)."""
    gib = llm.get("offload_gpu_gib")
    if not gib or device != "cuda":
        return {"device_map": device}, "all weights on the GPU"
    import torch

    free = torch.cuda.mem_get_info()[0] / 2**30
    skip = llm.get("offload_skip_if_free_gib")
    if skip and free >= float(skip) and not force_offload:
        return {"device_map": device}, f"offload not needed: {free:.1f} GiB free >= {skip}; all weights on the GPU"
    return ({"device_map": "auto", "max_memory": {0: f"{gib}GiB", "cpu": f"{llm.get('offload_cpu_gib', 24)}GiB"}},
            f"A16c CPU offload: {free:.1f} GiB free on the slice; at most {gib} GiB of weights on the GPU")


def load_llm(cfg: dict, device: str = "cuda", force_offload: bool = False):
    setup_hf_env(cfg)  # must run before transformers is imported
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    llm = cfg["llm"]
    src = llm.get("local_path") or llm["repo_id"]
    kw = {} if llm.get("local_path") else {"revision": llm.get("revision", "main")}
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    where, why = placement(llm, device, force_offload)
    model = AutoModelForCausalLM.from_pretrained(
        src, local_files_only=True, torch_dtype=getattr(torch, llm["dtype"]),
        attn_implementation=llm["attn_implementation"], **where, **kw)
    model.eval()
    dm = getattr(model, "hf_device_map", None) or {}
    off = sorted(k for k, v in dm.items() if v in ("cpu", "disk"))
    if "disk" in dm.values() or dm.get("model.embed_tokens", 0) in ("cpu", "disk"):
        raise RuntimeError(f"A16c: unsupported placement {dm} (disk offload or embeddings off the GPU)")
    model.a16c_placement = {"how": why, "offloaded_modules": off, "n_offloaded": len(off)}
    print(f"load_llm: {why}" + (f"; {len(off)} modules held in CPU RAM and run on the GPU ({off[0]} .. {off[-1]})"
                                if off else ""), flush=True)
    return model, tok


_FEWSHOT_CACHE: dict = {}


def fewshot_prefix(cfg: dict) -> str:
    """SAR-style k-shot prefix (Duan et al., ACL 2024, src/parse_sciq.py): header + the first n rows
    of a training file as "Question: q Answer: a". Empty string when generation.fewshot is null."""
    gen = cfg["generation"]
    fs = gen.get("fewshot")
    if not fs:
        return ""
    from pathlib import Path

    import pandas as pd

    key = (fs["file"], int(fs["n"]))
    if key not in _FEWSHOT_CACHE:
        df = pd.read_parquet(Path(cfg["paths"]["raw_data_root"]) / fs["file"]).head(int(fs["n"]))
        items = "".join(gen["fewshot_item"].format(question=r["question"], answer=r["correct_answer"])
                        for _, r in df.iterrows())
        _FEWSHOT_CACHE[key] = gen["fewshot_header"] + items
    return _FEWSHOT_CACHE[key]


def use_chat(cfg: dict, tok) -> bool:
    flag = cfg["generation"].get("use_chat_template")
    flag = cfg["llm"].get("use_chat_template") if flag is None else flag
    return bool(flag) and bool(tok.chat_template)


def build_prompt_ids(tok, cfg: dict, question: str, context: str | None = None) -> list[int]:
    gen = cfg["generation"]
    q = question if not context else f"{context}\n{question}"
    if gen.get("fewshot"):  # plain-text k-shot prompt (no chat template), as in SAR / Kuhn et al.
        return tok(fewshot_prefix(cfg) + gen["fewshot_prompt"].format(question=q), add_special_tokens=True)["input_ids"]
    if use_chat(cfg, tok):
        msgs = [{"role": "user", "content": gen["chat_prompt"].format(question=q)}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    return tok(gen["prompt"].format(question=q), add_special_tokens=True)["input_ids"]


def clean_answer(text: str, first_line_only: bool = True, first_sentence_only: bool = False) -> str:
    import re

    text = text.strip()
    for stop in ("\nQuestion:", "Question:", "\nQ:", "Q:", "Answer the question concisely"):  # HaloScope corner case
        if stop in text:
            text = text.split(stop)[0]
    if first_line_only:
        lines = [l for l in text.strip().split("\n") if l.strip()]
        text = lines[0] if lines else ""
    if first_sentence_only:
        m = re.search(r"(?<!\b[A-Z])(?<!\d)[.!?](\s|$)", text)  # skip "U.S." initials and "3.5"
        if m:
            text = text[: m.end()]
    return text.strip()
