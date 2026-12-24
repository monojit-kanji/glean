"""§32.6 E1 efficiency (R vs GLEAN), on the fixed MIG slice, on the 300 VALIDATION answers only (§32.1a: the test is processed
exactly once per method, by `src.plus.e1 score`). GPU. Writes outputs_e1/efficiency.json once.

    python -m src.plus.e1_eff run

  scoring   per answer: graph building from the cache + graph-model forward, at batch 1 and at the eval batch size
            (train.batch_size = 8), seed-0 checkpoint of each run, num_workers 0; 10 warm-up answers, then all 300 timed.
            R-5k reads the §20 FULL validation records (its view). GLEAN-5k reads COMPACT records, its cache form: the 300
            are written once by compact_record from the same FULL records into outputs_e1/_eff_val_compact (identical to what
            the extractor stores, src.plus.mllm5k.equiv) and removed afterwards.
  end2end   per answer, batch 1, no disk: teacher-forced LLM pass with attention outputs (src.features.extract.forward_features,
            record moved to the CPU as the extractor does) + graph build (compact_record for GLEAN) + graph-model forward;
            10 warm-up answers, then all 300 timed; torch.cuda.synchronize around each timed region. LLM placement: offload
            only if the slice is short of memory (llm.offload_gpu_gib=8, offload_skip_if_free_gib 20, the default); the actual
            placement (one load, the same for GLEAN-5k and R-5k in this job) is recorded once.
Median and IQR are reported (seconds per answer). Hardware, driver / CUDA / torch / transformers versions, CPU-offload
settings and nvidia-smi at start (concurrent load on the slice) are recorded. The OS page cache is not dropped (no root).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.plus import e1
from src.utils.config import PROJECT_ROOT

OUTF = e1.OUT / "efficiency.json"
TMP = e1.OUT / "_eff_val_compact"
WARM = 10
EFF_OV = [f"llm.preset={e1.LLM}", "llm.offload_gpu_gib=8"]     # offload only if needed (skip-if-free default 20 GiB)


def _stats(x) -> dict:
    x = np.asarray(x, float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n": int(len(x)), "median_s": float(med), "iqr_s": [float(q1), float(q3)], "mean_s": float(x.mean())}


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def val_ids() -> list[str]:
    return sorted(json.loads((e1.cdir(e1.BASE20) / "split.json").read_text())["val"])


def load_graph_model(run: str, overrides: list[str], dev):
    from src.models.tracklgd import TrackLGD
    from src.utils.checkpoint import load_checkpoint
    from src.utils.config import load_config
    cfg = load_config(str(PROJECT_ROOT / e1.CFG), e1.DS, overrides)
    st = load_checkpoint(e1.run_path(run) / "seed0" / "best.pt", map_location=dev, restore_rng=False)
    m = TrackLGD.from_config(cfg, st["d_model"]).to(dev)
    m.load_state_dict(st["model"])
    m.eval()
    return cfg, m


def compact_val(ids: list[str]) -> Path:
    import torch

    from src.features.extract import compact_record
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    src = e1.cdir(e1.BASE20) / "features"
    for i in ids:
        torch.save(compact_record(torch.load(src / f"{i}.pt", map_location="cpu", weights_only=True)), TMP / f"{i}.pt")
    return TMP


def scoring_time(name: str, run: str, overrides: list[str], fdir: Path, ids: list[str], bs: int, dev) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from src.data.graph_dataset import MultiplexGraphDataset, collate_graphs
    from src.train import forward_batch, to_device
    cfg, model = load_graph_model(run, overrides, dev)
    g = cfg["graph"]
    bf16 = bool(cfg["train"]["bf16"])                # as src.evaluate on the GPU (autocast bf16); CPU only in the tests
    dummy = {i: 0 for i in ids}                    # labels are not needed for timing (none is read)

    def loader(sel, b):
        ds = MultiplexGraphDataset(fdir, sel, dummy, g["layers"], g["token_scope"], g["drop_bos"])
        return DataLoader(ds, batch_size=b, shuffle=False, num_workers=0, collate_fn=collate_graphs)

    def one_pass(sel, b, timed):
        per, it = [], iter(loader(sel, b))
        while True:
            _sync(); t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            bb = to_device(batch, dev)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                forward_batch(model, bb)
            _sync()
            if timed:
                per.append((time.perf_counter() - t0) / len(batch["ids"]))
        return per
    one_pass(ids[:WARM], b=bs, timed=False)
    per = one_pass(ids, b=bs, timed=True)
    return {"method": name, "run": run, "seed": 0, "batch_size": bs, "records": str(fdir), "per_answer": _stats(per)}


def end_to_end(name: str, run: str, overrides: list[str], llm, tok, llm_cfg, rows: list[dict], dev) -> dict:
    import torch

    from src.data.graph_dataset import collate_graphs, graph_item
    from src.features.extract import build_sequences, compact_record, forward_features
    from src.train import forward_batch, to_device
    cfg, model = load_graph_model(run, overrides, dev)
    g = cfg["graph"]
    bf16 = bool(cfg["train"]["bf16"])                # as src.evaluate on the GPU (autocast bf16); CPU only in the tests
    answer = g["token_scope"] == "answer"

    def one(e):
        _sync(); t0 = time.perf_counter()
        seq = build_sequences(tok, llm_cfg, [e])
        rec = forward_features(llm, tok, llm_cfg, seq)[0]
        if answer:
            rec = compact_record(rec)
        b = to_device(collate_graphs([graph_item(rec, e["id"], 0, g["layers"], g["token_scope"], g["drop_bos"])]), dev)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
            forward_batch(model, b)
        _sync()
        return time.perf_counter() - t0
    for e in rows[:WARM]:
        one(e)
    per = [one(e) for e in rows]
    return {"method": name, "run": run, "seed": 0, "batch_size": 1, "per_answer": _stats(per)}


def hardware() -> dict:
    import torch
    import transformers

    def sh(cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else f"(failed: {r.stderr.strip()[:200]})"
    return {"nvidia_smi_L": sh(["nvidia-smi", "-L"]),
            "nvidia_smi_query": sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
                                    "--format=csv"]),
            "nvidia_smi_processes": sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv"]),
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename,
            "slice_free_gib_at_start": (torch.cuda.mem_get_info()[0] / 2**30) if torch.cuda.is_available() else None}


def run() -> dict:
    import torch

    from src.features.llm import load_llm
    from src.utils.config import load_config
    e1.require_amendment()
    gs = e1.git_state(True)
    if OUTF.exists():
        e1._no(f"{OUTF} exists: measured once")
    for r in (e1.RUN_R, e1.RUN_G):
        if not all((e1.run_path(r) / f"seed{s}" / "done.json").exists() for s in e1.SEEDS):
            e1._no(f"{r} is not trained")
    dev = torch.device("cuda")
    hw = hardware()
    ids = val_ids()
    t0 = time.time()
    res = {"commit": gs["commit"], "hardware": hw, "warmup_answers": WARM, "n_val": len(ids), "scoring": [], "end_to_end": None}
    full_dir = e1.cdir(e1.BASE20) / "features"
    comp_dir = compact_val(ids)
    du_comp = int(subprocess.run(["du", "-sB1", str(comp_dir)], capture_output=True, text=True).stdout.split()[0])
    bs = int(load_config(str(PROJECT_ROOT / e1.CFG), e1.DS, e1.R_OV)["train"]["batch_size"])
    try:
        for b in (1, bs):
            res["scoring"].append(scoring_time("R-5k", e1.RUN_R, e1.R_OV, full_dir, ids, b, dev))
            res["scoring"].append(scoring_time("GLEAN-5k", e1.RUN_G, e1.G_OV, comp_dir, ids, b, dev))
    finally:
        shutil.rmtree(comp_dir, ignore_errors=True)
    res["val_compact_du_bytes"] = du_comp
    llm_cfg = load_config(str(PROJECT_ROOT / e1.CFG), e1.DS, EFF_OV + [f"cache_tag={e1.BASE20}"])
    llm, tok = load_llm(llm_cfg)                    # ONE load: GLEAN-5k and R-5k run on this same placement, in this job
    res["end_to_end_llm"] = {"placement": getattr(llm, "a16c_placement", None),
                             "device_map": {str(k): str(v) for k, v in (getattr(llm, "hf_device_map", None) or {}).items()},
                             "overrides": EFF_OV, "shared_by": ["R-5k", "GLEAN-5k"], "loads": 1}
    from src.plus.mllm5k import _gens
    gens = _gens(e1.cdir(e1.BASE20) / "generations.jsonl")
    rows = [{"id": i, "question": gens[i]["question"], "answer": gens[i]["answer"], "context": gens[i].get("context"),
             "label": int(gens[i]["label"])} for i in ids]
    res["end_to_end"] = [end_to_end(name, run_, ov, llm, tok, llm_cfg, rows, dev)
                         for name, run_, ov in (("R-5k", e1.RUN_R, e1.R_OV), ("GLEAN-5k", e1.RUN_G, e1.G_OV))]
    if {str(k): str(v) for k, v in (getattr(llm, "hf_device_map", None) or {}).items()} != res["end_to_end_llm"]["device_map"]:
        e1._no("LLM placement changed during the end-to-end timing")
    res["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    res["wall_s"] = round(time.time() - t0, 1)
    OUTF.parent.mkdir(parents=True, exist_ok=True)
    OUTF.write_text(json.dumps(res, indent=1) + "\n")
    e1.step_log("efficiency", commit=gs["commit"], file=str(OUTF.relative_to(PROJECT_ROOT)), wall_s=res["wall_s"])
    print(f"[e1] efficiency -> {OUTF}")
    return res


if __name__ == "__main__":
    if sys.argv[1:] != ["run"]:
        raise SystemExit(__doc__)
    run()
