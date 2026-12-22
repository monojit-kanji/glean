"""A16f (2026-11-19) CPU test: empty answers in the answer-only graph, and the NaN guards. Reads real caches, writes only
under <WORK> (outputs too); never opens fresh3.

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/test_a16f_empty_answer.py <WORK dir>

1. the two real empty answers (qz_4118 in the 20k view, qw_5295 in the 40k view) give a 1-node graph (the token before
   the answer), n_answer 0, finite G10k predictions, finite loss and finite gradients in a training step;
2. full vs compact: real FULL records (pool5k validation) cut at answer_start reproduce exactly what extraction gives
   for an empty answer (causal model: prompt states and edges do not depend on later tokens); graph_item(answer) on the
   full and on the compact form gives the same 1-node sample, and that node is the last prompt token;
3. NaN guard in training: with NaN logits, train_one_seed stops at epoch 0 step 0 with FloatingPointError and writes no
   checkpoint; NaN guard in predict: raises instead of returning NaN scores.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.graph_dataset import MultiplexGraphDataset, collate_graphs, graph_item  # noqa: E402
from src.features.extract import compact_record  # noqa: E402
from src.models.tracklgd import TrackLGD  # noqa: E402
import src.train as T  # noqa: E402
from src.utils.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import dataset_cache_dir, load_config  # noqa: E402

CFG = "configs/experiments/plus_short.yaml"
A16 = "graph.token_scope=answer features.store_scope=answer nsr.anchor_setup=short dataset.fresh_set=fresh3".split()
KEYS = ("hidden", "nbr_idx", "nbr_w", "nbr_mask", "answer_mask")
fails = []


def check(name, ok):
    print(("[PASS] " if ok else "[FAIL] ") + name)
    if not ok:
        fails.append(name)


def cfg_for(size, extra=()):
    return load_config(CFG, "triviaqa", ["llm.preset=mistral-7b-instruct", f"cache_tag=short_a16_{size}",
                                         "train.run_name=a16_g10k", *A16, *extra])


def items_from(size, ids):
    c = cfg_for(size); d = dataset_cache_dir(c); g = c["graph"]
    gens = {json.loads(l)["id"]: json.loads(l) for l in open(d / "generations.jsonl")}
    ds = MultiplexGraphDataset(d / "features", ids, {i: gens[i]["label"] for i in ids}, g["layers"], g["token_scope"], g["drop_bos"])
    out = []
    for k in range(len(ids)):
        it = ds[k]; it["hidden"] = it["hidden"].float(); out.append(it)
    return out, gens


def main():
    work = Path(sys.argv[1]); work.mkdir(parents=True, exist_ok=True)
    # 1. real empty answers
    e20, g20 = items_from("20k", ["qz_4118"]); e40, g40 = items_from("40k", ["qw_5295"])
    v10 = json.load(open(dataset_cache_dir(cfg_for("10k")) / "split.json"))["val"][:7]
    nrm, _ = items_from("10k", v10)
    check("real empty answers: answers are '' in generations", g20["qz_4118"]["answer"] == "" and g40["qw_5295"]["answer"] == "")
    check("real empty answers -> 1-node answer-only graph, n_answer 0, empty answer_mask",
          all(it["hidden"].shape[1] == 1 and it["n_answer"] == 0 and not it["answer_mask"].any() for it in e20 + e40))
    c = cfg_for("10k"); t = c["train"]
    st = load_checkpoint(ROOT / "outputs/mistral-7b-instruct/triviaqa/a16_g10k/seed0/best.pt", map_location="cpu", restore_rng=False)
    model = TrackLGD.from_config(c, st["d_model"]); model.load_state_dict(st["model"])
    b = collate_graphs(e20 + e40 + nrm)
    model.train(); model.zero_grad()
    out = T.forward_batch(model, b)
    loss, ce, ent = T.tracklgd_loss(out, b["label"], t["entropy_lambda"], t["entropy_eps"], t.get("entropy_norm", "none"),
                                    b["node_mask"], ce_fn=lambda lg, y: torch.nn.functional.cross_entropy(lg.float(), y))
    loss.backward()
    grads_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    check(f"training step on a batch with both empty answers (G10k seed0 weights): loss {float(loss):.4f} finite, all gradients finite",
          bool(torch.isfinite(loss)) and grads_ok)
    model.eval()
    with torch.no_grad():
        p = torch.softmax(T.forward_batch(model, b)["logits"].float(), -1)[:, 1]
    check("eval: finite predictions for every sample of the batch", bool(torch.isfinite(p).all()))

    # 2. full vs compact for empty answers (real full pool5k validation records, cut at answer_start)
    pk = ROOT / "cache/mistral-7b-instruct__short_pool5k/triviaqa/features"
    val = json.load(open(ROOT / "data/plus/triviaqa_pool5k_ids.json"))["val"]
    files = [pk / f"{i}.pt" for i in val if (pk / f"{i}.pt").exists()][:40]
    same = last_tok = 0
    for f in files:
        r = torch.load(f, map_location="cpu", weights_only=True)
        if "offset" in r:                                  # compacted by D3: cannot emulate from it
            continue
        a = int(r["answer_start"])
        full = {**r, "hidden": r["hidden"][:, :a], "nbr_idx": r["nbr_idx"][:, :a], "nbr_w": r["nbr_w"][:, :a],
                "nbr_mask": r["nbr_mask"][:, :a], "n_tokens": a, "answer_start": a}     # = extraction of an empty answer
        x, y = graph_item(full, f.stem, 1, token_scope="answer"), graph_item(compact_record(full), f.stem, 1, token_scope="answer")
        same += all(torch.equal(x[k], y[k]) for k in KEYS) and x["n_answer"] == y["n_answer"] == 0 and x["hidden"].shape[1] == 1
        last_tok += torch.equal(x["hidden"][:, 0], r["hidden"][:, a - 1])
    n = len([f for f in files if "offset" not in torch.load(f, map_location="cpu", weights_only=True)])
    check(f"empty answer, full vs compact record: identical 1-node sample ({same}/{n}); the node is the last prompt token ({last_tok}/{n})",
          n > 0 and same == n and last_tok == n)

    # 3. NaN guards
    def nan_fwd(m, bb):                                    # CPU: features to fp32 (on GPU autocast does this)
        o = T._ORIG_FWD(m, {**bb, "hidden": bb["hidden"].float()})
        return {**o, "logits": torch.full_like(o["logits"], float("nan"))}
    T._ORIG_FWD = T.forward_batch
    T.forward_batch = nan_fwd
    gc = cfg_for("20k", ["train.run_name=_a16f_nan_guard_test", f"paths.output_dir={work / 'outputs'}", "train.num_workers=0",
                         "train.seeds=[0]"])
    try:
        T.train_one_seed(gc, 0)
        check("training NaN guard raises", False)
    except FloatingPointError as e:
        rd = T.run_dir(gc, 0)
        check(f"training NaN guard: stops at the first NaN loss ({str(e)[:60]}...); no checkpoint written",
              "epoch 0, step 0" in str(e) and not (rd / "last.pt").exists() and not (rd / "best.pt").exists())
    try:
        T.predict(model, [b], torch.device("cpu"), False)
        check("predict NaN guard raises", False)
    except FloatingPointError:
        check("predict NaN guard: raises on non-finite predictions", True)
    T.forward_batch = T._ORIG_FWD
    check("predict without NaN: works and is finite", bool(torch.isfinite(torch.as_tensor(T.predict(model, [b], torch.device("cpu"), False)["p"])).all()))
    print(f"\n{len(fails)} failure(s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
