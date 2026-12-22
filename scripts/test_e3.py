"""§31 E3 tests (CPU only; no GPU, no sealed data; reads §20 / §22 VALIDATION records and the mllm_g5k / mllm_g checkpoints read-only).

Part 1 — every switch OFF reproduces the CURRENT model bit-for-bit. "Current" = the code at the registry commit c9daf51
(src/models/tracklgd.py, src/data/graph_dataset.py, loaded from git as separate modules), compared with the working tree:
  1a same initial weights for the same seed (state_dict keys, shapes, values); same parameter count
  1b graph_item: every tensor equal on all 300 val records (full records) and on 64 compact records (compact_record(full))
  1c eval forward: logits / omega / beta / hidden bit-equal on val batches (float32 and bf16 autocast)
  1d one training step (dropout on, same seed): loss, every gradient and the weights after one AdamW step bit-equal
  1e the real mllm_g5k and mllm_g checkpoints (5 seeds each) load strictly and give bit-equal outputs
  1f the E3 guard: v1 resolves to the reference config except run name / output dir; any other difference is refused
Part 2 — each switch ON does what §31.2 says (V2–V8), parameter counts.
Part 3 — wrapper logic: gate rule, git refusal, re-extraction comparison/protection, bootstrap.
    CUDA_VISIBLE_DEVICES="" python scripts/test_e3.py [--quick]
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# temporary files stay inside the project (git-ignored outputs*/), never in /tmp (user, 2026-12-23)
TMP = ROOT / "outputs_e3_20261223" / "_test_tmp"
TMP.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(ROOT))
from src.plus import e3, e3_verify  # noqa: E402

BASE = e3.BASE_COMMIT
QUICK = "--quick" in sys.argv
RES = []


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({info})" if info else ""), flush=True)


def old_module(rel: str, name: str):
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:{rel}"], capture_output=True, text=True, check=True).stdout
    tmp = Path(tempfile.mkdtemp()) / f"{name}.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OLD_M = old_module("src/models/tracklgd.py", "old_tracklgd")
OLD_G = old_module("src/data/graph_dataset.py", "old_graph_dataset")
from src.data import graph_dataset as NEW_G  # noqa: E402
from src.features.extract import compact_record  # noqa: E402
from src.models import tracklgd as NEW_M  # noqa: E402

REFCFG = {a: json.loads((e3.ref_dir(a) / "seed0" / "config.json").read_text()) for a in e3.ARMS}
FULL = ROOT / "cache" / "mistral-7b-instruct__mllm" / "triviaqa"
VAL = json.loads((FULL / "split.json").read_text())["val"]
VAL = VAL[:40] if QUICK else VAL


def items_equal(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, torch.Tensor):
            if not (isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)):
                return False
        elif x != y:
            return False
    return True


def outs_equal(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in ("logits", "omega", "beta", "hidden"))


def cfg_with(arm="A", **sw) -> dict:
    c = copy.deepcopy(REFCFG[arm])
    for k, v in sw.items():
        sec, key = k.split("__")
        c[sec][key] = v
    return c


def load(i):
    return torch.load(FULL / "features" / f"{i}.pt", map_location="cpu", weights_only=True)


# ------------------------------------------------------------------ Part 1: OFF == current, bit for bit
print("== Part 1: every switch OFF reproduces the model at", BASE[:7])
for arm in e3.ARMS:
    cfg = REFCFG[arm]
    torch.manual_seed(0); mo = OLD_M.TrackLGD.from_config(cfg, 4096)
    torch.manual_seed(0); mn = NEW_M.TrackLGD.from_config(cfg, 4096)
    so, sn = mo.state_dict(), mn.state_dict()
    check(f"1a [{arm}] same state_dict keys, shapes and initial values (seed 0)",
          list(so) == list(sn) and all(torch.equal(so[k], sn[k]) for k in so), f"{len(so)} tensors")
    check(f"1a [{arm}] same parameter counts", mo.param_counts() == mn.param_counts(), str(mn.param_counts()))
    check(f"1a [{arm}] same named_parameters order", [n for n, _ in mo.named_parameters()] == [n for n, _ in mn.named_parameters()])

recs = {i: load(i) for i in VAL}
eq = all(items_equal(OLD_G.graph_item(r, i, 1, None, "answer", False), NEW_G.graph_item(r, i, 1, None, "answer", False)) for i, r in recs.items())
check(f"1b graph_item(answer) bit-equal on {len(recs)} val FULL records", eq)
eq = all(items_equal(OLD_G.graph_item(r, i, 0, None, "all", False), NEW_G.graph_item(r, i, 0, None, "all", False)) for i, r in list(recs.items())[:16])
check("1b graph_item(all) bit-equal (R scope, 16 records)", eq)
comp = {i: compact_record(r) for i, r in list(recs.items())[:64]}
eq = all(items_equal(OLD_G.graph_item(r, i, 1, None, "answer", False), NEW_G.graph_item(r, i, 1, None, "answer", False)) for i, r in comp.items())
check(f"1b graph_item(answer) bit-equal on {len(comp)} compact records", eq)
eq = all(items_equal(NEW_G.graph_item(c, i, 1, None, "answer", False), NEW_G.graph_item(recs[i], i, 1, None, "answer", False)) for i, c in comp.items())
check("1b compact and full records give the same graph (unchanged A16 property)", eq)
n_empty = sum(int(r["n_tokens"]) == int(r["answer_start"]) for r in recs.values())
print(f"     ({n_empty} empty answers among the {len(recs)} val records)")


def make_empty(r: dict) -> dict:
    """A synthetic EMPTY-answer record: a real record cut at its answer start (causal: the prompt's states and edges do
    not depend on later tokens; edges to removed tokens cannot exist)."""
    a0 = int(r["answer_start"])
    e = dict(r)
    for k in ("hidden", "nbr_idx", "nbr_w", "nbr_mask"):
        e[k] = r[k][:, :a0].clone()
    e["n_tokens"] = a0
    return e


EMPTY = {f"empty_{i}": make_empty(r) for i, r in list(recs.items())[:16]}
eq = all(items_equal(OLD_G.graph_item(r, i, 1, None, "answer", False), NEW_G.graph_item(r, i, 1, None, "answer", False))
         and items_equal(OLD_G.graph_item(compact_record(r), i, 1, None, "answer", False),
                         NEW_G.graph_item(compact_record(r), i, 1, None, "answer", False)) for i, r in EMPTY.items())
check(f"1b graph_item(answer) bit-equal on {len(EMPTY)} synthetic EMPTY answers (full and compact records)", eq)

items = [NEW_G.graph_item(recs[i], i, int(k % 2), None, "answer", False) for k, i in enumerate(VAL)]
batches = [NEW_G.collate_graphs(items[s:s + 8]) for s in range(0, min(len(items), 64), 8)]   # hidden bf16, as stored
batches32 = [{**b, "hidden": b["hidden"].float()} for b in batches]                              # float32 copies
fw = lambda m, b: m(b["hidden"], b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"], answer_mask=b["answer_mask"])  # noqa: E731
for arm in e3.ARMS:
    cfg = REFCFG[arm]
    torch.manual_seed(1); mo = OLD_M.TrackLGD.from_config(cfg, 4096).eval()
    torch.manual_seed(1); mn = NEW_M.TrackLGD.from_config(cfg, 4096).eval()
    with torch.no_grad():
        ok32 = all(outs_equal(fw(mo, b), fw(mn, b)) for b in batches32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            okbf = all(outs_equal(fw(mo, b), fw(mn, b)) for b in batches)
    check(f"1c [{arm}] eval forward bit-equal, float32 ({len(batches)} batches of 8 val graphs)", ok32)
    check(f"1c [{arm}] eval forward bit-equal, bf16 autocast", okbf)

    t = cfg["train"]
    res = []
    for M in (OLD_M, NEW_M):
        torch.manual_seed(2); m = M.TrackLGD.from_config(cfg, 4096).train()
        opt = torch.optim.AdamW([{"params": list(m.parameters())}], lr=t["lr"], weight_decay=t["weight_decay"])
        torch.manual_seed(3)
        b = batches[0]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = fw(m, b)
        loss, ce, ent = M.tracklgd_loss(out, b["label"], t["entropy_lambda"], t["entropy_eps"], t["entropy_norm"], b["node_mask"])
        loss.backward()
        g = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        opt.step()
        res.append((loss.detach(), g, {k: v.clone() for k, v in m.state_dict().items()}))
    (l0, g0, w0), (l1, g1, w1) = res
    check(f"1d [{arm}] one training step: loss bit-equal", torch.equal(l0, l1), f"loss {float(l0):.6f}")
    check(f"1d [{arm}] every gradient bit-equal", list(g0) == list(g1) and all(torch.equal(g0[k], g1[k]) for k in g0), f"{len(g0)} grads")
    check(f"1d [{arm}] weights after one AdamW step bit-equal", all(torch.equal(w0[k], w1[k]) for k in w0))

    ok, n = True, 0
    for s in e3.SEEDS:
        st = torch.load(e3.ref_dir(arm) / f"seed{s}" / "best.pt", map_location="cpu", weights_only=False)
        mo = OLD_M.TrackLGD.from_config(cfg, st["d_model"]).eval(); mo.load_state_dict(st["model"], strict=True)
        mn = NEW_M.TrackLGD.from_config(cfg, st["d_model"]).eval(); mn.load_state_dict(st["model"], strict=True)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            ok &= all(outs_equal(fw(mo, bb), fw(mn, bb)) for bb in batches[:2]); n += 1
    check(f"1e [{arm}] {e3.ARMS[arm]['ref']} checkpoints ({n} seeds) load strictly; outputs bit-equal", ok)

for arm in e3.ARMS:
    cfg = e3.guard(arm, "v1")
    a, b = e3._flat(cfg), e3._flat(REFCFG[arm])
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and not k.startswith("llm_presets."))
    check(f"1f [{arm}] guard v1 OK; resolved config = reference except {diff}", diff == ["paths.output_dir", "train.run_name"])
    check(f"1f [{arm}] no E3 switch key appears in the v1 config", not (e3.NEW_KEYS & set(a)))
orig = e3.overrides
for extra in ("train.lr=0.001", "graph.ablate_intra=true", "model.d_gnn=128", "cache_tag=mllm"):
    e3.overrides = lambda arm, var, x=extra: orig(arm, var) + [x]
    try:
        e3.guard("A", "v1"); refused = False
    except SystemExit:
        refused = True
    check(f"1f guard refuses an extra difference ({extra}) for A v1", refused)
e3.overrides = orig
for v in e3.VARIANTS:
    for arm in e3.ARMS:
        try:
            e3.guard(arm, v); ok = True
        except SystemExit as ex:
            ok = False; print(ex)
    check(f"1f guard OK for {v} in both arms (only its switch differs)", ok)

# ------------------------------------------------------------------ Part 2: switches ON
print("== Part 2: switches ON")
b = batches32[0]


def attn(m, b):
    x = m.proj(m.norm(b["hidden"])) * b["node_mask"][:, None, :, None]
    return m.convs[0](x, b["nbr_idx"], b["nbr_w"], b["nbr_mask"], b["node_mask"], m.inter_w, return_attention=True)


pc = {}
for v in e3.VARIANTS:
    pc[v] = e3.param_count(e3.guard("A", v))
print("     parameter counts (d_model 4096):", json.dumps(pc))
torch.manual_seed(0); m1 = NEW_M.TrackLGD.from_config(REFCFG["A"], 4096).eval()
K = b["nbr_idx"].shape[-1]
with torch.no_grad():
    _, a1 = attn(m1, b)
    torch.manual_seed(0); m2 = NEW_M.TrackLGD.from_config(cfg_with(graph__ablate_intra=True), 4096).eval()
    _, a2 = attn(m2, b)
    nm = b["node_mask"][:, None, :]
    check("V2 no intra edges: every intra-layer alpha is 0", float(a2[..., :K, :].abs().max()) == 0.0)
    check("V2 inter alpha = 1 at layers >= 2 for real nodes; layer 1 rows empty",
          torch.allclose(a2[:, 1:, :, K, :][nm[:, :, :].expand(-1, a2.shape[1] - 1, -1)], torch.tensor(1.0)) and float(a2[:, 0].abs().max()) == 0.0)
    check("V2 same parameters as V1 (edges only masked)", pc["v2"] == pc["v1"])
    torch.manual_seed(0); m3 = NEW_M.TrackLGD.from_config(cfg_with(graph__ablate_inter=True), 4096).eval()
    _, a3 = attn(m3, b)
    rows = (b["nbr_mask"] & b["node_mask"][:, None, :, None]).any(-1)
    check("V3 no inter edges: every inter-layer alpha is 0", float(a3[..., K, :].abs().max()) == 0.0)
    check("V3 intra alphas sum to 1 on every row that has intra edges", torch.allclose(a3[..., :K, :].sum(3)[rows], torch.tensor(1.0), atol=1e-5))
    check("V1 uses both edge types (sanity)", float(a1[..., K, :].max()) > 0 and float(a1[..., :K, :].max()) > 0)
m3t = NEW_M.TrackLGD.from_config(cfg_with(graph__ablate_inter=True), 4096).train()
out = fw(m3t, b); out["logits"].sum().backward()
check("V3 gamma receives no gradient (no inter edge)", float(m3t.convs[0].log_gamma.grad.abs()) == 0.0)

torch.manual_seed(0); m4 = NEW_M.TrackLGD.from_config(cfg_with(model__node_wise=True), 4096).eval()
check("V4 node-wise: every conv is NodeWiseLayer (Linear 256->256 + residual + GELU)",
      all(isinstance(c, NEW_M.NodeWiseLayer) for c in m4.convs) and tuple(m4.convs[0].lin.weight.shape) == (256, 256))
gat = sum(p.numel() for p in m1.convs.parameters()); nwl = sum(p.numel() for p in m4.convs.parameters())
check("V4 parameter counts reported", nwl == 256 * 256 + 256, f"GATv2 layer {gat:,} vs node-wise layer {nwl:,}; totals {pc['v1']['total']:,} vs {pc['v4']['total']:,}")
b2 = dict(b); b2["nbr_idx"] = torch.zeros_like(b["nbr_idx"]); b2["nbr_mask"] = ~b["nbr_mask"]
with torch.no_grad():
    check("V4 output does not depend on the edges", outs_equal(fw(m4, b), fw(m4, b2)))
    check("V1 output does depend on the edges (sanity)", not outs_equal(fw(m1, b), fw(m1, b2)))
try:
    NEW_M.TrackLGD.from_config(cfg_with(model__node_wise=True, graph__ablate_intra=True), 4096); r = False
except ValueError:
    r = True
check("V4 refuses to be combined with another E3 switch", r)

m5 = NEW_M.TrackLGD.from_config(cfg_with(model__gamma_fixed=True), 4096)
names = [n for n, _ in m5.named_parameters()]
check("V5 gamma fixed: log_gamma is a buffer (not a parameter), gamma = 1",
      not any("log_gamma" in n for n in names) and float(m5.convs[0].log_gamma.exp()) == 1.0 and "convs.0.log_gamma" in dict(m5.named_buffers()))
check("V5 has exactly one parameter fewer than V1", pc["v1"]["total"] - pc["v5"]["total"] == 1)
opt = torch.optim.AdamW(m5.parameters(), lr=1e-3, weight_decay=0.01)
fw(m5.train(), b)["logits"].sum().backward(); opt.step()
check("V5 gamma unchanged after an optimizer step", float(m5.convs[0].log_gamma) == 0.0)
with torch.no_grad():
    torch.manual_seed(0); m5e = NEW_M.TrackLGD.from_config(cfg_with(model__gamma_fixed=True), 4096).eval()
    torch.manual_seed(0); m1e = NEW_M.TrackLGD.from_config(REFCFG["A"], 4096).eval()
    check("V5 at initialisation equals V1 (same gamma value, same RNG use)", outs_equal(fw(m5e, b), fw(m1e, b)))

c6 = e3.guard("A", "v6")
o = fw(m1, b)
loss, ce, ent = NEW_M.tracklgd_loss(o, b["label"], c6["train"]["entropy_lambda"], 1e-9, "none", b["node_mask"])
check("V6 lambda = 0: resolved train.entropy_lambda 0.0 and loss == CE", c6["train"]["entropy_lambda"] == 0.0 and torch.equal(loss, ce))

torch.manual_seed(0); m7 = NEW_M.TrackLGD.from_config(cfg_with(model__use_la2=False), 4096).eval()
with torch.no_grad():
    o7 = fw(m7, b)
    nn_ = b["node_mask"].sum(-1).float() * o7["omega"].shape[1]
    uni = torch.allclose(o7["omega"].sum((1, 2)), torch.ones(len(nn_))) and torch.allclose(o7["omega"][b["node_mask"][:, None, :].expand_as(o7["omega"])].view(-1),
                                                                                           (1 / nn_).repeat_interleave((nn_).long()), atol=1e-7)
check("V7 uniform pooling: omega = 1/(L*N) on every real (layer, node) pair, read-out [mean || max]", uni and m7.la2 is None,
      f"LA2 params removed: {pc['v1']['total'] - pc['v7']['total']:,}")

ne = [i for i in VAL if int(recs[i]["n_tokens"]) > int(recs[i]["answer_start"])][:32]
em = [i for i in VAL if int(recs[i]["n_tokens"]) == int(recs[i]["answer_start"])]
recs.update(EMPTY); em += list(EMPTY)          # synthetic empty answers (the val set has none)
ok8 = True
for i in ne:
    g1 = NEW_G.graph_item(recs[i], i, 1, None, "answer", False)
    g8 = NEW_G.graph_item(recs[i], i, 1, None, "answer", False, include_prompt_last=True)
    g8c = NEW_G.graph_item(compact_record(recs[i]), i, 1, None, "answer", False, include_prompt_last=True)
    P = int(recs[i]["answer_start"]) - 1
    ok8 &= (g8["hidden"].shape[1] == g1["hidden"].shape[1] + 1 and torch.equal(g8["hidden"][:, 0], recs[i]["hidden"][:, P])
            and torch.equal(g8["hidden"][:, 1:], g1["hidden"]) and not bool(g8["answer_mask"][0]) and bool(g8["answer_mask"][1:].all())
            and items_equal(g8, g8c))
check(f"V8 include P: non-empty answers get P as their first node, not in answer_mask; compact == full ({len(ne)} answers)", ok8)
ok8e = all(items_equal(NEW_G.graph_item(recs[i], i, 1, None, "answer", False),
                       NEW_G.graph_item(recs[i], i, 1, None, "answer", False, include_prompt_last=True)) for i in em)
ok8e &= all(NEW_G.graph_item(recs[i], i, 1, None, "answer", False, include_prompt_last=True)["hidden"].shape[1] == 1 for i in EMPTY)
check(f"V8 empty answers unchanged: still the single node P ({len(em)} answers, {len(EMPTY)} synthetic)", ok8e)
try:
    NEW_G.graph_item(recs[ne[0]], ne[0], 1, None, "all", False, include_prompt_last=True); r = False
except ValueError:
    r = True
check("V8 refuses token_scope=all", r)
with tempfile.TemporaryDirectory() as td:
    for i in ne[:3]:
        torch.save(recs[i], Path(td) / f"{i}.pt")
    ds = NEW_G.MultiplexGraphDataset(td, ne[:3], {i: 1 for i in ne[:3]}, None, "answer", False, include_prompt_last=True)
    ds0 = NEW_G.MultiplexGraphDataset(td, ne[:3], {i: 1 for i in ne[:3]}, None, "answer", False)
    check("V8 dataset flag reaches graph_item; flag off = unchanged",
          ds[0]["hidden"].shape[1] == ds0[0]["hidden"].shape[1] + 1 and items_equal(ds0[0], OLD_G.MultiplexGraphDataset(td, ne[:3], {i: 1 for i in ne[:3]}, None, "answer", False)[0]))

# ------------------------------------------------------------------ Part 3: wrapper logic
print("== Part 3: wrapper logic")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    ref = json.loads((e3.ref_dir("A") / "eval" / "triviaqa" / "summary_val.json").read_text())["val_auroc"]["values"]
    def put(vals):
        p = td / e3.LLM / e3.DS / "e3_v1" / "eval" / e3.DS
        p.mkdir(parents=True, exist_ok=True)
        (p / "summary_val.json").write_text(json.dumps({"val_auroc": {"values": vals}}))
    put([x + 0.002 for x in ref]); r1 = e3.gate("A", root=td)["result"]
    put([x + 0.004 for x in ref]); r2 = e3.gate("A", root=td)["result"]
    put([ref[0] + 0.006] + [x - 0.0015 for x in ref[1:]]); r3 = e3.gate("A", root=td)["result"]
    put(ref); r4 = e3.gate("A", root=td)["result"]
    check("gate: +0.002 all seeds PASS; +0.004 mean STOP; one seed +0.006 STOP; identical PASS", (r1, r2, r3, r4) == ("PASS", "STOP", "STOP", "PASS"))
saved = e3._git
e3._git = lambda *a: {"rev-parse": "f" * 40, "status": " M src/models/tracklgd.py"}[a[0]]
try:
    e3.git_state(require_clean=True); r = False
except SystemExit:
    r = True
e3._git = saved
check("git: uncommitted change in src/ -> refused", r)
gsv = e3.git_state(require_clean=False)
check("git: state recorded (commit, clean flag, descends from registry commit)", len(gsv["commit"]) == 40 and gsv["descends_from_registry"], str(gsv))

x = (np.random.default_rng(0).standard_normal((50, 32, 64)) * 8).astype(np.float16)
y = x.copy(); y.view(np.uint16)[0, 0, 0] += 1
z = x.copy(); z[1, 2, 3] = np.float16(float(z[1, 2, 3]) + 1.0)
c0, c1, c2 = e3_verify.compare(x, x.copy()), e3_verify.compare(y, x), e3_verify.compare(z, x)
check("verify: identical -> bit-identical; 1 fp16 ulp -> within tolerance; +1.0 -> outside",
      c0["bit_identical"] and (not c1["bit_identical"] and c1["within_tol"]) and not c2["within_tol"])
with tempfile.TemporaryDirectory() as td:
    td = Path(td); c = td / "cache"; o = td / "out"
    (c / "plus").mkdir(parents=True)
    for f in e3_verify.PROTECTED:
        (c / f).write_text(json.dumps({"n": 1, "top_k": 10, "llm": "x", "store_dtype": "bfloat16", "store_scope": "answer",
                                       "examples": [{"id": "a", "label": 1, "file": "a.pt"}]}) if f == "index.json" else f)
    e3_verify.protect(c, o); (o / "ib.json").write_text((c / "index.json").read_text())
    (c / "features").mkdir()
    for k in range(e3_verify.N):
        (c / "features" / f"{k}.pt").write_bytes(b"")
    (c / "index.json").write_text(json.dumps(json.loads((c / "index.json").read_text()), indent=2))   # rewritten, same content
    r_ok = e3_verify.check(c, o, o / "ib.json")["result"]
    (c / "plus" / "signals.json").write_text("changed")
    r_bad = e3_verify.check(c, o, o / "ib.json")["result"]
    try:
        e3_verify.protect(c, o); rp = False
    except SystemExit:
        rp = True
check("protect/check: index.json rewritten with same content OK; a changed protected file STOP; protect refuses once features exist",
      r_ok == "OK" and r_bad == "STOP" and rp)

try:
    from scripts import e3_table as T
    y = np.array([0] * 60 + [1] * 40); rng = np.random.default_rng(1)
    P1 = np.clip(y[None] * 0.3 + rng.random((5, 100)), 0, 1); P2 = P1.copy()
    qd = T.question_draws(100, 200, np.random.default_rng(0))
    res = T.two_level_diff(y, P2, P1, qd, np.random.default_rng(5), np.random.default_rng(6))
    check("bootstrap: identical models -> Δ 0 and a CI containing 0", res["delta"] == 0.0 and res["ci"][0] <= 0 <= res["ci"][1], str(res["ci"]))
    a_ = T.auroc_rows(y, P1)
    from sklearn.metrics import roc_auc_score
    check("bootstrap: rank AUROC equals sklearn", np.allclose(a_, [roc_auc_score(y, p) for p in P1]))
except ImportError as ex:
    check(f"bootstrap module importable ({ex})", False)

n_fail = sum(not ok for _, ok in RES)
print(f"\n{len(RES) - n_fail}/{len(RES)} checks passed" + ("" if not n_fail else f"; FAILED: {[n for n, ok in RES if not ok]}"))
sys.exit(1 if n_fail else 0)
