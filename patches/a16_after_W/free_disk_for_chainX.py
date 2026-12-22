"""A16: free disk on /Data4 for chain X (20k) and fresh3 (prepared 2026-11-18; run by the user). Dry run by default.

    python patches/a16_after_W/free_disk_for_chainX.py old-short            [--yes]   # D1, any time
    python patches/a16_after_W/free_disk_for_chainX.py compact-a15-val      [--yes]   # D3, any time (CPU, ~5 min)
    python patches/a16_after_W/free_disk_for_chainX.py shrink-pooled 10k    [--yes]   # D2, after W6 (SAPLMA 10k trained)
    python patches/a16_after_W/free_disk_for_chainX.py shrink-pooled 20k    [--yes]   # after X5 (SAPLMA 20k trained)

D1 old-short       deletes the 700 TRAIN and 150 TEST feature files of cache/mistral-7b-instruct__short/triviaqa
                   (old short-answer models: no retraining, no re-scoring of that old test; answers kept, re-extraction
                   ~1 min GPU). Keeps its 150 VALIDATION files (A15 references G5k/F5k validate on them). ~14.5 GB.
D3 compact-a15-val rewrites IN PLACE, to the compact form (src.features.extract.compact_record), the 650 validation
                   feature files of the A15 references (cache short_a15 val -> 150 in cache short + 500 in short_pool5k).
                   Before each replacement it checks that graph_item(token_scope=answer) gives exactly the same sample;
                   otherwise it stops. G5k/F5k (answer-only) score identically; the full-graph R5k / old R models can no
                   longer be run on these files (graph_item refuses, it does not silently differ). ~7.8 GB.
D2 shrink-pooled   keeps only the VALIDATION rows of the view's pooled_last.npy (cache short_a16_<size>/plus). After its
                   SAPLMA is trained nothing reads the train rows: fresh_linear applies models.pt and checks the
                   validation predictions only. Refuses unless outputs/.../a16_baselines<size>/plus_probes/summary_val.json
                   exists. 10k: ~2.6 GB, 20k: ~5.3 GB.
Each --yes run appends one line to docs/disk_deletions.jsonl.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache"
SHORT = CACHE / "mistral-7b-instruct__short" / "triviaqa"
A15 = CACHE / "mistral-7b-instruct__short_a15" / "triviaqa"
OUT = ROOT / "outputs" / "mistral-7b-instruct" / "triviaqa"
LOG = ROOT / "docs" / "disk_deletions.jsonl"


def gb(n):
    return f"{n / 1e9:.1f} GB"


def free():
    return shutil.disk_usage(ROOT).free


def receipt(step, **kw):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "step": step, **kw}) + "\n")


def guard_val_links(gone: set):
    """No cache may use a file to delete as validation or test."""
    bad = []
    for spf in CACHE.glob("*/*/split.json"):
        s = json.loads(spf.read_text())
        for part in ("val", "test"):
            for i in s.get(part, []):
                p = spf.parent / "features" / f"{i}.pt"
                if p.is_symlink() and Path(os.path.realpath(p)) in gone:
                    bad.append(f"{p} ({part})")
    if bad:
        sys.exit(f"REFUSED: {len(bad)} validation/test symlinks point at files to delete, e.g. {bad[:3]}")


def old_short(yes):
    sp = json.loads((SHORT / "split.json").read_text())
    files = [SHORT / "features" / f"{i}.pt" for i in sp["train"] + sp["test"]]
    files = [f for f in files if f.exists()]
    keep = [SHORT / "features" / f"{i}.pt" for i in sp["val"]]
    if not all(p.exists() for p in keep):
        sys.exit("REFUSED: some of the 150 short validation files are already missing")
    guard_val_links({f.resolve() for f in files})
    n = sum(f.stat().st_size for f in files)
    print(f"{'DELETE' if yes else 'would delete'} {len(files)} files ({len(sp['train'])} train + {len(sp['test'])} test) "
          f"in {SHORT / 'features'}: {gb(n)}; keeps its {len(keep)} validation files; free now {gb(free())}")
    if yes:
        for f in files:
            f.unlink()
        receipt("old-short", n_files=len(files), bytes=n)
        print(f"done; free now {gb(free())}")


def compact_a15_val(yes):
    import io

    import torch

    from src.data.graph_dataset import graph_item
    from src.features.extract import compact_record

    keys = ("hidden", "nbr_idx", "nbr_w", "nbr_mask", "answer_mask")
    ids = json.loads((A15 / "split.json").read_text())["val"]
    before = after = done = 0
    for j, i in enumerate(ids):
        t = Path(os.path.realpath(A15 / "features" / f"{i}.pt"))
        r = torch.load(t, map_location="cpu", weights_only=True)
        if "offset" in r:
            done += 1
            continue
        c = compact_record(r)
        a, b = graph_item(r, i, 0, token_scope="answer"), graph_item(c, i, 0, token_scope="answer")
        if not (all(torch.equal(a[k], b[k]) for k in keys) and all(a[k] == b[k] for k in ("n_answer", "n_tokens"))):
            sys.exit(f"STOPPED at {i}: compact record gives a different answer-only sample; nothing more changed")
        buf = io.BytesIO(); torch.save(c, buf)
        before += t.stat().st_size; after += buf.tell()
        if yes:
            tmp = t.with_name(f".{t.name}.compact.tmp")
            tmp.write_bytes(buf.getvalue())
            os.replace(tmp, t)
        if j % 100 == 0:
            print(f"  {j + 1}/{len(ids)}", flush=True)
    print(f"{'COMPACTED' if yes else 'would compact'} {len(ids) - done} of {len(ids)} A15 validation files "
          f"({done} already compact): {gb(before)} -> {gb(after)}, saves {gb(before - after)}; every answer-only sample "
          f"checked identical; free now {gb(free())}")
    if yes:
        for d in (SHORT / "features", CACHE / "mistral-7b-instruct__short_pool5k" / "triviaqa" / "features"):
            (d / "COMPACTED_VAL_2026-11-18.json").write_text(json.dumps(
                {"note": "A16 D3: these validation files of cache short_a15 were rewritten to the compact answer-only form "
                         "(graph.token_scope=answer only)", "ids": sorted(i for i in ids if os.path.realpath(A15 / "features" / f"{i}.pt").startswith(str(d)))},
                indent=1) + "\n")
        receipt("compact-a15-val", n_files=len(ids) - done, bytes_before=before, bytes_after=after)


def shrink_pooled(size, yes):
    view = CACHE / f"mistral-7b-instruct__short_a16_{size}" / "triviaqa"
    if not (OUT / f"a16_baselines{size}" / "plus_probes" / "summary_val.json").exists():
        sys.exit(f"REFUSED: SAPLMA {size} has not finished (no a16_baselines{size}/plus_probes/summary_val.json)")
    pid = json.loads((view / "plus" / "pooled_ids.json").read_text())
    val = json.loads((view / "split.json").read_text())["val"]
    pos = {i: j for j, i in enumerate(pid["ids"])}
    if len(pid["ids"]) == len(val):
        print("already validation rows only"); return
    arr = np.load(view / "plus" / "pooled_last.npy", mmap_mode="r")
    n0 = (view / "plus" / "pooled_last.npy").stat().st_size
    print(f"{'SHRINK' if yes else 'would shrink'} {view}/plus/pooled_last.npy: {len(pid['ids'])} -> {len(val)} rows "
          f"(validation only), saves ~{gb(n0 * (1 - len(val) / len(pid['ids'])))}; free now {gb(free())}")
    if not yes:
        return
    tmp = view / "plus" / "pooled_last.npy.tmp"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=arr.dtype, shape=(len(val),) + arr.shape[1:])
    for k, i in enumerate(val):
        out[k] = arr[pos[i]]
    out.flush(); del out
    check = np.load(tmp, mmap_mode="r")
    assert all(np.array_equal(check[k], arr[pos[i]]) for k, i in enumerate(val))
    del arr, check
    os.replace(tmp, view / "plus" / "pooled_last.npy")
    (view / "plus" / "pooled_ids.json").write_text(json.dumps(
        {**pid, "ids": val, "shape": [len(val)] + list(pid.get("shape", [0, 0, 0]))[1:],
         "note": "A16 D2 (2026-11-18): validation rows only, after SAPLMA was trained"}) + "\n")
    receipt("shrink-pooled", view=str(view), rows_before=len(pos), rows_after=len(val))
    print(f"done; free now {gb(free())}")


def main():
    a = [x for x in sys.argv[1:] if x != "--yes"]
    yes = "--yes" in sys.argv
    if a[:1] == ["old-short"]:
        old_short(yes)
    elif a[:1] == ["compact-a15-val"]:
        compact_a15_val(yes)
    elif a[:1] == ["shrink-pooled"] and len(a) == 2:
        shrink_pooled(a[1], yes)
    else:
        sys.exit(__doc__)
    if not yes:
        print("dry run: nothing changed (add --yes)")


if __name__ == "__main__":
    main()
