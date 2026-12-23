"""Manifest, then deletion, of re-creatable Hugging Face model snapshots in hf_cache (user's decision 2026-12-23: Llama-2-13b-chat-hf
and Qwen2-7B-Instruct only, immediately before §32 step 5 `train_full`). CPU, no network.

    python scripts/hf_manifest.py write  --repo meta-llama/Llama-2-13b-chat-hf --repo Qwen/Qwen2-7B-Instruct
    python scripts/hf_manifest.py delete --manifest docs/hf_manifest_<date>.json

write   docs/hf_manifest_<date>.json: per repo the revision (refs/main), and EVERY snapshot file (path in the snapshot, the blob
        it links to, bytes, sha256) and EVERY blob (bytes, sha256; for LFS blobs, named by their sha256, whether the name
        matches), so a later re-download (huggingface_hub, revision=<sha>) can be verified bit-identical. Refuses to overwrite.
delete  re-checks every listed file's size against the manifest, then removes hf_cache/hub/models--<org>--<name> and its
        hf_cache/hub/.locks/models--<org>--<name> entry for exactly the repos in the manifest. Nothing else.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / "hf_cache" / "hub"
ALLOWED = {"meta-llama/Llama-2-13b-chat-hf", "Qwen/Qwen2-7B-Instruct"}     # the user's list; nothing else may be deleted


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def repo_dir(repo: str, hub: Path = HUB) -> Path:
    return hub / ("models--" + repo.replace("/", "--"))


def describe(repo: str, hub: Path = HUB) -> dict:
    d = repo_dir(repo, hub)
    if not d.is_dir() or d.is_symlink():
        raise SystemExit(f"{d} is not a model folder")
    rev = (d / "refs" / "main").read_text().strip()
    snaps = sorted(p.name for p in (d / "snapshots").iterdir())
    files = []
    for s in snaps:
        for p in sorted((d / "snapshots" / s).rglob("*")):
            if p.is_dir():
                continue
            t = p.resolve()
            if hub.resolve() not in t.parents:
                raise SystemExit(f"{p} points outside the hub: {t}")
            files.append({"snapshot": s, "path": str(p.relative_to(d / "snapshots" / s)), "blob": t.name,
                          "bytes": t.stat().st_size, "sha256": sha_file(t)})
    blobs = []
    for p in sorted((d / "blobs").iterdir()):
        h = sha_file(p)
        blobs.append({"blob": p.name, "bytes": p.stat().st_size, "sha256": h, "lfs_name_matches": p.name == h if len(p.name) == 64 else None})
    if any(b["lfs_name_matches"] is False for b in blobs):
        raise SystemExit(f"{repo}: an LFS blob's content does not match its name")
    return {"repo": repo, "revision": rev, "snapshots": snaps, "files": files, "blobs": blobs,
            "bytes_blobs": sum(b["bytes"] for b in blobs), "folder": str(d.relative_to(ROOT))}


def write(repos: list[str], out: Path | None = None, hub: Path = HUB) -> Path:
    bad = set(repos) - ALLOWED
    if bad:
        raise SystemExit(f"not on the user's list: {sorted(bad)}")
    out = out or ROOT / "docs" / f"hf_manifest_{dt.date.today().isoformat()}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    rec = {"written": dt.datetime.now().isoformat(timespec="seconds"), "purpose": "re-creatable models deleted for §32 disk space "
           "(user's decision 2026-12-23); re-download with huggingface_hub at the listed revision and compare sha256",
           "repos": [describe(r, hub) for r in repos]}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    for r in rec["repos"]:
        print(f"{r['repo']} @ {r['revision']}: {len(r['files'])} snapshot files, {len(r['blobs'])} blobs, {r['bytes_blobs'] / 1e9:.2f} GB")
    print(f"wrote {out}")
    return out


def delete(manifest: Path, hub: Path = HUB) -> list[str]:
    rec = json.loads(Path(manifest).read_text())
    gone = []
    for r in rec["repos"]:
        if r["repo"] not in ALLOWED:
            raise SystemExit(f"{r['repo']} is not on the user's list")
        d = repo_dir(r["repo"], hub)
        sizes = {b["blob"]: b["bytes"] for b in r["blobs"]}
        now = {p.name: p.stat().st_size for p in (d / "blobs").iterdir()}
        if now != sizes or (d / "refs" / "main").read_text().strip() != r["revision"]:
            raise SystemExit(f"{d} changed since the manifest")
    for r in rec["repos"]:
        d = repo_dir(r["repo"], hub)
        shutil.rmtree(d)
        lk = hub / ".locks" / d.name
        if lk.exists():
            shutil.rmtree(lk)
        gone.append(str(d))
    print("deleted:", *gone, sep="\n  ")
    print(f"free on {hub}: {shutil.disk_usage(hub).free / 1e9:.2f} GB")
    return gone


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["write", "delete"])
    ap.add_argument("--repo", action="append", default=[])
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "write":
        write(a.repo)
    else:
        delete(Path(a.manifest))


if __name__ == "__main__":
    sys.exit(main())
