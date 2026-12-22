"""Pre-download LLM weights + tokenizer into the local HF cache. Run on the LOGIN node (has internet).

    python scripts/download_models.py                         # the preset in configs/default.yaml
    python scripts/download_models.py --presets mistral-7b-instruct llama3-8b-instruct gemma2-9b
    python scripts/download_models.py --presets all --token hf_xxx
    python scripts/download_models.py --presets mistral-7b-instruct-v0.1      # ~14.5 GB (docs/model_version.md)
    python scripts/download_models.py --presets --extra bleurt              # BLEURT-20 only (~2.3 GB)

All three paper models are gated on Hugging Face: accept each licence on its model page first,
then either `huggingface-cli login` or pass --token / set HF_TOKEN.
Files go to paths.hf_home (default <project>/hf_cache), which the PBS job uses as HF_HOME
together with HF_HUB_OFFLINE=1, so compute nodes never touch the network.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.utils.config import CONFIG_DIR, resolve_path  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"]
# Mistral ships a duplicate 14 GB consolidated.safetensors; Llama-3 ships original/ weights.
IGNORE = ["consolidated*", "original/*", "*.pth", "*.bin"]


# Extra checkpoints. bleurt: HaloScope / TruthfulQA labels, PyTorch port used with bleurt-pytorch
# (pip install git+https://github.com/lucadiliello/bleurt-pytorch.git).
EXTRA = {"bleurt": "lucadiliello/BLEURT-20"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets", nargs="*", default=None, help="llm_presets names, or 'all'")
    ap.add_argument("--hf-home", default=None, help="override paths.hf_home")
    ap.add_argument("--token", default=None, help="HF access token (else HF_TOKEN / cached login)")
    ap.add_argument("--extra", nargs="*", default=[], choices=list(EXTRA),
                    help="non-LLM checkpoints, e.g. bleurt (BLEURT-20 for the bleurt / bleurt_diff labels)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(CONFIG_DIR / "default.yaml"))
    hf_home = str(resolve_path(args.hf_home or cfg["paths"]["hf_home"]))
    os.environ["HF_HOME"] = hf_home
    for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(v, None)
    from huggingface_hub import snapshot_download  # import after HF_HOME is set

    for name in args.extra:
        print(f"==> extra {name}: {EXTRA[name]} -> {hf_home}", flush=True)
        path = snapshot_download(repo_id=EXTRA[name], token=args.token,
                                 allow_patterns=["*.json", "*.bin", "*.safetensors", "*.model", "*.txt"])
        print(f"    done: {path}", flush=True)
    presets = [cfg["llm"]["preset"]] if args.presets is None else args.presets
    if not presets and args.extra:
        print(f"\nAll done. Compute jobs must use HF_HOME={hf_home}")
        return
    if presets == ["all"]:
        presets = list(cfg["llm_presets"])
    for name in presets:
        p = cfg["llm_presets"][name]
        print(f"==> {name}: {p['repo_id']}@{p.get('revision', 'main')} -> {hf_home}", flush=True)
        path = snapshot_download(repo_id=p["repo_id"], revision=p.get("revision", "main"),
                                 allow_patterns=PATTERNS, ignore_patterns=IGNORE,
                                 token=args.token)
        print(f"    done: {path}", flush=True)
    print(f"\nAll done. Compute jobs must use HF_HOME={hf_home}")


if __name__ == "__main__":
    main()
