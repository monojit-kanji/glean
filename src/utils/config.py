"""Config loading: default.yaml < configs/<dataset>.yaml < --config < --override."""
from __future__ import annotations

import re

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATASETS = ("truthfulqa", "triviaqa", "sciq", "halueval")


def _deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _apply_override(cfg: dict, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override must be key=value, got {item!r}")
    key, raw = item.split("=", 1)
    node = cfg
    parts = key.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)


def resolve_path(p: str | os.PathLike) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def load_config(config: str | None = None, dataset: str | None = None,
                overrides: list[str] | None = None) -> dict:
    cfg = _read_yaml(CONFIG_DIR / "default.yaml")
    if dataset:
        ds_file = CONFIG_DIR / f"{dataset}.yaml"
        if ds_file.exists():
            cfg = _deep_merge(cfg, _read_yaml(ds_file))
    if config:
        cpath = resolve_path(config)
        if cpath != (CONFIG_DIR / "default.yaml").resolve():
            cfg = _deep_merge(cfg, _read_yaml(cpath))
    for item in overrides or []:
        _apply_override(cfg, item)
    # experiment files may hold dataset-specific blocks: per_dataset: {sciq: {...}}
    ds_name = dataset or cfg["dataset"].get("name")
    per = cfg.pop("per_dataset", None) or {}
    if ds_name in per:
        cfg = _deep_merge(cfg, per[ds_name])
        for item in overrides or []:  # command-line overrides still win
            _apply_override(cfg, item)
    if dataset:
        cfg["dataset"]["name"] = dataset
    if not cfg["dataset"].get("name"):
        raise ValueError("No dataset given: pass --dataset or set dataset.name in the config")
    if cfg["dataset"]["name"] not in DATASETS:
        raise ValueError(f"Unknown dataset {cfg['dataset']['name']!r}; choose from {DATASETS}")

    preset = cfg["llm"]["preset"]
    if preset not in cfg["llm_presets"]:
        raise ValueError(f"Unknown llm.preset {preset!r}")
    cfg["llm"] = _deep_merge(cfg["llm_presets"][preset], cfg["llm"])
    cfg["paths"] = {k: str(resolve_path(v)) for k, v in cfg["paths"].items()}
    return cfg


def config_hash(cfg: dict, keys: tuple[str, ...] = ("model", "train", "graph", "features", "labels",
                                                    "cache_tag")) -> str:
    sub = {k: cfg.get(k) for k in keys}
    return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:10]


# ------------------------------------------------------------------ directory layout
def cache_name(cfg: dict) -> str:
    """cache/<preset>/ for the baseline answers, cache/<preset>__<tag>/ for other answer variants."""
    tag = cfg.get("cache_tag")
    return cfg["llm"]["preset"] + (f"__{tag}" if tag else "")


def dataset_cache_dir(cfg: dict, dataset: str | None = None) -> Path:
    """cache/<llm preset>[__tag]/<dataset>/ : generations.jsonl, split.json, features/, labels/."""
    ds = dataset or cfg["dataset"]["name"]
    return Path(cfg["paths"]["cache_dir"]) / cache_name(cfg) / ds


def default_cache_dir(cfg: dict, dataset: str | None = None) -> Path:
    """The baseline (untagged) cache for this LLM, used to reuse its split ids."""
    ds = dataset or cfg["dataset"]["name"]
    return Path(cfg["paths"]["cache_dir"]) / cfg["llm"]["preset"] / ds


def label_set_file(cfg: dict, dataset: str | None = None) -> Path | None:
    """cache/.../<dataset>/labels/<set>.json, or None for the labels written at generation time."""
    name = (cfg.get("labels") or {}).get("set")
    return dataset_cache_dir(cfg, dataset) / "labels" / f"{name}.json" if name else None


def processed_file(cfg: dict, dataset: str | None = None) -> Path:
    ds = dataset or cfg["dataset"]["name"]
    tag = cfg.get("cache_tag")
    return Path(cfg["paths"]["processed_dir"]) / (ds + (f"__{tag}" if tag else "")) / "questions.jsonl"


def run_dir(cfg: dict, seed: int | None = None) -> Path:
    d = (Path(cfg["paths"]["output_dir"]) / cfg["llm"]["preset"] / cfg["dataset"]["name"]
         / cfg["train"]["run_name"])  # run_name = experiment name; never shared between experiments
    return d / f"seed{seed}" if seed is not None else d


def setup_hf_env(cfg: dict) -> None:
    """Point Hugging Face at the local cache. Call BEFORE importing transformers."""
    os.environ.setdefault("HF_HOME", cfg["paths"]["hf_home"])
    if cfg["llm"].get("offline", True):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"


def add_common_args(parser) -> None:
    parser.add_argument("--config", default=None, help="extra YAML merged over default + dataset config")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="e.g. train.lr=5e-5 llm.preset=llama3-8b-instruct")


def trainx_overrides(cfg: dict) -> list[str]:
    """TrackLGD+ item 7: the extra training pool gets its own cache folder <preset>__<tag>_trainx
    (answers, labels AND features, all questions in "train"); same generation/label settings."""
    tag = cfg.get("cache_tag")
    return [f"cache_tag={tag}_trainx" if tag else "cache_tag=trainx", "dataset.pool=train_extra",
            "dataset.split.mode=all_train", "dataset.split.reuse_default_split=false", "protocol=null"]


def xtest_overrides(cfg: dict) -> list[str]:
    """Overrides that turn an experiment config into its extra held-out test pool (Step 5): same
    answer/label settings, questions never used by the main pool, every question in "test", and
    its own cache folder <preset>__<tag>_xtest (features are never written for it)."""
    tag = cfg.get("cache_tag")
    return [f"cache_tag={tag}_xtest" if tag else "cache_tag=xtest", "dataset.pool=extra_test",
            "dataset.split.mode=all_test", "dataset.split.reuse_default_split=false"]


def fresh_overrides(cfg: dict) -> list[str]:
    """TrackLGD+ Step 5 (A13 item 6): overrides that turn a development config into its SEALED fresh test
    pool (docs/fresh_test_ids/<dataset>.json): the same answer, label and feature settings, every question
    in "test", and its own cache folder <preset>__<tag>_fresh (the name src.plus.sampling --pool fresh
    expects). protocol=null only because the pool has no train/val part; the pool itself opens only
    through src.plus.protocol.require_unsealed (src.data.loaders, dataset.pool=fresh)."""
    if cfg["dataset"]["name"] == "truthfulqa":
        raise ValueError("TruthfulQA has no fresh pool: its sealed test is the CV test folds (evaluate --splits val test)")
    tag = cfg.get("cache_tag")
    if tag and tag.endswith("_a15"):          # A15 development cache: the answers are those of the base setup
        tag = tag[: -len("_a15")]
    if tag and re.search(r"_a(1[67]|20)(_\w+)?$", tag):   # A16/A17 master <tag>_a16|a17, views <tag>_a16|a17_<size>, A20 views
        tag = re.sub(r"_a(1[67]|20)(_\w+)?$", "", tag)    # <tag>_a20_<name> (2026-11-21)
    fset = cfg["dataset"].get("fresh_set", "fresh")   # A15: "fresh2" (TriviaQA) -> cache <preset>__<tag>_fresh2
    return [f"cache_tag={tag}_{fset}" if tag else f"cache_tag={fset}", "dataset.pool=fresh",
            "dataset.split.mode=all_test", "dataset.split.reuse_default_split=false", "protocol=null"]


def a17_overrides(cfg: dict) -> list[str]:
    """A17 (2026-11-20): the nested SciQ training pool (data/plus/sciq_a17_ids.json) in the master cache <preset>__<tag>_a17;
    the same layout as A16 (views <tag>_a17_<size> by src.plus.a16_view --pool a17)."""
    tag = cfg.get("cache_tag")
    if not tag or re.search(r"_a1[67]", tag):
        raise ValueError("run with the base answer setup's cache_tag (e.g. short)")
    return [f"cache_tag={tag}_a17", "dataset.pool=a17", "dataset.split.mode=all_train",
            "dataset.split.reuse_default_split=false", "protocol=null"]


def a16_overrides(cfg: dict) -> list[str]:
    """A16: the nested TriviaQA training pool (data/plus/triviaqa_a16_ids.json) in the master cache <preset>__<tag>_a16
    (answers + labels for the blocks in dataset.a16_blocks; features of the blocks extracted, compact). Every question is
    "train" there; training runs use the views <tag>_a16_<size> (src.plus.a16_view)."""
    tag = cfg.get("cache_tag")
    if not tag or "_a16" in tag:
        raise ValueError("run with the base answer setup's cache_tag (e.g. short)")
    return [f"cache_tag={tag}_a16", "dataset.pool=a16", "dataset.split.mode=all_train",
            "dataset.split.reuse_default_split=false", "protocol=null"]


def pool5k_overrides(cfg: dict) -> list[str]:
    """A15: the enlarged TriviaQA training pool (data/plus/triviaqa_pool5k_ids.json) in its own cache
    <preset>__<tag>_pool5k, same answer/label/feature settings as the run. Every question is "train" in that
    cache's split.json; its train/val division is the one recorded in the pool file (4,500 / 500)."""
    tag = cfg.get("cache_tag")
    return [f"cache_tag={tag}_pool5k" if tag else "cache_tag=pool5k", "dataset.pool=pool5k",
            "dataset.split.mode=all_train", "dataset.split.reuse_default_split=false", "protocol=null"]
