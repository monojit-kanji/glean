"""§21 (2026-11-22; docs/beat_plan.md §21.2): the MLLM sealed sets, registered IN-PROCESS.

scripts/mllm_waiter.sh was running when §21 was written, and its jobs import the shared modules (src/plus/protocol.py,
src/utils/config.py, src/evaluate.py, ...), which therefore were not edited. Every §21 sealed step runs through this wrapper
instead, which adds exactly two entries in its own process before running the unchanged module:

  * protocol: fresh set "mllm" -> seal key <dataset>_mllm (docs/fresh_test_ids/<dataset>_mllm.json, written by
    scripts/make_mllm_pools.py), opened by the UNSEAL lines in docs/final_config_mllm.md (FINAL_FILES["mllm"]);
  * config.fresh_overrides: dataset.fresh_set=mllm with cache_tag mllm or mllm400 -> the sealed cache <preset>__mllm_sealed
    (all test, protocol off), the same for the full and the 400-train arm.
Every other fresh set and every other key behaves exactly as before (the original functions are called).

    python -m src.plus.mllm_final run <module> <its arguments...>     # e.g. run src.evaluate --dataset sciq ... --fresh
    python -m src.plus.mllm_final fov --dataset sciq --config configs/experiments/mllm.yaml --override llm.preset=<P>
"""
from __future__ import annotations

import runpy
import sys

from src.utils.config import PROJECT_ROOT

FSET = "mllm"
SEALED_TAG = "mllm_sealed"
DATASETS = ("triviaqa", "sciq", "halueval")
FINAL = PROJECT_ROOT / "docs" / "final_config_mllm.md"


def register(final_file=None) -> None:
    import src.plus.protocol as P
    import src.utils.config as C
    P.FINAL_FILES[FSET] = final_file or FINAL
    if getattr(P, "_mllm_registered", False):
        return
    orig_key, orig_fo = P._seal_key, C.fresh_overrides

    def _seal_key(dataset: str, fresh_set: str) -> str:
        if fresh_set == FSET:
            if dataset not in DATASETS:
                raise ValueError(f"fresh set {FSET} exists for {DATASETS} only")
            return f"{dataset}_{FSET}"
        return orig_key(dataset, fresh_set)

    def fresh_overrides(cfg: dict) -> list[str]:
        if cfg["dataset"].get("fresh_set") == FSET:
            if cfg.get("cache_tag") not in ("mllm", "mllm400") or cfg["dataset"]["name"] not in DATASETS:
                raise ValueError(f"fresh_set={FSET} needs cache_tag mllm / mllm400 and one of {DATASETS}")
            return [f"cache_tag={SEALED_TAG}", "dataset.pool=fresh", "dataset.split.mode=all_test",
                    "dataset.split.reuse_default_split=false", "protocol=null"]
        return orig_fo(cfg)

    P._seal_key, C.fresh_overrides = _seal_key, fresh_overrides
    for name in ("src.evaluate", "src.plus.fresh_linear"):      # modules that imported the name earlier in this process
        if name in sys.modules and hasattr(sys.modules[name], "fresh_overrides"):
            sys.modules[name].fresh_overrides = fresh_overrides
    P._mllm_registered = True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "fov"):
        raise SystemExit(__doc__)
    register()
    if argv[0] == "fov":
        import argparse
        from src.utils.config import add_common_args, fresh_overrides, load_config
        ap = argparse.ArgumentParser()
        add_common_args(ap)
        a = ap.parse_args(argv[1:])
        cfg = load_config(a.config, a.dataset, list(a.override or []) + [f"dataset.fresh_set={FSET}"])
        print(" ".join(fresh_overrides(cfg)))
        return
    mod, rest = argv[1], argv[2:]
    sys.argv = [mod] + rest
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
