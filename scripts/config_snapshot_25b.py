"""§25b: snapshot of how every existing config resolves (sha256 of the resolved dict without the llm_presets catalogue), taken
BEFORE the llama2-13b-chat preset was added to configs/default.yaml; test_cwse13b recomputes and compares.

    python scripts/config_snapshot_25b.py write    # once, before the edit (refuses to overwrite)
    python scripts/config_snapshot_25b.py check    # recompute and compare
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SNAP = ROOT / "docs" / "cwse13b_config_snapshot.json"
PRESETS = ["mistral-7b-instruct", "qwen2-7b-instruct", "llama2-7b-chat", "gemma2-9b-it"]


def resolved() -> dict:
    import src.plus.cwse as W
    from src.utils.config import load_config
    W.register()
    out = {}
    exps = [None] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs" / "experiments").glob("*.yaml") if p.name != "cwse13b.yaml")
    for exp in exps:
        dss = ["truthfulqa", "triviaqa", "sciq", "halueval"] + (list(W.NEW) if exp and exp.endswith("cwse.yaml") else [])
        for ds in dss:
            for P in PRESETS:
                try:
                    c = load_config(exp, ds, [f"llm.preset={P}"])
                except Exception as e:  # noqa: BLE001
                    out[f"{exp}|{ds}|{P}"] = f"ERROR {type(e).__name__}"
                    continue
                c.pop("llm_presets", None)
                out[f"{exp}|{ds}|{P}"] = hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()
    return out


def main(argv):
    if argv[:1] == ["write"]:
        if SNAP.exists():
            sys.exit(f"{SNAP} exists")
        r = resolved()
        SNAP.write_text(json.dumps({"note": __doc__, "n": len(r), "configs": r}, indent=1) + "\n")
        print(f"wrote {SNAP}: {len(r)} resolved configs")
    else:
        old, new = json.loads(SNAP.read_text())["configs"], resolved()
        bad = [k for k in old if old[k] != new.get(k)]
        print(f"{len(old)} configs, {len(bad)} differ", bad[:5])
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
