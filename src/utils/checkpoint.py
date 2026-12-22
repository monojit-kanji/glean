"""Atomic checkpoint save/load with RNG state, so a killed PBS job can resume."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: str | os.PathLike, **state) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state["rng"] = _rng_state()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a kill during save never corrupts the old file


def load_checkpoint(path: str | os.PathLike, map_location="cpu", restore_rng: bool = True) -> dict:
    # weights_only=False: the file also holds optimizer/scheduler/RNG state written by us.
    state = torch.load(path, map_location=map_location, weights_only=False)
    if restore_rng and "rng" in state:
        _set_rng_state(state["rng"])
    return state
