"""Shared paths and device helpers for the kiosk package."""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RIG_DIR = ROOT / "rig"  # rig.yaml + calibration captures (git-ignored except the example)


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(dev: str | torch.device) -> None:
    kind = dev.type if isinstance(dev, torch.device) else dev
    if kind == "mps":
        torch.mps.synchronize()
    elif kind == "cuda":
        torch.cuda.synchronize()


@contextmanager
def timer(store: list[float], dev: str | None = None):
    """Append elapsed milliseconds to `store` (device-synced when dev is given)."""
    if dev:
        sync(dev)
    t0 = time.perf_counter()
    yield
    if dev:
        sync(dev)
    store.append((time.perf_counter() - t0) * 1000)
