"""Shared paths, model registry and helpers."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBSET = DATA / "coco_val_subset"
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"

# name -> (family, weights file). Comparable sizes: *-L models are all ~25-33M params.
MODELS = {
    "YOLO26-N": ("yolo", "yolo26n.pt"),
    "YOLO26-L": ("yolo", "yolo26l.pt"),
    "YOLO11-L": ("yolo", "yolo11l.pt"),
    "RT-DETR-L": ("rtdetr", "rtdetr-l.pt"),
}


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def load(name: str):
    """Load an Ultralytics model wrapper (downloads weights into ./weights on first use)."""
    from ultralytics import RTDETR, YOLO

    family, w = MODELS[name]
    WEIGHTS.mkdir(exist_ok=True)
    return (RTDETR if family == "rtdetr" else YOLO)(str(WEIGHTS / w))


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")
