"""Detector interface and registry.

All detectors take a list of RGB uint8 images (one per camera view, any size) and return one
`Detections` per image, in that image's pixel coordinates. Batching over views happens inside.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) xyxy, pixels
    scores: np.ndarray  # (N,)
    labels: np.ndarray  # (N,) int class ids (model-specific; COCO for pretrained checkpoints)
    masks: np.ndarray | None = None  # (N, H, W) bool, when the model has a mask head
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.scores)

    def filter(self, keep: np.ndarray) -> "Detections":
        return Detections(self.boxes[keep], self.scores[keep], self.labels[keep],
                          None if self.masks is None else self.masks[keep], self.meta)


class Detector:
    name: str = "base"
    has_masks: bool = False

    def __init__(self, device: str, threshold: float = 0.3):
        self.device = device
        self.threshold = threshold

    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        raise NotImplementedError


# name -> (module, class, kwargs). Every entry is Apache-2.0 code + weights.
REGISTRY = {
    "rfdetr-n": ("kiosk.detect.rfdetr", "RFDETRDetector", {"variant": "RFDETRNano"}),
    "rfdetr-s": ("kiosk.detect.rfdetr", "RFDETRDetector", {"variant": "RFDETRSmall"}),
    "rfdetr-seg-s": ("kiosk.detect.rfdetr", "RFDETRDetector", {"variant": "RFDETRSegSmall"}),
    "dfine-n": ("kiosk.detect.hf", "HFDetector", {"repo": "ustc-community/dfine-nano-coco"}),
    "dfine-s": ("kiosk.detect.hf", "HFDetector", {"repo": "ustc-community/dfine-small-coco"}),
    "dfine-m": ("kiosk.detect.hf", "HFDetector", {"repo": "ustc-community/dfine-medium-coco"}),
    "rtdetrv2-r18": ("kiosk.detect.hf", "HFDetector", {"repo": "PekingU/rtdetr_v2_r18vd"}),
}


def build(name: str, device: str, threshold: float = 0.3) -> Detector:
    import importlib

    module, cls, kw = REGISTRY[name]
    det = getattr(importlib.import_module(module), cls)(device=device, threshold=threshold, **kw)
    det.name = name
    return det
