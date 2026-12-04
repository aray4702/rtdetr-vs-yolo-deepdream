"""RF-DETR (Roboflow, Apache-2.0 for N/S/M and Seg N/S/M) via the `rfdetr` package."""
from __future__ import annotations

import numpy as np

from kiosk.detect.base import Detections, Detector


class RFDETRDetector(Detector):
    def __init__(self, device: str, threshold: float = 0.3, variant: str = "RFDETRSmall"):
        super().__init__(device, threshold)
        import rfdetr

        self.model = getattr(rfdetr, variant)(device=device)
        self.has_masks = "Seg" in variant

    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        out = self.model.predict(list(images), threshold=self.threshold)
        out = out if isinstance(out, list) else [out]
        return [Detections(d.xyxy.astype(np.float32), d.confidence.astype(np.float32), d.class_id.astype(int),
                           None if d.mask is None else d.mask.astype(bool)) for d in out]
