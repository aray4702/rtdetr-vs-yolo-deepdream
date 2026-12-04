"""D-FINE and RT-DETRv2 through Hugging Face transformers (Apache-2.0 code and weights)."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from kiosk.detect.base import Detections, Detector


class HFDetector(Detector):
    def __init__(self, device: str, threshold: float = 0.3, repo: str = ""):
        super().__init__(device, threshold)
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForObjectDetection.from_pretrained(repo).to(device).eval()

    @torch.inference_mode()
    def predict(self, images: list[np.ndarray]) -> list[Detections]:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        sizes = [im.shape[:2] for im in images]
        results = self.processor.post_process_object_detection(outputs, threshold=self.threshold,
                                                                target_sizes=sizes)
        return [Detections(r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(),
                           r["labels"].cpu().numpy()) for r in results]
