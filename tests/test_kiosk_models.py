"""Model-side tests that need no downloaded weights."""
import numpy as np

from kiosk.detect.base import REGISTRY, Detections
from kiosk.embed.backbones import NORM, preprocess


def test_preprocess_pads_to_square_without_cropping():
    tall = np.zeros((300, 100, 3), np.uint8)
    tall[:, :] = (255, 0, 0)  # red product, tall and thin
    x = preprocess([tall], 224, "dinov2")
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    mean, std = (np.array(v) for v in NORM["dinov2"])
    red = (1.0 - mean[0]) / std[0]
    gray = (128 / 255 - mean[0]) / std[0]
    row = x[0, 0, 112]
    assert np.isclose(row[112], red, atol=0.05)  # centre is the product
    assert np.isclose(row[2], gray, atol=0.05)  # sides are padding, product edges not cut off


def test_detections_filter_keeps_masks_aligned():
    d = Detections(np.arange(12, dtype=np.float32).reshape(3, 4), np.array([0.9, 0.2, 0.7], np.float32),
                   np.array([1, 2, 3]), np.zeros((3, 4, 4), bool))
    kept = d.filter(d.scores > 0.5)
    assert len(kept) == 2 and kept.labels.tolist() == [1, 3] and kept.masks.shape == (2, 4, 4)


def test_registry_is_license_clean():
    # Only Apache-2.0 detectors: RF-DETR N/S/M (not XL/2XL, PML), D-FINE, RT-DETRv2. No Ultralytics.
    for name, (module, _, kw) in REGISTRY.items():
        assert "ultralytics" not in module
        assert "XLarge" not in kw.get("variant", "")
