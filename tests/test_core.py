"""Fast tests that need no weights, dataset or GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark import iou, per_image_counts  # noqa: E402
from deepdream import Dreamer  # noqa: E402


def make_coco(anns):
    coco = COCO()
    coco.dataset = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        "annotations": [{"id": i, "image_id": 1, "iscrowd": 0, "area": b[2] * b[3], "category_id": c, "bbox": b}
                        for i, (c, b) in enumerate(anns, start=1)],
    }
    coco.createIndex()
    return coco


def test_iou_identity_and_disjoint():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [20, 20, 5, 5], [5, 0, 10, 10]], float)
    out = iou(a, b)[0]
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(50 / 150)


def test_per_image_counts_matching():
    coco = make_coco([(1, [0, 0, 10, 10]), (2, [50, 50, 10, 10])])
    dets = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},  # TP
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},  # duplicate -> FP
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.7},  # wrong class -> FP
        {"image_id": 1, "category_id": 2, "bbox": [50, 50, 10, 10], "score": 0.1},  # below conf, ignored
    ]
    (row,) = per_image_counts(coco, dets, conf=0.35)
    assert (row["tp"], row["fp"], row["fn"]) == (1, 2, 1)


def test_dreamer_stops_at_layer_and_changes_image():
    torch.manual_seed(0)
    tail_called = []
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(),
                              torch.nn.Conv2d(8, 8, 3, stride=2, padding=1),
                              torch.nn.Flatten())
    net[3].register_forward_hook(lambda *_: tail_called.append(True))
    dreamer = Dreamer(net, net[1], stride=8)
    img = torch.rand(1, 3, 48, 64)
    out = dreamer.dream(img, octaves=2, steps=3, jitter=4)
    assert out.shape == img.shape
    assert 0 <= out.min() and out.max() <= 1
    assert not torch.allclose(out, img)
    assert not tail_called, "forward pass should stop at the tapped layer"
