"""Retail barcode reading with zxing-cpp (Apache-2.0)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import zxingcpp

_F = zxingcpp.BarcodeFormat
RETAIL = (_F.EAN13, _F.EAN8, _F.UPCA, _F.UPCE, _F.DataBar, _F.DataBarExp, _F.QRCode, _F.DataMatrix)


@dataclass
class Barcode:
    text: str
    format: str
    quad: np.ndarray  # (4, 2) corner points in the input image's pixel coordinates


def read(image: np.ndarray, min_side: int = 400) -> list[Barcode]:
    """Decode retail barcodes in an RGB/BGR/gray uint8 image.

    Small crops are upscaled so the short side is at least `min_side` pixels; returned
    corner points are mapped back to the original image coordinates.
    """
    scale = max(1.0, min_side / max(1, min(image.shape[:2])))
    img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else image
    out = []
    for r in zxingcpp.read_barcodes(img, formats=RETAIL):
        p = r.position
        quad = np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                         [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]], float) / scale
        out.append(Barcode(r.text, r.format.name, quad))
    return out


def render(text: str, fmt: str = "EAN13", scale: int = 3) -> np.ndarray:
    """Render a barcode to a grayscale image (used by tests and synthetic data)."""
    return np.array(zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, fmt)).to_image(scale=scale))
