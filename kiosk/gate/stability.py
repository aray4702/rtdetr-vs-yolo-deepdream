"""When to look: tray stability and foreground (items) vs the empty tray.

`StabilityGate` fires once every camera has shown no motion for `hold_s`.
`TrayBackground` learns the empty tray per camera and segments what is on it; enrollment uses it
to cut out products automatically, and the kiosk uses it for "tray empty" and lighting-drift checks.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

WORK_W = 320  # processing width (motion and background are computed on small images)


def _small(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (WORK_W, round(h * WORK_W / w)), interpolation=cv2.INTER_AREA)


class StabilityGate:
    def __init__(self, hold_s: float = 0.3, motion_thresh: float = 0.004, pixel_delta: int = 18):
        self.hold_s, self.motion_thresh, self.pixel_delta = hold_s, motion_thresh, pixel_delta
        self._prev: dict[str, np.ndarray] = {}
        self._still_since: float | None = None
        self.motion: dict[str, float] = {}

    def update(self, frames: dict[str, np.ndarray], now: float | None = None) -> bool:
        """Feed the latest frame of every camera; returns True while the whole tray is stable."""
        now = time.monotonic() if now is None else now
        moving = False
        for name, img in frames.items():
            g = cv2.GaussianBlur(cv2.cvtColor(_small(img), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            prev = self._prev.get(name)
            self._prev[name] = g
            if prev is None or prev.shape != g.shape:
                moving = True
                continue
            self.motion[name] = float((cv2.absdiff(g, prev) > self.pixel_delta).mean())
            moving |= self.motion[name] > self.motion_thresh
        if moving:
            self._still_since = None
            return False
        self._still_since = self._still_since or now
        return now - self._still_since >= self.hold_s


class TrayBackground:
    """Per-camera empty-tray model in Lab colour space."""

    def __init__(self, delta_e: float = 14.0, min_area_frac: float = 0.002):
        self.delta_e, self.min_area_frac = delta_e, min_area_frac
        self.bg: dict[str, np.ndarray] = {}

    @staticmethod
    def _lab(img):
        return cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    def set_empty(self, frames: dict[str, np.ndarray]) -> None:
        for name, img in frames.items():
            self.bg[name] = self._lab(img)

    def foreground(self, name: str, img: np.ndarray, roi: np.ndarray | None = None) -> np.ndarray:
        """Boolean mask (full resolution) of pixels that differ from the empty tray."""
        lab = self._lab(img)
        bg = self.bg[name]
        if bg.shape != lab.shape:
            raise ValueError(f"{name}: background {bg.shape[:2]} vs frame {lab.shape[:2]}")
        d = lab - bg
        d[..., 0] *= 0.5  # down-weight lightness: soft shadows are not items
        mask = (np.linalg.norm(d, axis=2) > self.delta_e).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
        if roi is not None:
            mask &= roi.astype(np.uint8)
        return mask.astype(bool)

    def components(self, mask: np.ndarray) -> list[np.ndarray]:
        """Connected foreground blobs larger than min_area_frac of the image, largest first."""
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        min_area = self.min_area_frac * mask.size
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        keep.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        return [lab == i for i in keep]

    def is_empty(self, frames: dict[str, np.ndarray]) -> bool:
        return all(not self.components(self.foreground(n, f)) for n, f in frames.items() if n in self.bg)

    def drift(self, frames: dict[str, np.ndarray]) -> dict[str, float]:
        """Mean Lab difference of an (assumed empty) tray vs the model: lighting-drift alarm."""
        return {n: float(np.linalg.norm(self._lab(f) - self.bg[n], axis=2).mean())
                for n, f in frames.items() if n in self.bg}
