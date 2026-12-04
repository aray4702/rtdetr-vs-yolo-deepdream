"""Rig description: cameras, calibration, tray geometry. Stored as rig/rig.yaml.

Tray frame = the calibration board's frame (OpenCV convention): origin at the board's top-left
corner, x right, y down (as printed), **z into the tray**. Cameras above the tray therefore have
negative z, and an item's height above the tray is -z. Units: millimetres.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass
class CameraCalib:
    name: str
    source: str  # "0", "1", a video file path or an rtsp:// URL
    width: int = 1920
    height: int = 1080
    K: list | None = None  # 3x3 intrinsics
    dist: list | None = None  # distortion coefficients
    rvec: list | None = None  # tray -> camera rotation (Rodrigues)
    tvec: list | None = None  # tray -> camera translation, mm
    rms_px: float | None = None  # intrinsic calibration RMS reprojection error
    extrinsic_err_px: float | None = None

    @property
    def K_(self) -> np.ndarray:
        return np.asarray(self.K, float)

    @property
    def dist_(self) -> np.ndarray:
        return np.asarray(self.dist if self.dist is not None else np.zeros(5), float)

    @property
    def calibrated(self) -> bool:
        return self.K is not None and self.rvec is not None and self.tvec is not None


@dataclass
class Board:
    squares_x: int = 9
    squares_y: int = 6
    square_mm: float = 40.0
    marker_mm: float = 30.0
    dictionary: str = "DICT_5X5_250"


@dataclass
class Rig:
    cameras: list[CameraCalib] = field(default_factory=list)
    board: Board = field(default_factory=Board)
    tray_mm: tuple[float, float] = (500.0, 400.0)  # usable tray width, height
    tray_origin_mm: tuple[float, float] = (0.0, 0.0)  # tray corner in board coordinates
    exposure_locked: bool = False

    def camera(self, name: str) -> CameraCalib:
        return next(c for c in self.cameras if c.name == name)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> "Rig":
        d = yaml.safe_load(Path(path).read_text())
        d["cameras"] = [CameraCalib(**c) for c in d.get("cameras", [])]
        d["board"] = Board(**d.get("board", {}))
        d["tray_mm"] = tuple(d.get("tray_mm", (500.0, 400.0)))
        d["tray_origin_mm"] = tuple(d.get("tray_origin_mm", (0.0, 0.0)))
        return cls(**d)
