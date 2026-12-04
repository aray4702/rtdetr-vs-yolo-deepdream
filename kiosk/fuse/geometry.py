"""Camera <-> tray geometry: projection, tray-plane homographies, undistortion."""
from __future__ import annotations

import cv2
import numpy as np

from kiosk.rig.config import CameraCalib


def extrinsic_matrix(cam: CameraCalib) -> np.ndarray:
    """3x4 [R|t] mapping tray (mm) -> camera coordinates."""
    R, _ = cv2.Rodrigues(np.asarray(cam.rvec, float))
    return np.hstack([R, np.asarray(cam.tvec, float).reshape(3, 1)])


def tray_to_image_homography(cam: CameraCalib) -> np.ndarray:
    """H such that pixel ~ H @ [x, y, 1] for tray points with z = 0 (undistorted pixels)."""
    Rt = extrinsic_matrix(cam)
    return cam.K_ @ np.column_stack([Rt[:, 0], Rt[:, 1], Rt[:, 3]])


def image_to_tray(cam: CameraCalib, pts_px: np.ndarray) -> np.ndarray:
    """Map distorted pixel points (N, 2) to tray-plane points (N, 2) in mm, assuming z = 0."""
    pts = np.asarray(pts_px, float).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, cam.K_, cam.dist_, P=cam.K_).reshape(-1, 2)
    H_inv = np.linalg.inv(tray_to_image_homography(cam))
    h = np.c_[und, np.ones(len(und))] @ H_inv.T
    return h[:, :2] / h[:, 2:3]


def project(cam: CameraCalib, pts_mm: np.ndarray) -> np.ndarray:
    """Project 3D tray points (N, 3) in mm to distorted pixels (N, 2)."""
    px, _ = cv2.projectPoints(np.asarray(pts_mm, float).reshape(-1, 1, 3), np.asarray(cam.rvec, float),
                              np.asarray(cam.tvec, float), cam.K_, cam.dist_)
    return px.reshape(-1, 2)


def camera_center(cam: CameraCalib) -> np.ndarray:
    """Camera centre in tray coordinates (mm)."""
    R, _ = cv2.Rodrigues(np.asarray(cam.rvec, float))
    return (-R.T @ np.asarray(cam.tvec, float).reshape(3)).ravel()


def tray_coverage(cams: list[CameraCalib], tray_mm: tuple[float, float], step: float = 10.0,
                  origin=(0.0, 0.0)) -> np.ndarray:
    """Number of cameras seeing each tray cell (grid of `step` mm). Used to check the rig layout."""
    xs = np.arange(origin[0], origin[0] + tray_mm[0], step) + step / 2
    ys = np.arange(origin[1], origin[1] + tray_mm[1], step) + step / 2
    gx, gy = np.meshgrid(xs, ys)
    pts = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    count = np.zeros(gx.size, int)
    for cam in cams:
        Rt = extrinsic_matrix(cam)
        in_front = (np.c_[pts, np.ones(len(pts))] @ Rt.T)[:, 2] > 0
        px = project(cam, pts)
        inside = (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
        count += in_front & inside
    return count.reshape(gx.shape)
