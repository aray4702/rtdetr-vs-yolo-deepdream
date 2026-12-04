"""Rig, geometry, gate, barcode and enrollment tests on synthetic images (no cameras, no weights)."""
import json

import cv2
import numpy as np
import pytest

from kiosk.barcode import zxing
from kiosk.data.enroll import EnrollSession
from kiosk.fuse.geometry import camera_center, image_to_tray, project, tray_coverage
from kiosk.gate.stability import StabilityGate, TrayBackground
from kiosk.rig.calibrate import board_image, calibrate_intrinsics, estimate_extrinsics
from kiosk.rig.config import Board, CameraCalib, Rig

W, H = 1280, 720
K = np.array([[900.0, 0, W / 2], [0, 900.0, H / 2], [0, 0, 1]])
DPI = 200
MARGIN = 10.0


def look_at(center_mm, target_mm=(180, 120, 0)):
    """rvec, tvec for a camera at center_mm looking at target_mm.

    Tray frame: z points into the tray, so cameras above it have z < 0."""
    c, t = np.asarray(center_mm, float), np.asarray(target_mm, float)
    z = (t - c) / np.linalg.norm(t - c)  # camera forward
    x = np.cross(z, [0, -1, 0]) if abs(z[1]) < 0.99 else np.cross(z, [1, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    rvec, _ = cv2.Rodrigues(R)
    return rvec.ravel(), -R @ c


def render_view(board: Board, rvec, tvec):
    """Synthetic camera image of the printed board lying on the tray (z = 0)."""
    img = board_image(board, dpi=DPI, margin_mm=MARGIN)
    s = DPI / 25.4
    A = np.array([[1 / s, 0, -MARGIN], [0, 1 / s, -MARGIN], [0, 0, 1]])  # board px -> mm
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec, float)])
    out = cv2.warpPerspective(img, Hm @ A, (W, H), borderValue=128)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def board():
    return Board(squares_x=9, squares_y=6, square_mm=40, marker_mm=30)


def test_extrinsics_recover_pose_and_tray_mapping(board):
    rvec, tvec = look_at((180, -250, -550))
    cam = CameraCalib("side", "0", W, H, K.tolist(), [0] * 5)
    r_est, t_est, err = estimate_extrinsics(board, cam, render_view(board, rvec, tvec))
    assert err < 1.0
    cam.rvec, cam.tvec = r_est.tolist(), t_est.tolist()
    assert np.allclose(camera_center(cam), (180, -250, -550), atol=8)  # mm
    pts = np.array([[40, 40, 0], [200, 120, 0], [320, 200, 0]], float)
    assert np.allclose(image_to_tray(cam, project(cam, pts)), pts[:, :2], atol=1.0)


def test_intrinsics_from_synthetic_views(board):
    views = [render_view(board, *look_at(c)) for c in
             [(180, 120, -600), (0, -150, -500), (360, -150, -500), (-100, 120, -550), (450, 300, -550),
              (180, 450, -600), (100, -200, -450), (300, 400, -500)]]
    K_est, dist, rms, n = calibrate_intrinsics(board, views)
    assert n >= 6 and rms < 1.0
    assert abs(K_est[0, 0] - 900) / 900 < 0.03


def test_tray_coverage_counts_cameras(board):
    cams = []
    for name, c in [("top", (180, 120, -700)), ("left", (-300, 120, -400))]:
        rvec, tvec = look_at(c)
        cams.append(CameraCalib(name, "0", W, H, K.tolist(), [0] * 5, rvec.tolist(), tvec.tolist()))
    cov = tray_coverage(cams, (360, 240), step=20)
    assert cov.max() == 2 and (cov >= 1).mean() > 0.9


def test_rig_roundtrip(tmp_path):
    rig = Rig(cameras=[CameraCalib("top", "0", K=K.tolist(), dist=[0] * 5, rvec=[0, 0, 0], tvec=[0, 0, 500])])
    rig.save(tmp_path / "rig.yaml")
    back = Rig.load(tmp_path / "rig.yaml")
    assert back.camera("top").calibrated and back.board.square_mm == rig.board.square_mm


def test_stability_gate():
    g = StabilityGate(hold_s=0.3)
    a = np.full((480, 640, 3), 120, np.uint8)
    b = a.copy()
    b[100:300, 100:300] = 250
    assert not g.update({"c": a}, now=0.0)  # first frame: unknown
    assert not g.update({"c": a}, now=0.1)  # still, but not held long enough
    assert g.update({"c": a}, now=0.45)
    assert not g.update({"c": b}, now=0.5)  # motion resets
    assert not g.update({"c": b}, now=0.6)
    assert g.update({"c": b}, now=0.95)


def test_background_segments_item_and_ignores_shadow():
    bg = TrayBackground()
    empty = np.full((480, 640, 3), (120, 120, 120), np.uint8)
    bg.set_empty({"c": empty})
    frame = empty.copy()
    frame[200:300, 250:400] = (30, 60, 200)  # item (BGR red-ish box)
    frame[310:360, 250:400] = (95, 95, 95)  # soft shadow: darker, same hue
    blobs = bg.components(bg.foreground("c", frame))
    assert len(blobs) == 1
    x, y, w, h = cv2.boundingRect(blobs[0].astype(np.uint8))
    assert abs(x - 250) <= 4 and abs(y - 200) <= 4 and abs(w - 150) <= 8 and abs(h - 100) <= 8
    assert bg.is_empty({"c": empty})


def test_barcode_roundtrip_small_crop():
    code = zxing.render("4006381333931", scale=2)
    crop = cv2.cvtColor(cv2.copyMakeBorder(code, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
    res = zxing.read(crop)
    assert [r.text for r in res] == ["4006381333931"] and res[0].format == "EAN13"


def test_enroll_session_writes_pose(tmp_path):
    s = EnrollSession(tmp_path)
    empty = {c: np.full((480, 640, 3), 140, np.uint8) for c in ("top", "left")}
    s.bg.set_empty(empty)
    s.start_sku("pending_1", "Test cereal")
    frames = {c: f.copy() for c, f in empty.items()}
    code = cv2.cvtColor(zxing.render("4006381333931", scale=2), cv2.COLOR_GRAY2BGR)
    frames["top"][150:330, 180:470] = (40, 40, 180)
    frames["top"][160:160 + code.shape[0], 190:190 + code.shape[1]] = code
    frames["left"][200:300, 100:200] = (40, 40, 180)
    views = s.capture(frames)
    assert all(v.crop for v in views)
    cat = json.loads((tmp_path / "catalog.json").read_text())
    assert cat["pending_1"]["barcode"] == "4006381333931"
    assert (tmp_path / "pending_1" / "pose00_top_crop.jpg").exists()
