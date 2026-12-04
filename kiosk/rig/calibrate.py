"""Rig calibration with a ChArUco board (OpenCV, Apache-2.0).

    # 1. print the board at 100% scale (A3 for the default 9x6 x 40 mm board)
    python -m kiosk.rig.calibrate board --out rig/board.png

    # 2. intrinsics per camera: move the board around in front of it, SPACE to grab (>= 15 views)
    python -m kiosk.rig.calibrate intrinsics --rig rig/rig.yaml --cam top
    #    ...or from saved images
    python -m kiosk.rig.calibrate intrinsics --rig rig/rig.yaml --cam top --images captures/top/

    # 3. extrinsics: lay the board flat on the tray (defines the tray frame), all cameras at once
    python -m kiosk.rig.calibrate extrinsics --rig rig/rig.yaml

    # 4. check: reprojection errors + how many cameras see each part of the tray
    python -m kiosk.rig.calibrate report --rig rig/rig.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from kiosk.rig.config import Board, CameraCalib, Rig

MIN_CORNERS = 8


def charuco(board: Board):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board.dictionary))
    b = cv2.aruco.CharucoBoard((board.squares_x, board.squares_y), board.square_mm, board.marker_mm, d)
    return b, cv2.aruco.CharucoDetector(b)


def board_image(board: Board, dpi: int = 300, margin_mm: float = 10.0) -> np.ndarray:
    """Board rendered at exact physical scale for printing at `dpi`."""
    px_per_mm = dpi / 25.4
    b, _ = charuco(board)
    w = round((board.squares_x * board.square_mm + 2 * margin_mm) * px_per_mm)
    h = round((board.squares_y * board.square_mm + 2 * margin_mm) * px_per_mm)
    return b.generateImage((w, h), marginSize=round(margin_mm * px_per_mm), borderBits=1)


def detect(board: Board, image: np.ndarray):
    """-> (object points (N,3) mm, image points (N,2) px) or (None, None) if too few corners."""
    b, det = charuco(board)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    cc, ci, _, _ = det.detectBoard(gray)
    if cc is None or len(cc) < MIN_CORNERS:
        return None, None
    obj, img = b.matchImagePoints(cc, ci)
    return obj.reshape(-1, 3).astype(np.float32), img.reshape(-1, 2).astype(np.float32)


def calibrate_intrinsics(board: Board, images: list[np.ndarray]):
    objs, imgs = [], []
    for im in images:
        o, i = detect(board, im)
        if o is not None:
            objs.append(o)
            imgs.append(i)
    if len(objs) < 5:
        raise ValueError(f"board found in only {len(objs)} images; need >= 5 (aim for 15+ varied poses)")
    h, w = images[0].shape[:2]
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, (w, h), None, None)
    return K, dist.ravel(), float(rms), len(objs)


def estimate_extrinsics(board: Board, cam: CameraCalib, image: np.ndarray):
    """Pose of the board (= tray frame) in this camera -> (rvec, tvec, mean reprojection error px)."""
    obj, img = detect(board, image)
    if obj is None:
        raise ValueError(f"{cam.name}: board not visible (need >= {MIN_CORNERS} corners)")
    ok, rvec, tvec = cv2.solvePnP(obj, img, cam.K_, cam.dist_, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError(f"{cam.name}: solvePnP failed")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K_, cam.dist_)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())
    return rvec.ravel(), tvec.ravel(), err


# ---------------------------------------------------------------- CLI


def _grab_interactive(cams, label, want):
    """Live preview; SPACE grabs a frame from every camera, Q/ESC finishes. Returns {name: [frames]}."""
    from kiosk.rig.cameras import CameraSet, tile

    grabbed = {c.name: [] for c in cams}
    with CameraSet(cams) as cs:
        while True:
            frames = cs.latest()
            view = {n: _overlay(f, n, len(grabbed[n])) for n, f in frames.items() if f is not None}
            if view:
                cv2.imshow(label, tile(list(view.values())))
            k = cv2.waitKey(30) & 0xFF
            if k == ord(" "):
                for n, f in frames.items():
                    if f is not None:
                        grabbed[n].append(f.copy())
                if want and min(len(v) for v in grabbed.values()) >= want:
                    break
            elif k in (ord("q"), 27):
                break
    cv2.destroyAllWindows()
    return grabbed


def _overlay(frame, name, n):
    f = frame.copy()
    cv2.putText(f, f"{name}  grabbed {n}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    return f


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("board")
    p.add_argument("--out", default="rig/board.png")
    p.add_argument("--dpi", type=int, default=300)
    for name in ("intrinsics", "extrinsics", "report"):
        p = sub.add_parser(name)
        p.add_argument("--rig", default="rig/rig.yaml")
        if name == "intrinsics":
            p.add_argument("--cam", required=True)
            p.add_argument("--images", help="folder of saved board images instead of live capture")
        if name == "extrinsics":
            p.add_argument("--images", help="folder with <camera name>.jpg per camera instead of live capture")
    args = ap.parse_args()

    if args.cmd == "board":
        rig = Rig()
        img = board_image(rig.board, args.dpi)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, img)
        b = rig.board
        print(f"{args.out}: {b.squares_x}x{b.squares_y} squares of {b.square_mm} mm "
              f"({b.squares_x * b.square_mm:.0f} x {b.squares_y * b.square_mm:.0f} mm). "
              f"Print at 100% / {args.dpi} dpi, check one square with a ruler, mount flat.")
        return

    rig = Rig.load(args.rig)
    if args.cmd == "intrinsics":
        cam = rig.camera(args.cam)
        if args.images:
            frames = [cv2.imread(str(p)) for p in sorted(Path(args.images).glob("*.*"))]
        else:
            frames = _grab_interactive([cam], f"intrinsics: {cam.name} (SPACE grab, Q done)", want=0)[cam.name]
        K, dist, rms, n = calibrate_intrinsics(rig.board, frames)
        cam.K, cam.dist, cam.rms_px = K.tolist(), dist.tolist(), rms
        cam.height, cam.width = frames[0].shape[:2]
        rig.save(args.rig)
        print(f"{cam.name}: RMS {rms:.3f} px from {n} views ({'good' if rms < 0.5 else 'check focus/poses'})")

    elif args.cmd == "extrinsics":
        cams = [c for c in rig.cameras if c.K is not None]
        if args.images:
            frames = {c.name: cv2.imread(str(Path(args.images) / f"{c.name}.jpg")) for c in cams}
        else:
            g = _grab_interactive(cams, "extrinsics: board flat on tray (SPACE grab)", want=1)
            frames = {n: v[-1] for n, v in g.items() if v}
        for cam in cams:
            rvec, tvec, err = estimate_extrinsics(rig.board, cam, frames[cam.name])
            cam.rvec, cam.tvec, cam.extrinsic_err_px = rvec.tolist(), tvec.tolist(), err
            print(f"{cam.name}: reprojection {err:.2f} px, distance {np.linalg.norm(tvec):.0f} mm")
        rig.save(args.rig)

    elif args.cmd == "report":
        from kiosk.fuse.geometry import camera_center, tray_coverage

        cams = [c for c in rig.cameras if c.calibrated]
        for c in cams:
            rms, ext = c.rms_px or float("nan"), c.extrinsic_err_px or float("nan")
            centre = np.round(camera_center(c)).astype(int).tolist()
            print(f"{c.name:8s} RMS {rms:.3f} px · extrinsic {ext:.2f} px · centre {centre} mm")
        cov = tray_coverage(cams, rig.tray_mm, origin=rig.tray_origin_mm)
        print(f"tray cells seen by >=2 cameras: {(cov >= 2).mean():.0%} · by >=3: {(cov >= 3).mean():.0%}"
              f" · unseen: {(cov == 0).mean():.0%}")


if __name__ == "__main__":
    main()
