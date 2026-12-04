"""Multi-camera capture: one thread per camera, always the latest frame.

    python -m kiosk.rig.cameras --probe                 # list working camera indices
    python -m kiosk.rig.cameras --preview 0 1 2 3       # live grid with per-camera fps
    python -m kiosk.rig.cameras --preview demo.mp4      # files loop at their native fps

Sources are camera indices ("0"), video files or rtsp:// URLs. The kiosk decides on a static
tray, so frames are not hardware-synced; `latest()` returns each camera's newest frame.
"""
from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from kiosk.rig.config import CameraCalib


@dataclass
class Frame:
    image: np.ndarray  # BGR uint8
    t: float  # time.monotonic() at grab
    index: int


class Camera:
    def __init__(self, cfg: CameraCalib, lock_exposure: bool = True):
        self.cfg = cfg
        self.is_file = not cfg.source.isdigit() and not cfg.source.startswith(("rtsp://", "http"))
        self.cap = cv2.VideoCapture(int(cfg.source) if cfg.source.isdigit() else cfg.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {cfg.name}: cannot open source {cfg.source!r}")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.locked = self.lock() if lock_exposure and not self.is_file else {}
        self.fps_src = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._frame: Frame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._times: list[float] = []
        self._thread = threading.Thread(target=self._run, name=f"cam-{cfg.name}", daemon=True)

    def lock(self) -> dict[str, bool]:
        """Best effort: disable auto exposure / white balance / focus. Backends differ; the result
        says which properties the driver accepted. (macOS AVFoundation accepts few of these: use the
        camera's own app/firmware, or UVC tools such as `uvc-util`, to lock them there.)"""
        cap = self.cap
        return {
            "auto_exposure_off": cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25) or cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1),
            "auto_wb_off": cap.set(cv2.CAP_PROP_AUTO_WB, 0),
            "autofocus_off": cap.set(cv2.CAP_PROP_AUTOFOCUS, 0),
        }

    def start(self) -> "Camera":
        self._thread.start()
        return self

    def _run(self):
        i, period = 0, 1.0 / self.fps_src
        while not self._stop.is_set():
            t0 = time.monotonic()
            ok, img = self.cap.read()
            if not ok:
                if self.is_file:  # loop recordings
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue
            now = time.monotonic()
            with self._lock:
                self._frame = Frame(img, now, i)
                self._times = [t for t in self._times if now - t < 2.0] + [now]
            i += 1
            if self.is_file:  # play files at native speed
                time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    @property
    def fps(self) -> float:
        with self._lock:
            ts = list(self._times)
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


class CameraSet:
    """Context manager over several cameras: `with CameraSet(cfgs) as cs: frames = cs.latest()`."""

    def __init__(self, cfgs: list[CameraCalib], lock_exposure: bool = True):
        self.cams = [Camera(c, lock_exposure) for c in cfgs]

    def __enter__(self) -> "CameraSet":
        for c in self.cams:
            c.start()
        deadline = time.monotonic() + 5.0
        while any(c.latest() is None for c in self.cams) and time.monotonic() < deadline:
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        for c in self.cams:
            c.stop()

    def latest(self) -> dict[str, np.ndarray | None]:
        return {c.cfg.name: (f.image if (f := c.latest()) else None) for c in self.cams}

    def fps(self) -> dict[str, float]:
        return {c.cfg.name: c.fps for c in self.cams}


def tile(images: list[np.ndarray], cols: int | None = None, width: int = 1600) -> np.ndarray:
    """Grid of images (resized to a common cell size) for previews."""
    if not images:
        return np.zeros((10, 10, 3), np.uint8)
    cols = cols or int(np.ceil(np.sqrt(len(images))))
    rows = int(np.ceil(len(images) / cols))
    cw = width // cols
    ch = int(cw * images[0].shape[0] / images[0].shape[1])
    grid = np.zeros((rows * ch, cols * cw, 3), np.uint8)
    for k, im in enumerate(images):
        im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        r, c = divmod(k, cols)
        grid[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = cv2.resize(im, (cw, ch))
    return grid


def probe(max_index: int = 8) -> list[tuple[int, int, int]]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, img = cap.read()
            if ok:
                found.append((i, img.shape[1], img.shape[0]))
        cap.release()
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--preview", nargs="+", metavar="SOURCE")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    if args.probe:
        for i, w, h in probe():
            print(f"camera {i}: {w}x{h}")
        return
    if args.preview:
        cfgs = [CameraCalib(name=f"cam{k}", source=s, width=args.width, height=args.height)
                for k, s in enumerate(args.preview)]
        with CameraSet(cfgs) as cs:
            for c in cs.cams:
                print(f"{c.cfg.name}: locked {c.locked or 'n/a (file)'}")
            while True:
                frames, fps = cs.latest(), cs.fps()
                imgs = []
                for n, f in frames.items():
                    if f is not None:
                        f = f.copy()
                        cv2.putText(f, f"{n} {fps[n]:.1f} fps", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                                    (0, 255, 0), 3)
                        imgs.append(f)
                cv2.imshow("kiosk cameras (Q to quit)", tile(imgs))
                if cv2.waitKey(15) & 0xFF in (ord("q"), 27):
                    break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
