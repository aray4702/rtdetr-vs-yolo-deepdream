"""Enrollment: build the SKU gallery and training data with the kiosk itself.

    python -m kiosk.data.enroll --rig rig/rig.yaml --poses 15

Flow:
  1. clear the tray and press B to learn the empty tray;
  2. place one product. Once the tray is still, every camera is captured automatically;
  3. turn or flip the product (sides, top, bottom, barcode side) and let it settle again; each
     settle is one pose. The product's barcode, once read in any view, names the SKU;
  4. after --poses captures the tool asks for the next product.

Output (git-ignored, product imagery stays private):
  data/enroll/catalog.json
  data/enroll/<sku>/pose03_top.jpg        full frame
  data/enroll/<sku>/pose03_top_mask.png   item mask (auto: empty-tray subtraction)
  data/enroll/<sku>/pose03_top_crop.jpg   tight crop for embedding
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from kiosk.barcode import zxing
from kiosk.common import DATA
from kiosk.gate.stability import StabilityGate, TrayBackground

ENROLL_DIR = DATA / "enroll"


@dataclass
class ViewCapture:
    camera: str
    frame: str
    mask: str | None
    crop: str | None
    bbox: list[int] | None  # x, y, w, h in the full frame
    area_frac: float


class EnrollSession:
    """Camera-agnostic core: give it frames, it segments, reads barcodes and writes files."""

    def __init__(self, root: Path = ENROLL_DIR, background: TrayBackground | None = None, pad: int = 12):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.bg = background or TrayBackground()
        self.pad = pad
        self.catalog_path = self.root / "catalog.json"
        self.catalog = json.loads(self.catalog_path.read_text()) if self.catalog_path.exists() else {}
        self.sku: str | None = None

    def start_sku(self, sku: str, name: str = "", barcode: str = "") -> None:
        sku = re.sub(r"[^A-Za-z0-9_.-]", "_", sku)
        self.sku = sku
        entry = self.catalog.setdefault(sku, {"name": name, "barcode": barcode, "poses": []})
        entry["name"] = name or entry["name"]
        entry["barcode"] = barcode or entry["barcode"]
        self._save()

    def read_barcodes(self, frames: dict[str, np.ndarray]) -> list[str]:
        codes = []
        for img in frames.values():
            codes += [b.text for b in zxing.read(img)]
        return sorted(set(codes))

    def capture(self, frames: dict[str, np.ndarray]) -> list[ViewCapture]:
        """Save one pose of the current SKU from every camera."""
        if self.sku is None:
            raise RuntimeError("start_sku() first")
        entry = self.catalog[self.sku]
        pose = len(entry["poses"])
        d = self.root / self.sku
        d.mkdir(exist_ok=True)
        views = []
        for cam, img in frames.items():
            stem = f"pose{pose:02d}_{cam}"
            cv2.imwrite(str(d / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            v = ViewCapture(cam, f"{stem}.jpg", None, None, None, 0.0)
            if cam in self.bg.bg:
                blobs = self.bg.components(self.bg.foreground(cam, img))
                if blobs:
                    m = blobs[0]
                    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
                    x0, y0 = max(0, x - self.pad), max(0, y - self.pad)
                    x1, y1 = min(img.shape[1], x + w + self.pad), min(img.shape[0], y + h + self.pad)
                    cv2.imwrite(str(d / f"{stem}_mask.png"), m.astype(np.uint8) * 255)
                    cv2.imwrite(str(d / f"{stem}_crop.jpg"), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    v = ViewCapture(cam, f"{stem}.jpg", f"{stem}_mask.png", f"{stem}_crop.jpg",
                                    [x0, y0, x1 - x0, y1 - y0], float(m.mean()))
            views.append(v)
        codes = self.read_barcodes(frames)
        if codes and not entry["barcode"]:
            entry["barcode"] = codes[0]
        entry["poses"].append({"pose": pose, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "barcodes": codes,
                               "views": [v.__dict__ for v in views]})
        self._save()
        return views

    def _save(self):
        self.catalog_path.write_text(json.dumps(self.catalog, indent=2))


def run(rig_path: str, poses: int):
    from kiosk.rig.cameras import CameraSet, tile
    from kiosk.rig.config import Rig

    rig = Rig.load(rig_path)
    session, gate = EnrollSession(), StabilityGate(hold_s=0.5)
    state, armed, msg, done = "need_bg", False, "Clear the tray, then press B", 0
    win = "enrollment (B: empty tray · N: next SKU · Q: quit)"
    with CameraSet(rig.cameras) as cs:
        while True:
            frames = {n: f for n, f in cs.latest().items() if f is not None}
            stable = gate.update(frames)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                session.bg.set_empty(frames)
                state, msg = "need_sku", "Empty tray learned. Press N to start a product"
            if key == ord("n") and state != "need_bg":
                cv2.destroyAllWindows()
                sku = input("SKU id (Enter = use barcode once seen): ").strip()
                name = input("Product name (optional): ").strip()
                session.start_sku(sku or f"pending_{int(time.time())}", name)
                state, armed, done, msg = "capturing", True, 0, "Place the product and let go"
            if state == "capturing":
                if not stable:
                    armed = True
                elif armed and not session.bg.is_empty(frames):
                    views = session.capture(frames)
                    armed, done = False, done + 1
                    entry = session.catalog[session.sku]
                    if session.sku.startswith("pending_") and entry["barcode"]:  # rename to barcode
                        old = session.root / session.sku
                        session.catalog[entry["barcode"]] = session.catalog.pop(session.sku)
                        if old.exists():
                            old.rename(session.root / entry["barcode"])
                        session.sku = entry["barcode"]
                        session._save()
                    seen = sum(v.crop is not None for v in views)
                    msg = (f"{session.sku}: pose {done}/{poses} ({seen}/{len(views)} views segmented)"
                           + (" - turn/flip the product" if done < poses else " - done, press N for next"))
                    if done >= poses:
                        state = "need_sku"
            view = []
            for n, f in frames.items():
                f = f.copy()
                if n in session.bg.bg:
                    m = session.bg.foreground(n, f)
                    f[m] = (0.5 * f[m] + [0, 90, 0]).astype(np.uint8)
                view.append(f)
            g = tile(view)
            cv2.rectangle(g, (0, 0), (g.shape[1], 46), (0, 0, 0), -1)
            cv2.putText(g, f"{'STABLE' if stable else 'moving'} | {msg}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0) if stable else (0, 200, 255), 2)
            cv2.imshow(win, g)
    cv2.destroyAllWindows()
    print(f"catalog: {len(session.catalog)} SKUs -> {session.catalog_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", default="rig/rig.yaml")
    ap.add_argument("--poses", type=int, default=15)
    args = ap.parse_args()
    run(args.rig, args.poses)


if __name__ == "__main__":
    main()
