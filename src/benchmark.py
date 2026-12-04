"""Benchmark RT-DETR vs YOLO on the COCO val subset.

For every model:
  * COCO bbox metrics (pycocotools)           -> results/metrics.csv
  * per-class AP                              -> results/per_class_ap.csv
  * per-image TP/FP/FN at a deployment conf   -> results/per_image.csv (used to pick disagreement images)
  * raw detections in COCO json format        -> results/detections/<model>.json
  * latency: pure forward (synthetic 640x640, device-synced) and end-to-end
    (decode + preprocess + forward + postprocess/NMS, per real image)
"""
import argparse
import contextlib
import io
import json
import time

import numpy as np
import pandas as pd
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm
from ultralytics.data.converter import coco80_to_coco91_class

from common import MODELS, RESULTS, SUBSET, device, load, slug, sync

STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
C91 = coco80_to_coco91_class()


def model_info(model, imgsz=640):
    from ultralytics.utils.torch_utils import get_flops

    n_params = sum(p.numel() for p in model.model.parameters())
    return n_params / 1e6, get_flops(model.model, imgsz)


def pure_forward_ms(model, imgsz, dev, iters=50, warmup=10):
    net = model.predictor.model  # AutoBackend, already fused + on device after predict()
    x = torch.rand(1, 3, imgsz, imgsz, device=dev)
    with torch.inference_mode():
        for _ in range(warmup):
            net(x)
        sync(dev)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            net(x)
            sync(dev)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def predict_all(model, coco, imgsz, dev, warmup=5):
    ids = sorted(coco.getImgIds())
    files = [str(SUBSET / "images" / coco.imgs[i]["file_name"]) for i in ids]
    kw = dict(imgsz=imgsz, device=dev, conf=0.001, max_det=300, verbose=False)
    for f in files[:warmup]:
        model.predict(f, **kw)

    dets, e2e = [], []
    for img_id, f in tqdm(list(zip(ids, files)), desc="predict", leave=False):
        t0 = time.perf_counter()
        r = model.predict(f, **kw)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()  # .cpu() forces a device sync
        e2e.append((time.perf_counter() - t0) * 1000)
        for (x1, y1, x2, y2), s, c in zip(xyxy, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            dets.append({"image_id": img_id, "category_id": C91[int(c)],
                         "bbox": [round(float(x1), 2), round(float(y1), 2),
                                  round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                         "score": round(float(s), 5)})
    return dets, float(np.median(e2e))


def coco_eval(coco, dets):
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(coco, coco.loadRes(dets), "bbox")
        E.evaluate()
        E.accumulate()
        E.summarize()
    stats = dict(zip(STAT_NAMES, E.stats))
    # precision: [IoU thr, recall, class, area, maxDets]; area 0 = all, maxDets 2 = 100
    prec = E.eval["precision"][:, :, :, 0, 2]
    per_class = {}
    for k, cat_id in enumerate(E.params.catIds):
        p = prec[:, :, k]
        p = p[p > -1]
        if p.size:
            per_class[coco.cats[cat_id]["name"]] = float(p.mean())
    return stats, per_class


def iou(a, b):
    """a: (N,4) xywh, b: (M,4) xywh -> (N,M)"""
    a = np.c_[a[:, :2], a[:, :2] + a[:, 2:]]
    b = np.c_[b[:, :2], b[:, :2] + b[:, 2:]]
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def per_image_counts(coco, dets, conf, thr=0.5):
    """Greedy class-aware matching at a fixed confidence -> TP/FP/FN per image."""
    by_img = {}
    for d in dets:
        if d["score"] >= conf:
            by_img.setdefault(d["image_id"], []).append(d)
    rows = []
    for img_id in coco.getImgIds():
        gts = [a for a in coco.imgToAnns[img_id] if not a["iscrowd"]]
        preds = sorted(by_img.get(img_id, []), key=lambda d: -d["score"])
        used, tp = set(), 0
        for p in preds:
            cands = [(j, g) for j, g in enumerate(gts) if j not in used and g["category_id"] == p["category_id"]]
            if not cands:
                continue
            ious = iou(np.array([p["bbox"]]), np.array([g["bbox"] for _, g in cands]))[0]
            best = int(ious.argmax())
            if ious[best] >= thr:
                used.add(cands[best][0])
                tp += 1
        rows.append({"image_id": img_id, "tp": tp, "fp": len(preds) - tp, "fn": len(gts) - tp})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35, help="deployment threshold for per-image stats")
    args = ap.parse_args()

    dev = device()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(SUBSET / "annotations.json"))
    (RESULTS / "detections").mkdir(parents=True, exist_ok=True)

    metrics, per_class, per_image = [], {}, []
    for name in args.models:
        print(f"\n== {name} on {dev} ({len(coco.getImgIds())} images)")
        model = load(name)
        params_m, gflops = model_info(model, args.imgsz)
        dets, e2e_ms = predict_all(model, coco, args.imgsz, dev)
        fwd_ms = pure_forward_ms(model, args.imgsz, dev)
        (RESULTS / "detections" / f"{slug(name)}.json").write_text(json.dumps(dets))

        stats, pc = coco_eval(coco, dets)
        per_class[name] = pc
        per_image += [{"model": name, **r} for r in per_image_counts(coco, dets, args.conf)]
        row = {"model": name, "family": MODELS[name][0], "params_M": round(params_m, 1),
               "GFLOPs": round(gflops, 1), "forward_ms": round(fwd_ms, 1), "end2end_ms": round(e2e_ms, 1),
               **{k: round(v * 100, 1) for k, v in stats.items()}}
        metrics.append(row)
        keys = ["params_M", "GFLOPs", "forward_ms", "end2end_ms", "AP", "AP50", "AP_small", "AP_large"]
        print({k: row[k] for k in keys})

    pd.DataFrame(metrics).to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(per_class).rename_axis("class").to_csv(RESULTS / "per_class_ap.csv")
    pd.DataFrame(per_image).to_csv(RESULTS / "per_image.csv", index=False)
    cols = ["model", "params_M", "GFLOPs", "forward_ms", "end2end_ms",
            "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    print("\n" + pd.DataFrame(metrics)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
