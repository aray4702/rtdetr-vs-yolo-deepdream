"""Phase 1 gate: can a detector + embedder fit the kiosk latency budget on this machine?

Gate: stability hold (300 ms) + detection of all views (p95) + embeddings of all crops (p95) + fusion
(20 ms) <= 1000 ms, the end-to-end target in docs/DESIGN.md. Barcode decoding runs concurrently on the
CPU. Per-stage allocations (detect 250 ms, embed 150 ms) are shown for reference.

    python -m kiosk.bench.components                       # all candidates
    python -m kiosk.bench.components --detectors rfdetr-s dfine-s --views 4 --runs 20

Writes results/phase1/components.csv, components.md and components.png.
"""
from __future__ import annotations

import argparse
import gc
import platform
import random

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

from kiosk.barcode import zxing
from kiosk.common import RESULTS, device, timer
from kiosk.detect.base import REGISTRY as DETECTORS
from kiosk.detect.base import build
from kiosk.embed.backbones import Embedder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BUDGET = {"detect": 250.0, "embed": 150.0, "barcode": 100.0}
HOLD_MS, FUSION_MS, TARGET_MS = 300.0, 20.0, 1000.0
DEFAULT_EMBEDDERS = ["dinov2-s:torch", "dinov2-s:coreml", "dinov2-b:coreml", "siglip2-b:torch"]
OUT = RESULTS / "phase1"


def sample_frames(n: int, size=(1920, 1080), seed=0) -> list[np.ndarray]:
    """Real photos (COCO subset if present) resized to camera resolution, else noise."""
    imgs = sorted((RESULTS.parent / "data" / "coco_val_subset" / "images").glob("*.jpg"))
    rng = random.Random(seed)
    frames = []
    for i in range(n):
        if imgs:
            im = cv2.cvtColor(cv2.imread(str(rng.choice(imgs))), cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(im, size, interpolation=cv2.INTER_LINEAR))
        else:
            frames.append(np.random.default_rng(i).integers(0, 255, (size[1], size[0], 3), np.uint8))
    return frames


def sample_crops(frames, n, seed=0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    crops = []
    for _ in range(n):
        f = frames[rng.integers(len(frames))]
        h, w = rng.integers(120, 400, 2)
        y, x = rng.integers(0, f.shape[0] - h), rng.integers(0, f.shape[1] - w)
        crops.append(f[y:y + h, x:x + w].copy())
    return crops


def bench_detector(name, frames, views, runs, dev):
    det = build(name, dev)
    batch = frames[:views]
    for _ in range(3):
        det.predict(batch)
    times = []
    for _ in range(runs):
        with timer(times, dev):
            det.predict(batch)
    params = sum(p.numel() for p in _torch_module(det).parameters()) / 1e6
    del det
    return np.median(times), np.percentile(times, 95), params


def _torch_module(det):
    m = getattr(det, "model", None)
    if isinstance(m, torch.nn.Module):
        return m
    inner = getattr(getattr(m, "model", None), "model", None)  # rfdetr wrapper -> torch module
    return inner if isinstance(inner, torch.nn.Module) else torch.nn.Linear(1, 1)


def bench_embedder(spec, crops, runs, dev):
    name, backend = spec.split(":") if ":" in spec else (spec, "torch")
    emb = Embedder(name, dev, backend=backend)
    for _ in range(2):
        emb.embed(crops)
    times = []
    for _ in range(runs):
        with timer(times, dev):
            v = emb.embed(crops)
    params = emb.parameters_m()
    dim = v.shape[1]
    del emb
    return np.median(times), np.percentile(times, 95), params, dim


def bench_barcode(frames, crops, runs):
    code = zxing.render("4006381333931", scale=4)
    frame = frames[0].copy()
    frame[400:400 + code.shape[0], 800:800 + code.shape[1]] = code[..., None]
    assert zxing.read(frame), "barcode benchmark frame did not decode"
    t_frame, t_crops = [], []
    for _ in range(runs):
        with timer(t_frame):
            zxing.read(frame)
        with timer(t_crops):
            for c in crops:
                zxing.read(c)
    return np.median(t_frame), np.median(t_crops)


def plot(combos, df, out):
    """Stacked end-to-end latency per detector + embedder pair vs the 1 s target."""
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT2,
                         "axes.titlelocation": "left", "axes.titleweight": "bold", "font.size": 10})
    p95 = {(r.stage, r.model): r.p95_ms for r in df.itertuples()}
    c = combos[combos.embedder.str.startswith("dinov2-s")].sort_values("end_to_end_p95_ms", ascending=False)
    labels = [f"{r.detector} + {r.embedder}" for r in c.itertuples()]
    parts = [("stability hold", [HOLD_MS] * len(c), "#9c9c9c"),
             ("detection (all views)", [p95[("detect", d)] for d in c.detector], "#257de0"),
             ("embeddings (60 crops)", [p95[("embed", e)] for e in c.embedder], "#f47230"),
             ("fusion", [FUSION_MS] * len(c), "#00b894")]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(c) + 1.6))
    left = np.zeros(len(c))
    for name, vals, color in parts:
        ax.barh(labels, vals, left=left, color=color, edgecolor="white", lw=1.5, height=0.7, label=name)
        left += np.asarray(vals, float)
    for y, total in enumerate(left):
        ax.text(total + 8, y, f"{total:.0f}", va="center", fontsize=9, color=TEXT, zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.axvline(TARGET_MS, color=TEXT, lw=1.2, ls="--")
    ax.text(TARGET_MS + 8, len(c) - 0.5, "1 s target", fontsize=9, color=TEXT, va="bottom")
    ax.set_xlim(0, max(left.max(), TARGET_MS) * 1.12)
    ax.set_xlabel("p95 latency from 'tray stable' to bill, ms (worst case: 4 views, 60 crops)")
    ax.set_title("End-to-end decision latency on this machine", pad=28)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    ap.add_argument("--embedders", nargs="+", default=DEFAULT_EMBEDDERS, help="name:backend (torch|coreml)")
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--crops", type=int, default=60)
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--replot", action="store_true", help="redraw the figure from saved CSVs")
    args = ap.parse_args()
    if args.replot:
        plot(pd.read_csv(OUT / "combos.csv"), pd.read_csv(OUT / "components.csv"), OUT / "components.png")
        return

    dev = device()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = sample_frames(args.views)
    crops = sample_crops(frames, args.crops)
    rows = []

    for name in args.detectors:
        for views in sorted({1, args.views}):
            p50, p95, params = bench_detector(name, frames, views, args.runs, dev)
            rows.append({"stage": "detect" if views == args.views else "detect@1", "model": name,
                         "batch": views, "p50_ms": round(p50, 1), "p95_ms": round(p95, 1),
                         "params_M": round(params, 1)})
            print(f"detect {name:14s} views={views}  p50 {p50:7.1f} ms  p95 {p95:7.1f} ms")
        gc.collect()
        if dev == "mps":
            torch.mps.empty_cache()

    for name in args.embedders:
        p50, p95, params, dim = bench_embedder(name, crops, args.runs, dev)
        rows.append({"stage": "embed", "model": name, "batch": len(crops), "p50_ms": round(p50, 1),
                     "p95_ms": round(p95, 1), "params_M": round(params, 1), "dim": dim})
        print(f"embed  {name:16s} crops={len(crops)}  p50 {p50:7.1f} ms  p95 {p95:7.1f} ms  dim {dim}")

    t_frame, t_crops = bench_barcode(frames, crops, args.runs)
    rows.append({"stage": "barcode", "model": "zxing-cpp 1080p frame", "batch": 1, "p50_ms": round(t_frame, 1)})
    rows.append({"stage": "barcode", "model": f"zxing-cpp {len(crops)} crops", "batch": len(crops),
                 "p50_ms": round(t_crops, 1)})
    print(f"barcode 1080p frame {t_frame:.1f} ms · {len(crops)} crops {t_crops:.1f} ms (single thread)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "components.csv", index=False)

    det = df[df.stage == "detect"]
    emb = df[df.stage == "embed"]
    combos = pd.DataFrame([{"detector": d.model, "embedder": e.model,
                            "end_to_end_p95_ms": round(HOLD_MS + d.p95_ms + e.p95_ms + FUSION_MS)}
                           for d in det.itertuples() for e in emb.itertuples()]).sort_values("end_to_end_p95_ms")
    combos["within_1s"] = combos.end_to_end_p95_ms <= TARGET_MS
    combos.to_csv(OUT / "combos.csv", index=False)
    plot(combos, df, OUT / "components.png")
    ok = combos[combos.within_1s]
    verdict = (f"**PASS**: {len(ok)} of {len(combos)} detector + embedder pairs meet the {TARGET_MS:.0f} ms "
               f"end-to-end target at p95 with {len(crops)} crops (worst-case basket). Fastest: "
               f"{ok.iloc[0].detector} + {ok.iloc[0].embedder} at {ok.iloc[0].end_to_end_p95_ms} ms."
               if len(ok) else "**FAIL**: no pair meets the 1 s target; apply the fallbacks in DESIGN.md §4")
    md = [
        "# Phase 1 component benchmark", "",
        f"{platform.machine()} · {platform.mac_ver()[0] or platform.platform()} · torch {torch.__version__} · "
        f"device `{dev}` · {args.views} views at 1920×1080 · {len(crops)} crops · median of {args.runs} runs, "
        "pre- and post-processing included", "",
        f"Gate: {verdict}", "",
        f"End to end = {HOLD_MS:.0f} ms stability hold + detection p95 + embedding p95 + {FUSION_MS:.0f} ms fusion "
        "(barcode decoding overlaps on the CPU).", "",
        combos.head(12).to_markdown(index=False), "", "## All components", "",
        df.drop(columns=[c for c in ["dim"] if c not in df]).to_markdown(index=False), "",
        "![components](components.png)", "",
    ]
    (OUT / "components.md").write_text("\n".join(md))
    print("\n" + verdict)


if __name__ == "__main__":
    main()
