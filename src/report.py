"""Turn benchmark outputs into figures + a markdown summary.

Reads results/{metrics.csv, per_class_ap.csv, per_image.csv, detections/*.json}
Writes results/figures/*.png, results/compare/*.jpg, results/summary.md
"""
import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from common import RESULTS, SUBSET, slug  # noqa: E402

# Reference palette (validated categorical order; see dataviz skill references/palette.md)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
FAMILY = {"yolo": SERIES[0], "rtdetr": SERIES[1]}
POS, NEG, MID = "#257de0", "#ec4647", "#efefef"  # diverging blue <-> red
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": GRID,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def fig_ap_vs_latency(m, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for _, r in m.iterrows():
        c = FAMILY[r.family]
        ax.plot([r.forward_ms, r.end2end_ms], [r.AP, r.AP], color=c, lw=2, alpha=0.5, zorder=2)
        ax.scatter(r.forward_ms, r.AP, s=70, facecolor="white", edgecolor=c, lw=2, zorder=3)
        ax.scatter(r.end2end_ms, r.AP, s=70, color=c, edgecolor="white", lw=2, zorder=4)
        lo, hi = min(r.forward_ms, r.end2end_ms), max(r.forward_ms, r.end2end_ms)
        left = r.family == "yolo" and lo > 25  # label on the free side of the marker pair
        ax.annotate(r.model, (lo if left else hi, r.AP), xytext=(-9 if left else 9, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", fontsize=10, color=TEXT)
    ax.set_xlabel("latency per image, ms (batch 1, Apple M4 / MPS)")
    ax.set_ylabel("COCO AP@[.5:.95]")
    ax.set_title("Accuracy vs latency")
    ax.set_xlim(0, max(m.end2end_ms.max(), m.forward_ms.max()) * 1.3)
    ax.set_ylim(m.AP.min() - 3, m.AP.max() + 2)
    handles = [Line2D([], [], marker="o", ls="", color=FAMILY["yolo"], label="YOLO"),
               Line2D([], [], marker="o", ls="", color=FAMILY["rtdetr"], label="RT-DETR"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT2, label="model forward only"),
               Line2D([], [], marker="o", ls="", color=TEXT2, label="end-to-end (decode→post-process)")]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_ap_by_size(m, out):
    cols = [("AP_small", "small"), ("AP_medium", "medium"), ("AP_large", "large"), ("AP", "all")]
    x = np.arange(len(cols))
    w = 0.8 / len(m)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (_, r) in enumerate(m.iterrows()):
        ax.bar(x + (i - (len(m) - 1) / 2) * w, [r[c] for c, _ in cols], w, color=SERIES[i % len(SERIES)],
               edgecolor="white", lw=2, label=r.model)
    ax.set_xticks(x, [label for _, label in cols])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("COCO AP@[.5:.95]")
    ax.set_title("AP by object size")
    ax.legend(ncol=len(m), loc="upper left", fontsize=9, bbox_to_anchor=(0, -0.08))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_class_delta(pc, a, b, counts, out, k=12, min_gt=10):
    d = (pc[a] - pc[b]).mul(100).dropna()
    d = d[d.index.map(lambda c: counts.get(c, 0) >= min_gt)].sort_values()
    sel = pd.concat([d.head(k), d.tail(k)]).drop_duplicates()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(sel) + 1.2))
    ax.barh(sel.index, sel.values, color=[POS if v > 0 else NEG for v in sel.values], edgecolor="white", lw=1.5,
            height=0.8)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.set_xlabel(f"← {b} better   |   AP difference (points)   |   {a} better →")
    ax.set_title(f"Per-class AP: {a} − {b}", pad=20)
    ax.text(0, 1.01, f"top/bottom {k} classes with ≥{min_gt} ground-truth boxes in the subset", fontsize=9,
            color=TEXT2, transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw_panel(ax, img, boxes, color, title, names):
    ax.imshow(img)
    for b in boxes:
        x, y, w, h = b["bbox"]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=color, lw=1.5))
        label = names[b["category_id"]] + (f" {b['score']:.2f}" if "score" in b else "")
        ax.text(x, y - 2, label, fontsize=6, color="white", va="bottom",
                bbox=dict(fc=color, ec="none", pad=0.8, alpha=0.9))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def compare_images(models, a, b, conf, n, out_dir):
    gt = json.loads((SUBSET / "annotations.json").read_text())
    names = {c["id"]: c["name"] for c in gt["categories"]}
    files = {im["id"]: im["file_name"] for im in gt["images"]}
    gts = {}
    for g in gt["annotations"]:
        if not g["iscrowd"]:
            gts.setdefault(g["image_id"], []).append(g)
    dets = {}
    for mname in models:
        for d in json.loads((RESULTS / "detections" / f"{slug(mname)}.json").read_text()):
            if d["score"] >= conf:
                dets.setdefault(mname, {}).setdefault(d["image_id"], []).append(d)

    pi = pd.read_csv(RESULTS / "per_image.csv")
    pi["score"] = pi.tp - pi.fp - pi.fn
    piv = pi.pivot(index="image_id", columns="model", values="score")
    diff = (piv[a] - piv[b]).sort_values()
    picks = list(diff.tail(n).index[::-1]) + list(diff.head(n).index)  # a wins, then b wins

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    saved = []
    for rank, img_id in enumerate(picks):
        img = Image.open(SUBSET / "images" / files[img_id]).convert("RGB")
        aspect = img.width / img.height
        fig, axes = plt.subplots(1, len(models) + 1, figsize=(3.2 * aspect * (len(models) + 1) + 0.6, 3.6))
        g = gts.get(img_id, [])
        draw_panel(axes[0], img, g, "#383838", f"ground truth\n{len(g)} boxes", names)
        for ax, mname, color in zip(axes[1:], models, SERIES[1:] + SERIES[:1]):
            ds = dets.get(mname, {}).get(img_id, [])
            row = pi[(pi.model == mname) & (pi.image_id == img_id)].iloc[0]
            draw_panel(ax, img, ds, color, f"{mname}\nTP {row.tp} · FP {row.fp} · FN {row.fn}", names)
        winner = a if rank < n else b
        fig.suptitle(f"image {img_id} — {winner} does better here (conf ≥ {conf})", x=0.01, ha="left",
                     fontsize=11, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        path = out_dir / f"{'a' if rank < n else 'b'}_{img_id}.jpg"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        saved.append(path)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="RT-DETR-L")
    ap.add_argument("--b", default="YOLO26-L")
    ap.add_argument("--compare", nargs="+", default=["YOLO26-L", "YOLO11-L", "RT-DETR-L"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--n", type=int, default=3, help="disagreement images per direction")
    args = ap.parse_args()

    m = pd.read_csv(RESULTS / "metrics.csv")
    pc = pd.read_csv(RESULTS / "per_class_ap.csv", index_col="class")
    gt = json.loads((SUBSET / "annotations.json").read_text())
    cat = {c["id"]: c["name"] for c in gt["categories"]}
    counts = pd.Series([cat[a["category_id"]] for a in gt["annotations"]]).value_counts().to_dict()

    figs = RESULTS / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_ap_vs_latency(m, figs / "ap_vs_latency.png")
    fig_ap_by_size(m, figs / "ap_by_size.png")
    fig_class_delta(pc, args.a, args.b, counts, figs / "per_class_delta.png")
    compare_images(args.compare, args.a, args.b, args.conf, args.n, RESULTS / "compare")

    cols = ["model", "params_M", "GFLOPs", "forward_ms", "end2end_ms", "AP", "AP50", "AP75",
            "AP_small", "AP_medium", "AP_large", "AR100"]
    md = ["# Benchmark summary", "",
          f"COCO val2017 random subset: {len(gt['images'])} images, {len(gt['annotations'])} boxes. "
          "imgsz 640, batch 1.", "",
          m[cols].to_markdown(index=False), "",
          "![AP vs latency](figures/ap_vs_latency.png)", "", "![AP by size](figures/ap_by_size.png)", "",
          "![Per-class delta](figures/per_class_delta.png)", ""]
    (RESULTS / "summary.md").write_text("\n".join(md))
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
