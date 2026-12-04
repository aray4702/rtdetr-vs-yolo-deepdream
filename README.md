# RT-DETR vs YOLO vs DeepDream

**Benchmark a transformer detector against CNN detectors on COCO, then use DeepDream to see what each one learned.**

![DeepDream through GoogLeNet, YOLO26-L, YOLO11-L and RT-DETR-L backbones](results/deepdream/grid.jpg)
*The same image, "dreamed" through matched-depth layers of each network. YOLO's backbone amplifies the structure already in the scene. RT-DETR's backbone invents new objects (animals, clocks, people), like the ImageNet classifier GoogLeNet.*

> **Where this is going:** this benchmark is Phase 0 of a **multi-view auto-checkout kiosk** that detects, recognizes, identifies (exact SKU) and counts retail items on a tray seen by several cameras.
> See the [SOTA survey](docs/SOTA_SURVEY.md), the [system design](docs/DESIGN.md) and the [rig guide](docs/RIG.md). Phase 1 (rig + components) is in [`kiosk/`](kiosk/).

## Results at a glance

COCO val2017, random 500-image subset, imgsz 640, batch 1, Apple M4 (MPS). Full write-up: **[REPORT.md](REPORT.md)**.

| model | params (M) | AP | AP large | AR100 | forward ms | end-to-end ms |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26-N | 2.6 | 40.9 | 60.7 | 54.5 | 10.5 | 14.5 |
| YOLO26-L | 26.3 | **53.9** | 69.9 | 66.1 | 55.6 | **49.2** |
| YOLO11-L | 25.4 | 53.2 | 70.9 | 64.5 | 56.3 | 50.0 |
| RT-DETR-L | 33.0 | **53.9** | **75.3** | **71.4** | 68.2 | 72.3 |

- RT-DETR-L and YOLO26-L tie on overall AP.
- RT-DETR is better on **large objects** and **recall**. YOLO is better on medium objects and is more **precise** at a fixed confidence threshold.
- YOLO is faster on Apple Silicon. NMS barely costs anything here, so RT-DETR's NMS-free design doesn't save time.

<p>
<img src="results/figures/ap_vs_latency.png" width="49%" alt="AP vs latency">
<img src="results/figures/ap_by_size.png" width="49%" alt="AP by object size">
</p>

## Auto-checkout kiosk (Phase 1)

The [`kiosk/`](kiosk/) package is the multi-view checkout system described in [docs/DESIGN.md](docs/DESIGN.md). Every model and library in its default path is Apache-2.0 or MIT.

| module | what it does |
|---|---|
| `kiosk/rig/cameras.py` | threaded multi-camera capture (USB index, video file or RTSP), latest-frame grabbing, preview grid |
| `kiosk/rig/calibrate.py` | ChArUco board, intrinsics, tray extrinsics, coverage report → `rig/rig.yaml` |
| `kiosk/gate/stability.py` | "tray is still" trigger; empty-tray model for segmentation and lighting drift |
| `kiosk/data/enroll.py` | enrollment mode: auto-captures every pose from every camera, segments the product, reads its barcode |
| `kiosk/detect/` | RF-DETR, D-FINE and RT-DETRv2 behind one interface, batched over views |
| `kiosk/embed/backbones.py` | DINOv2 / SigLIP2 embeddings; **CoreML export for the Apple Neural Engine** |
| `kiosk/barcode/zxing.py` | EAN/UPC/DataBar/QR reading (zxing-cpp) |
| `kiosk/bench/components.py` | the Phase 1 latency gate on your machine |

```bash
python -m kiosk.bench.components            # latency gate -> results/phase1/components.md
python -m kiosk.rig.cameras --probe         # then follow docs/RIG.md to calibrate and enroll
```

Latest gate result: [results/phase1/components.md](results/phase1/components.md).

## Quick start (Phase 0 benchmark)

```bash
git clone https://github.com/aray4702/rtdetr-vs-yolo-deepdream.git
cd rtdetr-vs-yolo-deepdream
uv venv --python 3.12 && uv pip install -r requirements.txt pytest ruff
source .venv/bin/activate

python src/coco_subset.py --n 500   # COCO val2017 subset -> data/coco_val_subset  (~330 MB download)
python src/benchmark.py             # mAP, per-class AP, latency -> results/*.csv
python src/report.py                # charts + disagreement panels -> results/figures, results/compare
python src/deepdream.py             # dream grid -> results/deepdream/grid.jpg
```

Weights download into `weights/` on first use. The code runs on Apple Silicon (MPS), CUDA or CPU.
Run `pytest` to check the matching and DeepDream logic. The tests need no weights or data.

### Useful flags

```bash
python src/benchmark.py --models YOLO26-L RT-DETR-L --imgsz 640
python src/report.py --a RT-DETR-L --b YOLO11-L --n 5          # which pair to diff, how many disagreement images
python src/deepdream.py --image my.jpg --steps 30 --octaves 5   # dream your own image
python src/deepdream.py --channel 17                            # dream one channel instead of the whole layer
python src/deepdream.py --grid-only                             # rebuild the grid from saved panels
```

### Adding a model

1. Add it to `MODELS` in [src/common.py](src/common.py). Any Ultralytics `YOLO` or `RTDETR` checkpoint works.
2. For DeepDream, give its layer indices in `LAYERS` in [src/deepdream.py](src/deepdream.py).
   To see them, print the layer list with `load(name).model.model`.

## What is measured

| metric | how |
|---|---|
| AP, AP50, AP75, AP small/medium/large, AR | `pycocotools` COCOeval, conf 0.001, max_det 300 |
| `forward_ms` | median model forward time on a 640×640 tensor, synced with the device |
| `end2end_ms` | median wall time per real image: decode → preprocess → forward → post-process (including NMS where the model uses it) |
| per-image TP/FP/FN | greedy, class-aware matching at IoU ≥ 0.5 and conf 0.35, used to find images where the models disagree |

### DeepDream layer map

| depth | YOLO26-L / YOLO11-L | RT-DETR-L | GoogLeNet |
|---|---|---|---|
| stride 8 | 4 · C3k2 | 3 · HGBlock | inception3b |
| stride 16 | 6 · C3k2 | 7 · HGBlock | inception4c |
| stride 32 | 10 · C2PSA (attention) | 11 · AIFI (transformer encoder) | inception5b |
| neck P3 | 16 · C3k2 | 21 · RepC3 | n/a |

A forward hook raises an exception at the tapped layer, so each gradient step only computes the network up to that layer.

## Project layout

```text
kiosk/             multi-view auto-checkout system (Phase 1+), see table above
docs/              SOTA survey, design, rig guide
rig/               rig.example.yaml (your rig.yaml and captures are git-ignored)
src/               Phase 0 benchmark:
  common.py        model registry, paths, device helpers
  coco_subset.py   reproducible COCO val2017 subset download
  benchmark.py     COCO eval, latency, per-class / per-image stats
  report.py        figures, disagreement panels, summary.md
  deepdream.py     DeepDream engine + backbone layer map
tests/             fast tests (no weights / data needed)
results/           Phase 0 outputs; results/phase1/ = component gate (raw detections git-ignored)
REPORT.md          findings and interpretation
```

## Contributing

Issues and PRs are welcome. Some useful directions:

- running on the full 5k val set;
- CUDA/TensorRT latency numbers;
- class-targeted dreaming through the detection head;
- feeding dreamed images back into the detectors as adversarial inputs.

Please run `ruff check src tests && pytest` before opening a PR.

## Acknowledgements and citations

- **Ultralytics** ([YOLO11, YOLO26, RT-DETR implementations](https://github.com/ultralytics/ultralytics)), AGPL-3.0.
- **RT-DETR**: Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024.
- **DeepDream**: Mordvintsev, Olah & Tyka, *Inceptionism: Going Deeper into Neural Networks*, Google Research blog, 2015.
- **GoogLeNet**: Szegedy et al., *Going Deeper with Convolutions*, CVPR 2015 (torchvision weights).
- **COCO**: Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.

## License

The code in this repository is licensed under [Apache-2.0](LICENSE).

The benchmark and DeepDream scripts import [Ultralytics](https://github.com/ultralytics/ultralytics), which is a separate dependency licensed under **AGPL-3.0**. Ultralytics is not included in this repo. If you distribute or serve this code together with Ultralytics, the AGPL-3.0 terms apply to that combination. Otherwise you need an Ultralytics Enterprise license.

The images in `results/compare/` and `results/deepdream/` come from (or are derived from) COCO val2017 images. Those images are subject to the [COCO terms of use](https://cocodataset.org/#termsofuse) and the original Flickr licenses. COCO annotations are licensed CC BY 4.0. The dataset itself is not redistributed here; `coco_subset.py` downloads it from the official source.
