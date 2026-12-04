# RT-DETR vs YOLO vs DeepDream: findings

*Run on 2026-12-04 · Apple M4 (16 GB), PyTorch 2.15 MPS, Ultralytics 8.4.227 · COCO val2017, random 500-image subset (seed 0), 3,824 boxes · imgsz 640, batch 1*

## TL;DR

- **Accuracy is a tie.** RT-DETR-L and YOLO26-L both reach **53.9 AP**. YOLO11-L gets 53.2. With 500 images, differences under about 1 AP are noise.
- **They make different kinds of errors.** RT-DETR is clearly better on **large objects** (+5.4 AP over YOLO26-L) and has much higher **recall** (AR100 71.4 vs 66.1). YOLO is slightly better on medium objects and is far more **precise at a fixed threshold**.
- **YOLO is faster on this Mac.** RT-DETR-L's forward pass is **~22% slower** (68 vs 56 ms) and its end-to-end time is **~47% slower** (72 vs 49 ms). NMS-free decoding doesn't help RT-DETR here: YOLO11, which needs NMS, is within 1 ms of NMS-free YOLO26 end to end.
- **DeepDream shows the backbones learned different things.** YOLO's backbone exaggerates the *structure already in the scene*. RT-DETR's backbone *hallucinates new objects* (animals, clocks, people, a teddy bear), much like the ImageNet-trained GoogLeNet does.

## 1 · Detection benchmark

| model | params (M) | GFLOPs | forward ms | end-to-end ms | AP | AP50 | AP75 | AP small | AP medium | AP large | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26-N | 2.6 | 6.2 | 10.5 | 14.5 | 40.9 | 57.9 | 43.9 | 18.8 | 47.7 | 60.7 | 54.5 |
| YOLO26-L | 26.3 | 94.2 | 55.6 | **49.2** | **53.9** | **72.4** | **57.4** | **37.1** | **61.9** | 69.9 | 66.1 |
| YOLO11-L | 25.4 | 87.9 | 56.3 | 50.0 | 53.2 | 70.8 | 56.6 | 36.0 | 61.7 | 70.9 | 64.5 |
| RT-DETR-L | 33.0 | 110.2 | 68.2 | 72.3 | **53.9** | **72.4** | 57.1 | 36.4 | 59.7 | **75.3** | **71.4** |

![Accuracy vs latency](results/figures/ap_vs_latency.png)

**About the latency numbers.** `forward ms` is the model alone on a square 640×640 tensor. `end-to-end ms` is the median over real images and includes JPEG decode, preprocessing and post-processing.

For the YOLO models, end-to-end time is *lower* than forward time. In predict mode Ultralytics letterboxes YOLO inputs to a rectangle (typically 640×480 on COCO), but RT-DETR always gets a full 640×640 square. Part of the 23 ms end-to-end gap therefore comes from processing about 33% more pixels, not from the architecture. The forward column is the like-for-like comparison.

### Object size

![AP by size](results/figures/ap_by_size.png)

The size pattern matches the architectures. RT-DETR's AIFI layer applies **global self-attention** on the stride-32 feature map, so every location sees the whole image. That helps with large objects and with context. YOLO's convolutional neck is better at **medium** objects and about equal on small ones.

### Precision vs recall at a fixed threshold (conf ≥ 0.35, IoU ≥ 0.5)

| model | TP | FP | FN | precision | recall |
|---|---:|---:|---:|---:|---:|
| YOLO26-N | 1679 | 301 | 2099 | 0.85 | 0.44 |
| YOLO26-L | 2339 | 517 | 1439 | 0.82 | 0.62 |
| YOLO11-L | 2256 | 462 | 1522 | 0.83 | 0.60 |
| RT-DETR-L | 2706 | 1561 | 1072 | 0.63 | **0.72** |

The two families' confidence scores are on **different scales**. A single shared threshold makes RT-DETR look noisy and makes YOLO look like it misses objects. For deployment, choose a threshold for each model, for example the one that maximizes F1 on a validation set. AP is threshold-free, so it isn't affected.

Many of RT-DETR's "false positives" aren't really errors. They come from how COCO is annotated:

![RT-DETR wins: crowded chairs](results/compare/a_444142.jpg)
*RT-DETR finds 12 of the 13 chairs in the dim background. The YOLO models find 2–4.*

![YOLO wins: carrots](results/compare/b_34257.jpg)
*COCO labels the carrot pile as one box. RT-DETR boxes the individual carrots, and the matcher counts every one of them as a false positive.*

More examples are in [results/compare/](results/compare/). Files starting `a_` are images where RT-DETR-L does better, and `b_` are images where YOLO26-L does better.

### Per class

![Per-class AP delta](results/figures/per_class_delta.png)

On this subset, RT-DETR is ahead on **tabletop and food** classes (hot dog, wine glass, banana, spoon, orange). YOLO is ahead on **sports equipment and furniture** (tennis racket, sports ball, chair, clock). Many classes have only 10–40 boxes in 500 images, so treat these as hypotheses to check on the full 5k val set.

## 2 · DeepDream through the detectors

Classic DeepDream maximizes the L2 norm of one layer's activations using multi-octave gradient ascent with jitter. Here it runs at matched depths in every model. The settings were the same for all models: 4 octaves, 20 steps, step size 0.02 on a gradient normalized by its mean absolute value, and the same seed. GoogLeNet, the original DeepDream network trained for ImageNet classification, is the reference row.

![DeepDream grid](results/deepdream/grid.jpg)

Each depth tells a different story:

| depth | GoogLeNet (ref) | YOLO26-L / YOLO11-L | RT-DETR-L |
|---|---|---|---|
| stride 8 | psychedelic eye/spiral texture | swirling ridges that follow edges; the room's layout survives | dense eyes and blobs that look like objects, very close to GoogLeNet |
| stride 16 | the classic dog faces and arched architecture | *reinforces objects that are already there*: chairs, windows, bottles, flowers | *invents new objects*: a teddy bear, horses or giraffes, clocks, a person with a racket |
| stride 32 | busy, low-structure texture | vases and bottles, meshy texture | furniture-like repetition across the room |
| neck P3 | n/a | mostly sharper edges; YOLO11 adds people at the table | broccoli and plant texture everywhere |

**Interpretation.** RT-DETR's HGNetv2 backbone behaves like an image **classifier** backbone. Its mid-level features are strongly tuned to *what object this is*, so gradient ascent paints whole COCO/ImageNet objects into the scene. YOLO's backbone behaves more like a **localization** backbone: its features encode *where edges and shapes are*, so dreaming amplifies the existing geometry instead of inventing content.

One likely cause is pretraining. RT-DETR's backbone starts from ImageNet classification weights, while Ultralytics YOLO models are usually trained on COCO detection end to end. Check this against the papers before relying on it. YOLO26 and YOLO11 dream almost identically, which fits their nearly identical backbones.

This matches the benchmark: an object-centric backbone combined with global attention helps on large, context-dependent objects and on recall. It hurts slightly where precise local shape matters (medium objects, thin sports equipment).

## Caveats

- The subset has 500 images. Overall AP is stable to about ±1. Per-class AP is noisy.
- Latency is on MPS with PyTorch at batch 1. CUDA with TensorRT, where RT-DETR's NMS-free design was designed to pay off, can rank the models differently.
- The objective is mean squared activation over the whole layer. Activation scales differ between networks, but because the gradient is normalized, every model takes the same size step in pixel space.

## Next experiments

1. **Full 5k val + per-model F1-optimal thresholds** (`coco_subset.py --n 5000`). This gives firm per-class conclusions and a fair precision/recall comparison.
2. **Equal letterboxing**: run YOLO at a square 640×640 so end-to-end latency compares like for like.
3. **Class-targeted dreaming**: maximize a single detection class score (for example "dog") through the full detector head to see what each model thinks a dog is.
4. **DeepDream as an adversarial test**: feed dreamed images back into all the detectors and measure how detections drift as dream strength increases.
5. **RT-DETR-X vs YOLO26-X**: does the gap on large objects persist at larger scale?

## Reproduce

```bash
python src/coco_subset.py --n 500 && python src/benchmark.py && python src/report.py && python src/deepdream.py
```
