# Design: multi-view auto-checkout kiosk

*Status: **approved 2026-12-04** (Phase 1 in progress) · Evidence behind each choice: [SOTA_SURVEY.md](SOTA_SURVEY.md)*

## 1 · Goal

A customer puts items on a tray. Three or four fixed cameras view the tray. Within about 1 second of the tray settling, the kiosk produces a **bill**: every item **detected**, **recognized** (category), **identified** (exact SKU) and **counted**.

If the kiosk isn't sure about an item, it says so and asks for that item to be re-placed or scanned. It never guesses.

### Requirements

| | target (prototype) |
|---|---|
| Catalog | 100–200 SKUs. Architecture scales to thousands without retraining (enroll, don't retrain). |
| Basket | 1–15 items, touching, partly occluded, some stacked (≤ 2 high) |
| Rig | Apple M4 (16 GB) + 3–4 USB cameras (1 top-down + 2–3 angled at ~45°), diffuse LED light, matte tray ~50×40 cm |
| Latency | ≤ 1 s p95 from "tray stable" to bill; camera preview ≥ 15 fps |
| Accuracy | **≥ 99% item accuracy on baskets that need no help**, with the intervention rate reported alongside. Exact targets are set after Phase 2 measurements. |
| License | everything shipped is Apache/MIT-compatible; **training data is our own captures only** |
| Privacy | cameras cropped to the tray; no faces stored; images kept only with explicit opt-in |

### Key metrics

- **cAcc**: the fraction of baskets that are exactly right. This is the headline number.
- **Intervention rate**: the fraction of baskets that ask for help.
- **Error rate among baskets that didn't ask for help**: a silent error means a wrong charge, so this one matters most.
- **Item-level precision and recall**, plus RPC's **ACD, mCCD and mCIoU**.

## 2 · Approach in one paragraph

On each view we run a **class-agnostic item detector and segmenter** (an Apache DETR, fine-tuned on our captures). Each crop is turned into a **fine-tuned DINOv2 embedding** and matched against an **enrolled gallery** of every SKU, seen from every camera in many poses. Detections of the same physical item are **associated across views** using tray calibration, mask geometry and appearance. For each item we **fuse the evidence**: retrieval scores from every view, plus a **barcode decoded from whichever view can see it**. Finally, a **calibrated decision step** either commits each item to the bill or asks for help.

## 3 · Architecture

```mermaid
flowchart LR
  subgraph Rig
    C[3-4 USB cams<br/>locked exposure/focus] --> G[Grabber<br/>latest frame per cam]
  end
  G --> M[Motion and hand gate<br/>trigger when stable]
  M -->|stable| D[Per-view item detector + masks<br/>batched over views]
  D --> E[Crop embeddings<br/>fine-tuned DINOv2]
  D --> B[Barcode reader<br/>zxing-cpp on crops]
  D --> X[Cross-view association<br/>tray calibration + epipolar + appearance]
  E --> X
  X --> F[Per-item evidence fusion<br/>retrieval scores x views + barcode]
  B --> F
  F --> Q[Decision + open-set rejection<br/>commit / ask to re-place / ask to scan]
  Q --> UI[Bill UI + overlay per camera]
  Gal[(SKU gallery<br/>embeddings per SKU x view x pose)] --> F
  Enr[Enrollment mode<br/>same rig] --> Gal
```

### 3.1 Rig and capture

- **Cameras:** 3–4 UVC USB cameras in MJPEG at 1080p. Exposure, white balance and focus are **locked** after calibration, because auto-exposure drift destroys embeddings.
  - 1 top-down, plus 2–3 on the sides at about 45°, placed so every tray location is seen by at least 2 cameras.
  - **Watch USB bandwidth:** use separate controllers or hubs, or drop to 720p for the side cameras.
- **Lighting:** diffuse LED panel(s), with no direct glare on shiny packaging. A cross-polarizing filter on the top camera is an optional later improvement.
- **Tray:** matte, single-colour (mid-gray), with a fiducial ChArUco pattern on the border. The pattern gives continuous calibration checks and lets the kiosk detect if a camera gets bumped.
- **Grabber:** one thread per camera keeps the latest frame. The scene is static at decision time, so no hardware sync is needed; we take each camera's frame after the stability trigger.

### 3.2 Stability gate

- **Motion:** frame differencing against a running average on downscaled frames. "Stable" means motion stays below a threshold for about 300 ms in every view.
- **Hands:** a check for hands or arms over the tray. The class-agnostic detector can carry a "hand" class, or we use MediaPipe Hands (Apache-2.0). We don't trigger while a hand is present.
- **Empty-tray background model** per camera, refreshed whenever the tray is empty. It drives quick "new item" detection and **lighting-drift alarms**.

### 3.3 Per-view detection and segmentation

- **Model:** one class-agnostic "item" class, plus "hand". Candidates: RF-DETR-S (segmentation variant), DEIM-D-FINE-S and RT-DETRv2-S, all Apache-2.0. One batched forward pass per decision, with batch size = number of cameras.
- **Masks:** these give clean crops for embedding, contact points for geometry, and silhouettes for the visual hull. If the chosen detector has no mask head, use SAM 2 with box prompts (Apache-2.0).
- **Training data** comes from **synthetic copy-paste**. Segmented enrollment crops (3.8) are pasted onto empty-tray backgrounds for each camera, with realistic occlusion, stacking, shadows and lighting jitter. That is then mixed with a few hundred hand-labelled real baskets.

### 3.4 Embeddings and the SKU gallery

- **Backbone:** DINOv2-S/14 (Apache-2.0), with DINOv2-B as the accuracy option. It is fine-tuned with ArcFace or SupCon on enrollment crops so that look-alikes separate. The output is L2-normalized 384- or 768-dimensional vectors.
- **Gallery:** each SKU has about 15 poses × 4 cameras = **~60 reference embeddings**. It is stored as a matrix; 200 SKUs × 60 is only 12k vectors, so a single matrix product is enough and FAISS isn't needed until thousands of SKUs.
- **Per-crop score:** for each SKU, the max cosine similarity over that SKU's references. We keep the top-5.

### 3.5 Barcode and text cues

- zxing-cpp (Apache-2.0) runs on each crop, upscaled where needed, for EAN/UPC, DataBar and QR codes.
- **A decode that maps to a gallery SKU is treated as near-definitive.** If it contradicts the visual top-1, the item is flagged; this is also a fraud signal.
- OCR of size and flavour text for look-alike groups is a Phase 4 option.

### 3.6 Cross-view association: the item count

This is the multi-view core. Without it, the same item seen by four cameras would be billed four times.

1. **Calibration:** each camera gets K, distortion and its pose relative to the tray from a ChArUco board (OpenCV).
2. **Contact footprint:** each mask's bottom contact points are projected through the camera's tray homography to give a **footprint polygon** on the tray plane. The top camera's mask *is* the footprint directly.
3. **Pairwise affinity** between detections in different views combines:
   - footprint IoU / centre distance on the tray;
   - an epipolar check that the mask centroids are consistent;
   - embedding cosine similarity;
   - top-5 SKU agreement.
4. **Clustering:** greedy agglomerative clustering by affinity, with the constraint that each cluster holds **at most one detection per view**. Detections left unassigned become single-view items.
5. **Stacks and occlusion (Phase 4):** a **visual hull** is carved from all views' masks on a voxel grid of about 5 mm. Connected 3D components give the item count even when items are stacked, and they also detect a cluster that actually covers two items.

### 3.7 Evidence fusion and decision

- **Per item (cluster):**
  - The fused SKU score is Σ over views of wᵥ · log p(SKU | cropᵥ). Here p comes from a temperature-scaled softmax over similarities, and the weight wᵥ grows with crop size and visible-mask fraction and shrinks with blur.
  - A barcode overrides the fused score.
- **Calibration:** the temperature and thresholds are fitted on a held-out set of real baskets, so that the reported confidence ≈ the actual probability of being correct.
- **Decision for each item:**
  - **commit** when p(top-1) ≥ τ and the margin over top-2 ≥ m;
  - **ask to re-place** when the item is occluded or visible in only one view at low confidence;
  - **ask to scan** for unknown or look-alike items.
  - τ and m are chosen on the curve of **error rate vs intervention rate**. That's a business decision, so the report shows the curve.
- **Open set:** an item whose best similarity is below the known-SKU distribution becomes "unknown item", which is never billed silently.

### 3.8 Enrollment mode, which builds the dataset

- The same rig in a guided UI:
  1. Place a single SKU.
  2. The kiosk captures all cameras.
  3. The UI prompts "rotate/flip" for about 15 poses (sides, top and bottom, barcode side).
  4. The SKU barcode is scanned once to label everything.
- **Automatic segmentation** by background subtraction against the empty tray, refined with SAM 2, gives crops plus masks with no manual labelling.
- At roughly 1 minute per SKU, **200 SKUs ≈ 3–4 hours** of capture. This produces the gallery, the embedding fine-tuning data, and the copy-paste source for detector training.
- **Real-basket capture:** a "label this basket" mode where the operator confirms the bill. It builds the evaluation set and the active-learning pool.

### 3.9 Outputs

- **Bill:** a list of `{sku, name, qty, confidence, evidence: [views, barcode?]}`, plus items that need help.
- **Overlay** per camera: masks coloured by item ID with the SKU name. A unified **tray map** shows the footprints.
- **Audit log** (opt-in): decisions and confidences. Images are stored only when opt-in is enabled, for model improvement.

## 4 · Latency budget (M4, 4 cameras, one decision)

| stage | budget | basis |
|---|---:|---|
| stability wait | ~300 ms | by design |
| detection + masks, batch 4 at 640 | ≤ 250 ms | **Phase 1 gate.** RT-DETR-L takes 68 ms per image on MPS; S models are about ¼ of the compute |
| embeddings, ≤ 60 crops at 224, DINOv2-S | ≤ 150 ms | Phase 1 gate |
| barcode decode on crops (CPU, parallel) | ≤ 100 ms | runs concurrently with the embeddings |
| association + fusion + decision | ≤ 20 ms | NumPy, small n |
| **"stable" → bill** | **≤ ~0.8 s** | |

**Fallbacks, in order:**

1. CoreML on the Neural Engine.
2. Run the top-down camera first and side views only for items that are ambiguous or occluded.
3. Smaller input sizes.
4. Pipeline embeddings with the barcode decode.

### Measured on M4 (Phase 1, 2026-12-04)

Full table: [results/phase1/components.md](../results/phase1/components.md).

| | measured p95 | note |
|---|---:|---|
| detection, 4 views at 1080p | RF-DETR-N 133 · D-FINE-N 168 · D-FINE-S 195 · RF-DETR-S 199 · RT-DETRv2-R18 246 · RF-DETR-Seg-S 259 · D-FINE-M 320 ms | PyTorch MPS, pre- and post-processing included |
| embeddings, 60 crops at 224 | DINOv2-S **317 ms on CoreML / Neural Engine**, 510 ms on MPS; DINOv2-B 744 ms (CoreML); SigLIP2-B 1256 ms (MPS) | DINOv2 on MPS runs at ~5× below the GPU's peak; CoreML fp16 matches PyTorch (cosine ≥ 0.9996) |
| barcode, 60 crops / one 1080p frame | 101 / 15 ms | one CPU thread, overlaps the GPU and Neural Engine work |
| **end to end, worst case (15 items × 4 views)** | **770–957 ms** for every detector paired with DINOv2-S on CoreML | **gate passed**; the per-stage 150 ms embedding allocation is not met, but the 1 s total is |

The final detector is chosen on **accuracy on our own enrolled data** in Phase 2. The candidates are RF-DETR-N, D-FINE-S, and RF-DETR-Seg-S if masks are needed. The embedder is DINOv2-S (CoreML). DINOv2-B and SigLIP2-B exceed the budget in the worst case, so they come back only if look-alike accuracy needs them, combined with fewer crops (for example by caching embeddings of items that haven't moved).

## 5 · Evaluation plan

| level | data | metrics |
|---|---|---|
| detection | real baskets (labelled), synthetic validation set | AP (1 class), recall on occluded items |
| SKU identification | held-out poses of enrolled SKUs; **20 held-out SKUs** for open-set testing | top-1/top-5, look-alike confusion matrix, AUROC for unknown items |
| **basket (end to end)** | **≥ 300 real baskets** (1–15 items), several lighting and placement conditions | **cAcc, error rate vs intervention rate**, item precision/recall, ACD, mCCD, mCIoU |
| ablations | same baskets | top-only vs multi-view; with/without barcode; with/without fine-tuning; with/without visual hull |
| external benchmark (research only) | RPC (non-commercial terms); D2S (CC BY-NC-SA) | cAcc and mCIoU vs published methods; **not used to train shippable weights** |
| runtime | live rig | stable→bill p50/p95, preview fps, memory |

The `benchmark.py` and `report.py` patterns from Phase 0 extend to every level.

## 6 · Roadmap and gates

| phase | deliverable | gate |
|---|---|---|
| **0 ✅** | detector benchmark (RT-DETR vs YOLO), report tooling | done |
| **1 · Rig + components** (~1–2 weeks) · *software done, latency gate passed; rig hardware and enrollment pending* | rig build; calibration tool; enrollment mode; capture 100–200 SKUs. Detector and embedding candidates benchmarked on M4 (MPS/CoreML): latency + accuracy on our crops | a detector + embedding pair fits the budget; zero-shot DINOv2 baseline measured |
| **2 · Single → multi-view** (~2 weeks) | copy-paste training; fine-tuned embeddings; cross-view association; fusion + decision; 300 real labelled baskets | **cAcc and error-vs-intervention curve reported**; multi-view gain over top-only quantified |
| **3 · Kiosk app** (~1–2 weeks) | stability gate, live overlay, bill UI, enrollment and labelling UIs, audit log | ≤ 1 s p95 end to end; first operator test session |
| **4 · Hardening** | visual hull for stacks; OCR for look-alikes; active learning from interventions; Jetson/TensorRT port; scale to 1k+ SKUs with FAISS | as needed |

### Proposed code layout

```text
kiosk/                     # new package; the Phase 0 benchmark scripts stay in src/
  rig/       cameras.py (UVC grab, locked exposure), calibrate.py (ChArUco), rig.yaml
  gate/      stability.py, hands.py
  detect/    base.py, rfdetr.py, deim.py, rtdetr.py, backends/ (mps, coreml, onnx)
  embed/     dinov2.py, train_metric.py (ArcFace/SupCon), gallery.py
  barcode/   zxing.py
  fuse/      geometry.py (homography, epipolar, visual hull), associate.py, decide.py
  data/      enroll.py, copy_paste.py, baskets.py (labelling), rpc.py (benchmark only)
  eval/      checkout_metrics.py (cAcc, ACD, mCCD, mCIoU), curves.py
  app/       ui.py (bill + overlays), run.py
tests/
docs/
```

## 7 · Legal, licensing and privacy checklist

- **Patents:** granted US patents cover multi-camera checkout terminals and cross-view item association (see the survey, §5). **Get a freedom-to-operate review by patent counsel before any commercial deployment.**
- **Datasets:** RPC and D2S are non-commercial and used only for benchmarking. Shippable weights are trained only on our own captures.
- **Model licenses:** the default stack is Apache/MIT (RF-DETR S/M, DEIM, RT-DETR, DINOv2, SAM 2, zxing-cpp, OpenCV). DINOv3 and SAM 3 (custom Meta licenses), RF-DETR XL/2XL (PML), Ultralytics (AGPL) and YOLO-World (GPL) are **excluded by default**.
- **Product imagery:** packaging artwork and logos belong to their brands. Keep enrollment images in a private store; the public repo ships code and synthetic or self-shot demo assets only.
- **Privacy:** crop camera views to the tray region, avoid capturing customers' faces, keep no images by default, and post signage where required.
- **Public repo hygiene:** the public repository describes a **generic retail auto-checkout kiosk** and names no retailer or partner.

## 8 · Decisions

| question | decision (2026-12-04) |
|---|---|
| Item types | **Packaged goods only.** Produce and bulk items are out of scope, so no scale is needed for weighing. |
| Barcodes | **Allowed.** A barcode decoded in any view is near-definitive evidence (§3.5). |
| Extra sensors | **None for now:** USB RGB cameras only. Depth camera and tray scale are possible Phase 4 additions. |
| Prototype catalog | 100–200 packaged SKUs, captured with enrollment mode in Phase 1 |
| Repository | keep the current name for now |
