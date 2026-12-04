# State of the art: multi-view product recognition for retail auto-checkout

*Survey date: 2026-12-04.*

**Scope:**

- a self-checkout kiosk where items are placed on a tray and seen by 3–4 fixed cameras;
- **detect** every item, **recognize** it (product category), **identify** it (exact SKU), and **count** it;
- a prototype catalog of 100–200 SKUs;
- runs on an Apple M4;
- code is Apache-2.0, intended for commercial use.

Numbers are **as reported by their authors or vendor** unless marked *measured here*. Licenses were read from each repository's LICENSE file on the survey date.

**Key:** ✅ Apache/MIT · ⚠️ custom, copyleft or unverified, so needs review · ❌ non-commercial.

---

## 1 · How the field frames automatic checkout (ACO)

| framing | idea | fit for a kiosk |
|---|---|---|
| **Closed-set detector** (one class per SKU) | train a detector with N SKU classes | simple, but **every new or changed SKU needs retraining**. Catalogs change weekly. |
| **Detect, then retrieve** | class-agnostic "item" detector, then an embedding model matches each crop against a reference gallery per SKU | **adding a SKU means enrolling images, not retraining**; the field has moved here ([Cat2Real 2026](https://arxiv.org/pdf/2607.09888), [width.ai 2026](https://www.width.ai/post/product-recognition)) |
| **Detection → tracking → counting** (video) | single camera; count items as they cross a region | AI City Challenge Track 4; built for scan-lane video, not a static tray |
| **Multi-view fusion** | associate the same item across cameras; fuse evidence; resolve occlusion and stacking | what a kiosk needs; mostly described in **patents**, not open papers (§5) |

## 2 · Benchmarks and datasets

| dataset | what | size | license |
|---|---|---|---|
| **RPC** (Retail Product Checkout) | single-product exemplars + top-down multi-item checkout images, with shopping-list labels | 200 SKUs, 53,739 exemplars, 30,000 checkout images, 367,935 instances | ❌ third-party mirror says CC BY-NC-SA 4.0; no license on the official repo, so **treat as non-commercial** |
| **MVTec D2S** | top-down supermarket items on a tray, instance masks | 60 categories | ❌ CC BY-NC-SA 4.0 (confirmed by MVTec) |
| **AI City Challenge, Track 4 (ARC)** | synthetic training renders of 3D-scanned products + real checkout videos | 116 products | ⚠️ challenge terms |
| **RP2K, SKU-110K, Products-10K** | shelf images, fine-grained classification and retrieval | 2k+ SKUs | ⚠️ / ❌ research terms; shelf domain, not a tray |
| **Our own enrollment captures** | every SKU photographed on our kiosk from every camera | 100–200 SKUs to start | ✅ ours, the **only data we can ship a commercial model on** |

**RPC metrics, which we adopt:**

- **cAcc**: checkout accuracy, the fraction of baskets where *every* SKU count is exactly right;
- **ACD / mCCD**: count error per basket and per class;
- **mCIoU**: class-wise IoU of the predicted and true shopping lists.

cAcc is the number that matters commercially, because a single wrong item means a wrong bill.

**Reported results:**

- RPC's main difficulty is the **exemplar-to-checkout domain gap**: models are trained on isolated products and tested on cluttered trays. DPSNet tackled it with iterative knowledge distillation.
- SKU-Patch (2023) evaluates on RPC with 20, 50 and 100 *unseen* categories, and reports smaller drops than DPSNet, Rotated Faster R-CNN and CLCNet as the task gets harder.
- On AI City Track 4, team-reported F1 is about 0.44–0.48 for 2022 (DeepACO, region-based YOLOv5 + DeepSORT) and 0.66 for 2023 (adaptive RoI). Those are hard, single-camera video tasks with synthetic-only training.
- Single-view YOLO-based self-checkout papers report about 98% mAP50 in controlled setups, and name **occlusion and stacking** as the remaining failure modes. That is exactly what multiple views address.

## 3 · Building blocks

### 3.1 Item detection and segmentation, per view

| model | role | license |
|---|---|---|
| RF-DETR N/S/M (+ segmentation variant) | real-time DETR; fine-tune as a 1-class "item" detector | ✅ Apache-2.0 (XL/2XL ⚠️ PML) |
| DEIM-D-FINE / D-FINE S/M | real-time DETR | ✅ Apache-2.0 |
| RT-DETR / v2 / v4 (official) | real-time DETR | ✅ Apache-2.0 |
| SAM 2 | refines masks from box prompts | ✅ Apache-2.0 |
| SAM 3 | text- or exemplar-prompted segmentation | ⚠️ Meta "SAM License" (custom; royalty-free with conditions) |
| Grounding DINO | open-vocabulary detector, for bootstrapping labels | ✅ Apache-2.0 |
| YOLO-World | open-vocabulary detector | ❌ for us: GPL-3.0 |
| YOLO26 / Ultralytics | detector | ⚠️ AGPL-3.0 |

Section 1 of the earlier benchmark covers COCO accuracy and latency: RF-DETR leads the accuracy/latency curve, DEIM is close behind, and RT-DETR-L takes *68 ms per image on M4 MPS, measured here*. A kiosk's items are large, close and on a plain background, so an **S-size model at 512–640 px** should be plenty.

### 3.2 SKU identification by embedding retrieval

| model | notes | license |
|---|---|---|
| **DINOv2** S/B | strong general visual features; the usual retail retrieval baseline | ✅ Apache-2.0 |
| DINOv3 | newer and stronger features | ⚠️ Meta "DINOv3 License" (custom) |
| CLIP (OpenAI) | image–text embeddings | ✅ MIT |
| SigLIP / SigLIP2 (big_vision) | image–text embeddings | ✅ Apache-2.0 |
| OpenCLIP | many checkpoints | ⚠️ repo license unassigned; weights trained on LAION, so check data provenance |
| FAISS | nearest-neighbour index | ✅ MIT |

Important finding: off-the-shelf DINOv2/DINOv3 embeddings **perform poorly on fine-grained retail SKUs without domain adaptation** ([Cat2Real 2026](https://arxiv.org/pdf/2607.09888)). Look-alikes (same brand, different flavour or size) are the hard cases. The standard fix is **metric-learning fine-tuning** (ArcFace or SupCon) on our own enrollment images, combined with a gallery that holds **several views and poses per SKU**. Practical pipelines accept a match only when it clears **both a similarity threshold and a margin over the runner-up**, for example [skuscope](https://github.com/escudero/skuscope). That gives open-set rejection: an item that matches nothing well is flagged instead of guessed.

### 3.3 Barcode and text cues

| library | license |
|---|---|
| **zxing-cpp** (1D/2D barcodes, Python bindings) | ✅ Apache-2.0 |
| pyzbar / zbar | MIT wrapper around ⚠️ LGPL-2.1 zbar |

When any camera can read an item's barcode, the barcode gives the SKU with near-certainty. More cameras make it more likely that *some* view sees the barcode. That turns multi-view from "more evidence" into "**often a definitive answer**", and it settles look-alikes that pixels alone can't.

### 3.4 Multi-view geometry

Fixed cameras can be calibrated to the tray with a ChArUco board using OpenCV (✅ Apache-2.0). Once calibrated, every pixel ray is known in tray coordinates. That allows:

- **contact-point projection**: an item's bottom edge lies on the tray plane z = 0, so a homography maps it from each view;
- **epipolar consistency** between views;
- **visual-hull carving** from masks, which gives each item's 3D extent and separates stacked items.

The same late-fusion association used in multi-view pedestrian work (geometry plus appearance, at most one detection per view) applies directly.

## 4 · Real-time considerations

A kiosk is **event-driven, not video-rate**. Recognition only has to run once the tray contents are *stable* (no motion, no hands), and the result should appear about 0.5–1 s later. Live camera previews run at video rate, but they're cheap.

This also relaxes camera synchronization: a static scene means frames don't need hardware sync. And the compute per decision is a handful of images, not 60 frames per second.

## 5 · Commercial landscape and IP

- **Commercial multi-camera kiosks exist** that recognize trays of items at once. Their methods are proprietary.
- **Granted US patents** cover multi-camera checkout terminals. They include ones that use three cameras for depth to resolve occlusion, 3D mapping of the scan zone, and **associating items across views**. Examples: *Vision-based frictionless self-checkouts for small baskets* (several continuations) and *Multiview association of multiple items for item recognition*.
- **A freedom-to-operate review by patent counsel is needed before commercial deployment.** This survey is not legal advice.

## 6 · What this means for the design

1. **Detect, then retrieve, not a closed-set SKU detector.** A class-agnostic item detector plus embedding retrieval against an enrolled gallery means new SKUs need no retraining.
2. **Train only on data we own.** RPC and D2S are non-commercial, so they serve benchmarking only. The kiosk itself doubles as the **enrollment station** that builds the gallery and the training set.
3. **Fine-tune embeddings on our SKUs.** Off-the-shelf foundation features aren't enough for look-alike products. DINOv2 is the license-clean backbone.
4. **Use multi-view for three things:**
   - occlusion and stacking, via geometric association and a visual hull;
   - evidence fusion across views;
   - **barcode capture from any view** as a definitive answer.
5. **Optimize basket accuracy (cAcc) at a fixed human-intervention rate.** The system must know when it doesn't know, and ask for a scan instead of guessing.
6. **Legal checks before commercial use:**
   - patent freedom-to-operate review;
   - dataset terms;
   - DINOv3 and SAM 3 licenses (custom terms).

## Sources

- Detect-then-retrieve and open-set retrieval:
  - [Cat2Real: Bridging the Catalog-to-Real Gap (2026)](https://arxiv.org/pdf/2607.09888)
  - [width.ai: AI product recognition in 2026](https://www.width.ai/post/product-recognition)
  - [skuscope](https://github.com/escudero/skuscope)
  - [sku-vision-pipeline](https://github.com/Sanket758/sku-vision-pipeline)
  - [Zero-shot fine-grained retail discrimination (MIMEX)](https://arxiv.org/html/2409.14963v1)
  - [Domain invariant hierarchical embedding for grocery products](https://arxiv.org/pdf/1902.00760)
- Checkout datasets and methods:
  - [RPC](https://arxiv.org/pdf/1901.07249)
  - [RPC (SCIS 2022)](https://link.springer.com/content/pdf/10.1007/s11432-022-3513-y.pdf)
  - [RPC mirror with license note](https://platform.ultralytics.com/fatih/datasets/rpc-retail-checkout)
  - [RPC on Kaggle](https://www.kaggle.com/datasets/diyer22/retail-product-checkout-dataset)
  - [SKU-Patch](https://arxiv.org/pdf/2311.04645)
  - [RP2K](https://arxiv.org/pdf/2006.12634)
  - [MVTec D2S](https://www.mvtec.com/company/research/datasets/mvtec-d2s)
  - [D2S paper](https://arxiv.org/pdf/1804.08292v2.pdf)
- AI City Challenge Track 4:
  - [6th AI City Challenge](https://arxiv.org/pdf/2204.10380)
  - [DeepACO](https://openaccess.thecvf.com/content/CVPR2022W/AICity/papers/Pham_DeepACO_A_Robust_Deep_Learning-Based_Automatic_Checkout_System_CVPRW_2022_paper.pdf)
  - [Region-based approach](https://openaccess.thecvf.com/content/CVPR2022W/AICity/papers/Shoman_A_Region-Based_Deep_Learning_Approach_to_Automated_Retail_Checkout_CVPRW_2022_paper.pdf)
  - [PersonGONE](https://mlanthology.org/cvprw/2022/bartl2022cvprw-persongone/)
  - [Adaptive RoI (2023)](https://openaccess.thecvf.com/content/CVPR2023W/AICity/papers/Dhonde_Adaptive_RoI_With_Pretrained_Models_for_Automated_Retail_Checkout_CVPRW_2023_paper.pdf)
- Single-view self-checkout and multi-camera retail:
  - [Improved YOLOv10 self-checkout](https://www.researchgate.net/publication/384825846_Enhanced_Self-Checkout_System_for_Retail_Based_on_Improved_YOLOv10)
  - [Multi-camera product recognition for inventory](https://ieeexplore.ieee.org/document/10049880/)
- Patents:
  - [Vision-based frictionless self-checkouts for small baskets (11134798)](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11134798)
  - [11375827](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11375827)
  - [11944215](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11944215)
  - [12532976](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12532976)
  - [Multi-item product recognition for checkouts](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12380478)
  - [Multiview association of multiple items for item recognition](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12639907)
- Detectors:
  - [RF-DETR](https://github.com/roboflow/rf-detr)
  - [DEIM](https://github.com/Intellindust-AI-Lab/DEIM)
  - [D-FINE](https://arxiv.org/pdf/2410.13842)
  - [RT-DETR](https://github.com/lyuwenyu/RT-DETR)
  - [YOLO26](https://arxiv.org/pdf/2606.03748)
  - [JetBrains: best object detection models 2026](https://blog.jetbrains.com/pycharm/2026/07/best-object-detection-models-for-machine-learning-in-2026/)
- Licenses were read from the GitHub repositories of:
  - DINOv2, DINOv3, SAM 2, SAM 3;
  - Grounding DINO, big_vision, CLIP, OpenCLIP, YOLO-World;
  - zxing-cpp, pyzbar, zbar, FAISS, OpenCV.
