"""DeepDream through detector backbones: what features did YOLO vs RT-DETR learn?

Classic DeepDream (multi-octave gradient ascent on the L2 norm of a layer's activations,
with random jitter) applied to matched-depth layers of each model, plus GoogLeNet
(ImageNet classifier, the original DeepDream network) as a reference row.

    python src/deepdream.py                      # default image from the COCO subset
    python src/deepdream.py --image my.jpg --steps 30 --octaves 5
    python src/deepdream.py --channel 17         # dream a single channel instead of the whole layer

Outputs results/deepdream/<model>_<layer>.jpg and results/deepdream/grid.jpg
"""
import argparse
import random

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, SUBSET, device, load, slug  # noqa: E402

# Matched depths. Index = position in the Ultralytics layer list (see `model.model.model`).
#   YOLO26/11-L : 4=C3k2@s8, 6=C3k2@s16, 10=C2PSA (attention)@s32, 16=neck P3 output
#   RT-DETR-L   : 3=HGBlock@s8, 7=HGBlock@s16, 11=AIFI (transformer encoder)@s32, 21=neck P3 output (RepC3)
DEPTHS = ["stride 8", "stride 16", "stride 32", "neck P3"]
LAYERS = {
    "GoogLeNet (ref)": ["inception3b", "inception4c", "inception5b", None],
    "YOLO26-L": [4, 6, 10, 16],
    "YOLO11-L": [4, 6, 10, 16],
    "RT-DETR-L": [3, 7, 11, 21],
}

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class _Stop(Exception):
    """Raised from the hook so the forward pass ends at the tapped layer."""


class Dreamer:
    def __init__(self, net, layer_module, normalize=None, stride=32):
        self.net = net.eval().requires_grad_(False)
        self.normalize = normalize
        self.stride = stride
        self.act = None
        layer_module.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        self.act = out[0] if isinstance(out, (list, tuple)) else out
        raise _Stop

    def objective(self, x, channel=None):
        if self.normalize is not None:
            x = self.normalize(x)
        try:
            self.net(x)
        except _Stop:
            pass
        a = self.act if channel is None else self.act[:, channel]
        return a.pow(2).mean()

    def dream(self, img, octaves=4, octave_scale=1.4, steps=20, lr=0.02, jitter=32, channel=None):
        """img: (1,3,H,W) float in [0,1] on the right device."""
        H, W = img.shape[-2:]
        snap = lambda v: max(self.stride * 2, int(round(v / self.stride)) * self.stride)
        shapes = [(snap(H / octave_scale ** k), snap(W / octave_scale ** k)) for k in reversed(range(octaves))]
        detail = torch.zeros(1, 3, *shapes[0], device=img.device)
        for shape in shapes:
            base = F.interpolate(img, size=shape, mode="bilinear", align_corners=False)
            detail = F.interpolate(detail, size=shape, mode="bilinear", align_corners=False)
            x = (base + detail).clamp(0, 1).requires_grad_(True)
            for _ in range(steps):
                ox, oy = random.randint(-jitter, jitter), random.randint(-jitter, jitter)
                loss = self.objective(torch.roll(x, (ox, oy), (2, 3)), channel)
                (g,) = torch.autograd.grad(loss, x)
                with torch.no_grad():
                    x += lr * g / (g.abs().mean() + 1e-8)
                    x.clamp_(0, 1)
            detail = x.detach() - base
        out = F.interpolate(x.detach(), size=(H, W), mode="bilinear", align_corners=False)
        return out.clamp(0, 1)


def build(name, layer, dev):
    """Return (Dreamer) for a model name + layer spec."""
    if name.startswith("GoogLeNet"):
        from torchvision.models import GoogLeNet_Weights, googlenet

        net = googlenet(weights=GoogLeNet_Weights.IMAGENET1K_V1).to(dev)
        mean, std = IMNET_MEAN.to(dev), IMNET_STD.to(dev)
        return Dreamer(net, getattr(net, layer), normalize=lambda x: (x - mean) / std)
    net = load(name).model.to(dev).float()  # Ultralytics DetectionModel; expects RGB in [0,1]
    return Dreamer(net, net.model[layer])


def to_tensor(path, size, dev):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    return torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].float().div(255).to(dev)


def to_pil(t):
    return Image.fromarray((t[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))


def default_image():
    imgs = sorted((SUBSET / "images").glob("*.jpg"))
    if not imgs:
        raise SystemExit("No COCO subset found; run src/coco_subset.py or pass --image")
    return imgs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--models", nargs="+", default=list(LAYERS))
    ap.add_argument("--size", type=int, default=512, help="long side of the working image")
    ap.add_argument("--octaves", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--channel", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid-only", action="store_true", help="rebuild grid.jpg from saved panels")
    args = ap.parse_args()

    dev = device()
    src = args.image or default_image()
    out_dir = RESULTS / "deepdream"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.grid_only and (out_dir / "source.jpg").exists():
        src = out_dir / "source.jpg"
    img = to_tensor(src, args.size, dev)
    to_pil(img).save(out_dir / "source.jpg")

    panels = {}
    for name in args.models:
        for depth, layer in zip(DEPTHS, LAYERS[name]):
            if layer is None:
                continue
            saved = out_dir / f"{slug(name)}_{slug(depth)}.jpg"
            if args.grid_only and saved.exists():
                panels[(name, depth)] = Image.open(saved)
                continue
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            dreamer = build(name, layer, dev)
            out = dreamer.dream(img, octaves=args.octaves, steps=args.steps, lr=args.lr, channel=args.channel)
            pil = to_pil(out)
            pil.save(out_dir / f"{slug(name)}_{slug(depth)}.jpg", quality=92)
            panels[(name, depth)] = pil
            print(f"{name:16s} {depth:10s} layer={layer}")
            del dreamer
            if dev == "mps":
                torch.mps.empty_cache()

    # Grid: rows = models, columns = depth
    rows = [m for m in args.models]
    fig, axes = plt.subplots(len(rows), len(DEPTHS) + 1, figsize=(3.2 * (len(DEPTHS) + 1), 2.6 * len(rows)),
                             squeeze=False)
    for r, name in enumerate(rows):
        axes[r, 0].imshow(to_pil(img))
        axes[r, 0].set_ylabel(name, fontsize=11)
        for c, depth in enumerate(DEPTHS, start=1):
            ax = axes[r, c]
            if (name, depth) in panels:
                ax.imshow(panels[(name, depth)])
            else:
                ax.imshow(np.full((*img.shape[-2:], 3), 245, np.uint8))
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", color="#888", transform=ax.transAxes)
            if r == 0:
                ax.set_title(depth, fontsize=11)
        if r == 0:
            axes[r, 0].set_title("source", fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "grid.jpg", dpi=110)
    print(f"-> {out_dir / 'grid.jpg'}")


if __name__ == "__main__":
    main()
