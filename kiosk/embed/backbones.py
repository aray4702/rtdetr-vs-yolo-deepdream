"""Image embedding backbones for SKU retrieval (Apache-2.0 weights via transformers).

`Embedder.embed(crops)` takes RGB uint8 crops of any size and returns L2-normalized float32
vectors, one per crop. Crops are padded to square (no centre-crop, so product edges survive),
resized to `res` and normalized; the same preprocessing is used for gallery and queries.

Backends:
  torch  - PyTorch on MPS/CUDA/CPU (any registry model)
  coreml - DINOv2 exported to CoreML fp16 for the Apple Neural Engine (~2x faster than MPS on M4)
"""
from __future__ import annotations

import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

from kiosk.common import ROOT

REGISTRY = {
    "dinov2-s": "facebook/dinov2-small",
    "dinov2-b": "facebook/dinov2-base",
    "siglip2-b": "google/siglip2-base-patch16-224",
}
NORM = {  # (mean, std) per family
    "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "siglip2": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}
COREML_DIR = ROOT / "weights" / "coreml"


def preprocess(crops: list[np.ndarray], res: int, family: str) -> np.ndarray:
    """RGB uint8 crops -> (N, 3, res, res) float32: pad to square (mid-gray), resize, normalize."""
    mean, std = (np.array(v, np.float32).reshape(1, 1, 3) for v in NORM[family])
    out = np.empty((len(crops), 3, res, res), np.float32)
    for i, c in enumerate(crops):
        h, w = c.shape[:2]
        s = max(h, w)
        sq = np.full((s, s, 3), 128, np.uint8)
        sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
        r = cv2.resize(sq, (res, res), interpolation=cv2.INTER_AREA if s > res else cv2.INTER_LINEAR)
        out[i] = ((r.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)
    return out


def _load_torch(name: str, res: int, attn: str = "sdpa") -> torch.nn.Module:
    model = AutoModel.from_pretrained(REGISTRY[name], attn_implementation=attn)
    model = model.vision_model if hasattr(model, "vision_model") else model
    if name.startswith("dinov2"):  # freeze the position-embedding interpolation for a fixed input size
        emb = model.embeddings
        with torch.no_grad():
            dummy = torch.zeros(1, 1 + (res // 14) ** 2, emb.position_embeddings.shape[-1])
            emb.register_buffer("fixed_pos", emb.interpolate_pos_encoding(dummy, res, res).clone())
        emb.interpolate_pos_encoding = types.MethodType(lambda self, e, h, w: self.fixed_pos, emb)
    return model.eval()


class _Head(torch.nn.Module):
    """backbone -> pooled vector -> L2 norm (DINOv2: CLS after layernorm; SigLIP: pooled output)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(pixel_values=x)
        v = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
        return F.normalize(v, dim=-1)


def export_coreml(name: str, res: int, chunk: int) -> Path:
    import coremltools as ct

    path = COREML_DIR / f"{name}_{res}px_b{chunk}_eager.mlpackage"
    if path.exists():
        return path
    head = _Head(_load_torch(name, res, attn="eager").float()).eval()  # eager attention maps better to the ANE
    x = torch.rand(chunk, 3, res, res)
    traced = torch.jit.trace(head, x, strict=False)
    mlm = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=x.shape)], outputs=[ct.TensorType(name="emb")],
                     convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                     minimum_deployment_target=ct.target.macOS15)
    path.parent.mkdir(parents=True, exist_ok=True)
    mlm.save(str(path))
    return path


class Embedder:
    def __init__(self, name: str, device: str = "cpu", backend: str = "torch", res: int = 224, chunk: int = 16):
        if name not in REGISTRY:
            raise KeyError(f"unknown embedder {name!r}; choose from {list(REGISTRY)}")
        self.name, self.device, self.backend, self.res, self.chunk = name, device, backend, res, chunk
        self.family = name.split("-")[0]
        if backend == "coreml":
            import coremltools as ct

            if self.family != "dinov2":
                raise ValueError("coreml backend is implemented for DINOv2 only")
            self.mlmodel = ct.models.MLModel(str(export_coreml(name, res, chunk)), compute_units=ct.ComputeUnit.ALL)
            self.model = None
        else:
            self.model = _Head(_load_torch(name, res)).to(device).eval()

    @torch.inference_mode()
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        x = preprocess(crops, self.res, self.family)
        outs = []
        for i in range(0, len(x), self.chunk):
            b = x[i:i + self.chunk]
            n = len(b)
            if self.backend == "coreml":
                if n < self.chunk:  # fixed-shape model: pad the last chunk
                    b = np.concatenate([b, np.zeros((self.chunk - n, *b.shape[1:]), np.float32)])
                outs.append(self.mlmodel.predict({"x": b})["emb"][:n].astype(np.float32))
            else:
                outs.append(self.model(torch.from_numpy(b).to(self.device)).float().cpu().numpy())
        v = np.concatenate(outs)
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)

    @property
    def dim(self) -> int:
        return {"dinov2-s": 384, "dinov2-b": 768, "siglip2-b": 768}[self.name]

    def parameters_m(self) -> float:
        m = self.model if self.model is not None else _load_torch(self.name, self.res)
        return sum(p.numel() for p in m.parameters()) / 1e6
