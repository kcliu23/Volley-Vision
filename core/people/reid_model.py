"""Person look vectors from a pretrained re-identification model (LightMBN, Market-1501), used by
core.people.reid to tell players apart. Optional: without the package or the weights, nothing
breaks; the joiner uses colours only.

    pip install boxmot
    curl -L -o models/lmbn_n_market.pt \\
        https://github.com/mikel-brostrom/boxmot/releases/download/v21.0.0/lmbn_n_market.pt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "lmbn_n_market.pt"
VOLLEY = WEIGHTS.with_name("lmbn_volley.pt")   # the same model fine-tuned on your player labels (training/reid)


def load_embedder():
    """embed(img_bgr, boxes (n, 4) xyxy) -> (n, d) unit vectors; None if the model isn't there."""
    if not WEIGHTS.exists():
        return None
    try:
        import torch
        from boxmot.reid import create_reid_encoder
        from boxmot.structures.detections import Detections
        from boxmot.structures.frame import Frame
        from boxmot.structures.geometry import Boxes
    except ImportError:
        return None
    enc = create_reid_encoder(WEIGHTS, device="cpu", allow_download=False)

    def embed(img_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        if not len(boxes):
            return np.zeros((0, enc.embedding_dim), np.float32)
        rgb = torch.from_numpy(np.ascontiguousarray(img_bgr[..., ::-1].transpose(2, 0, 1)))
        det = Detections(geometry=Boxes(torch.tensor(np.asarray(boxes, np.float32))),
                         scores=torch.ones(len(boxes)), class_ids=torch.zeros(len(boxes), dtype=torch.int64),
                         sample_id="f")
        e = enc.encode([Frame(image=rgb, sample_id="f")], [det])[0].numpy().astype(np.float32)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    return embed


def load_volley_embedder():
    """embed(img_bgr, body boxes (n, 4) xyxy) -> (n, d) unit vectors from the fine-tuned model, prepared
    exactly as in training (training/reid/crops.py + train.py); None without the weights."""
    if not (WEIGHTS.exists() and VOLLEY.exists()):
        return None
    try:
        import cv2
        import torch
        import torch.nn.functional as Fn
        from boxmot.reid import create_reid_encoder
    except ImportError:
        return None
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    m = create_reid_encoder(WEIGHTS, device="cpu", allow_download=False)._runtime.model
    m.load_state_dict(torch.load(VOLLEY, map_location="cpu"))
    m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def embed(img_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        crops = [cv2.resize(img_bgr[int(y1):int(y2), int(x1):int(x2)], (64, 128), interpolation=cv2.INTER_AREA)
                 for x1, y1, x2, y2 in boxes]
        if not crops:
            return np.zeros((0, 1), np.float32)
        x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).to(dev).permute(0, 3, 1, 2).float() / 255
        x = ((Fn.interpolate(x, size=(384, 128), mode="bilinear", align_corners=False) - mean) / std).contiguous()
        with torch.no_grad():                              # MPS needs the contiguous copy at this size
            return Fn.normalize(m(x), dim=1).cpu().numpy()
    return embed
