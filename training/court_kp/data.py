"""Data for the court-keypoint model: camera frame + the existing click labels already in
data/cameras/*.json, as heatmap targets. No new labeling - the clicked points every calibration
already has (tools.calibrate_court) ARE the training labels.

34 of 66 cameras skip corner/net "points" entirely (too faint/ambiguous to click) but 65 of 66
have "line_clicks" (net tape/band, sidelines, centre/attack/end lines - 2-3 clicks anywhere along
each). Both are trained as heatmap channels; a channel with no clicks for a given camera is
masked out of that sample's loss rather than trained as "absent" (it's unobserved, not negative).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.geometry.court import LINE_ORDER, ORDER

CAM_DIR = Path("data/cameras")
CHANNELS = LINE_ORDER + ORDER                       # 9 lines, then 16 points: 25 heatmap channels
N_CHANNELS = len(CHANNELS)
NET_IN = (480, 224)                                 # network input (w, h): both /32, ~2.14 aspect (most clips 2622x1206)
STRIDE = 4                                           # heatmap output = NET_IN / STRIDE = (120, 56)
SIGMA = 1.5                                          # gaussian blob radius, in heatmap px

LEFT_RIGHT = {}                                      # channel name -> its mirror name, for the flip augmentation
for n in CHANNELS:
    if " left" in n:
        LEFT_RIGHT[n] = n.replace(" left", " right")
    elif " right" in n:
        LEFT_RIGHT[n] = n.replace(" right", " left")


def cam_files() -> list[Path]:
    return sorted(p for p in CAM_DIR.glob("*.json") if " 2.json" not in p.name)


def frame_at(video: str, width: int, height: int):
    """The same frame evaluation/claude_court.py scores against: 1/3 into the clip (the camera
    doesn't move, so any frame would do, but this keeps the two eval methods comparable)."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 3, 0))
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height))
    return img


class Sample:
    """One camera: its frame, decoded once, and its clicks (channel name -> [(u, v), ...] in the
    frame's own pixels, 1 per point / 2-3 per line)."""

    __slots__ = ("stem", "image", "labels", "net_height")

    def __init__(self, stem: str, image: np.ndarray, labels: dict[str, list], net_height: float):
        self.stem, self.image, self.labels, self.net_height = stem, image, labels, net_height


def load_all(log=print) -> list[Sample]:
    out = []
    for p in cam_files():
        d = json.load(open(p))
        img = frame_at(d["video"], d["width"], d["height"])
        if img is None:
            log(f"[court_kp] {p.stem}: can't read {d['video']}, skipped")
            continue
        labels: dict[str, list] = {n: [tuple(uv)] for n, uv in d.get("points", {}).items()}
        for n, cl in d.get("line_clicks", {}).items():
            labels[n] = [tuple(p) for p in cl]
        if not labels:
            log(f"[court_kp] {p.stem}: no clicks at all, skipped")
            continue
        out.append(Sample(p.stem, img, labels, d.get("net_height", 2.43)))
    return out


def gaussian_blob(cx: float, cy: float, w: int, h: int, sigma: float = SIGMA) -> np.ndarray:
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)[:, None]
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma * sigma)).astype(np.float32)


def kfold(stems: list[str], k: int, seed: int = 0) -> list[list[str]]:
    """k roughly-even folds of camera stems, shuffled once so fold membership doesn't track
    filename order (e.g. testNN vs holdoutNN)."""
    order = list(stems)
    rng = np.random.RandomState(seed)
    rng.shuffle(order)
    return [order[i::k] for i in range(k)]
