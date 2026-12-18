"""Touch detector v1 (EXPERIMENTAL): where the ball is touched, from the 2D ball track alone.

Idea from Volley3D (arXiv 2610.38358, sec. 5.1): a small 1D temporal convolutional network on the
ball's picture position and its change per frame, trained on your touch marks, gives a touch
score per frame; peaks are touches. It sees a few hundred milliseconds around each frame, so it
learns what a touch looks like in the track (a sharp turn, a stop on the hands, a set's slow
rise) instead of hand-written direction-change thresholds.

Channels per frame (picture size-free):
  x, y            position / picture width, height (short holes filled straight, long ones 0)
  dx, dy          change per frame x 30 (about the scale of x, y)
  seen            1 where the tracker saw the ball
  filled          1 where a short hole was filled

Labels: 1 on every frame of a touch you marked (m + type, serves included), a Gaussian around it;
trained only where the ball is in play (from a serve to the rally's end).

    python -m core.touch.tcn train  --data touchdata.json --out models/touch_tcn.pt
    p = predict(model, pos, W, H)         # (n,) touch score 0..1 per frame
    peaks(p, thr) -> [frames]
"""
from __future__ import annotations

import numpy as np

FILL_MAX = 8          # frames: holes up to this long are filled straight
SIGMA = 1.5           # frames: label spread around a marked touch
NMS = 6               # frames: two touches closer than this are one (a hit then a block is ~8+ apart)
CH = 6


def features(pos: np.ndarray, W: float, H: float) -> np.ndarray:
    """pos (n, 2) picture px, NaN where unseen -> (CH, n) float32."""
    n = len(pos)
    P = np.array(pos, float).copy()
    seen = np.isfinite(P[:, 0])
    filled = np.zeros(n, bool)
    idx = np.where(seen)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= FILL_MAX + 1:
            t = (np.arange(a + 1, b) - a) / (b - a)
            P[a + 1:b] = P[a] + t[:, None] * (P[b] - P[a])
            filled[a + 1:b] = True
    ok = seen | filled
    x = np.where(ok, P[:, 0] / W, 0.0)
    y = np.where(ok, P[:, 1] / H, 0.0)
    dx, dy = np.zeros(n), np.zeros(n)
    both = ok[1:] & ok[:-1]
    dx[1:][both] = (x[1:] - x[:-1])[both] * 30
    dy[1:][both] = (y[1:] - y[:-1])[both] * 30
    return np.stack([x, y, dx, dy, seen.astype(float), filled.astype(float)]).astype(np.float32)


def targets(runs: list, n: int) -> np.ndarray:
    """runs [(first, last, kind)] -> (n,) soft labels."""
    y = np.zeros(n, np.float32)
    k = np.arange(-int(4 * SIGMA), int(4 * SIGMA) + 1)
    g = np.exp(-0.5 * (k / SIGMA) ** 2)
    for a, b, kind in runs:
        if kind == "dead":
            continue
        y[max(0, a):min(n, b + 1)] = 1.0
        for c, s in ((a, -1), (b, 1)):
            for kk, gg in zip(k, g):
                f = c + kk
                if 0 <= f < n and (s * kk) > 0:
                    y[f] = max(y[f], gg)
    return y


def build():
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, c, d, p=0.1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(c, c, 3, padding=d, dilation=d), nn.GroupNorm(8, c), nn.GELU(), nn.Dropout(p),
                nn.Conv1d(c, c, 3, padding=d, dilation=d), nn.GroupNorm(8, c), nn.GELU())

        def forward(self, x):
            return x + self.net(x)

    class TCN(nn.Module):
        """Non-causal: each frame sees about +-60 frames (1 s at 60 fps)."""
        def __init__(self, c=64):
            super().__init__()
            self.inp = nn.Conv1d(CH, c, 5, padding=2)
            self.blocks = nn.Sequential(*[Block(c, d) for d in (1, 2, 4, 8, 16, 1)])
            self.out = nn.Conv1d(c, 1, 1)

        def forward(self, x):
            return self.out(self.blocks(self.inp(x)))[:, 0]
    return TCN()


def predict(model, pos: np.ndarray, W: float, H: float) -> np.ndarray:
    import torch
    model.eval()
    with torch.no_grad():
        X = torch.from_numpy(features(pos, W, H))[None]
        return torch.sigmoid(model(X))[0].numpy()


def peaks(p: np.ndarray, thr: float = 0.5, nms: int = NMS) -> list[int]:
    """Frames where the score is a local top above thr, at least nms apart (best first)."""
    cand = [i for i in range(1, len(p) - 1) if p[i] >= thr and p[i] >= p[i - 1] and p[i] >= p[i + 1]]
    out = []
    for i in sorted(cand, key=lambda i: -p[i]):
        if all(abs(i - j) >= nms for j in out):
            out.append(i)
    return sorted(out)


MODEL = "models/touch_tcn.pt"     # python -m tools.train_touch


def enabled() -> bool:
    """The detector in the 3D fit: on by default (VV_TOUCH_TCN=0 turns it off). Holdouts 2-10,
    Dec 18: invented touches 18 -> 7, found 90/93 unchanged, impossible paths 9 -> 8, reach the same.
    Without models/touch_tcn.pt or torch the fit runs as before."""
    import os
    return os.environ.get("VV_TOUCH_TCN", "1") != "0"


def scores_for(track: dict, n: int, log=print, model_path: str = MODEL, cache=None):
    """Touch score per video frame for a track.json (tools.track2d), or None: switched off, no
    model file, or no torch. cache: a .npy of saved scores (output/<clip>/touch_tcn.npy), used
    when it exists and is newer than the model."""
    from pathlib import Path
    if not enabled():
        return None
    if cache is not None and Path(cache).exists() and (not Path(model_path).exists()
                                                      or Path(cache).stat().st_mtime >= Path(model_path).stat().st_mtime):
        p = np.load(cache)
        p = np.r_[p, np.zeros(max(0, n - len(p)))][:n]
        log(f"touch detector: scores from {cache}")
        return p
    if not Path(model_path).exists():
        log(f"touch detector: no {model_path} (python -m tools.train_touch); the fit chooses touches alone")
        return None
    try:
        import torch
    except ImportError:
        log("touch detector: torch not installed; the fit chooses touches alone")
        return None
    from core.rally.pass_a import track_positions
    pos = track_positions(track)
    if len(pos) < n:
        pos = np.vstack([pos, np.full((n - len(pos), 2), np.nan)])
    m = build()
    m.load_state_dict(torch.load(model_path, map_location="cpu"))
    p = predict(m, pos[:n], float(track["width"]), float(track["height"]))
    if cache is not None:
        np.save(cache, p.astype(np.float32))
    log(f"touch detector: {len(peaks(p, 0.3))} touches seen in the 2D track; they steer the fit's touch choice")
    return p
