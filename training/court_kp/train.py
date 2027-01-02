"""Train + evaluate the court-keypoint model on the clicks already in data/cameras/*.json.

    python -m training.court_kp.train                 # 5-fold CV: every camera scored by a model
                                                        # that never saw its own clicks, then one
                                                        # final model trained on all of them, saved
                                                        # to models/court_kp.pt
    python -m training.court_kp.train --folds 1 --epochs 2   # quick smoke test

Scored the same way as evaluation/claude_court.py (median px reprojection error of the 16 named
keypoints, via the same core.geometry.camera.solve / refine_to_lines), so the numbers are directly
comparable: hand calibration ~2-3 px, Claude's vision pre-fill 38 px raw / 20 px after
refine_to_lines (evaluation/claude_court.py, 35 cameras, 2026-12-07).
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from core.geometry.camera import refine_to_lines, solve
from core.geometry.court import keypoints
from training.court_kp.data import (CHANNELS, LEFT_RIGHT, N_CHANNELS, NET_IN, SIGMA, STRIDE,
                                     Sample, gaussian_blob, kfold, load_all)
from training.court_kp.model import MEAN, STD, CourtKPNet

OUT_W, OUT_H = NET_IN[0] // STRIDE, NET_IN[1] // STRIDE
CHAN_IDX = {n: i for i, n in enumerate(CHANNELS)}
POINT_SET = set(CHANNELS[9:])                       # the 16 single-click keypoints (lines get 2-3 clicks)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# --- dataset: crop/flip/jitter augmentation done here, on the raw (image, clicks) pair ----------

class CourtKPDataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[Sample], train: bool):
        self.samples, self.train = samples, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = s.image
        h, w = img.shape[:2]
        labels = {n: list(pts) for n, pts in s.labels.items()}
        if self.train:
            # random crop to 85-100% of the frame: cheap, label-safe scale jitter for a 66-image set
            fx, fy = np.random.uniform(0.85, 1.0, 2)
            cw, ch = int(w * fx), int(h * fy)
            x0 = np.random.randint(0, w - cw + 1)
            y0 = np.random.randint(0, h - ch + 1)
            img = img[y0:y0 + ch, x0:x0 + cw]
            labels = {n: [(u - x0, v - y0) for u, v in pts if x0 <= u < x0 + cw and y0 <= v < y0 + ch]
                      for n, pts in labels.items()}
            labels = {n: pts for n, pts in labels.items() if pts}
            h, w = ch, cw
            if np.random.rand() < 0.5:                  # the court mirrors fine (core/ball/wasb's own note)
                img = img[:, ::-1]
                labels = {LEFT_RIGHT.get(n, n): [(w - 1 - u, v) for u, v in pts] for n, pts in labels.items()}
        sx, sy = NET_IN[0] / w, NET_IN[1] / h
        img = cv2.resize(img, NET_IN)
        if self.train:
            img = img.astype(np.float32)
            img *= np.random.uniform(0.8, 1.2)                           # brightness
            img = (img - 127.5) * np.random.uniform(0.85, 1.15) + 127.5  # contrast
            img = np.clip(img, 0, 255).astype(np.uint8)

        heat = np.zeros((N_CHANNELS, OUT_H, OUT_W), np.float32)
        mask = np.zeros(N_CHANNELS, np.float32)
        for n, pts in labels.items():
            c = CHAN_IDX.get(n)
            if c is None:
                continue
            mask[c] = 1.0
            for u, v in pts:
                hu, hv = u * sx / STRIDE, v * sy / STRIDE
                if 0 <= hu < OUT_W and 0 <= hv < OUT_H:
                    np.maximum(heat[c], gaussian_blob(hu, hv, OUT_W, OUT_H, SIGMA), out=heat[c])

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        x = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
        return x, torch.from_numpy(heat), torch.from_numpy(mask)


POS_WEIGHT = 80.0    # a heatmap is >99% background: plain MSE learns "predict ~0 everywhere" and
                     # never sharpens a peak (confirmed directly - v1's heatmaps were near-flat,
                     # e.g. 0.13-0.36 over the whole channel); weight pixels near the target peak
                     # the way training/wasb's own focal loss does, so missing the peak costs more
                     # than the many true-background pixels winning by sheer count.


def masked_mse(pred, heat, mask):
    weight = 1.0 + POS_WEIGHT * heat
    per_chan = (weight * (pred - heat) ** 2).mean(dim=(2, 3))     # (B, C)
    return (per_chan * mask).sum() / mask.sum().clamp(min=1)


def train_one(samples: list[Sample], epochs: int, lr: float, batch: int, log=print,
              model: CourtKPNet | None = None) -> CourtKPNet:
    """model: continue training this one (e.g. after synthetic pretraining) instead of a fresh
    ImageNet-initialised one."""
    model = model or CourtKPNet(N_CHANNELS).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dl = torch.utils.data.DataLoader(CourtKPDataset(samples, train=True), batch_size=min(batch, len(samples)),
                                      shuffle=True, drop_last=len(samples) > batch)
    model.train()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for x, heat, mask in dl:
            x, heat, mask = x.to(DEVICE), heat.to(DEVICE), mask.to(DEVICE)
            pred = model(x)
            loss = masked_mse(pred, heat, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        log(f"  epoch {ep + 1}/{epochs}  loss {tot / max(n, 1):.4f}")
    return model


# --- decode a prediction back into points / line_clicks, same shape core.geometry.camera.solve wants ---

def _peaks(ch: np.ndarray, k: int, min_dist: float, thresh: float) -> list[tuple[float, float, float]]:
    """Up to k local maxima of a heatmap, at least min_dist apart (simple greedy NMS). [(u, v, val), ...]."""
    flat = ch.ravel()
    order = np.argsort(flat)[::-1]
    picked = []
    for idx in order:
        if flat[idx] < thresh or len(picked) >= k:
            break
        y, x = divmod(int(idx), ch.shape[1])
        if all((x - px) ** 2 + (y - py) ** 2 >= min_dist ** 2 for px, py, _ in picked):
            picked.append((float(x), float(y), float(flat[idx])))
    return picked


@torch.no_grad()
def predict(model: CourtKPNet, image: np.ndarray, thresh: float = 0.35) -> tuple[dict, dict]:
    """image at its original size -> (points {name: (u, v)}, line_clicks {name: [(u, v), ...]}),
    in the image's own pixel coordinates."""
    h, w = image.shape[:2]
    sx, sy = NET_IN[0] / w, NET_IN[1] / h
    small = cv2.resize(image, NET_IN)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE)
    model.eval()
    heat = model(x)[0].cpu().numpy()
    points, line_clicks = {}, {}
    for i, name in enumerate(CHANNELS):
        is_point = name in POINT_SET
        peaks = _peaks(heat[i], k=1 if is_point else 3, min_dist=4 if is_point else 8, thresh=thresh)
        if not peaks:
            continue
        uv = [(px * STRIDE / sx, py * STRIDE / sy) for px, py, _ in peaks]
        if is_point:
            points[name] = uv[0]
        elif len(uv) >= 2:
            line_clicks[name] = uv
    return points, line_clicks


def court_err(cam, kp, order, true_proj) -> float:
    X = np.array([kp[n] for n in order])
    return float(np.median(np.linalg.norm(cam.project(X) - true_proj, axis=1)))


def evaluate(model: CourtKPNet, samples: list[Sample], log=print) -> dict:
    from core.geometry.camera import Camera
    agg = {"raw": [], "ref": []}
    for s in samples:
        p = json.load(open(f"data/cameras/{s.stem}.json"))
        true = Camera.load(f"data/cameras/{s.stem}.json")
        W, H = p["width"], p["height"]
        kp = keypoints(s.net_height)
        order = [n for n in CHANNELS[9:] if n in kp]
        tv = true.project(np.array([kp[n] for n in order]))
        inimg = [n for n, (x, y) in zip(order, tv) if 0 <= x < W and 0 <= y < H]
        tv_in = true.project(np.array([kp[n] for n in inimg]))
        points, line_clicks = predict(model, s.image)
        try:
            cam = solve(points, W, H, s.net_height, line_clicks=line_clicks)
        except ValueError:
            agg["raw"].append(np.nan)
            log(f"  {s.stem:16s} {len(points):2d} pts, {len(line_clicks)} lines | no solve")
            continue
        e0 = court_err(cam, kp, inimg, tv_in)
        agg["raw"].append(e0)
        line = f"  {s.stem:16s} {len(points):2d} pts, {len(line_clicks)} lines | solved court off {e0:6.1f} px"
        try:
            ref = refine_to_lines(cam, s.image, points, s.net_height, log=lambda *x: None)
            e1 = court_err(ref, kp, inimg, tv_in)
            agg["ref"].append(e1)
            line += f" | snapped to lines {e1:6.1f} px"
        except Exception as e:
            line += f" | snap failed ({type(e).__name__})"
        log(line)
    return agg


def _pretrained_copy(base_state: dict | None) -> CourtKPNet | None:
    """A fresh model loaded with the synthetic-pretrain weights (None if there's no pretrain),
    so each fold/final fine-tune starts from the same point rather than sharing one mutated model."""
    if base_state is None:
        return None
    m = CourtKPNet(N_CHANNELS).to(DEVICE)
    m.load_state_dict(base_state)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="models/court_kp.pt")
    ap.add_argument("--synth", type=int, default=0, help="pretrain on this many synthetic renders "
                     "(training.court_kp.synth) once, shared as the starting point for every fold's "
                     "real fine-tune, instead of starting each from plain ImageNet weights")
    ap.add_argument("--synth-epochs", type=int, default=15)
    ap.add_argument("--synth-batch", type=int, default=16, help="batch 16 measured fastest per-sample on MPS")
    a = ap.parse_args()

    samples = load_all()
    print(f"[court_kp] {len(samples)} cameras loaded, device {DEVICE}")
    by_stem = {s.stem: s for s in samples}
    folds = kfold(list(by_stem), max(a.folds, 1))

    base_state = None
    if a.synth:
        from training.court_kp.synth import make_samples
        synth = make_samples(a.synth)
        print(f"[court_kp] synthetic pretrain: {len(synth)} renders, {a.synth_epochs} epochs")
        base_state = train_one(synth, a.synth_epochs, a.lr, a.synth_batch).state_dict()

    t0 = time.time()
    agg = {"raw": [], "ref": []}
    if a.folds > 1:
        for i, held in enumerate(folds):
            train_s = [by_stem[s] for s in by_stem if s not in held]
            val_s = [by_stem[s] for s in held]
            print(f"[court_kp] fold {i + 1}/{a.folds}: {len(train_s)} train, {len(val_s)} val")
            model = train_one(train_s, a.epochs, a.lr, a.batch, model=_pretrained_copy(base_state))
            fold_agg = evaluate(model, val_s)
            agg["raw"] += fold_agg["raw"]
            agg["ref"] += fold_agg["ref"]
    else:
        fold_agg = evaluate(train_one(samples, a.epochs, a.lr, a.batch, model=_pretrained_copy(base_state)), samples)
        agg["raw"] += fold_agg["raw"]
        agg["ref"] += fold_agg["ref"]

    for k, v in agg.items():
        v = np.array(v, float)
        if len(v):
            print(f"[court_kp] {k}: median {np.nanmedian(v):.1f} px | under 10 px: {int((v < 10).sum())} "
                  f"| under 25 px: {int((v < 25).sum())} of {len(v)} ({np.isnan(v).sum()} unsolved)")
    print(f"[court_kp] {time.time() - t0:.0f}s total")

    final = train_one(samples, a.epochs, a.lr, a.batch, model=_pretrained_copy(base_state))
    torch.save({"state_dict": final.state_dict(), "channels": CHANNELS, "net_in": NET_IN, "stride": STRIDE}, a.out)
    print(f"[court_kp] final model (trained on all {len(samples)} cameras) -> {a.out}")


if __name__ == "__main__":
    main()
