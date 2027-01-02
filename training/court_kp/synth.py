"""Synthetic training.court_kp.data.Sample generation: render core.geometry.court's known 3D
court from many procedurally-varied camera poses, so the model sees far more geometric diversity
than the 66 real data/cameras/*.json allow. Labels come straight from core.geometry.camera's own
projection (cam.project), so they're exact - no click noise, unlike the real data.

Textures are plain/randomized, not photoreal: the point is geometric diversity (camera pose,
framing) for the spatial mapping the deconv head has to learn, not texture realism - the real
66 images are still what teaches it to find lines on an actual gym floor. Pretrain on this, then
fine-tune on the real set (the existing training.court_kp.train loop), same idea as any
sim-to-real domain-randomization pretrain.

    python -m training.court_kp.synth --preview /tmp/court_kp_synth   # dump a few PNGs to eyeball
"""
from __future__ import annotations

import numpy as np

from core.geometry.camera import Camera
from core.geometry.court import LINE_ORDER, NET_HEIGHT, ORDER, keypoints, lines, named_lines
from training.court_kp.data import NET_IN, Sample

W, H = NET_IN
# ranges a bit wider than the real data/cameras/*.json spread (position_m: x -19.5..-10.3,
# y -0.9..1.9, z 1.0..2.2; fov 57-87 deg) - cameras sit behind the near end line, roughly level
POS_X = (-21.0, -8.5)
POS_Y = (-2.0, 3.0)
POS_Z = (0.7, 2.6)
FOV_DEG = (50.0, 95.0)
TARGET_JITTER = 3.0      # where the camera actually points, court metres off-centre
ROLL_DEG = 3.0           # a handheld phone isn't perfectly level


def _look_at_camera(rng: np.random.RandomState, net_h: float) -> Camera:
    pos = np.array([rng.uniform(*POS_X), rng.uniform(*POS_Y), rng.uniform(*POS_Z)])
    target = np.array([rng.uniform(-TARGET_JITTER, TARGET_JITTER), rng.uniform(-TARGET_JITTER, TARGET_JITTER),
                        rng.uniform(0.3, net_h)])
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    roll = np.radians(rng.uniform(-ROLL_DEG, ROLL_DEG))
    right, down = right * np.cos(roll) + down * np.sin(roll), down * np.cos(roll) - right * np.sin(roll)
    R = np.stack([right, down, fwd])
    t = -R @ pos
    fov = np.radians(rng.uniform(*FOV_DEG))
    f = W / 2 / np.tan(fov / 2)
    import cv2
    rvec = cv2.Rodrigues(R)[0].ravel()
    return Camera(W, H, float(f), list(rvec), list(t))


def _clipped(cam: Camera, pts_xyz: np.ndarray) -> np.ndarray:
    """(u, v) for the points in front of the camera and inside the frame; NaN rows otherwise."""
    depth = cam.depth(pts_xyz)
    uv = cam.project(pts_xyz)
    bad = (depth <= 0.1) | (uv[:, 0] < 0) | (uv[:, 0] >= W) | (uv[:, 1] < 0) | (uv[:, 1] >= H)
    uv[bad] = np.nan
    return uv


def render(rng: np.random.RandomState) -> Sample | None:
    net_h = NET_HEIGHT["men" if rng.rand() < 0.5 else "women"]
    cam = _look_at_camera(rng, net_h)
    kp = keypoints(net_h)

    floor = rng.uniform(70, 170, 3)                      # BGR base floor colour, broad hardwood/rubber range
    wall = np.clip(floor + rng.uniform(-40, 40, 3), 0, 255)
    img = np.tile(wall.astype(np.uint8), (H, W, 1))
    # ground plane, filled out past the court so the floor/wall split looks like a real gym photo
    ring = np.array([[x, y, 0.0] for x in (-14, 14) for y in (-8, 8)] +
                     [[x, y, 0.0] for x in np.linspace(-14, 14, 20) for y in (-8, 8)] +
                     [[x, y, 0.0] for x in (-14, 14) for y in np.linspace(-8, 8, 20)])
    uv = cam.project(ring[cam.depth(ring) > 0.1])
    import cv2
    if len(uv) >= 3:
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(img, hull.astype(np.int32), tuple(float(c) for c in floor))
    noise = rng.normal(0, 6, (H, W, 1)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    line_col = tuple(float(c) for c in np.clip(floor + rng.choice([1, -1]) * rng.uniform(60, 140), 0, 255))
    thick = rng.randint(1, 4)
    for a, b in lines(net_h):
        seg = np.linspace(a, b, 30)
        ok = cam.depth(seg) > 0.1
        if ok.sum() < 2:
            continue
        pts = cam.project(seg[ok]).astype(np.int32)
        cv2.polylines(img, [pts], False, line_col, thick, cv2.LINE_AA)
    for side in (-1, 1):                                  # antenna: alternating stripes, sideline x net
        bot, top = np.array([0, side * 4.5, net_h - 1.0]), np.array([0, side * 4.5, net_h + 0.8])
        for i in range(6):
            s0, s1 = bot + (top - bot) * i / 6, bot + (top - bot) * (i + 1) / 6
            if cam.depth([s0])[0] <= 0.1 or cam.depth([s1])[0] <= 0.1:
                continue
            col = (40, 40, 220) if i % 2 == 0 else (240, 240, 240)
            cv2.line(img, tuple(cam.project([s0])[0].astype(int)), tuple(cam.project([s1])[0].astype(int)), col, 2, cv2.LINE_AA)
    if rng.rand() < 0.4:                                   # a distractor curve (basketball-style lines): ignore-me clutter
        cx, cy, r = rng.uniform(0, W), rng.uniform(H * 0.4, H), rng.uniform(40, 150)
        cv2.ellipse(img, (int(cx), int(cy)), (int(r), int(r * 0.4)), rng.uniform(0, 180), 0, 360,
                    tuple(rng.uniform(0, 255, 3)), 1, cv2.LINE_AA)
    if rng.rand() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    img = np.clip(img.astype(np.float32) * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)

    labels: dict[str, list] = {}
    names = ORDER
    uv = _clipped(cam, np.array([kp[n] for n in names]))
    for n, (u, v) in zip(names, uv):
        if np.isfinite(u):
            labels[n] = [(float(u), float(v))]
    NL = named_lines(net_h)
    for n in LINE_ORDER:
        a, b = NL[n]
        seg = np.array([a + (np.array(b) - np.array(a)) * t for t in np.linspace(0.05, 0.95, 5)])
        uv = _clipped(cam, seg)
        pts = [(float(u), float(v)) for u, v in uv if np.isfinite(u)]
        if len(pts) >= 2:
            labels[n] = pts
    if not labels:
        return None
    return Sample(f"synth-{rng.randint(1 << 30)}", img, labels, net_h)


def make_samples(n: int, seed: int = 0) -> list[Sample]:
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n:
        s = render(rng)
        if s is not None:
            out.append(s)
    return out


if __name__ == "__main__":
    import argparse

    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", required=True)
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    from pathlib import Path
    Path(a.preview).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(make_samples(a.n)):
        img = s.image.copy()
        for name, pts in s.labels.items():
            for u, v in pts:
                cv2.circle(img, (int(u), int(v)), 3, (0, 255, 255), -1)
        cv2.imwrite(f"{a.preview}/{i}.png", img)
    print(f"[court_kp.synth] wrote {a.n} previews -> {a.preview}")
