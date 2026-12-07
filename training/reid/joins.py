"""build_ids on full_rally_test with a chosen look model, scored against your numbers.
python joins.py base|WEIGHTS.pt torso|body [LOOK_MAX ...]   (looks cached per model+box)"""

import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

import core.people.reid as R
from core.geometry.camera import Camera
from core.people.player_labels import PlayerLabels

here = Path(__file__).parent
wts, kind = sys.argv[1], sys.argv[2]
maxes = [float(x) for x in sys.argv[3:]] or [R.TUNED_LOOK_MAX if wts != "base" else R.LOOK_MAX]
stem = "full_rally_test"
P = json.load(open(f"output/{stem}/pose.json"))
F = P["frames"]
video = str(next(Path("videos").glob(f"{stem}.*")))
cam = Camera.load(f"data/cameras/{stem}.json")
FPS = float(json.load(open(f"output/{stem}/track.json"))["fps"])
body = {(int(f), p["id"]): p["box"] for f, ps in F.items() for p in ps}
cache = here / f"looks_{Path(wts).stem}_{kind}.pkl"


def looks(T, v, per_track=10):
    if cache.exists():
        return (*pickle.load(open(cache, "rb")), wts != "base")
    from boxmot.reid import create_reid_encoder

    m = create_reid_encoder(Path("models/lmbn_n_market.pt"), device="cpu", allow_download=False)._runtime.model
    if wts != "base":
        m.load_state_dict(torch.load(wts, map_location="cpu"))
    m = m.to("mps").eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="mps").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="mps").view(1, 3, 1, 1)
    want = defaultdict(list)
    for tid, t in T.items():
        bs = t["boxes"]
        for f, b in bs[:: max(1, len(bs) // per_track)][:per_track]:
            want[f].append((tid, b, body[(f, tid)]))
    hists, embs = defaultdict(list), defaultdict(list)
    cap = cv2.VideoCapture(v)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    f = 0
    last = max(want)
    while f <= last:
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        crops = []
        for tid, tb, bb in want.get(f, []):
            x1, y1, x2, y2 = max(0, tb[0]), max(0, tb[1]), min(W, tb[2]), min(H, tb[3])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            c = img[y1:y2, x1:x2]
            if c.size >= 30:
                h = cv2.calcHist([cv2.cvtColor(c, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 8], [0, 180, 0, 256])
                hists[tid].append(cv2.normalize(h, h).flatten())
            b = (
                (x1, y1, x2, y2)
                if kind == "torso"
                else tuple(int(q) for q in (max(0, bb[0]), max(0, bb[1]), min(W, bb[2]), min(H, bb[3])))
            )
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                crops.append(
                    (
                        tid,
                        cv2.resize(
                            img[b[1] : b[3], b[0] : b[2]],
                            (64, 128) if kind == "body" else (64, 64),
                            interpolation=cv2.INTER_AREA,
                        ),
                    )
                )
        if crops:
            x = (
                torch.from_numpy(np.stack([c for _, c in crops])[..., ::-1].copy())
                .to("mps")
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            x = ((Fn.interpolate(x, size=(384, 128), mode="bilinear", align_corners=False) - mean) / std).contiguous()
            with torch.no_grad():
                e = Fn.normalize(m(x), dim=1).cpu().numpy()
            for (tid, _), v_ in zip(crops, e):
                embs[tid].append(v_)
        f += 1
    r = (
        {t: np.mean(h, 0).astype(np.float32) for t, h in hists.items() if h},
        {t: (lambda q: q / np.linalg.norm(q))(np.mean(e, 0)) for t, e in embs.items() if e},
    )
    pickle.dump(r, open(cache, "wb"))
    return (*r, wts != "base")


R._looks = looks
L = PlayerLabels.load(stem, f"output/{stem}/pose.json")
rows = [(p["id"], L.number(p["id"], int(f))) for f, ps in F.items() for p in ps]
rows = [(t, n) for t, n in rows if isinstance(n, int)]


def score(ids):
    grp = defaultdict(Counter)
    for t, n in rows:
        grp[ids[t]["player"]][n] += 1
    tot = len(rows)
    pure = sum(c.most_common(1)[0][1] for c in grp.values())
    cum = k90 = 0
    for c in sorted(grp.values(), key=lambda c: -sum(c.values())):
        cum += sum(c.values())
        k90 += 1
        if cum >= 0.9 * tot:
            break
    right = k80 = 0
    for c in sorted(grp.values(), key=lambda c: -sum(c.values())):
        right += c.most_common(1)[0][1]
        k80 += 1
        if right >= 0.8 * tot:
            break
    else:
        k80 = -1  # never: too impure
    return f"groups {len(grp):4d} | to name for 90%: {k90:4d} | purity {pure / tot:.1%} | names for 80% right: {k80}"


for mx in maxes:
    R.LOOK_MAX = R.TUNED_LOOK_MAX = mx
    t0 = time.time()
    print(
        f"{Path(wts).stem:12s} {kind:5s} LOOK_MAX {mx:.2f}: {score(R.build_ids(F, video, cam, FPS))} ({time.time() - t0:.0f} s)",
        flush=True,
    )
