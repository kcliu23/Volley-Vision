"""Labeled player crops for re-ID training: per clip, up to K frames per named piece.
out/<stem>.npz: body (n,128,64,3) uint8, torso (n,64,64,3), num (n,), piece (n,) str, frame (n,), tid (n,)"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from core.people.player_labels import PlayerLabels
from core.people.reid import _torso_box

K = 15
out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
stems = sys.argv[2:]


def find(stem):
    for d in ("videos", "holdout"):
        for p in Path(d).glob(f"{stem}.*"):
            if p.suffix.lower() in (".mov", ".mp4"):
                return str(p)


for stem in stems:
    if (out / f"{stem}.npz").exists():
        print(stem, "done")
        continue
    pj = f"output/{stem}/pose.json"
    v = find(stem)
    if not Path(pj).exists() or v is None:
        print(stem, "skip")
        continue
    F = json.load(open(pj))["frames"]
    L = PlayerLabels.load(stem, pj)
    if L is None:
        print(stem, "no labels")
        continue
    by = defaultdict(list)
    for f, ps in F.items():
        for p in ps:
            if p["id"] < 0:
                continue
            n = L.number(p["id"], int(f))
            if isinstance(n, int):
                by[L.piece(p["id"], int(f))].append((int(f), p, n))
    want = defaultdict(list)
    for pc, rows in by.items():
        rows.sort(key=lambda r: r[0])
        for r in rows[:: max(1, len(rows) // K)][:K]:
            want[r[0]].append((pc, r[1], r[2]))
    cap = cv2.VideoCapture(v)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    B, T, N, P, Fr, Ti = [], [], [], [], [], []
    last = max(want)
    f = 0
    while f <= last:
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        for pc, p, n in want.get(f, []):
            x1, y1, x2, y2 = p["box"]
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
            tx1, ty1, tx2, ty2 = _torso_box(p["kp"], p["box"])
            tx1, ty1, tx2, ty2 = max(0, tx1), max(0, ty1), min(W, tx2), min(H, ty2)
            if x2 - x1 < 4 or y2 - y1 < 8 or tx2 - tx1 < 2 or ty2 - ty1 < 2:
                continue
            B.append(cv2.resize(img[y1:y2, x1:x2], (64, 128), interpolation=cv2.INTER_AREA))
            T.append(cv2.resize(img[ty1:ty2, tx1:tx2], (64, 64), interpolation=cv2.INTER_AREA))
            N.append(n)
            P.append(pc)
            Fr.append(f)
            Ti.append(p["id"])
        f += 1
    np.savez_compressed(
        out / f"{stem}.npz",
        body=np.array(B),
        torso=np.array(T),
        num=np.array(N),
        piece=np.array(P),
        frame=np.array(Fr),
        tid=np.array(Ti),
    )
    print(stem, len(B), "crops", len(by), "pieces", flush=True)
