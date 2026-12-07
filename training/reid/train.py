"""Fine-tune LMBN on labeled player crops: batches from ONE clip (teammates = hard negatives),
batch-hard triplet loss, BN frozen (eval mode). Eval: piece-level same-side retrieval on held-out clips.
python train.py CROPS OUT.pt --kind body|torso --epochs N --eval full_rally_test [--train-on ...]"""

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ap = argparse.ArgumentParser()
ap.add_argument("crops")
ap.add_argument("out")
ap.add_argument("--kind", default="body")
ap.add_argument("--epochs", type=int, default=0)
ap.add_argument("--eval", nargs="*", default=["full_rally_test"])
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--size", nargs=2, type=int, default=[256, 128])
a = ap.parse_args()
dev = "mps"


def load(stem):
    z = np.load(Path(a.crops) / f"{stem}.npz")
    return {k: z[k] for k in z.files}


allc = sorted(p.stem for p in Path(a.crops).glob("*.npz"))
train = [s for s in allc if s not in a.eval]
from boxmot.reid import create_reid_encoder  # noqa: E402  (after argparse: --help stays fast)

enc = create_reid_encoder(Path("models/lmbn_n_market.pt"), device="cpu", allow_download=False)
m = enc._runtime.model.to(dev)
m.eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
H, W = a.size


def prep(x, aug=False):  # x uint8 (n,h,w,3) BGR
    t = torch.from_numpy(x[..., ::-1].copy()).to(dev).permute(0, 3, 1, 2).float() / 255
    if aug:
        if random.random() < 0.5:
            t = t.flip(3)
        t = t * (0.8 + 0.4 * torch.rand(len(t), 1, 1, 1, device=dev))
    t = Fn.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
    return ((t - mean) / std).contiguous()


def embed(x, bs=128):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(Fn.normalize(m(prep(x[i : i + bs])), dim=1).cpu())
    return torch.cat(out).numpy()


def evaluate(stem):
    d = load(stem)
    e = embed(d[a.kind])
    pcs = defaultdict(list)
    for i, p in enumerate(d["piece"]):
        pcs[p].append(i)
    keys = [k for k in pcs]
    E = np.stack([e[pcs[k]].mean(0) for k in keys])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    num = np.array([d["num"][pcs[k][0]] for k in keys])
    side = num > 6
    tid = np.array([int(str(k).split("@")[0]) for k in keys])
    S = E @ E.T
    r1 = n = 0
    pos, neg = [], []
    for i in range(len(keys)):
        ok = (side == side[i]) & (tid != tid[i])
        if not ok.any():
            continue
        j = np.where(ok)[0][np.argmax(S[i, ok])]
        r1 += num[j] == num[i]
        n += 1
        for j in np.where(ok)[0]:
            if j > i:
                (pos if num[j] == num[i] else neg).append(S[i, j])
    pos, neg = np.array(pos), np.array(neg)
    # AUC by ranks
    allv = np.concatenate([pos, neg])
    rk = allv.argsort().argsort() + 1
    auc = (rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return f"{stem}: rank1 same-side {r1 / n:.1%} ({n} pieces), teammate AUC {auc:.3f}"


for s in a.eval:
    print("before", evaluate(s), flush=True)
if a.epochs:
    data = {s: load(s) for s in train}
    ids = {s: defaultdict(list) for s in train}
    for s, d in data.items():
        for i, n in enumerate(d["num"]):
            ids[s][int(n)].append(i)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=5e-4)
    for ep in range(a.epochs):
        t0 = time.time()
        L = []
        for _step in range(a.steps):
            s = random.choice(train)
            d = data[s]
            nums = [n for n, v in ids[s].items() if len(v) >= 2]
            side = random.choice([[n for n in nums if n <= 6], [n for n in nums if n > 6]])
            if len(side) < 2:
                side = nums
            P = random.sample(side, min(6, len(side)))
            idx, lab = [], []
            for n in P:
                for i in random.sample(ids[s][n], min(4, len(ids[s][n]))):
                    idx.append(i)
                    lab.append(n)
            x = prep(d[a.kind][idx], aug=True)
            y = torch.tensor(lab, device=dev)
            e = Fn.normalize(m(x), dim=1)
            D = 1 - e @ e.T
            same = y[:, None] == y[None]
            hp = (D * same).max(1).values
            hn = (D + 2 * same).min(1).values
            loss = Fn.softplus((hp - hn) * 10).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            L.append(loss.item())
        print(f"epoch {ep}: loss {np.mean(L):.3f} ({time.time() - t0:.0f} s)", flush=True)
        for s in a.eval:
            print("  ", evaluate(s), flush=True)
    torch.save(m.state_dict(), a.out)
