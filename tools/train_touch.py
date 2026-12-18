"""Train the touch detector (core.touch.tcn) on your touch marks and score it on the holdouts.

    python -m tools.train_touch                     # -> models/touch_tcn.pt (+ touch_tcn.json: threshold, gate)
    python -m tools.train_touch --steps 1800 --seed 1

Train: full_rally_test + every testN clip with touch marks (role "train"), except VAL.
Validation (VAL): picks the training step, the threshold and the gate. Holdouts: only scored, never
used to pick anything. Scored like evaluation.touches3d (in play, serves left out, +-3 frames):
  TCN alone        its own touches (peaks above the threshold)
  3D touches       the 3D fit's touches (ball3d.json), kept only where the TCN agrees (score >= gate):
                   the cheap first use, it drops the fit's invented touches
First run (Dec 17, cloud, 2 seeds): 3D touches 90/93 found, 20 invented -> 89/93, 7 and 86/93, 6.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from core.touch import tcn

VAL = {"test95", "test29", "test4", "test7"}
TOL, FLOOR_M = 3, 0.35


def load_clips(data: str | None, output: str) -> dict:
    """{stem: {...}} from a touchdata.json export, or straight from data/verified + output/."""
    if data:
        D = json.load(open(data))
    else:
        import glob

        from core.rally.pass_a import track_positions
        from evaluation.inplay import in_play
        from evaluation.touches3d import fit_touches
        D = {}
        for p in sorted(glob.glob("data/verified/*.json")):
            stem = Path(p).stem
            tp = Path(output) / stem / "track.json"
            try:
                V = json.load(open(p))
                if not V.get("contacts") or not tp.exists():
                    continue
                T = json.load(open(tp))
            except OSError as e:                       # iCloud: file not downloaded
                print(f"  skip {stem}: {e}")
                continue
            C = sorted((int(k), v) for k, v in V["contacts"].items())
            runs = []
            for f, v in C:
                if runs and f - runs[-1][1] <= 1 and runs[-1][2] == v:
                    runs[-1][1] = f
                else:
                    runs.append([f, f, v])
            pos = track_positions(T)
            play = in_play(V)
            d = {"W": T["width"], "H": T["height"], "fps": T["fps"], "n": int(V.get("n") or len(pos)),
                 "pos": [[None if not np.isfinite(x) else float(x) for x in q] for q in pos],
                 "runs": runs, "play": sorted(play) if play else None, "unseen": sorted(V.get("unseen") or []),
                 "role": V.get("role"), "fit": None}
            bp = Path(output) / stem / "ball3d.json"
            try:
                if bp.exists():
                    d["fit"] = [[f, z if np.isfinite(z) else None] for f, z in fit_touches(json.load(open(bp)))]
            except OSError:
                pass
            D[stem] = d
    return D


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", help="a touchdata.json export instead of data/verified + output/")
    ap.add_argument("--output", default="output")
    ap.add_argument("--out", default="models/touch_tcn.pt")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    D = load_clips(args.data, args.output)
    clips = {}
    for s, d in D.items():
        pos = np.array([[np.nan if v is None else v for v in p] for p in d["pos"]], float)
        n = d["n"]
        if len(pos) < n:
            pos = np.vstack([pos, np.full((n - len(pos), 2), np.nan)])
        pos = pos[:n]
        play = np.zeros(n, bool)
        if d["play"]:
            pl = np.array(d["play"]); play[pl[pl < n]] = True
        clips[s] = dict(d, pos=pos, play=play, X=tcn.features(pos, d["W"], d["H"]), y=tcn.targets(d["runs"], n))

    train = [s for s in clips if s.startswith("test") and s not in VAL or s == "full_rally_test"]
    val = [s for s in clips if s in VAL]
    hold = sorted([s for s in clips if s.startswith("holdout")], key=lambda s: int(s[7:]))
    print("train", len(train), "val", val, "holdouts", hold)

    # training windows: in play, padded
    L = 192
    starts = []
    for s in train:
        c = clips[s]
        m = np.convolve(c["play"].astype(float), np.ones(61), "same") > 0          # +-30 frames of play
        for a in range(0, c["X"].shape[1] - L, 16):
            if m[a:a + L].mean() > 0.5:
                starts.append((s, a))
    print("windows", len(starts))


    def batch(bs=32):
        X, Y, M = [], [], []
        for k in np.random.randint(len(starts), size=bs):
            s, a = starts[k]
            c = clips[s]
            x = c["X"][:, a:a + L].copy(); y = c["y"][a:a + L].copy()
            m = (np.convolve(c["play"].astype(float), np.ones(61), "same") > 0)[a:a + L].astype(np.float32)
            if np.random.rand() < 0.5:                                   # mirror left-right
                x[0] = np.where(x[4] + x[5] > 0, 1 - x[0], 0); x[2] = -x[2]
            sc = np.random.uniform(0.85, 1.15); sh = np.random.uniform(-0.05, 0.05, 2)
            on = (x[4] + x[5]) > 0
            x[0] = np.where(on, x[0] * sc + sh[0], 0); x[1] = np.where(on, x[1] * sc + sh[1], 0)
            x[2:4] *= sc
            for _ in range(np.random.poisson(1.0)):                       # tracker misses a stretch
                b = np.random.randint(L); w = np.random.randint(2, 12)
                x[:, b:b + w] = 0
            x[:4] += np.random.normal(0, 0.002, x[:4].shape).astype(np.float32) * (x[4] > 0)
            X.append(x); Y.append(y); M.append(m)
        return torch.tensor(np.stack(X)), torch.tensor(np.stack(Y)), torch.tensor(np.stack(M))


    def mine(c):
        """As evaluation.touches3d.your_touches: consecutive marked frames are one touch (kind of the first)."""
        un = set(c["unseen"])
        fr = sorted((f, k) for a, b, k in c["runs"] if k != "dead" for f in range(a, b + 1))
        out = []
        for f, k in fr:
            if out and f - out[-1][1] <= 1:
                out[-1][1] = f
            else:
                out.append([f, f, k])
        return [(a, b) for a, b, k in out if k != "serve"
                and (c["play"][a] or c["play"][min(b, c["n"] - 1)]) and not any(g in un for g in range(a, b + 1))]


    def score(stems, thr, gate=None):
        tot = dict(marks=0, found=0, inv=0, gfound=0, ginv=0, fmarks=0)
        for s in stems:
            c = clips[s]
            p = tcn.predict(model, c["pos"], c["W"], c["H"])
            c["p"] = p
            M = mine(c)
            pk = [f for f in tcn.peaks(p, thr) if c["play"][f]]
            tot["marks"] += len(M)
            tot["found"] += sum(any(a - TOL <= f <= b + TOL for f in pk) for a, b in M)
            tot["inv"] += sum(not any(a - TOL <= f <= b + TOL for a, b in M) for f in pk)
            if gate is not None and c.get("fit") is not None:
                fits = [(f, z) for f, z in c["fit"] if c["play"][min(int(round(f)), c["n"] - 1)] and not (z is not None and z < FLOOR_M)]
                keep = [f for f, z in fits if gate <= 0 or p[max(0, int(f) - TOL):int(f) + TOL + 2].max() >= gate]
                tot["fmarks"] += len(M)
                tot["gfound"] += sum(any(a - TOL <= f <= b + TOL for f in keep) for a, b in M)
                tot["ginv"] += sum(not any(a - TOL <= f <= b + TOL for a, b in M) for f in keep)
        return tot


    def f1_of(t):
        return 2 * t["found"] / max(1, 2 * t["found"] + (t["marks"] - t["found"]) + t["inv"])


    SEED = args.seed
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = tcn.build()
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    STEPS = args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    t0 = time.time(); bestv = (-1, None, None)
    for it in range(1, STEPS + 1):
        model.train()
        X, Y, M = batch()
        logit = model(X)
        w = 1 + 4 * Y
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, Y, reduction="none") * w * M).sum() / M.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 150 == 0:
            v = max((f1_of(score(val, th)), th) for th in (0.2, 0.3, 0.4, 0.5))
            if v[0] > bestv[0]:
                bestv = (v[0], v[1], copy.deepcopy(model.state_dict()), it)
            print(f"step {it} loss {loss.item():.3f} val F1 {v[0]:.3f} (thr {v[1]}) {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(bestv[2]); Path(args.out).parent.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), args.out)
    thr = bestv[1]
    print(f"kept step {bestv[3]}: val F1 {bestv[0]:.3f}, thr {thr}")

    print("\nvalidation: gate for the 3D touches (picked here, never on holdouts)")
    gs = []
    for g in (0.0, 0.05, 0.1, 0.2, 0.3):
        t = score(val, thr, gate=g)
        print(f"  gate {g}: found {t['gfound']}/{t['fmarks']} invented {t['ginv']}")
        gs.append((t["gfound"] - t["ginv"], -g, g))
    gate = max(gs)[2]
    print(f"picked gate {gate}")
    print("\nholdouts")
    for g in sorted({0.0, gate}):
        t = score(hold, thr, gate=g)
        print(f"  TCN alone (thr {thr}): found {t['found']}/{t['marks']} invented {t['inv']}   |  3D touches, gate {g}: "
              f"found {t['gfound']}/{t['fmarks']} invented {t['ginv']}")
    json.dump({"thr": thr, "gate": gate, "step": bestv[3], "val_f1": bestv[0], "seed": SEED},
              open(Path(args.out).with_suffix(".json"), "w"), indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
