"""The learned rally finder (core.rally.pass_b) vs the rule on ONE full game, split in two halves:
train on one half (+ the short clips), test on the other, both ways. Until a second full game is
labeled, this is the only test where the trees never saw the rallies they're judged on.

    python -m evaluation.rally_split [--game full_rally_test] [--split 23700] [--min-rally 0.5] [--detail]

Variants (features per 0.5 s window, each also averaged over +-1 s / +-3 s):
  v1          2D ball (seen, high, over the tape, speed, arcs) + people (count, movement)
  +touch3d    + the detected touches (any, serve) and the 3D ball (seen, highest point)
The rule: core/scene3d/rallies.py on the saved 3D, computed in memory (nothing written).
--split: a frame in a dead gap between two of your rallies (full_rally_test: 23,366 -> 24,084).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.common import paths
from core.rally import pass_b
from evaluation.rallies_eval import edge_hits, judge
from evaluation.rally_v1 import load

BUFFER_S = 5.0           # s: windows this close to the split are left out of training


def touch3d_rows(stem: str, n: int, fps: float, out: str) -> np.ndarray:
    """Per window: touches, serve touches, 3D ball seen (fraction of frames), 3D highest point (m)."""
    w = max(1, int(round(pass_b.WINDOW_S * fps)))
    nw = (n + w - 1) // w
    X = np.zeros((nw, 4))
    X[:, 3] = np.nan
    d = Path(out) / stem
    for t in json.load(open(d / "touches.json"))["touches"]:
        i = t["frame"] // w
        if i < nw:
            X[i, 0] += 1
            X[i, 1] += t.get("kind") == "serve"
    for k, v in json.load(open(d / "ball3d.json"))["frames"].items():
        i = int(k) // w
        if i < nw:
            X[i, 2] += 1 / w
            X[i, 3] = np.nanmax([X[i, 3], v["xyz"][2]])
    return np.hstack([X] + [pass_b._context(X, int(round(c / pass_b.WINDOW_S))) for c in pass_b.CONTEXT_S])


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, random_state=0)


def line(name: str, J: dict) -> str:
    return (f"  {name:16s} found {J['found']}/{J['n_true']}  fake {len(J['fake'])}  play kept "
            f"{J['play_kept'] / max(J['play'], 1):.0%}  dead cut {J['dead_cut'] / max(J['dead'], 1):.0%}  "
            f"end<=0.5s {J['end_ok']}/{J['end_n']}")


def run(game: str, split: int, others: list[str], out: str, variants=("v1", "+touch3d"), detail=False) -> dict:
    """{variant: totals over both halves} (and prints each half)."""
    from tools.ball3d_run import rally_rows
    C = {s: c for s in [game] + others if (c := load(s, out)) is not None}
    for s, c in C.items():
        c["v1"] = c["X"]
        c["+touch3d"] = np.hstack([c["X"], touch3d_rows(s, c["n"], c["fps"], out)])
    F = C[game]
    fps, n = F["fps"], F["n"]
    w = max(1, int(round(pass_b.WINDOW_S * fps)))
    rows = np.arange(len(F["X"]))
    lo_all, hi_all = F["span"]
    rule = [(r["f0"], r["f1"]) for r in rally_rows(Path(out) / game, "", game)]
    buf = int(BUFFER_S * fps)
    tot: dict = {}
    for name_half, (lo, hi) in (("first", (lo_all, split)), ("second", (split, hi_all))):
        train = F["keep"] & (((rows + 1) * w - 1 < lo - buf) | (rows * w > hi + buf))
        print(f"test: {name_half} half ({lo}-{hi}), trained on the other half + {len(C) - 1} short clips")
        res = {"rule": rule}
        for v in variants:
            Xtr = np.vstack([F[v][train]] + [o[v][o["keep"]] for s, o in C.items() if s != game])
            ytr = np.concatenate([F["y"][train]] + [o["y"][o["keep"]] for s, o in C.items() if s != game])
            p = model().fit(Xtr, ytr).predict_proba(F[v])[:, 1]
            res[v] = pass_b.to_rallies(p, fps, n)
        for name, R in res.items():
            J = judge(F["truth"], R, (lo, hi), F["rej"], unseen=F["unseen"])
            J.update(edge_hits(J, fps))
            print(line(name, J))
            if detail:
                print(f"      missed {[s for s, _ in J['missed']]}  fake {[f for f, _ in J['fake']]}")
            T = tot.setdefault(name, {"fake": [], "rallies": []})
            for k in ("found", "n_true", "play_kept", "play", "dead_cut", "dead", "end_ok", "end_n"):
                T[k] = T.get(k, 0) + J[k]
            T["fake"] += J["fake"]
            T["rallies"] += [r for r in R if lo <= r[0] < hi]      # the test half's rallies (both halves: all)
    print("both halves")
    for name, T in tot.items():
        print(line(name, T))
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--game", default="full_rally_test")
    ap.add_argument("--split", type=int, default=23700)
    ap.add_argument("--others", nargs="*", default=[f"holdout{i}" for i in range(1, 11)])
    ap.add_argument("--min-rally", type=float, default=pass_b.MIN_RALLY_S, help="s: shorter in-play runs dropped")
    ap.add_argument("--output", default=str(paths.OUTPUT))
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    pass_b.MIN_RALLY_S = a.min_rally
    run(a.game, a.split, a.others, a.output, detail=a.detail)


if __name__ == "__main__":
    main()
