"""Train the learned rally finder (core.rally.pass_b) on your marked rallies -> models/rally_finder.joblib.

    python -m tools.train_rally_finder                       # full_rally_test + holdout1..10
    python -m tools.train_rally_finder full_rally_test game2 holdout1 ...

Rerun after labeling a new game (and after changing pass_b's features). Uses only the part of each
clip you've checked (evaluation.rallies_eval.checked_span); clips with no output/<clip>/ are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from core.common import paths
from core.rally import pass_b


def main():
    import joblib

    from evaluation.rally_v1 import load
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stems", nargs="*", default=["full_rally_test"] + [f"holdout{i}" for i in range(1, 11)])
    ap.add_argument("--output", default=str(paths.OUTPUT))
    a = ap.parse_args()
    Xs, ys = [], []
    for s in a.stems:
        d = Path(a.output) / s
        c = load(s, a.output) if (d / "touches.json").exists() and (d / "ball3d.json").exists() else None
        if c is None:
            print(f"[train] {s}: skipped (no checked rallies, or no track/touches/ball3d in {d})")
            continue
        X = np.hstack([c["X"], pass_b.touch3d_rows(d, "", c["n"], c["fps"])])
        Xs.append(X[c["keep"]])
        ys.append(c["y"][c["keep"]])
        print(f"[train] {s}: {int(c['keep'].sum())} windows, {int(ys[-1].sum())} in play")
    if not Xs:
        raise SystemExit("[train] nothing to train on")
    m = pass_b.model().fit(np.vstack(Xs), np.concatenate(ys))
    pass_b.MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(m, pass_b.MODEL)
    print(f"[train] {sum(len(y) for y in ys)} windows from {len(Xs)} clips  ->  {pass_b.MODEL}")


if __name__ == "__main__":
    main()
