"""Who won each rally: the rally finder vs the real winners.

    python -m evaluation.winners_eval full_rally_test [--rallies <dir>]   # <dir>/<clip>/rallies.json

The real winners: the winner of a rally serves the next one (rally-point scoring), so they come from
who served each of your serve marks. Which team served: the players behind each end line at your
serve mark (core.scene3d.rallies.server_sides), overridden by the serves you checked by eye, and
the last rally's winner from the final score. All in data/score/<clip>.json:
    {"final": {"near": 23, "far": 11}, "serve_side": {"5198": "near", ...}}
The reference must add up to the final score; when it doesn't, it says so (a serve is misread:
check the ones listed as far / near by eye and add them to serve_side).

Without --rallies, the rule's rallies are computed in memory from the saved 3D (nothing written).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from core.common import paths
from evaluation.rallies_eval import truth_rallies

SIDE = {"near": -1, "far": 1}
NAME = {-1: "near", 1: "far", None: "?"}
OPEN_RALLY_F = 300           # frames: an open rally (no rally-over mark) counts this long for matching


def reference_winners(sides: list, final: dict) -> tuple[list, bool]:
    """sides: the serving team of each rally in order (-1 near, +1 far, None unknown). Winner of
    rally i = the server of rally i + 1; the last one from the final score. Returns (winners, adds_up)."""
    w = list(sides[1:])
    near, far = w.count(-1), w.count(1)
    last = -1 if final["near"] - near == 1 and final["far"] == far else 1 if final["far"] - far == 1 and final["near"] == near else None
    w.append(last)
    return w, last is not None and None not in w


def score_winners(serves: list[tuple[int, int | None]], ref: list, det: list[dict]) -> dict:
    """serves: your rallies [(serve, rally over | None)]; ref: their winners; det: rallies.json rows.
    Each of yours matched to the detected rally overlapping it most."""
    rows = []
    for (s, d), w in zip(serves, ref):
        e = d if d is not None else s + OPEN_RALLY_F
        m = [r for r in det if min(e, r["f1"]) > max(s, r["f0"])]
        r = max(m, key=lambda r: min(e, r["f1"]) - max(s, r["f0"])) if m else None
        rows.append({"serve": s, "real": w, "found": r is not None, "det": r["winner"] if r else None,
                     "why": r["why"] if r else ""})
    judged = [x for x in rows if x["found"] and x["real"] is not None]
    return {"rows": rows, "right": sum(x["det"] == x["real"] for x in judged), "judged": len(judged),
            "missed": sum(not x["found"] for x in rows)}


def load_reference(stem: str, out: str = str(paths.OUTPUT)) -> tuple[list, list, dict] | None:
    """(your serves, their winners, info) or None when data/score/<clip>.json is missing."""
    sp = Path("data/score") / f"{stem}.json"
    if not sp.exists():
        return None
    from core.geometry.camera import Camera
    from core.scene3d.rallies import server_sides
    ref = json.load(open(sp))
    V = json.load(open(paths.verified(stem)))
    serves = truth_rallies(V.get("contacts") or {})
    fps = float(V.get("fps") or 60.0)
    poses = json.load(open(Path(out) / stem / "pose.json"))["frames"]
    cam = Camera.load(Path("data/cameras") / f"{stem}.json")
    sides = server_sides([SimpleNamespace(f0=s, f1=d if d is not None else s + OPEN_RALLY_F) for s, d in serves],
                         poses, cam, fps)
    fixed = {int(k): SIDE[v] for k, v in ref.get("serve_side", {}).items()}
    sides = [fixed.get(s, x) for (s, _), x in zip(serves, sides)]
    winners, ok = reference_winners(sides, ref["final"])
    return serves, winners, {"adds_up": ok, "final": ref["final"], "sides": sides, "checked": set(fixed)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--rallies", default=None, help="folder with <clip>/rallies.json (default: the rule, in memory)")
    ap.add_argument("--output", default=str(paths.OUTPUT))
    a = ap.parse_args()
    for stem in a.stems:
        R = load_reference(stem, a.output)
        if R is None:
            print(f"{stem}: no data/score/{stem}.json")
            continue
        serves, winners, info = R
        if a.rallies:
            det = json.load(open(Path(a.rallies) / stem / "rallies.json"))["rallies"]
        else:
            from tools.ball3d_run import rally_rows
            det = rally_rows(Path(a.output) / stem, "", stem)
        S = score_winners(serves, winners, det)
        if not info["adds_up"]:
            n = info["sides"][1:]
            print(f"{stem}: !! the reference doesn't add up to {info['final']} (served after rally 1: near "
                  f"{n.count(-1)}, far {n.count(1)}, unknown {n.count(None)}): a serve is misread")
        for i, x in enumerate(S["rows"]):
            if not x["found"]:
                print(f"  rally {i + 1:2d} (serve {x['serve']}): missed, real winner {NAME[x['real']]}")
            elif x["det"] != x["real"]:
                print(f"  rally {i + 1:2d} (serve {x['serve']}): real {NAME[x['real']]}, rally finder "
                      f"{NAME[x['det']]}  ({x['why'][:70]})")
        print(f"{stem}: winner right {S['right']}/{S['judged']} rallies found, {S['missed']} missed "
              f"(final {info['final']['near']}:{info['final']['far']} near:far)")


if __name__ == "__main__":
    main()
