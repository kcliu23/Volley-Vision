"""Every accuracy number on every labeled clip and game, in one table, against the last saved baseline.

    python -m evaluation.score_all            # score what's in output/ now; compare with evaluation/scores.json
    python -m evaluation.score_all --refresh  # first re-run 3D, rallies and events with the code as it is now
    python -m evaluation.score_all --refresh --save   # ... and make this the new baseline (commit scores.json)
    python -m evaluation.score_all --output output/dev/score_all   # re-score the last refresh (seconds)

--refresh takes about 1.5 h (measured 2026-12-07; nearly all of it the full game, run twice: automatic
and with your player numbers). Fine overnight or after a change to 3D / rallies / events.

A row that got worse than the baseline is marked "<< worse". Without --refresh it scores what's in
output/<clip>/, which can be weeks older than the code. --refresh re-runs tools.ball3d_run and
tools.events on every scored clip into output/dev/score_all/ (your output/ is untouched), from the
saved 2D ball and poses: those two slow steps are NOT re-run (a ball-model change: evaluation.scoreboard).

  ball       on-ball rate (within one ball-width) on the test clips (holdouts, every frame checked)
  rallies    the learned rally finder, LEAVE-ONE-OUT: each clip / game is scored by trees trained on
             all the OTHER rally-marked clips, so it never saw the rallies it's judged on. With one
             full game, that game is scored by trees trained on the short clips only (pessimistic);
             each new labeled game makes this the real "works on a new gym" number.
  touches    your marked touches with an event within 3 frames, and its type right
  winners    who won each rally (games with data/score/<game>.json), from output/<game>/rallies.json
  receptions the first touch after each of your serves, when it's a pass: found / fake, team, zone;
             receiving player from the run with your player numbers (data/player_ids; --refresh
             makes it), since re-ID alone doesn't name players
Touches, winners and receptions use output/<clip>/rallies.json, from the finder that saw these
rallies in training (tools.train_rally_finder): their rally part is optimistic.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.common import paths

BASELINE = Path(__file__).with_name("scores.json")
REC_TOL_F = 15                     # frames: a reception event this close to your pass is the same touch


def _ball(stems: list[str], out: Path) -> dict:
    from evaluation.scoreboard import score
    from tools.calibrate import ball_px
    t = Counter()
    for s in stems:
        tp, dp = out / s / "track.json", paths.cache_dir(s, out) / "sample_dets.json"
        dp = dp if dp.exists() else paths.cache_dir(s) / "sample_dets.json"     # a refreshed folder has no cache
        if not tp.exists() or not dp.exists():
            continue
        rows = json.load(open(tp))["frames"]
        tr = SimpleNamespace(pos=[tuple(r["pos"]) if "pos" in r else None for r in rows], state=[r["state"] for r in rows])
        t.update(score(tr, json.load(open(paths.verified(s)))["labels"], ball_px(json.load(open(dp)))))
    return {"ball: on the ball (test clips)": (t["hit"], t["hit"] + t["wrong"] + t["miss"])}


def _rallies(stems: list[str], out: Path) -> dict:
    """Leave-one-out: each clip scored by trees trained on all the others."""
    from core.rally import pass_b
    from evaluation.rallies_eval import judge
    from evaluation.rally_v1 import load
    C = {}
    for s in stems:
        d = out / s
        if (d / "touches.json").exists() and (d / "ball3d.json").exists() and (c := load(s, str(out))) is not None:
            c["X"] = np.hstack([c["X"], pass_b.touch3d_rows(d, "", c["n"], c["fps"])])
            C[s] = c
    t = Counter()
    for s, c in C.items():
        others = [o for k, o in C.items() if k != s]
        m = pass_b.model().fit(np.vstack([o["X"][o["keep"]] for o in others]), np.concatenate([o["y"][o["keep"]] for o in others]))
        R = pass_b.to_rallies(m.predict_proba(c["X"])[:, 1], c["fps"], c["n"])
        J = judge(c["truth"], R, c["span"], c["rej"], unseen=c["unseen"])
        t.update({"n": J["n_true"], "found": J["found"], "fake": len(J["fake"]), "play": J["play"],
                  "kept": J["play_kept"], "dead": J["dead"], "cut": J["dead_cut"], "clips": 1})
    return {f"rallies: found ({t['clips']} clips, leave-one-out)": (t["found"], t["n"]),
            "rallies: fake (per rally of yours)": (t["fake"], t["n"]),
            "rallies: in-play frames kept": (t["kept"], t["play"]),
            "rallies: dead frames cut": (t["cut"], t["dead"])}


def _touches(stems: list[str], out: Path) -> dict:
    from evaluation.events_eval import SAME, compare
    n = found = right = 0
    for s in stems:
        if not (out / s / "touches.json").exists() or not (out / s / "rallies.json").exists():
            continue
        for _, mine, got in compare(s, str(out))[0]:
            n += 1
            found += got is not None
            right += got is not None and got in SAME[mine]
    return {"touches: found (an event within 3 frames)": (found, n), "touches: type right (of found)": (right, found)}


def _winners(games: list[str], out: Path) -> dict:
    from evaluation.winners_eval import load_reference, score_winners
    right = judged = 0
    for g in games:
        R = load_reference(g, str(out))
        S = score_winners(R[0], R[1], json.load(open(out / g / "rallies.json"))["rallies"])
        right, judged = right + S["right"], judged + S["judged"]
    return {"winners: right": (right, judged)}


def _truth_receptions(g: str, out: Path) -> list[dict]:
    """Your receptions in game g: the first touch after each serve, when it's a pass. Its zone from
    the toucher's box (feet on the floor); its player from touched_by, else data/player_ids."""
    from core.events import zone
    from core.geometry.camera import Camera
    from evaluation.winners_eval import SIDE, load_reference
    V = json.load(open(paths.verified(g)))
    C = {int(k): v for k, v in V["contacts"].items()}
    by = {int(k): v for k, v in (V.get("touched_by") or {}).items()}
    box = {int(k): v for k, v in (V.get("touched_box") or {}).items()}
    ip = Path("data/player_ids") / f"{g}.json"
    ids = json.load(open(ip))["frames"] if ip.exists() else {}
    ball = {r["f"]: r["pos"] for r in json.load(open(out / g / "track.json"))["frames"] if r.get("pos")}
    ball |= {int(k): v for k, v in V["labels"].items() if isinstance(v, list)}
    cam = Camera.load(Path("data/cameras") / f"{g}.json")
    serves, _, info = load_reference(g, str(out))
    groups = []                                          # (first frame, kind, frames): one touch
    for f in sorted(C):
        if groups and C[f] == groups[-1][1] and f - groups[-1][2][-1] <= 2:
            groups[-1][2].append(f)
        else:
            groups.append((f, C[f], [f]))
    T = []
    for (s, d), side in zip(serves, info["sides"]):
        nxt = next((x for x in groups if x[0] > s + 2), None)
        if side is None or nxt is None or (d is not None and nxt[0] >= d) or nxt[1] != "pass":
            continue
        team = "far" if side == SIDE["near"] else "near"
        who = next((by[f] for f in nxt[2] if f in by), None)
        b = next((box[f] for f in nxt[2] if f in box), None)
        if who is None or b is None:                     # your numbered box nearest your ball mark
            for f in (nxt[0] + o for o in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5)):
                mine = [x for x in ids.get(str(f), []) if isinstance(x["player"], int) and (x["player"] <= 6) == (team == "near")]
                if f in ball and mine:
                    u, v = ball[f][:2]
                    x = min(mine, key=lambda x: max(x["box"][0] - u, 0, u - x["box"][2]) + max(x["box"][1] - v, 0, v - x["box"][3]))
                    who, b = who or x["player"], b or x["box"]
                    break
        feet = np.ravel(cam.floor_point([(b[0] + b[2]) / 2, b[3]]))[:2] if b else None
        T.append({"frame": nxt[0], "team": team, "player": who, "zone": zone(list(feet), SIDE[team]) if feet is not None else None})
    return T


def _receptions(games: list[str], out: Path) -> dict:
    m = Counter()
    for g in games:
        if not (out / g / "events.json").exists():
            continue
        T = _truth_receptions(g, out)
        A = [e for e in json.load(open(out / g / "events.json"))["events"] if e["type"] == "reception"]
        ip = out / g / "events_ids.json"           # the run with your player numbers: who received
        P = [e for e in json.load(open(ip))["events"] if e["type"] == "reception"] if ip.exists() else []
        first = min(int(k) for k, v in json.load(open(paths.verified(g)))["contacts"].items() if v == "serve")
        m["n"] += len(T)
        for t in T:
            a = min(A, key=lambda e: abs(e["frame"] - t["frame"]), default=None)
            if a is None or abs(a["frame"] - t["frame"]) > REC_TOL_F:
                continue
            m["found"] += 1
            m["team"] += a["team"] == t["team"]
            m["zone_n"] += t["zone"] is not None
            m["zone"] += t["zone"] is not None and a["zone"] == t["zone"]
            b = min(P, key=lambda e: abs(e["frame"] - t["frame"]), default=None)
            if t["player"] is not None and b is not None and abs(b["frame"] - t["frame"]) <= REC_TOL_F:
                m["player_n"] += 1
                m["player"] += b["player"] == t["player"]
        m["fake"] += sum(a["frame"] >= first and min((abs(a["frame"] - t["frame"]) for t in T), default=99) > REC_TOL_F for a in A)
    return {"receptions: found": (m["found"], m["n"]), "receptions: fake (per real one)": (m["fake"], m["n"]),
            "receptions: team right": (m["team"], m["found"]), "receptions: zone right": (m["zone"], m["zone_n"]),
            "receptions: player right (named players run)": (m["player"], m["player_n"])}


WORSE_IF_UP = ("fake",)            # rows where a higher number is worse


def refresh(stems: list[str], src: Path, dst: Path, named: list[str]):
    """Re-run the 3D, rally and event steps on each clip into dst, from src's 2D track, poses and contacts;
    for the clips in named, also the run with your player numbers (--player-ids)."""
    import shutil
    import subprocess
    import sys

    from evaluation.scoreboard import find_video
    for s in stems:
        video = find_video(s, ["videos", "holdout"])
        if not video or not (src / s / "track.json").exists():
            print(f"[score_all] {s}: no video or no track.json: skipped")
            continue
        (dst / s).mkdir(parents=True, exist_ok=True)
        for f in ("track.json", "pose.json", "contacts.json", "frame_times.json"):
            if (src / s / f).exists():
                shutil.copy(src / s / f, dst / s / f)
        print(f"[score_all] refresh {s} ...", flush=True)
        with open(dst / s / "refresh.log", "w") as log:
            runs = [["tools.ball3d_run", video], ["tools.events", s]]
            runs += [[*c, "--player-ids"] for c in runs] if s in named else []
            for cmd in runs:
                subprocess.run([sys.executable, "-m", *cmd, "--output", str(dst)], stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--save", action="store_true", help="make this run the new baseline (evaluation/scores.json)")
    ap.add_argument("--refresh", action="store_true", help="re-run 3D, rallies and events first (output/dev/score_all)")
    ap.add_argument("--output", default=str(paths.OUTPUT))
    a = ap.parse_args()
    out = src = Path(a.output)
    stems = [p.stem for p in sorted(paths.VERIFIED.glob("*.json"))]
    role = {s: json.load(open(paths.verified(s))).get("role") for s in stems}
    marked = [s for s in stems if "serve" in (json.load(open(paths.verified(s))).get("contacts") or {}).values()]
    games = [s for s in marked if (Path("data/score") / f"{s}.json").exists()]
    if a.refresh:
        out = paths.dev() / "score_all"
        refresh(marked, src, out, [g for g in games if (Path("data/player_ids") / f"{g}.json").exists()])
    rows = {}
    for name, fn, arg in (("ball", lambda x, _: _ball(x, src), [s for s in stems if role[s] == "test"]), ("rallies", _rallies, marked),
                          ("touches", _touches, marked), ("winners", _winners, games), ("receptions", _receptions, games)):
        print(f"[score_all] {name} ...", flush=True)
        rows |= fn(arg, out)
    old = json.load(open(BASELINE))["rows"] if BASELINE.exists() else {}
    print(f"\n{'':46s} {'now':>14s} {'baseline':>14s}")
    for k, (x, n) in rows.items():
        p = x / n if n else math.nan
        now = f"{x}/{n} {p:5.0%}" if n else "-"
        was, flag = "", ""
        if k in old and old[k][1]:
            q = old[k][0] / old[k][1]
            was = f"{old[k][0]}/{old[k][1]} {q:5.0%}"
            d = (q - p) if any(w in k for w in WORSE_IF_UP) else (p - q)
            flag = "  << worse" if d < -0.005 else ("  better" if d > 0.005 else "")
        print(f"{k:46s} {now:>14s} {was:>14s}{flag}")
    print(f"\nscored: {out}" + ("" if a.refresh else "  (saved outputs: may be older than the code; --refresh)"))
    print(f"clips: {len(stems)} labeled, {sum(r == 'test' for r in role.values())} test, {len(marked)} with serves marked, "
          f"{len(games)} full game(s) with a final score: {', '.join(games)}")
    if a.save:
        json.dump({"rows": rows}, open(BASELINE, "w"), indent=1)
        print(f"[score_all] saved as the new baseline -> {BASELINE}")


if __name__ == "__main__":
    main()
