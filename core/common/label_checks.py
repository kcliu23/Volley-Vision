"""Frames in a clip's labels that deserve a second look (tools.review: b jumps there).

Built from YOUR labels (data/verified/<clip>.json), not from the autolabel proposals, so it works
on a clip you already finished. Each flag is a frame and a short reason. Nothing here changes a
label; it only points.

Ball (labels: frame -> [x, y] | "none" | "hidden" | "skip"):
    jump      the ball moves much farther between two frames than around them
    off arc   the point is far from a smooth curve through its neighbours (not near a touch)
    blink     one frame without a ball between frames with one (a missed click?)
    guessed   a long stretch of filled-in frames (i / I) right at a touch

Touches (contacts: frame -> type):
    gap       the same touch type two frames apart: one touch, or two? (a gap splits a touch)
    mixed     consecutive marked frames with different types
    no serve  a rally (ends with "rally over") with no serve mark before it (fine when the clip
              starts mid-rally: evaluation.inplay counts it in play from frame 0)
    no end    a serve with no "rally over" before the next serve
    turn      in play, the ball turns sharply (or comes out of a hidden stretch going another way)
              with no touch marked near: a touch you missed, or one behind a player (m + type, then
              v: not seen), or the floor (9)

3D from your labels (output/<clip>/ball3d_labels.json, tools.labeled; as of its last run):
    flight    one flight between your touches that no single arc fits (way off the points, or an
              impossible speed): a touch is missing in between, usually a block or the floor (9).
              test15/test19: 117 px / 87 m/s flights, each one a block or landing never marked
"""
from __future__ import annotations

import numpy as np

JUMP_X = 3.0            # [guess] a step this many times its neighbours' ...
JUMP_MIN_PX = 25.0      # [guess] ... and at least this long
ARC_PX = 10.0           # [guess] farther than this from the curve through 4 points on each side ...
ARC_BLUR = 0.25         # ... plus this x the ball's px per frame: a fast ball is a streak, and a click
                        # anywhere on it is right (40-80 px/frame balls: 17% flagged vs 0.6% slow ones)
TOUCH_NEAR = 4          # frames around a touch: the ball bends there, no arc check
GUESS_RUN = 8           # [guess] this many filled-in frames in a row at a touch
TURN_K = 4              # frames on each side for the ball's direction (turn)
TURN_MIN = 1.0          # [guess] change of velocity / the faster speed: at your marked touches the
                        #   median is 0.9 per frame, 90/102 touches pass 1.0 within 3 frames; elsewhere
                        #   in play 99% stay under 1.05 (holdouts, Nov 19)
TURN_MIN_PX = 4.0       # px/frame: slower (a high ball near its top, far court) is label jitter
TURN_FREE = 8           # frames: no touch / rally mark this close
TURN_HIDDEN_MAX = 30    # frames: a hidden stretch longer than this isn't judged
FLIGHT_FIT_PX = 10.0    # [guess] 3D flight this far off its points (median): not one arc (good ones: 1-7 px)
FLIGHT_MIN_F = 4        # frames: a shorter flight (hit at 231, block at 234: test) has no arc to fit
FLIGHT_SPEED = 30.0     # [guess] m/s (108 km/h) at its start: faster than any rec spike (test19 spike: 23.5)


def _xy(labels: dict, f: int):
    v = labels.get(f)
    return np.asarray(v[:2], float) if isinstance(v, (list, tuple)) and len(v) >= 2 else None


def _times(vis: list[int], pts: dict) -> dict[int, float]:
    """Each visible frame's time in real frames. Screen recordings repeat a picture (the ball
    doesn't move: that frame takes no time) and then skip one to catch up (a double step: two
    frames of time). Without this, every repeat looks like a ball off its arc."""
    t, cur, owed = {}, 0.0, 0
    for i, f in enumerate(vis):
        if i:
            a = vis[i - 1]
            d = float(np.linalg.norm(pts[f] - pts[a]))
            gap = f - a
            near = [float(np.linalg.norm(pts[vis[j]] - pts[vis[j - 1]])) / max(vis[j] - vis[j - 1], 1)
                    for j in range(max(1, i - 3), min(len(vis), i + 4)) if j != i]
            ref = float(np.median(near)) if near else 0.0
            if gap == 1 and d < 0.5 and ref > 3.0:      # a repeated picture
                owed += 1
                cur += 0.0
            elif owed and gap == 1 and ref > 3.0 and d > 1.6 * ref:   # the catch-up skip
                owed -= 1
                cur += 2.0
            else:
                cur += gap
        t[f] = cur
    return t


def ball_flags(labels: dict, contacts: dict | None = None, src: dict | None = None) -> dict[int, str]:
    labels = {int(k): v for k, v in labels.items()}
    touch = sorted(int(k) for k in (contacts or {}))
    near_touch = lambda f: any(abs(f - t) <= TOUCH_NEAR for t in touch)
    out: dict[int, str] = {}
    frames = sorted(labels)
    pts = {f: _xy(labels, f) for f in frames}
    vis = [f for f in frames if pts[f] is not None]
    T = _times(vis, pts)
    repeat = {f for a, f in zip(vis, vis[1:]) if f - a == 1 and T[f] == T[a]}
    step = {}
    for a, b in zip(vis, vis[1:]):
        if b - a == 1:
            step[a] = float(np.linalg.norm(pts[b] - pts[a]))
    for a, s in step.items():
        nb = [step[g] for g in (a - 2, a - 1, a + 1, a + 2) if g in step]
        dt = max(T[a + 1] - T[a], 1.0)
        if len(nb) >= 2 and s / dt > JUMP_MIN_PX and s / dt > JUMP_X * max(np.median(nb), 1.0) and not near_touch(a):
            out[a + 1] = f"jump: {s:.0f} px. Box on the ball? no: click it / fine: b"
    for f in vis:
        if f in out or near_touch(f) or f in repeat:
            continue
        nb = [g for g in range(f - 4, f + 5) if g != f and pts.get(g) is not None and g not in repeat]
        if len(nb) < 6 or not (any(g < f for g in nb) and any(g > f for g in nb)):
            continue
        t = np.array([T[g] for g in nb]) - T[f]
        P = np.array([pts[g] for g in nb])
        A = np.c_[np.ones_like(t), t, t * t]
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)
        r = float(np.linalg.norm(coef[0] - pts[f]))
        if r > ARC_PX + ARC_BLUR * float(np.linalg.norm(coef[1])):
            out[f] = f"off arc: {r:.0f} px. Box on the ball? no: click it / a touch: m / fine: b"
    for f in frames:
        if labels[f] in ("none",) and pts.get(f - 1) is not None and pts.get(f + 1) is not None:
            out.setdefault(f, "blink: ball gone 1 frame. See it? click it / covered: h / truly gone: b")
    if src:
        src = {int(k): v for k, v in src.items()}
        run = []
        for f in sorted(src) + [10 ** 9]:
            if src.get(f) == "interp" and (not run or f == run[-1] + 1):
                run.append(f)
                continue
            if len(run) >= GUESS_RUN and any(near_touch(g) for g in run):
                out.setdefault(run[0], f"guessed: {len(run)} frames {run[0]}-{run[-1]} at a touch. Step d, click the ball where it's wrong")
            run = [f] if src.get(f) == "interp" else []
    return out


def touch_flags(contacts: dict) -> dict[int, str]:
    c = sorted((int(k), v) for k, v in contacts.items())
    out: dict[int, str] = {}
    for (f, a), (g, b) in zip(c, c[1:]):
        if g - f == 2 and a == b and a not in ("dead", "serve"):
            out[g] = f"gap: {a} at {f} and {g}. One touch? go to {f + 1}, m / two touches: b"
        if g - f == 1 and a != b and "dead" not in (a, b):
            out[g] = f"mixed: {a} at {f}, {b} at {g}. One touch = one type: m on the wrong one, m + right type"
    serve_open = None
    for f, v in c:
        if v == "serve":
            if serve_open is not None and f - serve_open > 3:
                out.setdefault(f, f"no end: rally from {serve_open} never ends. Find where the ball dies, m 9")
            if serve_open is None or f - serve_open > 3:
                serve_open = f
        elif v == "dead":
            if serve_open is None and dict(c).get(f - 1) != "dead":   # a run of "rally over" frames is one end
                out.setdefault(f, "no serve: serve in the video? m 1 at the hit / clip starts mid-rally: fine, b")
            serve_open = None
    return out


def _play(contacts: dict) -> list[tuple[int, int]]:
    """Serve -> rally over spans from the marks (evaluation.inplay without the clip length)."""
    c = sorted((int(k), v) for k, v in contacts.items())
    out, start = [], None
    for f, v in c:
        if v == "serve" and start is None:
            start = f
        elif v == "dead" and start is not None:
            out.append((start, f))
            start = None
    if start is not None:
        out.append((start, 10 ** 9))
    return out


def turn_flags(labels: dict, contacts: dict) -> dict[int, str]:
    labels = {int(k): v for k, v in labels.items()}
    pts = {f: np.array(v, float) for f, v in labels.items() if isinstance(v, list)}
    marks = sorted(int(k) for k in contacts)
    spans = _play(contacts)
    free = lambda f: all(abs(f - m) > TURN_FREE for m in marks)
    inplay = lambda f: any(a <= f <= b for a, b in spans)

    def vel(frames):
        p = [g for g in frames if g in pts]
        if len(p) < 2 or p[-1] == p[0]:
            return None
        return (pts[p[-1]] - pts[p[0]]) / (p[-1] - p[0])

    def turn(vb, va):
        if vb is None or va is None:
            return 0.0
        fast = max(np.linalg.norm(vb), np.linalg.norm(va))
        if fast < TURN_MIN_PX or fast > 200:                # slow: jitter; huge: a jump (own flag)
            return 0.0
        return float(np.linalg.norm(va - vb) / fast)

    out: dict[int, str] = {}
    best: dict[int, float] = {}
    for f in sorted(pts):                                   # visible: the sharpest frame of each turn
        if not inplay(f) or not free(f):
            continue
        t = turn(vel(range(f - TURN_K, f + 1)), vel(range(f, f + TURN_K + 1)))
        if t > TURN_MIN:
            best[f] = t
    for f in sorted(best):
        if best[f] >= max(best.get(g, 0.0) for g in range(f - TURN_K, f + TURN_K + 1)):
            out[f] = "turn: sharp turn, no touch. A touch: m + type (hidden: then v) / floor: m 9 / fine: b"
    hidden = sorted(f for f, v in labels.items() if v == "hidden")
    runs = []
    for f in hidden:
        if runs and f - runs[-1][1] <= 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    for a, b in runs:                                       # hidden: direction before vs after
        if b - a > TURN_HIDDEN_MAX or not inplay(a) or not all(free(g) for g in (a, b)):
            continue
        t = turn(vel(range(a - TURN_K - 2, a)), vel(range(b + 1, b + TURN_K + 3)))
        if t > TURN_MIN:
            out.setdefault(a, f"turn: behind a player ({a}-{b}). Touched there? m + type, then v / floor: m 9 / fine: b")
    return out


def flight_flags(flights: list) -> dict[int, str]:
    """{first frame: reason} for each 3D flight (from your labels) that can't be one arc."""
    out = {}
    for fl in flights:
        px, v = fl.get("median_px") or 0.0, fl.get("speed_start_mps") or 0.0
        if int(fl["f1"]) - int(fl["f0"]) >= FLIGHT_MIN_F and (px > FLIGHT_FIT_PX or v > FLIGHT_SPEED):
            out[int(fl["f0"])] = (f"flight: {fl['f0']}-{fl['f1']} impossible ({px:.0f} px, {v:.0f} m/s). Missed touch "
                                  f"or floor: m / box off the ball: click")
    return out


def labels_flights(stem: str, output=None) -> list:
    """The flights of output/<clip>/ball3d_labels.json (tools.labeled), [] if it isn't there."""
    import json

    from core.common import paths
    p = paths.clip_dir(stem, output or paths.OUTPUT) / "ball3d_labels.json"
    try:
        return json.load(open(p)).get("flights") or []
    except (OSError, ValueError):
        return []


def all_flags(verified: dict, flights: list | None = None) -> dict[int, str]:
    contacts = verified.get("contacts") or {}
    flags = ball_flags(verified.get("labels") or {}, contacts, verified.get("src"))
    for f, why in (list(touch_flags(contacts).items()) + list(turn_flags(verified.get("labels") or {}, contacts).items())
                   + list(flight_flags(flights or []).items())
                   + [(int(g), f"who: #{n}, but players are 1-12. m (removes it), m + type again, then the number")
                      for g, n in (verified.get("touched_by") or {}).items() if not 1 <= int(n) <= 12]):
        flags[f] = why if f not in flags else flags[f] + "; " + why
    return dict(sorted(flags.items()))
