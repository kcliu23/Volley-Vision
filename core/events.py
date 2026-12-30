"""events.json: one row per touch, with its rally, team, player, type, zone (notes/ANALYSIS_DESIGN.md
section 3). Built from what the pipeline already writes: touches.json (the 3D fit's touches, their
side and toucher) and rallies.json (core.scene3d.rallies: start, end, winner, score).

The type comes from types_dp, not from a model: the cheapest touch sequence the rules allow
(serve, then per team 1st touch = reception after the serve, else dig; 2nd = set; 3rd = attack;
a touch up at the tape right after the other team's attack = block). A block doesn't count as
one of the team's touches (FIVB 14.4.1): after it, the next touch by either team starts that
team's count again (core.rules.sequence counts the same way).
"""
from __future__ import annotations

import math

from core.rules.fivb import BLOCK_BELOW_TAPE_M, BLOCK_NEAR_M, NET_H_MEN_M, SERVE_HIT_X_M, SERVE_LOOK, SERVE_START_Z_M

TEAM = {-1: "near", 1: "far"}
ATTACK_LINE_M = 3.0
LANE_M = 1.5              # the middle lane is |y| <= 1.5 m (three 3 m lanes across 9 m)
PIN_Y_M = 4.5             # the sidelines (antennas stand on them): how "near the pin" a set is
TOUCH_FLIGHT_TOL = 3      # frames either side: match a touch to the flight that starts right after it


def zone(xy, side: int) -> int | None:
    """FIVB zone 1-6 of a floor spot (court metres, +x far) on that team's side, from the team's
    view facing the net (near team: right is -y; far team: right is +y). Off the court: the zone
    of the nearest lane / row (a server behind the end line is in their back row lane)."""
    if xy is None or side not in (-1, 1):
        return None
    x, y = float(xy[0]), float(xy[1])
    right = side * y             # + = to the team's right (near: -y, far: +y)
    lane = "r" if right > LANE_M else ("l" if right < -LANE_M else "m")
    front = abs(x) <= ATTACK_LINE_M
    return {("r", True): 2, ("m", True): 3, ("l", True): 4,
            ("r", False): 1, ("m", False): 6, ("l", False): 5}[(lane, front)]


TOUCH_FLIGHT_MAX_GAP = 15  # frames: a flight starting later than this after the touch isn't it
                            # (the fit lost the ball in between) — leave speed/height/pin None


def _flight_after(frame: int, flights: list[dict] | None) -> dict | None:
    """The flight that starts right after this touch, within TOUCH_FLIGHT_TOL..TOUCH_FLIGHT_MAX_GAP
    frames: the ball's outgoing speed and (for a set) apex belong to this flight, not the touch's
    own frame."""
    if not flights:
        return None
    cand = [f for f in flights if frame - TOUCH_FLIGHT_TOL <= f["f0"] <= frame + TOUCH_FLIGHT_MAX_GAP]
    return min(cand, key=lambda f: f["f0"]) if cand else None


def build(touches: list[dict], rallies: list[dict], clip: str, fps: float | None = None,
          net_h: float = NET_H_MEN_M, z_model: dict | None = None, ball3d: dict | None = None) -> dict:
    """touches: touches.json["touches"]; rallies: rallies.json["rallies"]. ball3d (optional):
    ball3d.json, for speed/height/angle fields that ride on the 3D fit's own flights:
      speed_mps       the outgoing ball speed right after this touch (any type): flight's speed_start_mps
      set_height_m    (set only) that flight's apex: how high the set actually went
      pin_distance_m  (set only) how far inside the sideline the set landed sideways, PIN_Y_M - |y|
                       at the touch itself (a set barely drifts sideways before being hit again,
                       so the touch position is a fair stand-in for "where the set ends up")
      attack_land     (attack only, the rally's LAST real touch, end == "in") {xy, angle_deg, zone}:
                       where it landed and the angle off the net-perpendicular (0 = line)
      attack_result   (attack only) "kill" / "error" / "in_play": in_play unless this was the
                       rally's last real touch; "kill"/"error" only once both this touch's team
                       and the rally's winner are known (else left None, same as core.stats
                       already excludes unknown-winner rallies from side_out/serve_won) — not
                       FIVB's exact kill/error rulebook (e.g. a blocked attack and a hitting error
                       both read as "error" here), a first cut
    speed_mps/set_height_m/pin_distance_m are None when ball3d isn't given or doesn't cover this
    touch's moment; attack_land/attack_result follow the rules above regardless of ball3d.

    jump_height_m: the toucher's core.people.players.Player.jumps peak height for the jump this
    touch fell inside (None standing, or without pose/player tracks)."""
    flights = (ball3d or {}).get("flights")
    R, E = [], []
    for ri, r in enumerate(rallies, 1):
        ts = [t for t in touches if r["f0"] - 3 <= t["frame"] <= r["f1"]]
        R.append({"id": ri, "f0": r["f0"], "f1": r["f1"], "serve_team": TEAM.get(r.get("serve_side")),
                  "winner": TEAM.get(r.get("winner")), "end": r.get("end"),
                  "score": [r.get("near"), r.get("far")]})
        kinds = types_dp(ts, net_h, z_model, r.get("serve_side"))
        # the rally window often picks up a trailing "other" touch past the real last play (the 3D
        # fit inventing a touch near a bad floor landing, same issue as night/2026-12-18's test31
        # fix) — so "the attack was the rally's last touch" means last of the REAL (non-"other")
        # touches, not literally the last of `ts`
        last_real = max((i for i, k in enumerate(kinds) if k != "other"), default=-1)
        for seq, (t, kind) in enumerate(zip(ts, kinds), 1):
            who = t.get("toucher") or {}
            feet, xyz, side = who.get("feet"), t.get("xyz"), t.get("side")
            team = TEAM.get(side)
            fl = _flight_after(t["frame"], flights)
            speed = fl.get("speed_start_mps") if fl else None
            set_height = pin_dist = attack_land = attack_result = None
            if kind == "set":
                set_height = fl.get("apex_m") if fl else None
                pin_dist = round(PIN_Y_M - abs(xyz[1]), 2) if xyz is not None else None
            elif kind == "attack":
                is_last = seq - 1 == last_real
                winner = R[-1]["winner"]
                if not is_last:
                    attack_result = "in_play"
                elif team in ("near", "far") and winner in ("near", "far"):
                    attack_result = "kill" if team == winner else "error"
                # else: last touch, but team or winner unresolved — leave attack_result None,
                # same as core.stats already excludes unknown-winner rallies from side_out/serve_won
                land = r.get("land") if is_last and r.get("end") == "in" else None
                if land is not None and xyz is not None and side in (-1, 1):
                    dx, dy = land[0] - xyz[0], land[1] - xyz[1]
                    attack_land = {"xy": land, "zone": zone(land, -side),
                                   "angle_deg": round(math.degrees(math.atan2(abs(dy), abs(dx))), 1) if dx or dy else None}
            E.append({"rally": ri, "seq": seq, "frame": t["frame"],
                      "t": t.get("time_s", round(t["frame"] / fps, 3) if fps else None),
                      "team": team, "player": who.get("number"), "type": kind,
                      "player_xy": feet, "zone": zone(feet, side),
                      "ball_xyz": xyz, "quality": None, "conf": None, "speed_mps": speed,
                      "set_height_m": set_height, "pin_distance_m": pin_dist,
                      "attack_result": attack_result, "attack_land": attack_land,
                      "jump_height_m": who.get("jump_height_m")})
    _grade_receptions(E)
    return {"schema": 1, "clip": clip, "rallies": R, "events": E}


SETTER_A_NET_M = 2.0      # [guess, design section 4] the setter within this of the net, zone 2-3: A
SETTER_B_NET_M = 3.5      # [guess] ... within this (or front row elsewhere): B; further: C


def _grade_receptions(E: list[dict]):
    """Reception quality from the setter's spot at the next touch (design section 4). Without a
    setter yet (no lineup), the team's next touch stands in for the set."""
    for i, e in enumerate(E):
        if e["type"] != "reception":
            continue
        nxt = E[i + 1] if i + 1 < len(E) and E[i + 1]["rally"] == e["rally"] else None
        if nxt is None or nxt["team"] != e["team"]:
            e["quality"] = "error"                         # ace / shank / overpass
            continue
        xy = nxt["player_xy"]
        if xy is None:
            continue
        d = abs(float(xy[0]))
        if nxt["zone"] in (2, 3) and d <= SETTER_A_NET_M:
            e["quality"] = "A"
        elif d <= SETTER_B_NET_M:
            e["quality"] = "B"
        else:
            e["quality"] = "C"


# --- types as the cheapest legal sequence (order = hard rules, height and side = evidence) -------

TYPE_Z = {"P1": (1.3, 0.45), "P2": (1.75, 0.3), "P3": (2.65, 0.4)}   # ball height at the touch (m):
                         # mean, sd per 1st / 2nd / 3rd touch [fit on holdouts 1-10, Nov 19; check
                         # with evaluation.events_eval --folds before trusting]
OVER_COST = 2.5          # [guess] nats: the ball sent over on the 1st or 2nd touch (overpass, dump)
INVENTED_COST = 3.0      # [guess] nats: a touch the 3D made up (2.2 per 10 real ones, Nov 18)
SIDE_COST_FAR = 2.5      # [guess] nats: the 3D's side overruled, away from the net ...
SIDE_COST_NET = 0.5      # ... and within NET_UNSURE_M of it (one camera: depth is weak there)
NET_UNSURE_M = 1.5
MID_LATER_COST = 1.0     # [guess] nats: a clip that starts mid-rally opens on its team's 2nd/3rd touch
DUP_S = 0.2              # [guess] a touch this soon after one on the same side, away from the net, is
DUP_COST = 0.5           # usually the same contact found twice: calling it made up is cheap


def _emit(t, kind: str, z_model: dict) -> float:
    xyz = t.get("xyz")
    if xyz is None or kind not in z_model:
        return 0.0
    mu, sd = z_model[kind]
    return 0.5 * ((xyz[2] - mu) / sd) ** 2 + math.log(sd)


def _side_cost(t, team: int) -> float:
    s, xyz = t.get("side"), t.get("xyz")
    if s not in (-1, 1) or s == team:
        return 0.0
    return SIDE_COST_NET if xyz is not None and abs(xyz[0]) < NET_UNSURE_M else SIDE_COST_FAR


def types_dp(touches: list[dict], net_h: float = NET_H_MEN_M, z_model: dict | None = None,
             serve_side: int | None = None) -> list[str]:
    """The type of each touch of ONE rally: the cheapest sequence the rules allow. serve_side: the
    serving team from the rally finder (the server behind the end line, core.scene3d.rallies):
    when no touch is far back and high (a serve the 3D didn't see: often the near server, behind
    the camera) and the first touch is on the other side, the serve isn't among the touches."""
    z_model = z_model or TYPE_Z
    if not touches:
        return []
    sv = next((i for i, t in enumerate(touches[:SERVE_LOOK]) if t.get("xyz") is not None
               and abs(t["xyz"][0]) >= SERVE_HIT_X_M and t["xyz"][2] >= SERVE_START_Z_M
               and (serve_side not in (-1, 1) or (t["xyz"][0] > 0) == (serve_side > 0))), None)   # not the other end
    mid = sv is None and serve_side not in (-1, 1)  # no serve seen or known: the clip starts mid-rally
    if mid:
        s0 = touches[0].get("side")
        s0 = s0 if s0 in (-1, 1) else (1 if (touches[0].get("xyz") or [1])[0] > 0 else -1)
        sv = -1                                     # the first touch is a dig (1st), set (2nd) or attack (3rd)
    elif sv is None and serve_side in (-1, 1) and touches[0].get("side") == -serve_side:
        sv, st = -1, serve_side                     # the serve is not among the touches
    else:
        sv = sv or 0
        st = touches[sv].get("side")
        if st not in (-1, 1):
            st = 1 if (touches[sv].get("xyz") or [1])[0] > 0 else -1
    # state: (kind of the last real touch, its team) -> (cost, path)
    best = ({("P3", -s0): (0.0, []), ("P1", s0): (MID_LATER_COST, []), ("P2", s0): (MID_LATER_COST, [])}
            if mid else {("S", st): (0.0, [])})
    nxt_of = {"S": [("P1", -1, 0.0)], "P1": [("P2", 1, 0.0), ("P1", -1, OVER_COST)],
              "P2": [("P3", 1, 0.0), ("P1", -1, OVER_COST)], "P3": [("P1", -1, 0.0), ("B", -1, 0.0)],
              "B": [("P1", 1, 0.0), ("P1", -1, 0.0)]}
    prev_t = touches[sv] if sv >= 0 else None
    for t in touches[sv + 1:]:
        new: dict = {}
        xyz = t.get("xyz")
        blockable = xyz is not None and abs(xyz[0]) < BLOCK_NEAR_M and xyz[2] > net_h - BLOCK_BELOW_TAPE_M
        dup = (prev_t is not None and not blockable and t.get("side") in (-1, 1) and t.get("side") == prev_t.get("side")
               and None not in (t.get("time_s"), prev_t.get("time_s")) and t["time_s"] - prev_t["time_s"] < DUP_S)
        prev_t = t
        for (k, team), (c, path) in best.items():
            opts = [(k, team, DUP_COST if dup else INVENTED_COST, "O")]  # made up: nothing changes
            for k2, same, extra in nxt_of[k]:
                if k2 == "B" and not blockable:
                    continue
                if k == "S" and t.get("side") == team:
                    continue                                             # still on the server's side: the serve didn't cross
                team2 = team * same
                opts.append((k2, team2, extra + _emit(t, k2, z_model) + _side_cost(t, team2), k2))
            for k2, team2, cc, lab in opts:
                tot = c + cc
                if tot < new.get((k2, team2), (math.inf,))[0]:
                    new[(k2, team2)] = (tot, path + [(lab, team2)])
        best = new
    _, path = min(best.values(), key=lambda v: v[0])
    out = [] if sv < 0 else ["other"] * sv + ["serve"]
    prev = "P3" if mid else "S"                     # mid-rally: a 1st touch is a dig, not a reception
    for lab, _team in path:
        if lab == "O":
            out.append("other")
            continue
        out.append({"P1": "reception" if prev == "S" else "dig", "P2": "set", "P3": "attack", "B": "block"}[lab])
        prev = lab
    return out
