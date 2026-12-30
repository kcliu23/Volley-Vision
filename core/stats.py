"""The first stats from events.json (notes/ANALYSIS_DESIGN.md section 4): counts over the events.
Per team, per FIVB zone 1-6 (where the receiver stood), and per player (touches with a number:
tools.ball3d_run --player-ids).

    serve       attempts (serves the 3D saw); served_rallies and serve_won (% of the rallies the
                team served that it won). Aces / errors: not yet (they need every reception seen).
                avg / max speed_mps, when ball3d was given to core.events.build
    reception   attempts, A / B / C / error, positive % (A + B); also per zone and per player.
                A team's serve targets are the other team's reception zones (how well they
                received where we served); aces the 3D missed aren't in them
    attack      attempts, kills, errors, in_play, efficiency = (kills - errors) / attempts (a
                first cut, core.events.build's attack_result — not FIVB's exact kill/error split);
                avg / max speed_mps
    set         avg pin_distance_m (how far inside the sideline, PIN_Y_M - |y|) and set_height_m
                (apex), and on_target % (within SET_PIN_GOOD_M of the pin and in the height band):
                both [guess] thresholds, check against a hand-graded game before trusting "on_target"
    timing      serve -> reception, reception -> set, set -> attack (s, medians); rally length
    side-out    the receiving team wins the rally / rallies with a known winner

Per player, alongside touches/reception/attack/sets: serve_avg_speed_mps, serve_max_speed_mps,
and jump {n, avg_m, max_m} from core.people.players.Player.jumps (a physics-fit gravity parabola
on their feet height, not a guess - see that module), for jumps a touch fell inside.
"""
from __future__ import annotations

from statistics import median

SET_PIN_GOOD_M = 1.0        # [guess] within this of the sideline counts as "to the pin"
SET_HEIGHT_BAND_M = (2.8, 4.5)  # [guess] too low (net risk) .. too high (slow, easy to defend)


def _med(v):
    return round(median(v), 2) if v else None


def _avg_max(v):
    return (round(sum(v) / len(v), 2), round(max(v), 2)) if v else (None, None)


def _grades(rec: list[dict]) -> dict:
    q = {g: sum(e["quality"] == g for e in rec) for g in ("A", "B", "C", "error")}
    graded = sum(q.values())
    return {"n": len(rec), **q, "positive": round((q["A"] + q["B"]) / graded, 2) if graded else None}


def _attack_stats(att: list[dict]) -> dict:
    n = len(att)
    k = sum(e["attack_result"] == "kill" for e in att)
    err = sum(e["attack_result"] == "error" for e in att)
    speeds = [e["speed_mps"] for e in att if e.get("speed_mps") is not None]
    avg_speed, max_speed = _avg_max(speeds)
    return {"attempts": n, "kills": k, "errors": err, "in_play": n - k - err,
            "efficiency": round((k - err) / n, 2) if n else None,
            "avg_speed_mps": avg_speed, "max_speed_mps": max_speed}


def _set_stats(sets: list[dict]) -> dict:
    pins = [e["pin_distance_m"] for e in sets if e.get("pin_distance_m") is not None]
    heights = [e["set_height_m"] for e in sets if e.get("set_height_m") is not None]
    on_target = [e for e in sets if e.get("pin_distance_m") is not None and e.get("set_height_m") is not None
                 and e["pin_distance_m"] <= SET_PIN_GOOD_M and SET_HEIGHT_BAND_M[0] <= e["set_height_m"] <= SET_HEIGHT_BAND_M[1]]
    graded = [e for e in sets if e.get("pin_distance_m") is not None and e.get("set_height_m") is not None]
    return {"n": len(sets), "avg_pin_distance_m": round(sum(pins) / len(pins), 2) if pins else None,
            "avg_height_m": round(sum(heights) / len(heights), 2) if heights else None,
            "on_target": round(len(on_target) / len(graded), 2) if graded else None}


def team_stats(ev: dict) -> dict:
    E, R = ev["events"], ev["rallies"]
    out = {}
    for team in ("near", "far"):
        mine = [e for e in E if e["team"] == team]
        rec = [e for e in mine if e["type"] == "reception"]
        q = {g: sum(e["quality"] == g for e in rec) for g in ("A", "B", "C", "error")}
        graded = sum(q.values())
        serves = [e for e in mine if e["type"] == "serve"]
        serve_speeds = _avg_max([e["speed_mps"] for e in serves if e.get("speed_mps") is not None])
        out[team] = {
            "serves": len(serves), "serve_avg_speed_mps": serve_speeds[0], "serve_max_speed_mps": serve_speeds[1],
            "receptions": len(rec), "reception_quality": q,
            "reception_positive": round((q["A"] + q["B"]) / graded, 2) if graded else None,
            "sets": _set_stats([e for e in mine if e["type"] == "set"]),
            "attack": _attack_stats([e for e in mine if e["type"] == "attack"]),
            "blocks": sum(e["type"] == "block" for e in mine),
            "digs": sum(e["type"] == "dig" for e in mine),
            "reception_by_zone": {z: _grades([e for e in rec if e["zone"] == z]) for z in range(1, 7)},
        }
    players = {}
    for e in E:
        if e.get("player") is not None:
            p = players.setdefault(str(e["player"]), {"team": e["team"], "touches": {}})
            p["touches"][e["type"]] = p["touches"].get(e["type"], 0) + 1
    for k, p in players.items():
        mine = [e for e in E if str(e.get("player")) == k]
        p["reception"] = _grades([e for e in mine if e["type"] == "reception"])
        p["attack"] = _attack_stats([e for e in mine if e["type"] == "attack"])
        p["sets"] = _set_stats([e for e in mine if e["type"] == "set"])
        serve_speed = _avg_max([e["speed_mps"] for e in mine if e["type"] == "serve" and e.get("speed_mps") is not None])
        p["serve_avg_speed_mps"], p["serve_max_speed_mps"] = serve_speed
        jumps = [e["jump_height_m"] for e in mine if e.get("jump_height_m") is not None]
        p["jump"] = {"n": len(jumps), "avg_m": round(sum(jumps) / len(jumps), 2) if jumps else None,
                     "max_m": round(max(jumps), 2) if jumps else None}
    gaps = {"serve_to_reception": [], "reception_to_set": [], "set_to_attack": []}
    pairs = {("serve", "reception"): "serve_to_reception", ("reception", "set"): "reception_to_set",
             ("set", "attack"): "set_to_attack"}
    for a, b in zip(E, E[1:]):
        k = pairs.get((a["type"], b["type"]))
        if k and a["rally"] == b["rally"] and a["t"] is not None and b["t"] is not None:
            gaps[k].append(b["t"] - a["t"])
    fps_t = [(e["rally"], e["t"]) for e in E if e["t"] is not None]
    lengths = []
    for r in R:
        ts = [t for ri, t in fps_t if ri == r["id"]]
        if len(ts) >= 2:
            lengths.append(max(ts) - min(ts))
    known = [r for r in R if r["winner"] and r["serve_team"]]
    side_out = [r["winner"] != r["serve_team"] for r in known]
    for team in out:                                       # points won on our own serve (break points)
        mine = [r["winner"] == team for r in known if r["serve_team"] == team]
        out[team]["served_rallies"] = len(mine)
        out[team]["serve_won"] = round(sum(mine) / len(mine), 2) if mine else None
    return {"teams": out, "players": players, "timing_s": {k: _med(v) for k, v in gaps.items()} | {"rally_length": _med(lengths)},
            "side_out": round(sum(side_out) / len(side_out), 2) if side_out else None,
            "rallies": len(R), "rallies_with_winner": len(known)}
