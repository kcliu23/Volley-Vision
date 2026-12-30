"""events.json (core.events) and the first stats (core.stats)."""
from core.events import build, types_dp, zone
from core.stats import team_stats


def T(f, x, z, side=None, y=0.0, feet=None):
    return {"frame": f, "xyz": [x, y, z], "side": side if side is not None else (1 if x > 0 else -1),
            "time_s": f / 60, "toucher": {"number": None, "feet": feet}}


def test_zone_fivb_numbering():
    assert zone([-1.0, -3.0], -1) == 2          # near team: right is -y, front row
    assert zone([-1.0, 0.0], -1) == 3
    assert zone([-6.0, 3.0], -1) == 5
    assert zone([1.0, 3.0], 1) == 2             # far team: right is +y
    assert zone([10.0, 3.0], 1) == 1            # a server behind the end line: zone 1 lane
    assert zone(None, 1) is None


def test_typical_rally():
    ts = [T(0, 10.0, 2.4), T(60, -5.0, 1.2), T(100, -1.0, 1.8), T(130, -0.5, 2.7), T(200, 5.0, 1.0)]
    assert types_dp(ts) == ["serve", "reception", "set", "attack", "dig"]


def test_held_ball_before_serve_and_wrong_side_at_net():
    ts = [T(0, 8.0, 1.0), T(40, 10.0, 2.4), T(100, -5.0, 1.2),
          T(140, 0.6, 1.8, side=1),             # the set, put on the wrong side at the net
          T(170, -0.5, 2.7)]
    assert types_dp(ts) == ["other", "serve", "reception", "set", "attack"]


def test_unseen_serve_uses_rally_serve_side():
    ts = [T(60, 5.0, 1.2), T(100, 1.0, 1.8), T(130, 0.5, 2.7)]       # near served; the far team plays
    assert types_dp(ts, serve_side=-1) == ["reception", "set", "attack"]


def test_block_after_attack():
    ts = [T(0, 10.0, 2.4), T(60, -5.0, 1.2), T(100, -1.0, 1.8), T(130, -0.5, 2.8), T(135, 0.4, 2.6)]
    assert types_dp(ts)[-1] == "block"


def test_stats_and_reception_grade():
    ts = [T(0, 10.0, 2.4, feet=[10.5, 3.0]), T(60, -5.0, 1.2, feet=[-6.0, 0.0]),
          T(100, -1.0, 1.8, feet=[-1.0, -2.0]), T(130, -0.5, 2.7, feet=[-1.5, 2.5])]
    ev = build(ts, [{"f0": 0, "f1": 200, "serve_side": 1, "winner": -1, "end": "in", "near": 1, "far": 0}], "c")
    rec = [e for e in ev["events"] if e["type"] == "reception"][0]
    assert rec["quality"] == "A"                 # the set taken in zone 2, 1 m off the net
    st = team_stats(ev)
    assert st["teams"]["near"]["attack"]["attempts"] == 1 and st["teams"]["far"]["serves"] == 1
    assert st["side_out"] == 1.0                 # the receiving team won it
    assert st["teams"]["far"]["served_rallies"] == 1 and st["teams"]["far"]["serve_won"] == 0.0
    assert st["teams"]["near"]["served_rallies"] == 0 and st["teams"]["near"]["serve_won"] is None
    assert st["timing_s"]["set_to_attack"] == 0.5


def test_stats_by_zone_and_player():
    def ev(t, typ, zone=None, q=None, player=None):
        return {"rally": 1, "t": None, "team": t, "type": typ, "zone": zone, "quality": q, "player": player}
    E = [ev("far", "serve", player=9), ev("near", "reception", 1, "A", 3), ev("near", "set", 3, player=2),
         ev("far", "serve"), ev("near", "reception", 1, "error", 3), ev("far", "serve"),
         ev("near", "reception", 5, "B")]
    st = team_stats({"events": E, "rallies": []})
    z = st["teams"]["near"]["reception_by_zone"]
    assert z[1] == {"n": 2, "A": 1, "B": 0, "C": 0, "error": 1, "positive": 0.5}
    assert z[5]["positive"] == 1.0 and z[6] == {"n": 0, "A": 0, "B": 0, "C": 0, "error": 0, "positive": None}
    assert st["players"]["3"]["reception"]["n"] == 2 and st["players"]["3"]["reception"]["positive"] == 0.5
    assert st["players"]["2"]["touches"] == {"set": 1} and st["players"]["2"]["reception"]["n"] == 0
    assert st["players"]["9"]["team"] == "far"
    from tools.events import report
    lines = report(st)                                    # the printout doesn't crash and shows zone 1
    assert any("1  2  50%" in s for s in lines) and any(s.startswith("# 3 near receptions  2") for s in lines)


def test_player_serve_speed_and_jump_height():
    def ev(t, typ, player=None, speed=None, jump=None):
        return {"rally": 1, "t": None, "team": t, "type": typ, "zone": None, "quality": None,
                "player": player, "speed_mps": speed, "jump_height_m": jump, "attack_result": None}
    E = [ev("far", "serve", player=9, speed=20.0), ev("far", "serve", player=9, speed=24.0),
         ev("near", "reception", player=3), ev("near", "attack", player=3, jump=0.4),
         ev("near", "attack", player=3, jump=0.6), ev("near", "block", player=5),
         ev("near", "attack", player=5, jump=0.0)]            # a jump that rounds to 0 m: still a jump
    st = team_stats({"events": E, "rallies": []})
    p9, p3, p5 = st["players"]["9"], st["players"]["3"], st["players"]["5"]
    assert (p9["serve_avg_speed_mps"], p9["serve_max_speed_mps"]) == (22.0, 24.0)
    assert p3["jump"] == {"n": 2, "avg_m": 0.5, "max_m": 0.6}
    assert p5["jump"] == {"n": 1, "avg_m": 0.0, "max_m": 0.0}
    assert p5["serve_avg_speed_mps"] is None


def test_serve_that_stays_on_the_servers_side_is_no_reception():
    ts = [T(0, -6.4, 2.5), T(29, -0.8, 1.8)]                          # near serve into the net
    assert types_dp(ts, serve_side=-1) == ["serve", "other"]


def test_serve_is_hit_on_the_serving_teams_end():
    ts = [T(0, 3.8, 1.9), T(64, 8.0, 1.7), T(76, 9.5, 1.4)]          # near served (unseen); far end touches later
    assert types_dp(ts, serve_side=-1)[0] == "reception"


def test_one_contact_found_twice_is_not_two_touches():
    ts = [T(0, 2.5, 1.7), T(75, -5.4, 1.9), T(181, -3.2, 1.7), T(190, -3.0, 1.7), T(286, -3.4, 2.1)]
    assert types_dp(ts, serve_side=1) == ["serve", "reception", "set", "other", "attack"]


def test_clip_that_starts_mid_rally_has_no_serve():
    """test22: the video starts on a set; nothing is the serve, the 1st touch after the crossing is a dig."""
    ts = [T(0, -1.0, 2.0), T(30, -0.5, 2.7), T(90, 5.0, 1.0), T(130, 1.0, 1.8)]
    assert types_dp(ts) == ["set", "attack", "dig", "set"]
