"""Rallies and the score (core.scene3d.rallies)."""
from core.scene3d.rallies import _serve_dir, find_rallies, score


def B(points, chains=None, fps=60.0):
    """points: {frame: (x, y, z)}; one flight per chain (default all in chain 0)."""
    chains = chains or [(min(points), max(points))]
    fl = [{"f0": a, "f1": b, "chain": i} for i, (a, b) in enumerate(chains)]
    return {"fps": fps, "flights": fl, "frames": {str(f): {"xyz": list(p)} for f, p in points.items()}}


def arc(f0, f1, x0, x1, top=4.0, z0=2.5, z1=0.2):
    """From z0 up to about top and down to z1 (default: the floor) at x1."""
    n = f1 - f0
    return {f0 + i: (x0 + (x1 - x0) * i / n, 0.0,
                     z0 + (z1 - z0) * (i / n) + top * 4 * (i / n) * (1 - i / n)) for i in range(n + 1)}


def test_lands_in_far_side_near_wins():
    r = find_rallies(B(arc(0, 100, -10, 5)), [{"frame": 0, "kind": "serve", "side": -1}])
    assert r[0].end == "in" and r[0].winner == -1


def test_out_after_far_touch_near_wins():
    pts = arc(0, 60, -10, 3, z1=1.0) | arc(61, 120, 3, -14, z0=1.0)            # far team sends it long, past our end line
    r = find_rallies(B(pts), [{"frame": 0, "kind": "serve", "side": -1}, {"frame": 61, "kind": "touch", "side": 1}])
    assert r[0].end == "out" and r[0].winner == -1


def test_pieces_join_until_the_floor_and_next_serve_decides():
    pts = {f: (-10 + f * 0.25, 0.0, 2.5 + 0.02 * f) for f in range(0, 41)}       # served, ball lost mid-air
    pts |= {f: (1.0 + (f - 80) * 0.05, 0.0, 3.0) for f in range(80, 100)}           # seen again, no landing
    pts |= arc(400, 500, 10, -3)
    chains = [(0, 40), (80, 99), (400, 500)]
    T = [{"frame": 0, "kind": "serve", "side": -1}, {"frame": 400, "kind": "serve", "side": 1}]
    r = find_rallies(B(pts, chains), T)
    assert len(r) == 2 and r[0].f0 == 0 and r[0].winner == 1        # the far team serves next: they won it
    rows = score(r)
    assert (rows[-1]["near"], rows[-1]["far"]) == (0, 2)


def test_serve_dir_from_the_flight_over_the_net():
    fr = {f: [-8.0 + 0.1 * (f - 100), 0.0, 2.5] for f in range(100, 160)}       # near end -> far
    flights = [{"f0": 100, "f1": 159, "net_crossing": {"clears_net_by_m": 0.5}}]
    assert _serve_dir(flights, fr, 95, 60.0) == -1                              # near served
    assert _serve_dir(flights, {f: [-x, y, z] for f, (x, y, z) in fr.items()}, 95, 60.0) == 1
    assert _serve_dir(flights, fr, 400, 60.0) is None                           # no flight near the start


def test_given_span_snaps_to_serve_and_finds_landing():
    pts = arc(100, 200, -10, 5)                                     # served, lands in on the far side
    T = [{"frame": 100, "kind": "serve", "side": -1}]
    r = find_rallies(B(pts), T, spans=[(80, 229)])                  # learned edges are off by windows
    assert (r[0].f0, r[0].f1, r[0].end, r[0].winner) == (100, 200, "in", -1)


def test_given_span_lands_a_little_past_its_own_end():
    """The learned finder (core.rally.pass_b) can cut a span a little before the ball's real floor
    contact (test31: predicted end 20 frames early, "lost" instead of the clean landing right after)
    - look a little further for one instead of taking the given end as final."""
    pts = arc(100, 250, -10, 5)                                     # lands in on the far side at 250
    T = [{"frame": 100, "kind": "serve", "side": -1}]
    r = find_rallies(B(pts), T, spans=[(80, 230)])                  # given span ends 20 frames early
    assert (r[0].f1, r[0].end, r[0].winner) == (250, "in", -1)


def test_given_span_too_far_from_any_landing_stays_lost():
    """The extension is bounded: a span cut far short of any real contact is still reported lost,
    not stretched arbitrarily far looking for one."""
    pts = arc(100, 250, -10, 5)
    T = [{"frame": 100, "kind": "serve", "side": -1}]
    r = find_rallies(B(pts), T, spans=[(80, 110)])                  # 140 frames short: past EXTEND_LAND_S
    assert r[0].end == "lost"


def test_impossibly_fast_serve_touch_starts_nothing():
    b = B(arc(0, 80, -10, -9, top=0.3, z0=1.5))                     # low ball: only a serve touch starts it
    T = [{"frame": 0, "kind": "serve", "side": -1}]
    b["flights"][0]["speed_start_mps"] = 12.0
    assert len(find_rallies(b, T)) == 1
    b["flights"][0]["speed_start_mps"] = 84.5                       # 3D noise, not a serve
    assert find_rallies(b, T) == []


def test_toss_before_the_serve_hit_is_not_a_serve():
    from tools.ball3d_run import toss_to_serve
    toss, hit, pass_ = (100, "serve", [10.0, 2.4, 1.5]), (136, "touch", [9.2, 2.5, 2.3]), (200, "touch", [-5.0, 0.0, 1.0])
    assert toss_to_serve([toss, hit, pass_], 60.0, 5.5) == [(136, "serve", [9.2, 2.5, 2.3]), pass_]
    serve, rec = (100, "serve", [-6.4, -2.0, 2.5]), (129, "touch", [-0.8, -0.5, 1.8])   # into the net: kept
    assert toss_to_serve([serve, rec], 60.0, 5.5) == [serve, rec]
