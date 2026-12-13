"""core.common.label_checks: frames to re-check in your labels; tools.review: who touched it."""
from core.common.label_checks import ball_flags, touch_flags
from tools.review import Review


def _line(n=40, step=10.0, start=0):
    return {f: [100 + step * (f - start), 300 + 0.5 * (f - start) ** 2 * 0.2] for f in range(start, start + n)}


def test_clean_flight_has_no_flags():
    assert ball_flags(_line()) == {}


def test_one_wrong_click_is_flagged():
    L = _line(); L[20] = [900.0, 50.0]
    F = ball_flags(L)
    assert 20 in F or 21 in F


def test_screen_recording_repeat_is_not_a_flag():
    L = _line()
    L[15] = list(L[14])                       # picture repeated ...
    for f in range(16, 40):                   # ... then a skipped frame to catch up: same path, one frame later
        L[f] = [100 + 10.0 * (f + 0), 300 + 0.5 * f ** 2 * 0.2]
    L = {f: v for f, v in L.items()}
    F = ball_flags(L)
    assert not any(14 <= f <= 17 for f in F), F


def test_blink_is_flagged():
    L = _line(); L[10] = "none"
    assert 10 in ball_flags(L)


def test_touch_gap_and_mixed_and_rally_marks():
    F = touch_flags({"10": "set", "12": "set", "30": "pass", "31": "dig", "50": "dead"})
    assert 12 in F and "gap" in F[12]
    assert 31 in F and "mixed" in F[31]
    assert 50 in F and "no serve" in F[50]
    assert touch_flags({"5": "serve", "40": "pass", "41": "pass", "90": "dead"}) == {}


def _review(verified=None):
    N = 50
    P = {"n": N, "fps": 30, "width": 1920, "height": 1080,
         "frames": [{"xy": [900, 500], "box": [30, 30], "doubt": []} for _ in range(N)],
         "segments": [{"f0": 0, "f1": N - 1, "kind": "rally"}]}
    return Review(P, verified, None)


def test_toucher_saved_removed_with_the_touch_and_undone():
    R = _review()
    R.set_contact(10, "set"); R.set_toucher(10, 7)
    assert R.to_json("v.mov")["touched_by"] == {"10": 7}
    R.set_contact(10, None)
    assert R.touched_by == {}
    R.undo()
    assert R.touched_by == {10: 7} and R.contacts == {10: "set"}
    assert Review(R.P, R.to_json("v.mov")).touched_by == {10: 7}


def test_unseen_touch_toggle_saves_and_undoes():
    R = _review()
    R.set_contact(10, "serve")
    assert R.toggle_unseen(10) is True
    J = R.to_json("v.mov")
    assert J["unseen"] == [10]
    assert Review(R.P, J).unseen == {10}
    R.undo()
    assert 10 not in R.unseen
    assert R.toggle_unseen(11) is None             # no touch there
    R.set_contact(12, "dead")
    assert R.toggle_unseen(12) is None             # a rally-over mark isn't a touch
    R.toggle_unseen(10); R.set_contact(10, None)
    assert R.to_json("v.mov")["unseen"] == []


def test_unseen_touch_not_scored():
    from evaluation.touches3d import your_touches
    V = {"contacts": {"5": "serve", "20": "pass", "40": "set", "41": "set"}, "unseen": [40]}
    assert your_touches(V) == [(20, 20, "pass")]


def test_rally_guesses():
    R = _review()
    R.load_guesses([{"f0": 5, "f1": 30}])
    assert R.open_guesses() == [5, 30]
    assert R.next_guess(10) == 30 and R.next_guess(40) == 5        # wraps around
    assert R.accept_guess(5) == "serve" and R.contacts[5] == "serve"
    assert R.open_guesses() == [30]
    R.set_contact(40, "dead")                                      # your own rally over nearby: guess done
    assert R.open_guesses() == []
    assert R.accept_guess(30) is None
    R.undo(); R.undo()
    assert R.open_guesses() == [5, 30]


def test_reject_rally_guess():
    R = _review()
    R.load_guesses([{"f0": 5, "f1": 30}, {"f0": 500, "f1": 600}])
    assert R.reject_guess(10) is None                              # no guess at this frame
    assert R.reject_guess(500) == "serve"
    assert R.open_guesses() == [5, 30, 600] and 500 not in R.contacts   # a rejection is not a mark
    assert R.reject_guess(500) is None                             # already rejected
    J = R.to_json("x.mp4")
    assert J["not_rally"] == {"500": "serve"}
    R2 = _review(J)                                                # survives a restart
    R2.load_guesses([{"f0": 5, "f1": 30}, {"f0": 520, "f1": 600}])  # rerun moved it a little: still gone
    assert R2.open_guesses() == [5, 30, 600]
    R.undo()
    assert R.open_guesses() == [5, 30, 500, 600]


def _seg(f0, f1, p0, v):
    return {str(f): [p0[0] + v[0] * (f - f0), p0[1] + v[1] * (f - f0)] for f in range(f0, f1)}


def test_turn_flag_unmarked_touch_and_hidden():
    from core.common.label_checks import turn_flags
    L = _seg(0, 50, (100, 100), (10, 5)) | _seg(50, 100, (600, 350), (10, -8))     # turns at 50
    C = {"0": "serve", "99": "dead"}
    assert list(turn_flags(L, C)) == [50]
    assert turn_flags(L, C | {"52": "pass"}) == {}                                   # marked: fine
    H = dict(L)
    for f in range(47, 54):
        H[str(f)] = "hidden"
    assert list(turn_flags(H, C)) == [47]                                            # out of hidden going up
    straight = _seg(0, 100, (100, 100), (10, 5))
    assert turn_flags(straight, C) == {}
    assert turn_flags(L, {}) == {}                                                   # not in play: no flag


def test_play_steps_keeps_speed():
    from tools.review import play_steps
    assert play_steps(0.005, 60, 1.0) == 0                          # too soon: wait
    assert play_steps(0.030, 60, 1.0) == 1
    assert play_steps(0.030, 60, 2.0) == 3                          # 2x on 60 fps: skip frames to keep up
    assert play_steps(0.030, 60, 4.0) == 7
    assert play_steps(1.0, 60, 4.0) == 8                            # a slow draw doesn't leap


def test_flight_check_flags_impossible_label_flights():
    """test15 / test19: a missed block or landing makes the 3D force one 117 px / 87 m/s arc."""
    from core.common.label_checks import all_flags, flight_flags
    good = {"f0": 0, "f1": 81, "median_px": 2.3, "speed_start_mps": 8.2}
    bad_fit = {"f0": 345, "f1": 406, "median_px": 117.2, "speed_start_mps": 43.1}
    bad_speed = {"f0": 648, "f1": 668, "median_px": 6.0, "speed_start_mps": 87.4}
    assert set(flight_flags([good, bad_fit, bad_speed])) == {345, 648}
    assert all_flags({"labels": {}, "contacts": {}}, [bad_fit])[345].startswith("flight:")
    assert all_flags({"labels": {}, "contacts": {}}) == {}


def test_off_arc_allows_more_on_a_fast_blurred_ball():
    """A click 15 px off on a slow ball is flagged; on a 60 px/frame streak it is fine."""
    from core.common.label_checks import ball_flags
    for step, flagged in ((5, True), (60, False)):
        L = {str(f): [100.0 + step * f, 500.0] for f in range(20)}
        L["10"] = [100.0 + step * 10, 515.0]
        assert (10 in ball_flags(L)) == flagged


def test_who_outside_1_to_12_is_flagged():
    """test21 286: a typed #32 put the touch on the far side (7-12) and bent the 3D."""
    from core.common.label_checks import all_flags
    f = all_flags({"labels": {}, "contacts": {"286": "hit"}, "touched_by": {"286": 32, "253": 11}})
    assert list(f) == [286] and f[286].startswith("who:")


def test_flight_check_skips_flights_too_short_to_fit():
    from core.common.label_checks import flight_flags
    assert flight_flags([{"f0": 232, "f1": 233, "median_px": 19.0, "speed_start_mps": 0.0}]) == {}
