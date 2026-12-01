from evaluation.winners_eval import reference_winners, score_winners


def test_reference_winner_is_next_server_and_last_from_final_score():
    w, ok = reference_winners([-1, 1, 1, -1], {"near": 2, "far": 2})
    assert w == [1, 1, -1, -1] and ok                       # last: near, so it adds up to 2:2
    w, ok = reference_winners([-1, 1, 1, -1], {"near": 3, "far": 3})
    assert w[-1] is None and not ok                         # can't add up: a serve is misread


def test_score_winners_matches_by_overlap_and_counts_misses():
    serves = [(100, 200), (400, None), (900, 1000)]
    det = [{"f0": 90, "f1": 210, "winner": 1, "why": ""}, {"f0": 410, "f1": 600, "winner": 1, "why": ""}]
    S = score_winners(serves, [1, -1, 1], det)
    assert S["right"] == 1 and S["judged"] == 2 and S["missed"] == 1
