import json
from pathlib import Path

from tools.publish_media import _ball_path


def test_ball_path_keeps_only_free_flight_frames(tmp_path):
    ball3d = {
        "flights": [{"free_flight": True}, {"free_flight": False}],
        "frames": {
            "0": {"xyz": [1.111, 2.222, 0.5], "flight": 0},
            "1": {"xyz": [1.5, 2.5, 0.6], "flight": 0},
            "2": {"xyz": [9.0, 9.0, 0.1], "flight": 1},   # held/rolling - dropped
        },
    }
    src = tmp_path / "ball3d.json"
    src.write_text(json.dumps(ball3d))
    out = _ball_path(src, tmp_path)
    assert json.loads(Path(out).read_text()) == [[0, 1.11, 2.22], [1, 1.5, 2.5]]
