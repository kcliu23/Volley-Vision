import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.publish_media import _ball_path, _player_path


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


class _FakePlayer:
    def __init__(self, id_, frames, ground):
        self.id = id_
        self.frames = frames
        self.ground = np.array(ground, float)


def test_player_path_keeps_only_numbered_players_with_a_floor_position(tmp_path, monkeypatch):
    stem = "test_player_path_stem"
    cam_path = Path("data/cameras") / f"{stem}.json"
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: True if self == cam_path else real_exists(self))

    players = [
        _FakePlayer(3, [10, 11], [[1.0, 2.0], [1.5, 2.5]]),       # numbered: kept
        _FakePlayer(1001, [10], [[0.0, 0.0]]),                    # unnamed tracker fragment: dropped
        _FakePlayer(4, [10], [[np.nan, np.nan]]),                 # not on the floor this frame: dropped
        _FakePlayer(5, [10], [[412.8, 3.0]]),                     # bad homography/pose outlier: dropped
        _FakePlayer(6, [10], [[5.0, np.nan]]),                    # finite x, NaN y: dropped too
    ]
    with patch("core.geometry.camera.Camera.load", return_value=object()), \
         patch("core.people.players.load_people", return_value=players):
        out = _player_path(stem, str(tmp_path), 30.0, tmp_path)
    rows = json.loads(Path(out).read_text())
    assert rows == [[10, 3, 1.0, 2.0], [11, 3, 1.5, 2.5]]
