import io
import json
import re
from pathlib import Path
from unittest.mock import patch

from tools.ball3d_viewer import build


class _FakeCam:
    position = (0.0, -12.0, 3.0)
    R = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    height = 1080
    f = 1400.0


CAM_JSON = json.dumps({"net_height": 2.43})


def test_build_embeds_rallies_for_the_embedded_viewer_to_scope_arcs_to(tmp_path):
    stem = "clip"
    d = tmp_path / stem
    d.mkdir()
    (d / "ball3d.json").write_text(json.dumps({
        "fps": 30.0,
        "flights": [{"free_flight": True, "f0": 0, "f1": 1, "apex_m": 1.0, "speed_start_mps": 5.0,
                      "net_crossing": None, "depth_std_m": 0.1}],
        "frames": {"0": {"xyz": [0.0, 0.0, 1.0], "flight": 0}, "1": {"xyz": [0.1, 0.0, 1.0], "flight": 0}},
    }))
    (d / "rallies.json").write_text(json.dumps({"rallies": [{"f0": 0, "f1": 1}, {"f0": 10, "f1": 20}]}))

    cam_path = Path("data/cameras") / f"{stem}.json"
    real_open = open

    def fake_open(path, *a, **kw):
        return io.StringIO(CAM_JSON) if Path(path) == cam_path else real_open(path, *a, **kw)

    with patch("core.geometry.camera.Camera.load", return_value=_FakeCam()), \
         patch("builtins.open", side_effect=fake_open):
        out = build(stem, output=str(tmp_path))

    m = re.search(r"const D = (\{.*?\});\s*\n", Path(out).read_text(), re.S)
    assert json.loads(m.group(1))["rallies"] == [[0, 1], [10, 20]]
