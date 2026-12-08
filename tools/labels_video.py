"""The 2D video from your labels: your ball and your touch marks drawn on the clip, like main's
tracked.mp4 (which is the automatic pipeline's). Run by tools.annotate --video.

    python -m tools.labels_video videos/test7.mov                  # -> output/test7/tracked.mp4
    python -m tools.labels_video videos/test7.mov --out some.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import namedtuple
from pathlib import Path

import cv2

from core.common import paths
from core.common.render import draw_ball, draw_touch_rings, draw_trail, finish_video
from core.pipeline import render_timing

Touch = namedtuple("Touch", "frame x y")
TRAIL = 10


def ball_of(lab):
    return (float(lab[0]), float(lab[1])) if isinstance(lab, list) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--output", default=str(paths.OUTPUT))
    ap.add_argument("--out", help="default: output/<clip>/tracked.mp4")
    a = ap.parse_args()
    stem = Path(a.video).stem
    V = json.load(open(paths.verified(stem)))
    pos = {int(k): ball_of(v) for k, v in V["labels"].items()}
    touches = [Touch(int(f), *pos[int(f)]) for f in V.get("contacts") or {} if pos.get(int(f))]
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sd = paths.cache_dir(stem, a.output) / "sample_dets.json"        # the clip's real frame times, if main ran
    times = (json.load(open(sd)).get("profile") or {}).get("times") if sd.exists() else None
    out_fps, repeats = render_timing(times, fps)
    out = a.out or str(paths.video(stem, a.output))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = os.path.join(tempfile.gettempdir(), f"{stem}_labels_render.mp4")
    writer, f = None, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if writer is None:
            writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (img.shape[1], img.shape[0]))
        draw_trail(img, [pos.get(i) for i in range(max(0, f - TRAIL + 1), f + 1)])
        if pos.get(f):
            draw_ball(img, pos[f])
        draw_touch_rings(img, f, touches, fps)
        for _ in range(repeats[f] if repeats is not None and f < len(repeats) else 1):
            writer.write(img)
        f += 1
    cap.release()
    writer.release()
    finish_video(tmp, a.video, out)
    print(f"[labels_video] {stem}: {sum(p is not None for p in pos.values())} ball frames, {len(touches)} touches -> {out}")


if __name__ == "__main__":
    main()
