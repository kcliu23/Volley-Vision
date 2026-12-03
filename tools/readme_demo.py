"""The README demo GIF: the video (ball, trail, a ring at each touch) next to the same moments in the
3D viewer (ball3d_view.html), recorded in a headless browser -> assets/readme/rally_demo.gif.

    python -m tools.readme_demo videos/test.MP4 --labels              # the README's: your checked labels
    python -m tools.readme_demo videos/test.MP4 --frames 0 373 --crop 239 2383

Needs ffmpeg and Playwright (not a project dependency):
    pip install playwright && playwright install chromium
--labels: your ball and touch marks (data/verified) and the 3D built from them (tools.labeled first);
without it: the automatic track and 3D (python -m main first; no touch rings: they're too noisy yet).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from core.common import paths
from core.common.render import draw_ball, draw_touch_rings, draw_trail
from core.rally.pass_a import track_positions

STEP, VIDEO_W = 4, 400             # every 4th frame (15 fps from 60); each half 400 px wide (the GIF stays < 5 MB)
COURT = (slice(100, 450), slice(175, 800))   # the viewer's court, cropped out of a 1000 x 900 page


def viewer_frames(html: Path) -> list[int]:
    """The frames the viewer has a ball for (it skips touches and unsure flights)."""
    m = re.search(r'"frames":\s*\[(.*?)\]\]', html.read_text(), re.S)
    return sorted({int(x) for x in re.findall(r"\[(\d+),", m.group(1))}) if m else []


def shoot(html: Path, frames: list[int], out: Path):
    """One screenshot of the viewer's stage per frame: orbit view, only the flight in play."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 1000, "height": 900}, device_scale_factor=1)
        pg.goto(html.resolve().as_uri())
        pg.wait_for_timeout(2500)                                   # three.js from the CDN
        pg.evaluate("document.getElementById('all').checked = false; document.getElementById('hint').style.display = 'none'")
        pg.click("#v-orbit")
        pg.wait_for_timeout(300)                                    # the camera moves to the view
        for i, f in enumerate(frames):
            pg.evaluate(f"(() => {{ const s = document.getElementById('scrub'); s.value = '{f}'; s.dispatchEvent(new Event('input')); }})()")
            pg.wait_for_timeout(60)
            pg.locator("#stage").screenshot(path=str(out / f"{i:04d}.png"))
        b.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--output", default=str(paths.OUTPUT))
    ap.add_argument("--labels", action="store_true", help="your checked ball and touches, and the 3D from them")
    ap.add_argument("--frames", nargs=2, type=int, default=None, help="first and last frame (default: the whole clip)")
    ap.add_argument("--crop", nargs=2, type=int, default=None, help="video columns to keep (drop side bars)")
    ap.add_argument("--out", default="assets/readme/rally_demo.gif")
    a = ap.parse_args()
    stem = Path(a.video).stem
    d = Path(a.output) / stem
    sfx = "_labels" if a.labels else ""
    if a.labels:
        V = json.load(open(paths.verified(stem)))
        pos = np.full((int(V["n"]) + 1, 2), np.nan)
        for k, v in V["labels"].items():
            if isinstance(v, list):
                pos[int(k)] = v[:2]
        T = json.load(open(d / "touches_labels.json"))["touches"]
    else:
        pos = track_positions(json.load(open(d / "track.json")))
        T = []
    fps = float(json.load(open(d / f"ball3d{sfx}.json")).get("fps") or 60.0)
    f0, f1 = a.frames or (0, len(pos) - 1)
    rings = [NS(frame=t["frame"], x=pos[t["frame"]][0], y=pos[t["frame"]][1]) for t in T
             if f0 <= t["frame"] <= f1 and t["frame"] < len(pos) and not np.isnan(pos[t["frame"]][0])]
    html = d / f"ball3d{sfx}_view.html"
    have = viewer_frames(html)
    want = list(range(f0, f1 + 1, STEP))
    # a frame the viewer skips (a touch) shows its nearest frame instead, so the 3D ball doesn't blink out
    shots = [f if f in have or not have or f > have[-1] + 5 else min(have, key=lambda g: abs(g - f)) for f in want]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "shots").mkdir()
        (tmp / "frames").mkdir()
        shoot(html, shots, tmp / "shots")
        cap = cv2.VideoCapture(a.video)          # read in order from frame 0: seeking can land on the wrong frame
        k = 0
        for f in range(f1 + 1):
            ok, img = cap.read()
            if not ok:
                break
            if f < f0 or (f - f0) % STEP:
                continue
            trail = [None if np.isnan(pos[g][0]) else tuple(pos[g]) for g in range(max(0, f - 24), f + 1)]
            draw_trail(img, trail)
            if trail[-1] is not None:
                draw_ball(img, trail[-1])
            draw_touch_rings(img, f, rings, fps)
            if a.crop:
                img = img[:, a.crop[0]:a.crop[1]]
            img = cv2.resize(img, (VIDEO_W, int(img.shape[0] * VIDEO_W / img.shape[1])), interpolation=cv2.INTER_AREA)
            shot = cv2.imread(str(tmp / "shots" / f"{k:04d}.png"))[COURT]
            shot = cv2.resize(shot, (int(shot.shape[1] * img.shape[0] / shot.shape[0]), img.shape[0]), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(tmp / "frames" / f"{k:04d}.png"), np.hstack([img, shot]))
            k += 1
        rate, frames, pal = str(fps / STEP), str(tmp / "frames" / "%04d.png"), str(tmp / "palette.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", rate, "-i", frames, "-vf", "palettegen=stats_mode=diff", pal], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", rate, "-i", frames, "-i", pal,
                        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4", "-loop", "0", a.out], check=True)
    print(f"[readme] {k} frames -> {a.out} ({Path(a.out).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
