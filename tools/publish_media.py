"""Upload a clip's media to R2, for the hosted gallery/rally player (web/, not the static
ball3d_view.html - see tools.publish_viewer for that).

    VV_R2_BUCKET=your-bucket python -m tools.publish_media holdout1 test46
    VV_R2_BUCKET=your-bucket python -m tools.publish_media                # every clip with ball3d.mp4

Needs rclone configured against a remote named "r2" (rclone config; Cloudflare provider) and
ffmpeg on PATH (for the gallery card's thumbnail). Uploads to r2:<bucket>/clips/<stem>/<file>:
ball3d.mp4 (the video the player seeks/clips per rally - touches.json's frame numbers match this,
not rallies.mp4's re-cut timeline), rallies.json, touches.json (enriched with each touch's
speed_mps/peak_height_m from the matching ball3d.json flight, when that flight exists locally -
these are the only per-touch numbers the pipeline actually computes; there's no player jump-height
anywhere), stats.json (rebuilt here from the current touches.json/rallies.json via tools.events,
so you don't have to remember to run that separately before publishing - skipped if either is
missing), thumb.jpg (one frame, from the middle of the first rally if known, else the
middle of the video), ball3d_view.html (the same self-contained 3D viewer tools.publish_viewer
copies into web/ - uploaded here too so the gallery's rally player can embed it without depending
on that separate deploy), ball_path.json (per-frame ball x/y, free flights only, pulled from
ball3d.json when it exists locally - feeds the gallery's standalone minimap), player_path.json
(per-frame player x/y + number, the same core.people.players data tools.ball3d_video's --debug
MiniTop already draws - skipped when there's no camera calibration or pose/player data locally).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from core.common import paths
from tools.events import run as rebuild_stats

FILES = ["ball3d.mp4", "rallies.json", "touches.json", "stats.json", "ball3d_view.html"]
# --ignore-times: these change on every republish and must actually go out even when rclone's
# size/mtime check would call them unchanged (bit us once: a stale ball3d_view.html stayed cached
# since R2 was serving no Cache-Control before this, and skip-if-unchanged meant it never got a
# chance to pick the header up either). --header-upload stops that from recurring.
RCLONE_FLAGS = ["--s3-no-check-bucket", "--ignore-times", "--header-upload", "Cache-Control: no-store"]


PLAYER_VIEW_L, PLAYER_VIEW_W = 14, 7  # gallery/app/clip/[stem]/RallyPlayer.js's own VIEW_L/VIEW_W


def _player_path(stem: str, output: str, fps: float | None, tmp_dir: Path) -> Path | None:
    """Slim per-frame player court position (x, y, like _ball_path) + jersey number - the same
    core.people.players data tools.ball3d_video's --debug MiniTop already draws for the baked
    overlay, reused here instead of recomputed. Numbered players only: an unnamed tracker
    fragment has nothing else in the gallery to tie it to (no name, no stats row) and would just
    be a noisy, meaningless dot - tried it, dropped it (see NOTES_overnight.md). None if there's
    no camera calibration, or no pose/player data to build players from (load_people)."""
    cam_path = Path("data/cameras") / f"{stem}.json"
    if not fps or not cam_path.exists():
        return None
    from core.geometry.camera import Camera
    from core.people.players import UNNAMED, load_people
    cam = Camera.load(cam_path)
    people = load_people(stem, output, cam, fps, log=lambda m: None) or []
    rows = []
    for p in people:
        if p.id >= UNNAMED:
            continue
        for i, f in enumerate(p.frames):
            x, y = p.ground[i]
            # a bad pose keypoint/homography divide can throw a "ground" position hundreds of
            # meters off court (seen directly on test77/test44) - drop it rather than publish a
            # dot the gallery's minimap would draw floating outside its own box.
            if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > PLAYER_VIEW_L or abs(y) > PLAYER_VIEW_W:
                continue
            rows.append([int(f), int(p.id), round(float(x), 2), round(float(y), 2)])
    if not rows:
        return None
    out = tmp_dir / "player_path.json"
    json.dump(rows, open(out, "w"))
    return out


def _enrich_touches(touches_path: Path, ball3d_path: Path, tmp_dir: Path) -> Path:
    """Attach each touch's resulting ball speed/peak height, from the flight that starts where
    it does (ball3d.json's flights[i].f0 lines up with touches[i].frame - confirmed on holdout1)."""
    touches = json.load(open(touches_path))
    items = touches["touches"] if isinstance(touches, dict) else touches
    by_f0 = {f["f0"]: f for f in json.load(open(ball3d_path))["flights"]}
    for t in items:
        fl = by_f0.get(t["frame"])
        if fl:
            t["speed_mps"] = fl.get("speed_start_mps")
            t["peak_height_m"] = fl.get("apex_m")
    out = tmp_dir / "touches.json"
    json.dump(touches, open(out, "w"))
    return out


def _ball_path(ball3d_path: Path, tmp_dir: Path) -> Path:
    """Slim per-frame ball court position (x, y only - the gallery's minimap is top-down), free
    flights only, same source tools.ball3d_viewer already turns into its 3D view's frames array."""
    B = json.load(open(ball3d_path))
    keep = {i for i, f in enumerate(B["flights"]) if f["free_flight"]}
    path = [[int(k), round(fr["xyz"][0], 2), round(fr["xyz"][1], 2)]
            for k, fr in sorted(B["frames"].items(), key=lambda kv: int(kv[0])) if fr["flight"] in keep]
    out = tmp_dir / "ball_path.json"
    json.dump(path, open(out, "w"))
    return out


def _thumbnail(video: Path, rallies_path: Path, fps: float | None, tmp_dir: Path) -> Path | None:
    t = None
    if rallies_path.exists() and fps:
        rallies = json.load(open(rallies_path))["rallies"]
        if rallies:
            r = rallies[0]
            t = (r["f0"] + r["f1"]) / 2 / fps
    if t is None:
        dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                               "-of", "csv=p=0", str(video)], capture_output=True, text=True)
        try:
            t = float(dur.stdout.strip()) / 2
        except ValueError:
            return None
    out = tmp_dir / "thumb.jpg"
    r = subprocess.run(["ffmpeg", "-y", "-ss", str(t), "-i", str(video), "-frames:v", "1",
                         "-vf", "scale=480:-1", str(out)], capture_output=True)
    return out if r.returncode == 0 and out.exists() else None


def main():
    bucket = os.environ.get("VV_R2_BUCKET")
    if not bucket:
        sys.exit("Set VV_R2_BUCKET=<your-bucket-name> first.")
    stems = sys.argv[1:] or sorted(p.parent.name for p in Path(paths.OUTPUT).glob("*/ball3d.mp4"))
    manifest = []
    for stem in stems:
        d = Path(paths.OUTPUT) / stem
        have = [f for f in FILES if (d / f).exists()]
        if "ball3d.mp4" not in have:
            print(f"skip {stem}: no output/{stem}/ball3d.mp4")
            continue
        if (d / "touches.json").exists() and (d / "rallies.json").exists():
            rebuild_stats(stem, str(paths.OUTPUT))      # fresh stats.json/events.json before upload
            if "stats.json" not in have:
                have.append("stats.json")               # rebuild_stats just created it
        missing = [f for f in FILES if f not in have]
        n_rallies = len(json.load(open(d / "rallies.json"))["rallies"]) if "rallies.json" in have else None
        fps = json.load(open(d / "track.json"))["fps"] if (d / "track.json").exists() else None
        has_thumb = has_ball_path = has_player_path = False
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for f in have:
                src = d / f
                if f == "touches.json" and (d / "ball3d.json").exists():
                    src = _enrich_touches(src, d / "ball3d.json", td)
                subprocess.run(["rclone", "copyto", *RCLONE_FLAGS, str(src), f"r2:{bucket}/clips/{stem}/{f}"],
                               check=True)
            if (d / "ball3d.json").exists():
                bp = _ball_path(d / "ball3d.json", td)
                subprocess.run(["rclone", "copyto", *RCLONE_FLAGS, str(bp), f"r2:{bucket}/clips/{stem}/ball_path.json"],
                               check=True)
                has_ball_path = True
            pp = _player_path(stem, str(paths.OUTPUT), fps, td)
            if pp:
                subprocess.run(["rclone", "copyto", *RCLONE_FLAGS, str(pp), f"r2:{bucket}/clips/{stem}/player_path.json"],
                               check=True)
                has_player_path = True
            thumb = _thumbnail(d / "ball3d.mp4", d / "rallies.json", fps, td)
            if thumb:
                subprocess.run(["rclone", "copyto", *RCLONE_FLAGS, str(thumb),
                                 f"r2:{bucket}/clips/{stem}/thumb.jpg"], check=True)
                has_thumb = True
        print(f"{stem}: uploaded {have}" + (f"  (missing {missing})" if missing else "")
              + ("" if has_thumb else "  (thumbnail failed)"))
        manifest.append({"stem": stem, "has_rallies": "rallies.json" in have, "has_touches": "touches.json" in have,
                          "has_stats": "stats.json" in have, "has_ball_path": has_ball_path,
                          "has_player_path": has_player_path, "n_rallies": n_rallies, "fps": fps,
                          "has_thumb": has_thumb, "has_viewer": "ball3d_view.html" in have})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"clips": manifest}, fh, indent=1)
        tmp = fh.name
    subprocess.run(["rclone", "copyto", *RCLONE_FLAGS, tmp, f"r2:{bucket}/manifest.json"], check=True)
    os.unlink(tmp)
    print(f"\nmanifest.json: {len(manifest)} clip(s)")


if __name__ == "__main__":
    main()
