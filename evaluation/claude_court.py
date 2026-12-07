"""EXPERIMENT (not wired in): can Claude place the 16 court points? One frame per calibrated camera (data/cameras), Claude's
points -> solve -> (optionally) refine_to_lines, scored against your calibration.
    python claude_court.py OUT --model M --cap 5 [--limit N] [--count-only]
    python claude_court.py OUT --score
Run from the repo root as python evaluation/claude_court.py. Needs ANTHROPIC_API_KEY (never in the repo).

Measured 2026-12-07, claude-opus-5-5, effort high, one frame per camera, all 35 cameras, $2.45:
  Claude's points 38 px off (median); solved court 40 px; after refine_to_lines 20 px
  (9 of 35 under 10 px, 20 under 25). Your hand calibrations: 2-3 px.
  Doubtful signal (refine_to_lines(radii=()) on the snapped camera): >= 6 lines found and median
  line offset < 3 px accepted 11 cameras (9 under 10 px, 2 at 13-15, 1 at 33); rule picked on
  these same 35, so optimistic. First prompt (no antenna-vs-post warning) put the net points on
  the posts, ~1 m outside the court: Sonnet 114 px. Sonnet with the fixed prompt: 57 px (3 cams).
Use: a pre-filled starting point for tools.calibrate_court, not a replacement."""

import argparse
import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from core.geometry.camera import Camera, refine_to_lines, solve
from core.geometry.court import ORDER, keypoints

PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50)}
LONG = 1568
PROMPT = """A frame from a phone filming an indoor volleyball game, camera behind one end line, looking down the court.
Give the pixel position (x right, y down, in THIS image, which is {w} x {h} px) of each court point below.
"left"/"right" = as seen in the image. "near" = the half closer to the camera, "far" = the other half.
- far/near end corner left/right: where the end line meets the sideline (floor)
- far/near attack line left/right: where the attack line (3 m from the net) meets the sideline (floor)
- centre line left/right: where the centre line under the net meets the sideline (floor), i.e. the foot of the net post line
- net top left/right: where the top tape of the net meets the antenna
- net bottom left/right: where the bottom band of the net meets the antenna
- antenna top left/right: the tip of the antenna
Careful:
- The ANTENNAS are thin red-and-white striped rods fixed to the net, directly above the two sidelines. The net POSTS (the poles holding the net, often padded) stand about 1 m OUTSIDE the court: never use the posts.
- So each net point lies straight above its sideline, and the floor points of the same side lie on one straight sideline going from far to near.
- The volleyball lines can be faint; the floor may also have basketball lines (curves, keys): ignore those. The volleyball court is 18 m long and 9 m wide, the net in the middle.
Use the painted lines of the volleyball court. If a point is outside the image or hidden, still estimate it but set visible=false."""
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ORDER,
    "properties": {
        n: {
            "type": "object",
            "additionalProperties": False,
            "required": ["x", "y", "visible"],
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "visible": {"type": "boolean"}},
        }
        for n in ORDER
    },
}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model", default="claude-sonnet-5-5")
ap.add_argument("--cap", type=float, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--count-only", action="store_true")
ap.add_argument("--score", action="store_true")
ap.add_argument("--effort", default="medium")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(exist_ok=True, parents=True)
cams = sorted(Path("data/cameras").glob("*.json"))
if a.limit:
    cams = cams[: a.limit]


def frame(d):
    cap = cv2.VideoCapture(d["video"])
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 3)
    ok, img = cap.read()
    if ok and img.shape[1] != d["width"]:
        img = cv2.resize(img, (d["width"], d["height"]))
    return img if ok else None


if not a.score:
    import anthropic

    PI, PO = (v / 1e6 for v in PRICES[a.model])
    client = anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip"})  # old Brotli breaks httpx2's decoder
    res = out / "answers.jsonl"
    done = {json.loads(r)["stem"] for r in open(res)} if res.exists() else set()
    jobs = []
    for p in cams:
        d = json.load(open(p))
        img = frame(d)
        if img is None:
            print("no frame", p.stem)
            continue
        s = LONG / max(img.shape[:2])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{p.stem}.jpg"), img)
        b64 = base64.standard_b64encode(
            cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        ).decode()
        jobs.append((p.stem, s, small.shape[1], small.shape[0], b64))

    def req(j):
        return dict(
            model=a.model,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            output_config={"effort": a.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": j[4]}},
                        {"type": "text", "text": PROMPT.format(w=j[2], h=j[3])},
                    ],
                }
            ],
        )

    one = client.messages.count_tokens(
        **{k: v for k, v in req(jobs[0]).items() if k in ("model", "messages")}
    ).input_tokens
    OUT_EST = 4000
    todo = [j for j in jobs if j[0] not in done]
    est = len(todo) * (one * PI + OUT_EST * PO)
    print(f"{len(todo)} frames, {one} input tokens each, est ${est:.2f} (cap ${a.cap})", flush=True)
    if a.count_only:
        raise SystemExit
    if est > a.cap:
        raise SystemExit("estimate over the cap: not sending")
    spent, lock, stop = [0.0], threading.Lock(), threading.Event()

    def run(j):
        if stop.is_set():
            return
        try:
            r = client.messages.create(**req(j))
        except anthropic.APIError as e:
            print("error", j[0], type(e).__name__, str(e)[:150], flush=True)
            return
        cost = r.usage.input_tokens * PI + r.usage.output_tokens * PO
        txt = next((b.text for b in r.content if b.type == "text"), "{}")
        try:
            ans = json.loads(txt)
        except json.JSONDecodeError:
            ans = {}
        row = {
            "stem": j[0],
            "scale": j[1],
            "points": ans,
            "cost": cost,
            "out_tok": r.usage.output_tokens,
            "stop": r.stop_reason,
        }
        with lock:
            spent[0] += cost
            if spent[0] > a.cap:
                stop.set()
                print(f"cap reached at ${spent[0]:.2f}", flush=True)
            open(res, "a").write(json.dumps(row) + "\n")
        print(f"{j[0]:16s} ${cost:.3f} out {r.usage.output_tokens}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run, todo))
    print(f"spent ${spent[0]:.2f} in {time.time() - t0:.0f} s", flush=True)
    raise SystemExit

# --- score
rows = [json.loads(r) for r in open(out / "answers.jsonl")]
agg = {"pts": [], "raw": [], "ref": []}
for r in rows:
    d = json.load(open(f"data/cameras/{r['stem']}.json"))
    true = Camera.load(f"data/cameras/{r['stem']}.json")
    W, H, nh = d["width"], d["height"], d.get("net_height", 2.43)
    kp = keypoints(nh)
    pts = {n: (v["x"] / r["scale"], v["y"] / r["scale"]) for n, v in r["points"].items() if v.get("visible")}
    tv = {n: true.project(np.array([kp[n]]))[0] for n in ORDER}
    inimg = [n for n in ORDER if 0 <= tv[n][0] < W and 0 <= tv[n][1] < H]
    perr = np.median([np.linalg.norm(np.array(pts[n]) - tv[n]) for n in pts if n in inimg]) if pts else np.nan
    X = np.array([kp[n] for n in inimg])
    T = np.array([tv[n] for n in inimg])

    def court_err(cam, X=X, T=T):
        return float(np.median(np.linalg.norm(cam.project(X) - T, axis=1)))

    line = f"{r['stem']:16s} {len(pts):2d} pts | points off {perr:6.1f} px"
    agg["pts"].append(perr)
    try:
        cam = solve(pts, W, H, nh)
        e0 = court_err(cam)
        agg["raw"].append(e0)
        line += f" | solved court off {e0:6.1f} px, camera {np.linalg.norm(cam.position - true.position):4.2f} m"
        img = cv2.imread(str(out / f"{r['stem']}.jpg"))
        try:
            ref = refine_to_lines(cam, img, pts, nh, log=lambda *x: None)
            e1 = court_err(ref)
            agg["ref"].append(e1)
            line += f" | snapped to lines {e1:6.1f} px"
        except Exception as e:
            line += f" | snap failed ({type(e).__name__})"
    except ValueError as e:
        line += f" | no solve ({e})"
        agg["raw"].append(np.nan)
    print(line + f"  (image {W} px)", flush=True)
for k, v in agg.items():
    v = np.array(v, float)
    if len(v):
        print(
            f"{k}: median {np.nanmedian(v):.1f} px | under 10 px: {(v < 10).sum()} | under 25 px: {(v < 25).sum()} of {len(v)}"
        )
print(f"cost ${sum(r['cost'] for r in rows):.2f}")
