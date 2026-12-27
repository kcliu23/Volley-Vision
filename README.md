# VolleyVision

**Volleyball analytics from a single phone video.** VolleyVision finds every rally in a full game,
cuts the dead time out, tells who won each point, and counts serves and receptions per team, zone
and player. All from one camera behind the court.

![One rally: the video with the ball tracked, next to the same ball in the 3D viewer](assets/readme/rally_demo.gif)

*One rally from a phone behind the court. Left: the ball and a ring at each touch. Right: the same ball rebuilt in 3D, in the interactive viewer (`ball3d_view.html`), with its height in metres. Ball and touches from hand-checked labels (`python -m tools.labeled`), so the demo shows the 3D at its best; the fully automatic numbers are under Accuracy.*

![One full game: your marks, the learned rally finder and the old rule chain](assets/readme/rally_timeline.png)

*A full game (13 minutes): each bar is a rally. Fully automatic.*

## What it does

| | |
|---|---|
| **Rallies** | Finds each rally's start and end in a full game and cuts the dead time out (`rallies.mp4`). |
| **Points** | Who served each rally and who won it, with the running score. |
| **Stats** | Per team: points won on serve, receptions by zone 1-6, touch counts. Per player (with player numbers): receptions and touches. |
| **Ball tracking** | Finds the ball in every frame, through blur, occlusion and screen-recording glitches. |
| **Touches** | Splits each rally into flights and the touches between them: serve, pass, set, hit, block, dig. |
| **3D ball flight** | The ball's path in metres: height, speed, net clearance, where it lands. |

![Serve receptions by zone, one game](assets/readme/receptions_by_zone.png)

## How it works

1. **2D ball tracking.** A multi-frame ball finder (WASB) proposes candidates on every frame, YOLO
   confirms them on small crops, and a physics-aware linker picks one consistent path.
2. **Court calibration.** Click a few court landmarks once per camera position; the camera's
   position and lens are solved from them.
3. **People.** A pose model tracks every player (with a zoomed pass on the far court), and
   re-identification keeps their numbers.
4. **3D reconstruction.** Each rally is fitted as a chain of physical flights (gravity, air drag,
   true frame timing), joined at the touches.
5. **Rallies.** A learned model (gradient-boosted trees) decides "in play or dead" for every half
   second, from the 2D ball, the players' movement, the touches and the 3D ball together. Rules
   then read the serve, the landing and the winner inside each rally (the winner serves next).
6. **Stats.** Each touch gets a type (the cheapest sequence the volleyball rules allow), a team, a
   player and a zone.

![One rally in 3D: the ball's flights and the touches between them](assets/readme/rally_3d.png)

*The demo rally above, from the side and from above: serve, pass, set, attack, block, dig.*

## Requirements

- Python 3.10+, macOS or Linux; an Apple-silicon or CUDA GPU is recommended
- `ffmpeg` (optional: keeps the original audio in rendered videos)
- Model weights in `models/`

```bash
pip install -e ".[ml]"
pip install numba            # optional: about 3.5x faster 3D fitting
```

## Quick start

```bash
# 1. Calibrate the court (once per camera position)
python -m tools.calibrate_court videos/match.mov

# 2. Track, find people, rebuild the 3D, find the rallies (+ --video: the cut video)
python -m main videos/match.mov --video

# 3. Stats
python -m tools.events videos/match.mov
```

Results land in `output/<clip>/`:

| File | What it is |
|---|---|
| `rallies.mp4`, `rallies.json` | The rallies back to back, dead time cut, with the score; each rally's start, end, serving team and winner |
| `stats.json`, `events.json` | The stats, and one row per touch (rally, team, player, type, zone) |
| `ball3d_view.html` | Interactive 3D view of every rally; open it in a browser |
| `tracked.mp4`, `ball3d.mp4` | The video with the 2D ball track and touches, and with the 3D ball (with `--video`) |
| `track.json`, `ball3d.json`, `touches.json` | The 2D track, the ball in metres, and the touches |

A 22-second clip takes a few minutes on an Apple-silicon Mac; most of it is pose estimation.

**Browse results online**, instead of opening files locally: `python -m tools.publish_media`
pushes a clip's video, 3D viewer, stats and touches to object storage for the hosted
[gallery](gallery/) (a clip list plus a rally player: video and 3D view side by side, one
transport bar for both, moments list, team stats).

## Labeling your own clips

Labels improve accuracy and train the models. One command walks a clip through every step:
court, people, player numbers, ball and touches, then a list of frames worth re-checking.

```bash
python -m tools.annotate videos/match.mov
python -m tools.check_labels match --summary
python -m tools.todo                       # which clips still need labeling
```

For full games, mark the serves and the rally ends in `python -m tools.review`, then retrain the
rally finder on every labeled game:

```bash
python -m tools.train_rally_finder full_game_1 full_game_2 holdout1 ...
```

Clips in `holdout/` are test clips: they are scored, never trained on.

## Accuracy

Honest numbers, and where it is still weak. One full game (34 rallies) is labeled so far, so the
game-level numbers are a first reading, not a proof.

| | | How it was measured |
|---|---|---|
| Ball found within one ball-width | about 95% of frames | 10 held-out clips, every frame checked |
| Touches found | 96% | same 10 clips |
| Rallies found | 33 of 34, 3 false rallies (old rule chain: 32 of 34, 5) | one game split in halves; the model never saw the half it was scored on |
| Rallies found, broader | 47 of 48, 9 false | 15 labeled clips, leave-one-out: each one scored by trees trained on all the others |
| Dead time cut | 97% | same |
| Who won the point | 28 of 33 | against the real 23:11 final score |
| Serving team, points won on serve | within a point or two per team | against the hand-checked serves |
| Receptions found | 24 of 29 (5 false), team always right | against the hand-marked touches |
| Reception zone | 15 of 23 (65%) | weak: the pass is missed, or the wrong player is picked |
| Receiving player | 17 of 24 (71%) with player numbers you named | re-ID can't name players on its own yet |

Accuracy is best on raw recordings filmed from behind the baseline with the camera raised.
Screen recordings and very low cameras make the 3D less certain near the net.

**Rally finder, stress-tested (Dec 2026):** checked against a held-out leave-one-out set, and
against a harder test where the 2D ball track is randomly blanked for 2-second stretches 20% of
the time (simulating real tracking loss). Losing the 2D ball that way costs about 9 points of
in-play recall; training with the ball hidden recovers most of it back but roughly doubles false
rallies. Extra signals were tried and dropped — video/action features, court floor motion, extra
pose features, a post-hoc rule to hold rallies open through a touch or a high ball (looked
promising on one clip, broke on two others once checked against their actual labels), a stricter
rule requiring 1-2 detected touches per rally (kills false rallies but drops real ones, because the
touch detector itself misses touches sometimes — not a rule problem, an input problem), an audio
whistle-before-serve detector (worked on 88% of serves, dropped since not every game has a
whistle). None beat the current model. Full detail: `notes/NIGHT_2026-12-10.md`.

## Project layout

```
main.py         the whole pipeline for one clip
core/           the library: ball tracking, geometry, people, 3D, rallies, events and stats
tools/          helpers: calibration, labeling, single steps, viewers, training the rally finder
evaluation/     benchmarks and accuracy checks
tests/          unit tests and the 3D accuracy gate
training/       model fine-tuning notebooks
data/           hand labels (ball, touches, rallies, player numbers) and court calibrations
gallery/        Next.js clip browser + rally player, reading published results from object storage
web/            standalone 3D viewer, same deployment path as gallery/
```

## Development

```bash
pip install -e ".[ml,dev]"
pytest && ruff check .
```

## Acknowledgements

Ball finding builds on [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) (MIT) and TrackNet;
detection and pose use [Ultralytics YOLO](https://github.com/ultralytics/ultralytics); player
re-identification uses LightMBN through [BoxMOT](https://github.com/mikel-brostrom/boxmot).
Check each project's license before redistributing.
