# VolleyVision - working notes for AI sessions

Product overview, architecture and quick start: `README.md`. This file is project status and
conventions, for picking up where a previous session left off.

## Conventions

- **`NOTES_<topic>.md`** at repo root: one file per investigation/feature, written as it happens
  (what was tried, what was rejected and why, what shipped). Check these before redoing work that
  looks finished - a plan file under `~/.claude/plans/` can be stale once its `NOTES_*.md`/commits
  land. `NOTES_overnight.md` is the most recent and has the fullest picture of current state.
- **Validation bar before adopting a pipeline change**: the 10-clip holdout set + 3D long-rally
  test clips, scored with `evaluation.touches3d`. Never trust a single clip, and run repeated
  trials for timing claims (run-to-run noise is real, ~3x on some clips).
- **Division of labor**: `data/cameras|player_ids|verified/*.json` and
  `training/*/finetune_*.ipynb` are the user's own labeling/calibration/training work in progress -
  don't commit, revert or restructure these without being asked, even mid-autonomous-session.
- **No AI attribution in commits**: no `Co-Authored-By` or Claude/session lines in commit messages
  or PR descriptions - the user's own rule, it overrides any tool default. Push only when asked.

## Current status (2026-12-31)

Explored closing the two model gaps identified from a walkthrough of the pipeline (see
`NOTES_court_kp.md`): court calibration (the confirmed gap - no auto-detector existed, only a
manual click tool) and touch-type/reception-zone accuracy (the weak spot, 65/71% in the
README). Discovered along the way that court calibration already had a partial answer
(`tools/calibrate_court.py --claude`, a Claude-vision pre-fill, shipped 2026-12-07 - 20-38px
median, not a replacement for clicking). Per the user's choice, tried training a dedicated local
model (`training/court_kp/`) on the clicks already in `data/cameras/*.json` instead of improving
the Claude-assist path. **Result: not adopted** - it overfits badly at 66 cameras (28px in-sample
vs 148px held-out), well short of the 20-38px Claude-assist baseline. Full writeup, including a
real class-imbalance loss bug found and fixed along the way, in `NOTES_court_kp.md`. Touch-type
was not started - it was second in the plan, gated on court calibration landing first.

Also ran the plan's item 2 (touch-type/reception-zone) error analysis the user asked for: walked
all 29 ground-truth receptions in `full_rally_test`, classifying every zone/player miss.
**Conclusion: not a rule-logic problem, don't build a model for it** - `core.events.zone()` is
exact geometry with nothing to get wrong given correct input; every miss traces to upstream
toucher assignment / floor position (lost toucher, wrong identity, or a small boundary-case
position error), the same lever `architecture_models` already names. See
`NOTES_reception_error_analysis.md`. Plan item 2 closed out this way, not built.

**Open / in progress:**
- User chose to pursue both remaining directions: synthetic-data augmentation for the
  court-calibration model (render `core.geometry.court`'s known 3D court from many procedurally
  varied camera positions to manufacture far more training pairs than the 66 real cameras), in
  progress - see `NOTES_court_kp.md` for updates.

## Status (2026-12-30)

Recently shipped (see `NOTES_overnight.md` for full detail): the gallery's standalone court
minimap (`CourtMap` in `gallery/app/clip/[stem]/RallyPlayer.js`) now plots numbered players
alongside the ball, with a show/hide toggle; a `courtY` scale bug and a raw winner-sentinel
display bug were fixed; four small pre-existing-but-uncommitted fixes were swept up and shipped
(ffmpeg faststart, per-player serve-speed/jump-height stats, iOS viewport fix, embedded 3D viewer
arc-scoping). The chain-solver plan at `~/.claude/plans/noble-humming-turing.md` was checked and
is **already fully shipped** (`core/scene3d/chainsolve.py`, `fit_rally_chain`, `VV_CHAIN_MIN=0`
default) - don't redo it.

Second overnight round (same night): added a Players show/hide toggle next to the Court panel
(`f3402d9`); then the user reported dots still floating outside the minimap on the live site -
root cause was `_player_path()` publishing real outlier ground positions (not a frontend bug: a
bad pose keypoint/homography divide occasionally puts a player hundreds of meters off court,
confirmed on `test77` max|x|=412.8m, `test44` max|x|=835.0m), fixed by dropping rows outside the
minimap's own view bounds (`6474f0d`); `/code-review medium` on that + the toggle then caught a
real latent gap - finite x with NaN y slipped through the first filter and would have written
invalid `NaN` JSON - fixed in `e976610`.

**Open / in progress:**
- **Not yet live**: `_player_path()`'s outlier filter is fixed and pushed, but the already-published
  `player_path.json` files on R2 still have the old, unfiltered data, so the bug still shows on the
  hosted gallery until `python -m tools.publish_media` is re-run. That needs `VV_R2_BUCKET` set and
  the user's own rclone R2 credentials (not available to an automated session) - ask the user to
  run it, or run it yourself once they've given you the bucket name/env.
- A large number of `data/cameras|player_ids|verified/*.json` files were found untracked (never
  committed - no git history exists for them) and a large number of macOS-style duplicate files
  (`test10 2.json`, etc.) across `data/`, `models/`, `training/`, and `.claude/skills/` - flagged,
  not touched (not an AI session's call to delete/commit).
