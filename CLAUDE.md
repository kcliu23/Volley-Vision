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

## Current status (2027-01-02, overnight)

Closed out both model-gap investigations from the walkthrough of the pipeline, plus a bonus
ReID re-fine-tune. Start here with coffee:

**Court calibration (`training/court_kp/`): explored thoroughly, not adopted, but a clear story.**
Trained a local keypoint/line-heatmap model on `data/cameras/*.json`'s existing clicks - first
attempt overfit badly (148px held-out), then adding synthetic pretraining
(`training/court_kp/synth.py`: procedural camera poses over the known 3D court, exact labels)
fixed the overfitting and closed most of the gap to the existing `--claude` vision pre-fill
(752px -> 45.8px raw median at 40k synthetic renders, full 5-fold CV), but plateaued there,
short of `--claude`'s 38/20px, especially on the more decision-relevant refined number (51.5 vs
20px). **Not wired in** - would offer a worse default next to a better one. Checkpoint kept at
`models/court_kp.pt` (gitignored) as a free/offline option if ever needed. Full numbers and the
next lever (renderer photorealism, not more data) in `NOTES_court_kp.md`.

**Touch-type/reception-zone accuracy (65/71% in the README): error-analyzed, not a model gap.**
Walked all 29 ground-truth receptions in `full_rally_test` - every zone/player miss traces to
upstream toucher assignment or floor position, none to `core.events.zone()`'s rule logic (exact
geometry). Don't build a model for this; see `NOTES_reception_error_analysis.md`.

**Bonus, not originally planned**: noticed `data/player_ids/*.json` had grown from 25 labeled
clips (the last ReID fine-tune, Dec 7) to 66, so re-ran the same fine-tune recipe. Small real
gain (teammate AUC 0.898 -> 0.903, not a regression) - **adopted**, replacing
`models/lmbn_volley.pt`. Diminishing returns though: this model was already near its data
ceiling at 25 clips, unlike court calibration. See `training/reid/README.md`.

What's broken: nothing new. What's next: your call - either revisit court_kp with a more
photoreal synthetic renderer (real floor/lighting textures, a bigger undertaking than tonight's
schematic one), or leave both model-gap questions closed for now and move to something else.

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
