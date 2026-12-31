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

## Current status (2026-12-30)

Recently shipped (see `NOTES_overnight.md` for full detail): the gallery's standalone court
minimap (`CourtMap` in `gallery/app/clip/[stem]/RallyPlayer.js`) now plots numbered players
alongside the ball, with a show/hide toggle; a `courtY` scale bug and a raw winner-sentinel
display bug were fixed; four small pre-existing-but-uncommitted fixes were swept up and shipped
(ffmpeg faststart, per-player serve-speed/jump-height stats, iOS viewport fix, embedded 3D viewer
arc-scoping). The chain-solver plan at `~/.claude/plans/noble-humming-turing.md` was checked and
is **already fully shipped** (`core/scene3d/chainsolve.py`, `fit_rally_chain`, `VV_CHAIN_MIN=0`
default) - don't redo it.

**Open / in progress:**
- `tools/publish_media.py`'s `_player_path()` was fixed to drop player ground-position outliers
  (a bad pose keypoint/homography divide occasionally puts a player hundreds of meters off court -
  confirmed on `test77`, `test44`) - commit `6474f0d`, pushed. **Not yet live**: the already-published
  `player_path.json` files on R2 still have the old, unfiltered data, so the bug still shows on the
  hosted gallery until `python -m tools.publish_media` is re-run. That needs `VV_R2_BUCKET` set and
  the user's own rclone R2 credentials (not available to an automated session) - ask the user to
  run it, or run it yourself once they've given you the bucket name/env.
- A large number of `data/cameras|player_ids|verified/*.json` files were found untracked (never
  committed - no git history exists for them) and a large number of macOS-style duplicate files
  (`test10 2.json`, etc.) across `data/`, `models/`, `training/`, and `.claude/skills/` - flagged,
  not touched (not an AI session's call to delete/commit).
