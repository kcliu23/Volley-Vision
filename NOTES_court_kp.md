# Court-keypoint model attempt (2026-12-31)

## What was tried

A dedicated local model for automatic court calibration, per the plan at
`~/.claude/plans/cb704403-d3a8-46cd-a93b-eb1d840ecd1b-drafts/plan-for-review.md` and the user's
explicit choice ("train a dedicated local keypoint model") over improving the existing
Claude-vision-assist or skipping calibration entirely.

`training/court_kp/`: MobileNetV3-Small (ImageNet pretrained) backbone + a 3-step deconv head,
predicting 25 heatmap channels (9 named lines from `core.geometry.court.LINE_ORDER`, 16 named
corner/net/antenna points from `ORDER`) at 1/4 resolution of a 480x224 input. Trained on the
clicks already in `data/cameras/*.json` (65 of 66 cameras have line clicks, 32 of 66 have point
clicks too) - no new labeling needed. Scored exactly like `evaluation/claude_court.py` (median px
reprojection error via `core.geometry.camera.solve`/`refine_to_lines`), for a direct comparison.

Baselines already measured (evaluation/claude_court.py, 2026-12-07, 35 cameras): hand
calibration ~2-3 px; Claude's vision pre-fill 38 px raw / 20 px after `refine_to_lines`
(9/35 under 10 px).

## What happened

**v1** (plain masked MSE loss, 60 epochs, 5-fold CV over all 66 cameras): raw median 752 px, ref
median 803 px, 0/67 under 25 px, 22 unsolved. Direct inspection of the predicted heatmaps showed
why: they were nearly flat (e.g. one channel ranged 0.13-0.36 over the whole image, no real
peak). A heatmap target is >99% background zeros; plain MSE lets the background's sheer pixel
count dominate the gradient, so the model learns "predict ~0 everywhere" and never sharpens a
peak - the same class-imbalance problem `training/wasb`'s own recipe already names and fixes with
a focal loss on the sigmoid output.

**v2** (same architecture, loss reweighted toward the labeled peak - `weight = 1 + 80*target`,
matching WASB's precedent): confirmed the fix worked - heatmaps now show real peaks. But a
train/val split (53 train / 13 held-out, 150 epochs, lr 3e-4) showed the real problem: in-sample
median error 28 px (the model CAN learn this), held-out median error 148 px (it does not
generalize). That gap is overfitting, not an unfixed bug - at 53-54 training cameras, a CNN head
learning precise pixel-level geometry for a specific scene type doesn't have enough examples to
generalize, however its backbone's generic ImageNet features transfer. 148 px held-out is still
far short of Claude's 20-38 px, let alone hand calibration's 2-3 px.

## Conclusion

**Not adopted.** The dataset (66 cameras, of which only ~53-54 are usable per fold) is too small
for this approach at any epoch count or learning rate this session tried - more tuning of the
current design is very unlikely to close a 4-8x gap that's explained by overfitting, not
underfitting. This is the same "not enough labels yet" pattern as the rally finder (one game,
34 rallies - see README) and reception zone/receiving player accuracy (see
[[architecture_models]]), not a one-off.

Left in the repo as a working, documented harness (`training/court_kp/`, `tests/test_court_kp.py`)
rather than deleted, in case there's a path to more training data later:
- **More real cameras**: every new `data/cameras/*.json` from normal calibration work adds a
  training example for free (no extra labeling) - worth re-running this once there are
  meaningfully more than 66, though it's unclear how many would actually be enough.
- **Synthetic data**: render the known 3D court (`core.geometry.court`) from many procedurally
  varied camera positions/lighting - a much bigger undertaking, not attempted here.

Not wired into `tools/calibrate_court.py`. The existing `--claude` vision pre-fill remains the
best automatic starting point for calibration; manual clicking remains the reliable fallback.
