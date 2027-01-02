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

**v3/v4/v5** (2026-12-31/2027-01-01, same night, per "try more synthetic samples, see if it
closes the gap"): `training/court_kp/synth.py` renders `core.geometry.court`'s known 3D court
from procedurally varied camera poses (position/fov sampled from the real `data/cameras/*.json`
spread, small look-at/roll jitter), with randomized floor/line colour, noise, blur and an
occasional distractor curve - not photoreal, but labels come straight from `cam.project()` so
they're exact, and it's cheap: ~3.7 ms/render. Pretrained on N synthetic renders, then fine-tuned
on the real per-fold training cameras (same 5-fold CV, same metric), batch 16 for pretrain (fastest
measured per-sample throughput on MPS: 13.7 ms vs 18.1 ms at batch 8):

| N synthetic | raw median | ref median | unsolved | wall time |
|---|---|---|---|---|
| 0 (v2, single split only) | - | ~148 px (direct point err, not solve()) | - | - |
| 3,000 | 66.2 px | 63.2 px | 16/67 | ~33 min |
| 12,000 | 53.6 px | 50.6 px | 4/67 | ~70 min |
| 40,000 | 45.8 px | 51.5 px | 1/67 | ~1h22m |

Synthetic pretraining is a real, large effect (752 -> 45.8 px raw, unsolved 22 -> 1 of 67) - it
fixes the overfitting v2 found, not just papers over it. But it plateaus: 12k -> 40k (3.3x more
renders, ~2x more wall time) still improved raw (53.6 -> 45.8) but the more decision-relevant
"snapped to lines" number didn't (50.6 -> 51.5, flat/noise) - diminishing returns from this
renderer's fidelity and the current architecture, not from too little synthetic data anymore.

## Conclusion

**Not adopted as a peer option to `--claude`.** Best result (40k synthetic, final model at
`models/court_kp.pt`, gitignored like the other local-only weights): 45.8 px raw / 51.5 px
refined, vs Claude's vision pre-fill's 38 / 20 px (different 35-camera sample, but same metric).
Meaningfully closer than v1/v2 (752-803 px, unusable) but still clearly behind, especially on the
refined number - not "genuinely competitive," the bar this session set before wiring anything in.
Adding it as an extra `--model` flag next to `--claude` in `tools/calibrate_court.py` would offer
users a worse default alongside a better one for no clear reason, so it isn't wired in.

Still useful to know about:
- **A free, offline alternative**: no per-call API cost or `ANTHROPIC_API_KEY` needed, useful if
  that ever matters (it hasn't been asked for).
- **More real cameras** would still help beyond synthetic pretraining - every new
  `data/cameras/*.json` from normal calibration work is a free additional real fine-tuning
  example; worth re-checking once there are meaningfully more than today's 66.
- **Renderer fidelity** is the likely next lever if this is revisited: today's synth.py is
  schematic (solid floor, painted-style lines, no real textures/shadows/multiple light sources) -
  closing more of the sim-to-real gap (actual floor photos as textures, more lighting variety)
  is a bigger undertaking than what was tried here and might push past the plateau.

Harness kept in the repo either way (`training/court_kp/`, `tests/test_court_kp.py`,
`models/court_kp.pt`), same as the chain-solver plan's two earlier rejected experiments - a
documented dead end is still worth keeping the record of.

The existing `--claude` vision pre-fill remains the best automatic starting point for
calibration; manual clicking remains the reliable fallback.
