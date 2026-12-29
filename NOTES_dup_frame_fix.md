# Overnight session: dup-frame double-counting in the physics fit

Started 2026-12-28 night, per user instruction: work autonomously, test after each step, commit
what works, branch + note what doesn't, only interrupt for something irreversible or a plan change.

## Morning summary (start here)

One commit to `main` tonight (no branch needed - small, validated, no regressions):

`tools/ball3d_run.py::positions()` fed every frame with a `pos` and a recognized `state` into the
physics least-squares fit as an independent observation, without checking the `dup` flag. A `dup`
frame is a genuinely repeated video frame (same image twice from the source), already correctly
collapsed to one timestamp by `core/common/frametime.py`. But `positions()` still added it as a
second, separately-weighted sample at the same bridged position as its predecessor - handing the
solver two identical-position points a frame apart, which reads as "the ball paused here," i.e.
a touch-like signature. Fix: skip `dup`-flagged frames when building `uv`/`w` (one line, `and not
r.get("dup")`).

**What this did and did not fix** - correcting last night's own hypothesis:
- Holdout set (10 clips): identical to baseline, found 98/102, missed 4, invented 12 - zero
  regression, as expected (short clips rarely coincide a dup frame with a touch).
- `full_rally_test` (the long, hard clip this was chasing): invented touches 84 -> 80 (via
  `evaluation.touches3d`, official script) - a real but modest drop, not the dramatic fix the
  dup-position correlation (39/84 invented touches had a nearby dup-position pair) suggested.
- Checked the flagship case directly (frame 13040/13041, traced in detail last night to a dup at
  13042): confirmed the fix now excludes 13042 from the fit's input, but the fit still splits the
  same flight at the same place - 13040.5 still invented, 13045.5 still matches the real touch at
  13044-13046. **The dup-position correlation found in 39/84 cases was not the cause for most of
  them** - it's a frequent coincidence (touches are exactly where the ball changes direction fast,
  which is also where tracknet/filled stretches and dup frames cluster), not the mechanism. The
  fix is still correct on its own terms (a repeated video frame should never count as two
  independent observations in a least-squares fit) and it does remove a handful of real spurious
  touches elsewhere in the clip - just not the one case that originally motivated it.

**Why ship it anyway**: no regressions anywhere, a real (if small) net improvement on the hard
clip, and it's a correct fix independent of how much of the original mystery it explains.

**Where this leaves the bigger question**: why `full_rally_test` still invents far more touches
per real touch than the holdouts is still mostly open. 80 invented against 147 marks is a much
worse rate than any holdout. Tonight's fix closes one real but minor leak; the dominant cause is
still unidentified. If picked up again: the 13040 case shows the fit splitting one real touch into
two clean, confident flights - that's a model/fit-structure question (why does splitting there
lower the joint cost vs. one flight through both marks?), not a data-quality one. Start by comparing
the fit's cost with and without forcing one flight across 13040-13046, on this specific window,
before looking for another systemic data bug.

## Validation

- `pytest -q`: 194/194 clean, both before and after.
- Holdout re-fit (all 10, `evaluation.touches3d`): identical totals before/after.
- `full_rally_test` re-fit (background, ~70 min): scored with the official `evaluation.touches3d`
  script post-fix (84 -> 80 invented); pre-fix count was a manual recomputation using the same
  matching logic (the file itself was overwritten by the re-fit, no backup existed).
