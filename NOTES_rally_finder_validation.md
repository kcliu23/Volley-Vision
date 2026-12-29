# Overnight session: rally-finder (core.rally.pass_b) validation gap

Started 2026-12-28 night, per user instruction: work autonomously, test after each step, commit
what works, branch + note what doesn't, only interrupt for something irreversible or a plan change.
Follows on from tonight's dup-frame fix (NOTES_dup_frame_fix.md) - started from `test44` showing no
touches in the gallery (its only rally span was `[0, 89]`, both its real touches are at 92 and 172).

## Morning summary (start here)

One small commit to `main`: `evaluation/rally_v1.py::rule_rallies()` was reading `<output>/<clip>/
rallies.json` as "the rule's" prediction - but that file is normally the *shipped* (learned)
model's own output, not the rule's, unless you'd separately generated a `--rules` dir with `--rule`.
With no `--rules` dir passed (the common case, and what I used all night), every "v1 vs rule"
comparison in that tool was silently comparing the shipped model against itself. Fixed to compute
the rule fresh from each clip's existing `ball3d.json`/`touches.json` via `tools.ball3d_run.
rally_rows(..., rule=True)` - cheap (no refit needed, the rally step is separate from the physics
fit) and now actually correct. `pytest -q` clean (194/194), smoke-tested on 3 clips against a
hand-rolled version of the same comparison.

**The honest numbers, measured right this time** (fresh `rally_rows(rule=True)` vs the currently
shipped `models/rally_finder.joblib`, scored with `evaluation.rallies_eval.judge`, across every
clip with a usable serve mark - 37 of 55 eligible clips; 18 more have no `serve` mark in their own
`contacts` and can't be scored by this harness at all, `test44` included):

On the 26 clips never in pass_b's training set (full set is +full_rally_test+holdout1-10, 11 clips):
- shipped: found 20/20, fake 6, play kept 98.7%, dead cut 56.7%, start<=3f 4/16, end<=0.5s 12/18
- rule:    found 20/20, fake 6, play kept 99.6%, dead cut 41.1%, start<=3f 1/16, end<=0.5s 6/13

**The model is not badly broken on unseen clips** - it's at least as good as the rule on every axis
except play_kept (barely). Last night's ad-hoc 33%-miss-rate number was a real signal but a cruder
one (±10 frames on every individual mark, not the found/fake/edge-accuracy breakdown above) - it
correctly flagged that something was off, the formal picture is less alarming than it looked.

## `test44` specifically: diagnosed, not fixed

Confirmed root cause: `core/scene3d/rallies.py::_given_spans()` extends a learned span looking for
a real floor landing up to `EXTEND_LAND_S` (2s) past its own end, *in case the learned finder cut it
short*. But when that extended search finds no landing at all (ball never reaches the floor in the
reconstructed 3D), it reports the end as `ks[-1]` - the *original, unextended* span's own bound -
discarding everything the extension search just walked through. For `test44`: given span `(0, 89)`,
3D reconstruction (`ball3d.json["frames"]`) only goes to frame 197 (the real `dead` mark is 211, past
where reconstruction stopped), no floor contact ever appears in 90-197, so the fallback reports 89 -
losing the two real touches at 92 and 172 entirely. The rule path (`_rally_spans`, no given span to
fall back to) handles the identical "ran out of data, never saw the floor" case by reporting how far
it actually got (197) - which is why `--rule` gets this one clip right.

**Tried the obvious fix**: report how far the extended search got (the loop's own `prev`) instead of
snapping back to the original span. Fixes `test44` (89 -> 197, matches the rule). **But regresses
three other novel clips** - `test14`, `test28`, `test33` - because "no floor contact found while
extending" is genuinely ambiguous: it means "the rally is still live, we just haven't seen the
landing yet" in `test44`, but in `test33` the rally really did end at the marked `dead` (528) and the
ball keeps getting tracked afterward (picked up, carried, bounced) all the way to the end of the
clip's 3D data (590) without ever registering a clean floor contact - extending ran straight past the
real end into 62 frames of dead time, dropping `test33`'s dead-cut from 100% to 0%. Both cases hit
the exact same code path (ran out of 3D data before finding a landing) for opposite reasons, and
nothing in the data available to `_given_spans` distinguishes them. **Reverted** - confirmed clean,
`git diff core/scene3d/rallies.py` is empty, nothing committed from this attempt.

**This needs a real feature, not a quick fix**: something that can tell "ball still live" from "ball
tracked post-whistle" when no floor contact ever shows up - a pose-based "someone's holding/carrying
it" cue, or (cheaper) labeling an explicit "picked up" event in `tools.review` so the training data
itself says which case it is, are the two candidates that come to mind. Flagging for daytime
decision rather than attempting a blinder workaround overnight - the regression on `test33` was a
clean, concrete demonstration that the ambiguity is real, not a surface bug.

## Validation

- `pytest -q`: 194/194 clean throughout (before the attempted fix, after it, and after the revert).
- `evaluation.rally_v1` full 55-clip sweep (37 scorable) ran clean before and after the
  `rule_rallies` fix; numbers above are from the corrected tool.
- The attempted `_given_spans` fix: full re-run of the 37-clip battery caught the 3 regressions
  before anything was committed - exactly the discipline [[validation-discipline]] asks for.

## Dead-signal idea checked and ruled out (no code changed)

Plan: use pass_b's own per-window P(in play) to decide when `_given_spans`'s extension search
should give up, instead of physics-floor-contact alone. Checked the raw probabilities before
writing any code (frame = window start, `w` = `pass_b.WINDOW_S` frames):

- `test33` (should stop extending at the real dead mark, 528): P stays ~1.0 through frame 493,
  crashes to 0.06 at frame 522 - 6 frames from the real mark. This part of the idea works well.
- `test44` (should keep extending to 197, past two real touches at 92 and 172): P is already
  *below 0.5* at frame 90 (0.33) and stays low (0.32-0.44) through frame 150, i.e. during real,
  verified play. The model's own confidence is simply wrong here, not just noisy at the edge.

That second result kills the approach, and for a structural reason, not bad luck: the span
`_given_spans` is extending *from* is itself the point where this exact probability signal
crossed below 0.5 (that's how `pass_b.to_rallies` built the span in the first place). Checking the
same signal again right after that point is closest to asking the model to contradict a decision
it just made from the same inputs - it essentially never will. The cases where extension matters
are exactly the cases where the learned signal and the physical reality disagree, so the learned
signal can't be the tiebreaker for them. Spent no further implementation time on this path.

**Falling to the plan's step 5 fallback**: this needs a new, independent source of information -
not a recombination of what pass_b already computes. The two real options are still a pose-based
"someone's holding/carrying the ball" feature (independent of the ball-trajectory signal that's
already been consulted and found wanting at this exact spot) or a new `tools.review` label marking
where play truly ends vs. where the ball is merely still visible, so a model can be trained on the
distinction directly. Either is a real feature-building effort (new labels or new pose logic, then
retraining and validating pass_b itself) - not a same-night fix, and worth a product call on
whether it's worth the labeling effort before writing code. Flagging for that decision rather than
guessing at an architecture for it unasked.
