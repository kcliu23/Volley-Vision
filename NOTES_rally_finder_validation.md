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

**Correction (same night, later)**: the "new label" half of that fallback was wrong - caught by
the user. `dead` already exists and `evaluation.inplay.in_play()` already trains pass_b on it; no
new label needed. The real gap: 14 of the 18 clips this session's harness couldn't score have a
`dead` mark but no `serve` (they start mid-rally, e.g. `test44`: `set, hit, dead`). `in_play()`
already has a fallback for that (frame 0 counts as the start); `evaluation.rallies_eval.
truth_rallies()` - used by both `evaluation.rally_v1` and `tools.train_rally_finder` - didn't.

## Fix shipped: mid-rally-start clips now usable, model NOT retrained

`truth_rallies()` now has the same mid-rally-start fallback as `in_play()` (one line + a guard);
`evaluation.rally_v1.load()` marks the synthetic frame-0 start as `unseen` so it's not penalized
for timing accuracy it was never marked to have. Unlocks 14 clips (`test44`, `test10`, `test12`,
`test16`, `test18`, `test19`, `test22`, `test23`, `test24`, `test25`, `test30`, `test43`, `test8`,
`test9`) for both scoring and training, using labels already on disk. `pytest -q` 194 -> 195
clean. Committed.

**Retrained pass_b on the expanded 25-clip set, measured honestly, did not ship it.** Leave-one-out
(each clip held out, trained on the other 24): big win on the newly-unlocked clips specifically -
`test44` alone: `dead cut` 0% -> 100%, `play kept` -> 84.9% (was missing over half the rally
before). `full_rally_test` also improved (found 27/34 -> 34/34). But that's LOO, which only proves
the *type* of data helps when a same-type clip is excluded from its own training - not that the
production model (trained on all 25 at once) generalizes better to clips it has never seen *of any
kind*. Checked that directly: scored the actual retrained `models/rally_finder.joblib` against the
same 26 always-novel clips from the first validation pass (never in either training set). Result:
flat-to-worse, not better (play kept 98.8% -> 96.9%, one new fake). The one fake is concrete and
real: `test14` (continuous rally, serve 209 to dead 862) got split into two spans with a false
290-550 gap in the middle, breaking `play_kept` on that clip from 100% to 60%. Plausible cause: 14
of the 25 training clips are now quite short (7-13 windows), and the extra short-rally examples may
have nudged the model toward expecting shorter sustained-confidence stretches, cutting a longer
rally's weaker middle (a `set`, low ball motion) where the old model held through fine.

**Reverted** `models/rally_finder.joblib` to the committed 11-clip version (confirmed by hash
match) - nothing shipped from the retrain. Same pattern as tonight's other two attempts: a real,
measurable win on the targeted case, paired with a real, measurable loss elsewhere. The code fix
(more usable ground truth) ships because it's unconditionally correct and costs nothing; the
retrain doesn't, because "clears the bar" means no regressions, and `test14` is one. If this gets
picked up again: try training on a mix that doesn't skew toward short clips (maybe weight by
window count, or add CONTEXT_S-scale features that distinguish "mid-rally lull" from "actually
over" before reaching for more raw data), and always check against this same 26-clip never-touched
set, not just LOO on the training pool.

## Tried pose-based contact features, didn't help either

Idea: `test44`'s real touches (frame 92, 172) sit in windows where `pass_b`'s probability stays
below 0.5 even though the 3D touch detector fired correctly there (confirmed: `touches=1` in the
window's existing feature already). Hypothesis: a direct pose signal - how close a wrist got to
the ball that window - might be a stronger, less noisy version of the same information and tip the
model over 0.5.

Tried one feature first (`arms up`: wrist above shoulder, in picture heights) as a sanity check
before committing to anything: it doesn't discriminate at all - the highest "reaching" value of the
whole clip (0.259) is in a window well *after* the ball is dead and out of frame, not during the
real hit (0.161). Likely picking up post-point celebration (raised arms), a known false-positive
trap for this kind of signal in volleyball. Dropped without writing it into `pass_b.py`.

Second feature (`hand_near_min`/`hand_near_frac`: min wrist-to-ball distance per window, picture
heights, + fraction of frames within 0.15) discriminates much better in isolation: `test44`
windows 3 and 5 (the real touches) show min distance 0.007-0.023; windows where the ball's gone
show NaN (unknown, correctly). Implemented in `core/rally/pass_b.py` (`_contact_rows`, added to
`features()`), unit-tested, `pytest -q` clean (196/196).

Retrained and measured honestly, same bar as before:
- 11-clip set (same data as the committed model, feature only): **zero effect** - `test44`'s
  predicted spans are byte-identical to the committed model's, confirmed by ablating the new
  columns to 0 and finding the per-window probabilities barely move (e.g. window 3: 0.318 -> 0.311).
  The gradient-boosted trees aren't using this feature at all given this training set; likely it's
  too correlated with features already present (ball height/speed, the existing 3D `touches` count)
  to earn a split, or the signal-to-noise in 1841 windows isn't enough for a feature this specific.
- 25-clip set (new feature + the newly-unlocked mid-rally-start clips together): `test44` itself
  looks fixed (it's in training now, not a fair test), but the true 26-clip never-touched holdout
  shows the *same* `test14` regression as the data-only retrain (play kept 64.5%, 1 fake, vs the
  rule's 100%/0 fake - a touch better than data-alone's 60.1% but still clearly broken). The new
  feature didn't fix or prevent that regression.

**Reverted** `core/rally/pass_b.py`, `tests/test_pass_b.py`, and `models/rally_finder.joblib` to
the committed versions (model hash-confirmed: `bc9b096b057e555b4f4f1a2f4a3364b8`). Nothing shipped.

Net: two pose-feature ideas tried, both negative results, for different reasons (one's not a real
signal, the other's a real signal the current training setup can't exploit). `test44` is still
unfixed in the shipped model. The `test14` regression looks like a property of the training-data
mix (short-clip skew), not something more features can route around - next attempt should address
that directly (e.g. weight training windows by clip length, or undersample the short new clips)
rather than adding more signals on top.
