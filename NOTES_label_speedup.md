# Overnight session: speeding up player labeling

Started 2026-12-28 night, per user instruction: work autonomously, test after each step, commit
what works, branch + note what doesn't, only interrupt for something irreversible or a plan change.

## Morning summary (start here)

No question waiting - nothing hit tonight needed stopping for, though one investigation ate most
of the night (see below). One commit on `night/2026-12-28-label-speedup` (branched off `main`),
tested and validated before being made:

`958cebc` - four additive, keyboard-only changes to `tools/label_players.py`, aimed at your
complaint that long-rally labeling is slow and error-prone:
1. **A** (shift+a): accept every re-ID guess in the whole clip at once, not just the current
   frame. Previously `a` only looked at pieces visible in the frame you're on, so a long rally
   with many tracker pieces meant stepping through frame by frame just to bulk-accept guesses
   that were already sitting there correctly guessed.
2. **N** (shift+n): jump to the start of the biggest still-un-named piece, instead of `n`'s
   strict next-frame-in-order. Naming the biggest piece first clears the most frames per click -
   better leverage on a long rally with many short tracker pieces.
3. **space**: accept the guess shown on the selected piece with one keystroke, instead of reading
   the "?N" and re-typing the digit - one less chance to fat-finger the wrong number.
4. A 2x-6x zoomed crop of the selected box, drawn in the top bar - small far-side players are
   genuinely hard to tell apart at native video resolution, which is the concrete mechanism
   behind "the longer the rally, the more I have to label, the more it's error-prone."

Also fixed a real bug hit while validating: `frame_cache()`'s "done, don't re-decode" check
required the cached frame count to be within 5 of the container's reported frame count, but some
clips' containers overcount by more than that (test74: container says 866, only 854 frames
actually decode - a 12-frame gap). That meant `label_players.py` would silently re-decode and
rewrite the *entire* clip's frames from scratch on every single open for any clip with this
pattern, which is itself a labeling-speed bug (every session eating a slow one-time decode that
should have been free) - directly in scope, not a tangent. Loosened the tolerance to whichever is
bigger: 5 frames or 2% of the container's count.

**Validated**: `tests/test_label_marks.py`, `test_label_checks.py`, `test_labels.py`,
`test_player_labels.py`, `test_reid.py`, `test_label_players.py` - 34 fast tests plus the full
8-scenario real-clip GUI-replay suite (added a 9th scenario, `bulk_accept`, confirming `A` never
overwrites a piece you already named by hand) - all pass. Nothing in `core/people/reid.py`'s
grouping/model was touched, per [[reid-tracklet-fragmentation]] - these are tool-only changes.

**Where most of the night actually went**: getting `test_label_players.py -m slow` to run at all.
It hung, repeatedly, for well over an hour, across three distinct causes stacked on top of each
other - worth recording precisely since the next person to hit this will otherwise re-walk the
same path:
1. The `frame_cache` tolerance bug above, forcing a full re-decode every run.
2. `output/test74/cache/reid.json`'s cache key was still `v1:...` while the current code expects
   `v3:...` (an old, never-refreshed cache committed to the repo) - forced a genuine from-scratch
   `build_ids()` recompute, which reads every cached frame.
3. One single file, `output/test74/cache/label_frames/00287.jpg`, had been evicted to
   `compressed,dataless` by macOS's iCloud "Optimize Mac Storage" (this repo lives on Desktop,
   which is iCloud-synced) - any read of it (even plain `xxd`, not just `cv2.imread`) hung
   indefinitely because this sandboxed session has no iCloud connectivity to fault it back in.
   Fixed by deleting that one stub and re-decoding it fresh from the (fully local) source video -
   writing straight over a dataless file's path did *not* work, it had to be unlinked first.

   This third one is worth your attention even though it's not code: if other cached frame
   directories (any clip) have individual files silently evicted the same way, anyone opening
   `label_players.py` on your actual machine (which *does* have iCloud connectivity) would just
   see a slow fault-in, not a hang - but if you ever run this tool somewhere without iCloud
   access, the same multi-minute silent freeze could recur. Not fixed generally tonight (would
   mean label_players.py pre-scanning every cached frame for the dataless flag on every launch,
   which is its own cost for a problem that's only ever actually been seen once) - flagging it
   rather than guessing at a fix nobody asked for.

**To use this tonight's work**: nothing to merge/build - it's already the behavior on this branch.
Review `958cebc`'s diff (`tools/label_players.py`, `tests/test_label_players.py`, small), try `A`,
`N`, and space on a real clip, `git merge --ff-only night/2026-12-28-label-speedup` into main.

**Jersey-number OCR: checked, it's a dead end - don't pursue it.** Pulled the smallest and a
median-size far-side box from `test74` at full native resolution (not the downscaled label cache)
and looked at them directly (`/tmp/vv_jersey_check/frame548.png`, `frame44.png` - not saved to the
repo, scratch only). This is casual/pickup play: plain T-shirts and all-black outfits, no team
jerseys, no numbers printed anywhere on either player. There's no number to OCR regardless of
resolution - this isn't a legibility problem to solve with a better crop or a bigger model, the
signal simply doesn't exist in this footage. If this ever becomes real for organized-league
footage with actual numbered jerseys, worth revisiting then, but not for the clips this project
has today.

**If continuing the speedup work**: with the jersey-OCR branch closed off, the next lever is
reducing the raw number of un-named pieces a long rally produces in the first place - i.e. the
far-court tracklet fragmentation documented in [[reid-tracklet-fragmentation]]. That memory
explicitly says not to reopen it without a concrete wrong-label case, which still holds - but it's
worth noting the calculus has shifted a little: that note was about `reid.py`'s own compute time,
not human labeling time, and fewer, longer-lived tracklets would mean fewer manual decisions
regardless of whether today's grouping is already "correct." Don't start this without the user's
go-ahead - it's real surgery on the pose tracker, a bigger validation surface than tonight's tool-
only changes, and the memory's existing caution is still the right default.
