# Touch-TCN revival and re-validation (branch touch-tcn-revival)

## Morning summary (start here)

Revived the touch detector from `night/2026-12-18` (`core.touch.tcn`, `tools.train_touch`),
which had been validated there but never merged — `main` had since drifted 22 commits past it
(mainly the chain-solver work, `fit_rally_chain`/`_fit`).

Cherry-picked the two commits (`5f6b688`, `f9e098e`) onto current `main` cleanly; one line needed
a manual fix (`95bcc3c`): the clean-up merge-back step still called `fit_rally` directly instead of
the `_fit` dispatch helper that didn't exist back in December, so it was bypassing the chain
solver every other call site now uses by default.

Retrained `models/touch_tcn.pt` on today's data (`python -m tools.train_touch`) and re-validated
against the real pipeline (`tools.ball3d_run`, not an offline approximation), on/off, across all
10 holdout clips — never used for training, per [[validation-discipline]]:

| | found | missed | invented |
|---|---|---|---|
| off (current main) | 98/102 | 4 | 22 |
| on (touch-TCN)      | 98/102 | 4 | **12** |

No clip regressed; several improved (holdout3 4→2, holdout4 1→0, holdout6 1→0, holdout7 1→0,
holdout8 7→3, holdout10 2→1). `pytest -q`: clean. This clears the project's bar for adoption as
default, same as the Dec 18 run did (18→7 there).

Also fixed, unrelated, while poking at the gallery (commit `96f3156`): the Moments panel's `n` key
stopped working once you reached the rally's last touch — `jumpToNextMoment()` only looked for a
touch after the current frame, so past the last one there was nothing to find. Now wraps to the
first touch.

**Not yet merged to `main`** — only commit/merge when you say so. `git merge --ff-only
touch-tcn-revival` once you're happy; it's 4 commits, clean diff.

## One thing to know before trusting this broadly

The training data itself is thin: only 16 of 78 verified clips have touch-contact labels at all
(most clips were labeled for ball/box but never hand-marked for touches). After holding out the
10 holdouts, that's 5 training clips, one of which (`full_rally_test`, 515 of ~605 marks) carries
almost all the signal, and the intended validation set of 4 clips (`test95`, `test29`, `test4`,
`test7`) shrank to just `test95` since the other three aren't labeled either. The holdout numbers
above are real and were never touched by training, so they're trustworthy evidence the detector
generalizes — but more touch-labeled clips (not just the holdouts) would make the next tuning pass
(threshold, gate, TCN_LAMBDA) much less dependent on one clip.

## Files touched

- Cherry-picked: `core/touch/tcn.py`, `core/touch/__init__.py`, `tools/train_touch.py`,
  `core/scene3d/params3d.py` (TCN_* params), `tools/ball3d_run.py` (wires `touch_p` in),
  `.gitignore` (`models/touch_tcn.*`)
- Fixed: `core/scene3d/rally3d.py` (the `_fit` dispatch fix)
- Unrelated fix: `gallery/app/clip/[stem]/RallyPlayer.js` (n-key wraparound)
- `models/touch_tcn.pt` / `.json`: retrained locally, gitignored (same as `lmbn_volley.pt`) - not
  part of this diff, but needed for the touch-TCN path to do anything (without it the fit runs
  exactly as before, per `core/touch/tcn.py::scores_for`).
