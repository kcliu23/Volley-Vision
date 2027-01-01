# Reception zone / receiving player error analysis (2026-12-31)

## Why

Per the plan (`~/.claude/plans/cb704403-d3a8-46cd-a93b-eb1d840ecd1b-drafts/plan-for-review.md`
item 2), before building any touch-type/reception-zone model: check whether the weak accuracy
(`evaluation/scores.json`: zone 15/23 = 65%, player 16/23 = 70%, on `full_rally_test`, the one
full labeled game) is a rule-logic problem or a tracking-accuracy problem.

## How

`core.events.zone()` is pure geometry: FIVB zone 1-6 from a floor (x, y) and team side, a fixed
lookup table, no model and no tunable logic. The zone/player fields in `events.json` come from
`who.get("feet")` / `who.get("number")` - the **toucher's** tracked floor position and (in the
player-numbered run) jersey number (`core/events.py` build(), `who = t.get("toucher")`). So a
wrong zone or player can only come from upstream: the 3D fit's toucher assignment, or that
player's tracked floor position - `zone()` itself has nothing to get wrong given correct input.

Walked all 29 ground-truth receptions in `full_rally_test` (reusing
`evaluation.score_all._truth_receptions` and the same `events.json`/`events_ids.json` the
scored baseline used), classifying every zone/player miss by its actual cause, not just
counting it.

## Result: all 8 zone misses and 7 player misses trace upstream, none to `zone()` itself

- **4 of 8 zone misses**: the toucher (or their floor position) wasn't available at all - the
  predicted event has `player_xy: null`. A tracking dropout, not a wrong answer.
- **2 of 8**: the pipeline named a *different* player as the toucher entirely (e.g. truth
  player 8, predicted player 11) - a toucher-assignment/ReID error.
- **2 of 8**: the *correct* player was named, but their tracked floor position landed just
  across a zone boundary by a small margin - one 0.0 m over the 1.5 m lane line, one 0.32 m
  over the 3 m attack line. Floor-position noise, not a logic bug.
- **Player misses (7)**: the same 4 "lost toucher" + 2 "wrong identity" cases above account for
  6 of them. The 7th is new: zone was *right* (the anonymous toucher's position was fine) but
  the player-numbering run still couldn't put a jersey number on that tracklet - the same
  short-tracklet-fragmentation gap [[reid-tracklet-fragmentation]] already covers, not a new
  issue.

## Conclusion

**Not a rule-logic problem - don't build a touch-type/reception-zone model.** `zone()` is already
exact given its input; every single miss traces to the upstream toucher/3D-touch assignment
(who touched the ball, and where their feet were), which is the existing ball/pose/ReID
pipeline, not a new model surface. The lever that would actually move these numbers is the same
one [[architecture-models]] already names: better player tracking/ReID and 3D touch-position
accuracy, not a new model for zone or touch-type classification.

This closes out plan item 2 as "investigated, model not warranted" rather than left undone.
