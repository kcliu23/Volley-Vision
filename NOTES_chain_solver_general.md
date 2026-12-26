# Overnight session: generalizing the chain solver (remove VV_CHAIN_MIN gate)

Started 2026-12-25 night, per user instruction: work autonomously, test after each step, commit
what works, branch + note what doesn't, only interrupt for something irreversible or a plan change.

## Starting point

`fit_rally_chain` (core/scene3d/ball3d.py) is correct and a huge win on long rallies (test46:
333s -> 155s whole-clip, one call 32x faster) but loses on short ones due to per-call overhead
(holdout1: 7x slower under VV_CHAIN_MIN=0). Currently gated at VV_CHAIN_MIN=40 (main, as of
da494aa). Goal tonight: find and cut that overhead so the gate can come down or go away entirely.
No interruption needed yet - this is a pure performance investigation on already-validated,
already-correct code (accuracy was already confirmed clean in both gated and ungated configs).

## Plan for tonight

1. Profile fit_rally_chain vs fit_rally on a short rally (test20, K=23) to find exactly where the
   extra time goes - don't guess, measure.
2. Attack the biggest cost(s) found, one at a time, re-measuring after each.
3. Re-run the single-call comparison script across the size range already established
   (test20 K=23, test29 K=26, holdout5 K=36, test46 K=46) after each change to check nothing
   regressed at the high end while fixing the low end.
4. If/when short-rally overhead is competitive: full 14-clip holdout+test battery
   (accuracy via evaluation.touches3d, pytest) before changing the shipped default.
5. Write the morning summary: what changed, what the numbers show, what's left.

(Log of decisions continues below as they're made.)

## Finding 1: where the overhead actually is (test20, K=23)

cProfile of fit_rally_chain vs fit_rally on the same captured real problem:
- fit_rally_chain: 1.900s total. Its OWN code (excluding calls into resid/jac/numpy) costs 0.205s -
  that's the per-iteration Python loop building diag/offdiag/rhs block-by-block
  (`Jb[k].T @ Jb[k]` etc, one Python+BLAS dispatch per flight per iteration).
- fit_rally: 1.580s total, but its own orchestration code costs ~0.001s - scipy's `trf` loop is
  C-level, not a Python per-block loop.
- Both call resid() a similar number of times per Jacobian rebuild (~17-18) - the Jacobian-building
  cost itself is NOT where mine loses. fit_rally_chain even needed FEWER outer iterations (11 vs
  14) - so it's not doing more optimization work either. The entire gap is per-iteration Python
  overhead from looping over flights one at a time in plain Python.

Decision: batch the per-block matrix ops (group flights by block size, one matmul call per group
instead of one per flight) rather than trying to reduce iteration count - that's where the actual
cost is.

## Change 1: batched block-normal-equations

Added `block_normal_equations(Jb, r)` to chainsolve.py (groups same-width blocks - usually just
1-2 distinct widths per rally, spin being the only thing that changes a block's width - into one
batched matmul per group instead of one tiny matmul per flight). Unit-tested against the naive
per-block loop across 6 size distributions (uniform, the real shape, one spin flight, fully
heterogeneous, K=1, K=2) - bit-matches to 1e-10 in every case. Wired into fit_rally_chain,
replacing its 3 per-k list comprehensions.

Result (re-profiled test20, K=23): fit_rally_chain's own overhead (excluding resid/jac/numpy
calls) dropped from 0.205s to 0.021s - the ~10x I was hoping for. Full pytest suite green.

## Result: single-call battery after batching

- test20 (K=23): 1.09x (was 0.93x before batching)
- test29 (K=26): 1.64x (was 0.78x before batching)
- holdout5/test46 this run captured tiny K=1-2 outlier calls instead of the big joint fit (noisy
  capture heuristic, see below) - not representative, see next section.

Both target-range results flipped from "slightly behind" to "ahead." Good - batching the block
ops was the right lever.

## Investigated: K=2 case where fit_rally_chain found a worse cost (holdout5)

One specific captured call (K=2, a tiny 2-flight problem) showed fit_rally reaching cost=43 while
fit_rally_chain reached cost=71-170 depending on the exact call - looked like a correctness
regression at first. Checked the actual 3D positions each landed on: fit_rally's "better" answer
sits ~65m from the court (p0=[65.6,-38.8,3.9]) - physically absurd for an 18m court; chain's
"worse"-cost answer sits ~14m out (p0=[14.0,-13.6,2.3]) - far more plausible. This is the
monocular depth ambiguity the codebase already documents (ball3d.py's own Nov 18 comment:
"flights that two depths fit equally well can land on the other one") - a pre-existing property
of this reconstruction problem with very little 2D data to disambiguate (K=2 is about as small as
a joint fit gets), not something either solver gets "right" in general, and not a new bug - the
two solvers just take different optimization paths and can land in different basins of a
genuinely multi-modal cost surface. Not touching this: (a) it's a pre-existing, documented
limitation affecting both solvers, not something my change introduced, (b) K=2 is nowhere near
the K>=40 gate, so it's never exposed in production as currently shipped, (c) fixing ambiguous-
depth reconstruction in general is a much bigger, separate problem.

## Result: full 14-clip battery at VV_CHAIN_MIN=20 (down from 40)

Timing (noisy machine, background load throughout - treat magnitudes loosely, trend is clear):
TOTAL 943.7s -> 683.8s, 1.38x overall. test46 3.16x (even better than the pre-batching 2.14x).
Most clips near parity (0.82-1.08x). holdout1 showed 0.49x but verified via a direct rerun + a
sizes-logging check that fit_rally_chain is never even called for it at this gate (K never
reaches 20) - confirmed pure machine noise, not a regression, by rerunning it alone right after
(20.4s, much closer to baseline's 16.7s than the batch run's 33.9s).

Accuracy (evaluation.touches3d, all 14 clips, 173 real touches total): baseline 163 found/10
missed/53 invented vs gate20 162 found/11 missed/53 invented - one single touch flipped, on
test46, identical to the flip already seen in the earlier (pre-batching) gate-vs-baseline
comparison - the same pre-existing solver non-determinism, not a new issue.

Committing gate=20 as the new default. Next: re-test VV_CHAIN_MIN=0 (every rally, including the
tiny ones) now that batching cut overhead ~10x - worth checking if the picture changed enough to
drop the gate requirement for genuinely tiny rallies too, now that the clear-loss zone found
tonight (the <20-flight range) might have shrunk.
