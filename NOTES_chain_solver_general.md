# Overnight session: generalizing the chain solver (remove VV_CHAIN_MIN gate)

Started 2026-12-25 night, per user instruction: work autonomously, test after each step, commit
what works, branch + note what doesn't, only interrupt for something irreversible or a plan change.

## Morning summary (start here)

No question waiting - nothing hit tonight needed stopping for. Three commits on
`perf/chain-solver-general` (branched off main @ da494aa), each tested and validated before the
next:

1. `e235e88` - batched fit_rally_chain's per-block matrix ops (~10x cut in its own per-iteration
   overhead).
2. `bf69f84` - lowered VV_CHAIN_MIN default 40 -> 20, validated on the full 14-clip battery:
   1.38x faster overall (943.7s -> 683.8s), accuracy unchanged (one touch flip on test46,
   matching solver non-determinism already documented, not new).
3. `66b43ae` - hardened the dispatcher so a single flight with no link never goes through
   fit_rally_chain regardless of the gate (zero effect today, protects against a real trap found
   while probing lower).

**Where it stopped**: tried to go further and remove the gate entirely (VV_CHAIN_MIN=0). Found a
real, reproducible regression on holdout1 (5x slower) caused by small rallies (K=2-19) needing
far more Jacobian rebuilds to converge in my hand-rolled LM loop than scipy's solver needs -
likely the same depth-ambiguity/multi-modal cost surface already documented in this codebase
(ball3d.py's Nov 18 comment), not a bug introduced tonight. Fixing that is a different, bigger
problem (LM convergence behavior on underdetermined fits) than tonight's scope (per-call
overhead), and risks accuracy if rushed - chose not to start it without sign-off. Full
investigation trail below, for whoever picks this up.

**To merge this into main**, small enough to start with coffee: review the 3 commits above (diff
is small - chainsolve.py, ball3d.py, rally3d.py, two test files), confirm the 14-clip
battery result still looks right, `git merge --ff-only perf/chain-solver-general` into main. No
code changes needed to ship what's here - it's already the new default on this branch.

**If continuing the generalization**: next real step is understanding why fit_rally_chain's LM
loop needs ~60 Jacobian rebuilds on some K=2-19 problems where scipy's trf converges faster -
start by comparing iteration-by-iteration cost trajectories (not just final cost) between the two
solvers on one of holdout1's actual small rallies, to see whether it's genuinely wandering a flat/
multi-modal landscape or whether the LM damping schedule itself is just more conservative than
scipy's. That's a convergence-behavior question, not a batching one - don't reach for more
batching, it won't help here (already tried, see below).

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

Committed gate=20 as the new default (bf69f84).

## Investigated: how far the gate can drop - tried VV_CHAIN_MIN=0 (every rally, including tiny ones)

Re-ran the full battery at VV_CHAIN_MIN=0 with the batched solver: overall 1.44x (943.7s ->
655.6s) - even better than gate=20's 1.38x on paper - but one clip, holdout1, was 5x *slower*
(16.7s -> 78.1s), a real regression, not noise (confirmed: at gate=20 holdout1 never even calls
fit_rally_chain, so its earlier 0.49x under gate=20 WAS noise, but under gate=0 it actually does
call it, and this new number is reproducible).

Root-caused via end-to-end cProfile of the real pipeline run (not the capture-one-call tool,
which only sees the single slowest call and would've missed this - had to profile the whole
holdout1 run): fit_rally_chain was called 843 times for a rally set that only has ~15 real
touches. Most of these are from rally3d.py's per-flight "drop bad points" recheck, which calls
the solver on a *single segment with zero links* - no chain structure at all to exploit, pure
setup-overhead cost paid for nothing. Fixed this specifically (66b43ae): the dispatcher now never
routes a link-less single-flight fit through fit_rally_chain, regardless of VV_CHAIN_MIN. Free
fix, zero behavior change at today's gate=20 (K=1 was always far under it anyway), but it matters
if the gate is ever pushed lower, so it's worth having now.

Re-profiled after that fix: call count dropped 843 -> 167, but cumulative time barely moved
(67.5s -> 53.8s) - so the *count* of trivial calls wasn't the whole story. The remaining 167 calls
(all K between 2 and 19 - exactly the range a gate of 20 excludes) are each individually slow:
~60 Jacobian rebuilds per call on average (10032 approx_derivative/_sparse_difference calls
across those 167 calls), meaning my LM loop needs many outer iterations to converge on these
small rallies specifically - this isn't a fixed setup cost I can batch away, it's the optimizer
genuinely doing more work. Plausible cause, not fully confirmed: the same multi-modal/depth-
ambiguity cost surface documented earlier (K=2 case, ball3d.py's Nov 18 comment) - a small rally
has little 2D data to pin down depth, so the trust region can wander and need more steps,
and scipy's generic trf loop (fit_rally) may simply tolerate or navigate that better than my
hand-rolled LM loop does. Fixing that would mean improving LM convergence behavior for small,
underdetermined problems specifically - a different, bigger problem than tonight's (which was
"cut fit_rally_chain's per-call overhead"), and risks accuracy regressions if rushed. Not
pursuing further tonight - flagging as the next real step for whoever continues this.

Decision (that night): stop lowering the gate at 20. Every clip below it is provably untouched,
and it captures essentially all of that night's win without holdout1's regression. Full gate
removal needs the LM-convergence investigation above, not another overhead pass.

## Follow-up: the convergence investigation, and removing the gate for real

Picked back up later. Compared fit_rally_chain's own iteration trace against scipy's trf on a
real small rally (holdout1, K=14, captured via a monkeypatched spy during a real pipeline run):
both landed near the same cost, but mine took ~2x the evaluations (60 vs 32), almost all of it a
15-iteration accept/reject oscillation right near convergence - accept a tiny step, divide lambda
by a flat /3 regardless of how good the step actually was, overshoot the next trial, reject,
lambda climbs back up by a flat *5 per reject, repeat.

Fixed: replaced the flat /3, *5 damping update with the standard Madsen/Nielsen/Tingleff
Levenberg-Marquardt scheme - shrink lambda by the gain ratio (actual cost drop vs. the model's own
predicted drop), escalate lambda faster on consecutive rejects (nu doubling) instead of a fixed
factor. Same real K=14 case afterward: 39 evaluations (vs scipy's 32), now converging to the SAME
basin scipy finds, not a different one. Full 14-clip battery at the (still gated) default:
943.7s -> 570.4s, 1.65x overall (up from 1.38x pre-fix), every single clip improved or unchanged,
no regressions, accuracy identical.

That fix also closed the K=2-19 convergence gap that was the whole reason VV_CHAIN_MIN=0 failed
before: re-tested gate=0 with the fix in place, and holdout1 (the clip that blew up to 78s, 5x
slower, the first time gate=0 was tried) came back at 18.7s - within noise of its 16.7s baseline.
Full battery at gate=0: 552.6s, actually *faster* than the gated default (570.4s), same accuracy
(162/173 found, same single non-deterministic flip on test46 as every other config here - not a
new issue). Removed the gate: VV_CHAIN_MIN now defaults to 0. The env var itself stays as an
override (not deleted) in case some rally shape outside this 14-clip set still needs it, but
nothing sets it anymore - fit_rally_chain is now just the default solver for any rally with 2+
flights, same as fit_rally always was, just faster on the rallies that used to be slow.

This is the actual answer to "a more general solution" - not a better-tuned threshold, but not
needing a threshold at all.
