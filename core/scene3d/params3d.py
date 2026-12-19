"""Every set number of the 3D step, in one place.

Physics (known, not tuned) stays with the physics in core.scene3d.ball3d / core.geometry.court: gravity, ball
size, air drag, court and net size. What is here is chosen, not measured, so each one says how
it was set:
    [synthetic]  tuned on evaluation.sim_rally (same physics as the fit: an optimistic test)
    [real]       checked on real clips (test74 / test75)
    [guess]      a reasonable value, not tested yet
As your holdout touch labels come in, these get checked on real clips, and the ones that matter
most (touch cost, player reach) are the candidates to become learned instead of set.
"""

# --- 2D measurement noise (core.scene3d.rally3d) ---------------------------------------------------------
SIGMA_PX = 3.0         # [real] floor for the 2D noise of a ball position; the actual level is
                       #        measured per rally (jitter, then fit residuals)
SIZE_REL = 0.15        # [guess] relative noise of the ball's box size
HUBER = 2.0            # [guess] residuals beyond this many sigma count linearly
OUT_CAP = 4.0          # [real] a 2D residual costs at most this (|r| = 3 sigma): a wrong point is
                       #        cheaper to ignore than to explain with touches (test74 709-710)
OUT_SIGMA = 6.0        # [guess] points this many sigma off are left out of the final fit

# --- touches: the global choice (core.scene3d.rally3d) -----------------------------------------------------
TOUCH_COST = 12.0      # [synthetic] score of one touch; THE main number
TCN_P0 = 0.3           # [val] the touch detector (core.touch.tcn) at this score leaves a touch at TOUCH_COST
TCN_GATE = 0.35        # [val] after the fit, a touch the detector scores below this (+-3 frames) is merged
                       #   (0.35 since Dec 18: holdouts 2-10 + val scored byte-identical; removes a confirmed-
                       #   bad touch in test31 that scored 0.33, just above the old 0.3 gate)
                       #   back into its flights, if the merged flight still fits the picture
TCN_LAMBDA = 0.0       # [real] nats of touch cost per nat of its log-odds inside the fit's choice. 3.0
                       #   was tried (Dec 17, holdouts 2-10 + val): no gain, and much slower; off
TCN_COST_MIN = 0.25    # [guess] x TOUCH_COST: the detector never makes a touch nearly free ...
TCN_COST_MAX = 2.0     # [guess] ... nor more than this many times dearer
DV_SOFT = 3.0          # [real] m/s: a touch must change the ball's velocity; one that barely does
                       #        costs up to 2x TOUCH_COST more (over-splitting on test74)
LINK_SIGMA_M = 0.30    # [guess] how well two fast-fitted pieces must meet at a touch
REACH_M = 3.5          # [guess] no touch above this height (jumping reach)
MAX_SPEED = 35.0       # [guess] m/s: faster than any rec hit
MAX_FLIGHT_S = 2.5     # [guess] longest flight between touches
MIN_PTS = 4            # [guess] fewest points in one flight
GRID_S = 0.15          # [synthetic] safety-net touch candidates every this many seconds
TURN_DEG = 25.0        # [guess] a 2D turn this sharp is a touch candidate
TURN_MIN_WEIGHT = 0.45 # [guess] low-confidence filled points alone don't propose touch boundaries

# --- players at touches (core.people.players, core.scene3d.rally3d) -----------------------------------------------
PLAYER_COST = 12.0     # [real] at most this extra for a touch far from every player (24 -> 14
                       #        touches on test74); capped: a player out of the picture still allows one
PLAYER_SOFT_M = 0.7    # [guess] distance outside reach where that extra is ~63% of PLAYER_COST
REACH_RADIUS_M = 1.0   # [guess] a player's reach around their floor spot
REACH_HEIGHT_X = 1.33  # [guess] standing reach = this x standing height (+ jump height)

# --- jumps (core.people.players) ----------------------------------------------------------------------------
JUMP_MIN_S, JUMP_MAX_S = 0.12, 1.0   # [real] how long a jump can last
JUMP_H = (0.15, 1.2)   # [real] m: peak FEET height (tucked feet rise ~0.3 m more than the body)
JUMP_FIT_M = 0.15      # [real] m: rms around the gravity parabola of the feet
LIFT_FRAC = 0.08       # [real] feet this far (x body height) above the ground line = a candidate

# --- poses (core.people.players, core.people.reid) ----------------------------------------------------------------
ANKLE_H = 0.09         # [real] m: the pose model's ankle point is this far above the floor (side
                       #        accuracy 77-83% -> 98.6-99.5% on test74/75 with it)

# --- solid floor and net (core.scene3d.ball3d.fit_rally) -----------------------------------------------------
SOLID_SIGMA_M = 0.03   # [guess] how hard the floor and net push back

# --- touches made by a seen player (poses: core.people.players.touch_evidence, core.scene3d.ball3d.fit_rally) ------
ANCHOR_OVER_M = 0.3    # [guess] a player's touch can be this far past the net (hands over it)
ANCHOR_UNDER_M = -0.105 # [physics] ... but only up at the tape: a touch lower than NET_REACH_BELOW_M
NET_REACH_BELOW_M = 0.3  # [guess]  under the net top has the whole ball on the player's side (radius)
ANTENNA_Y_M = 4.5      # [rules] antennas at the side lines: a ball changing side mid-rally crosses
                       #   inside them (FIVB 2.4, 10.1.1)
SERVE_BEHIND_M = 8.0   # [rules] a serve is hit behind the end line (9 m; a jump serve's hit can be
                       #   ~1 m inside it in the air) ...
SERVE_SIDE_M = 5.5     # ... and within the 9 m wide service zone (+1 m: the ball beside the server)
SERVE_AUTO_X_M = 5.5   # [guess] a rally's first flight starting this far from the net (and high) is a serve
ANCHOR_REACH_M = 1.0   # [guess] ... and this far (horizontally) from where they stood
SPIN_SIGMA_A = 1.5     # [guess] m/s^2: spin lift is pulled toward none with this softness (backspin
                       #   on test95 1013-1060 needs ~2: about 20% of gravity)
SPIN_MAX_A = 4.0       # [guess] m/s^2: no more spin lift than this (~40% of gravity)
SPIN_MODE = "pinned"   # [real] which flights get a spin number: off / all / pinned (a touch at both
                       #   ends); VV_SPIN overrides it. Holdouts 2026-11-16 (+ the under-the-tape rule):
                       #   touches 99/103 and 43 invented either way; flights not clean 9 -> 7 (all: 6),
                       #   over 3 m from a player 18.0% -> 17.1%, 3D fit +14% time (all: +32%).
                       #   test95 1005-1131 (block back to our side) needs it
ANCHOR_SIGMA_M = 0.1   # [guess] how hard those limits push back

# --- frame timing (core.common.frametime) ------------------------------------------------------------------
REPEAT = 0.15          # [real] picture change below this x its local level = a repeated frame
SKIP = 1.3             # [real] change above this x local level, next to a repeat = a skipped moment

# --- reporting (tools.ball3d_run) -------------------------------------------------------------------
FREE_X = 2.0           # [real] a free flight fits its 2D points within this many times their jitter
FREE_MIN_PX = 8.0      # [real] ... and is never asked for better than this (median px)
