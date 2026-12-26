"""The ball in 3D (meters, court coordinates) from one calibrated camera.

One camera gives a line of sight per frame, not a depth. The depth comes from physics and the
scene:
  gravity      between touches the ball flies a parabola with known g = 9.81 m/s^2 straight
               down (core.geometry.court's z axis): 6 unknowns per flight (position + velocity), 2
               measurements per frame, so a handful of frames fixes the flight in meters
  ball size    a 21 cm ball looks smaller further away: depth ~ f * 0.21 / size_px. Noisy per
               frame (blur, box fit), so a weak term; it matters most for flights going toward
               or away from the camera, where gravity alone pins depth poorly
  touches      a flight ends where the next one starts (same point, same time): short flights
               (blocks, tips) borrow depth from their neighbours
  bounces      at a floor bounce the ball's centre is one radius above the floor

  air drag     a volleyball is light for its size: dv/dt = g - k |v| v with k = rho Cd A / (2 m)
               ~ 0.035 /m (terminal speed ~17 m/s): at 10 m/s drag decelerates it by a third of
               g, so a pure parabola is wrong on long and fast flights. k comes from the ball's
               own weight and size (FIVB: 260-280 g, 65-67 cm round) and air density, Cd ~0.45
               below the drag crisis; it can also be fitted per clip (fit_rally(fit_drag=True))

fit_rally() solves all flights of a rally together by robust least squares (soft-L1: a few
wrong 2D points, e.g. a shoe, don't drag the fit) and returns per-frame 3D positions with 1-sigma
uncertainties from the fit.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from core.scene3d.chainsolve import block_normal_equations, block_tridiagonal_solve

G = np.array([0.0, 0.0, -9.81])
from core.scene3d.params3d import (  # noqa: E402
    ANCHOR_OVER_M,
    ANCHOR_REACH_M,
    ANCHOR_SIGMA_M,
    ANCHOR_UNDER_M,
    ANTENNA_Y_M,
    FREE_MIN_PX,
    FREE_X,
    NET_REACH_BELOW_M,
    SERVE_SIDE_M,
    SOLID_SIGMA_M,
    SPIN_MAX_A,
    SPIN_SIGMA_A,
)

NET_HALF_W = 4.5 + 0.1                # m: the net (and its antennas) spans the court's width
NET_BAND_M = 1.0                      # m: the net is 1 m tall
BALL_D = 0.21                      # m, volleyball diameter (65-67 cm circumference)
BALL_M = 0.27                      # kg (260-280 g)
AIR_RHO, BALL_CD = 1.2, 0.45
DRAG_K = AIR_RHO * BALL_CD * math.pi * (BALL_D / 2) ** 2 / (2 * BALL_M)     # ~0.035 1/m
STEP = 1 / 60                      # integration step (s); Hermite interpolation in between (error < 0.001 mm)


def _traj_dir(px, py, pz, u, v, w, q, k, sgn, step, sp, ax, ay):
    """One direction from the reference time: positions at |t - tr| = q (q >= 0), RK4 steps of
    about `step` s under gravity + quadratic drag k, cubic Hermite in between. Plain floats and
    loops: compiled by numba when it is installed (about 30x faster), run as Python otherwise.
    Spin: + sp * (a x V), a = (ax, ay, 0) the spin axis (horizontal, across the travel), sp the
    spin strength (1/s; > 0 backspin: lift, < 0 topspin: dive)."""
    g = -9.81
    T = 0.0
    for j in range(q.shape[0]):
        if q[j] > T:
            T = q[j]
    out = np.empty((q.shape[0], 3))
    if T == 0.0:
        for j in range(q.shape[0]):
            out[j, 0], out[j, 1], out[j, 2] = px, py, pz
        return out
    n = max(1, int(math.ceil(T / step)))
    h = sgn * T / n
    X = np.empty((n + 1, 3))
    V = np.empty((n + 1, 3))
    x, y, z = px, py, pz
    X[0, 0], X[0, 1], X[0, 2] = x, y, z
    V[0, 0], V[0, 1], V[0, 2] = u, v, w
    for i in range(n):
        if u * u + v * v + w * w <= 1e4:                    # > 100 m/s: a diverging guess; freeze it
            s = k * math.sqrt(u * u + v * v + w * w)
            a1u, a1v, a1w = -s * u + sp * ay * w, -s * v - sp * ax * w, g - s * w + sp * (ax * v - ay * u)
            u2, v2, w2 = u + 0.5 * h * a1u, v + 0.5 * h * a1v, w + 0.5 * h * a1w
            s = k * math.sqrt(u2 * u2 + v2 * v2 + w2 * w2)
            a2u, a2v, a2w = -s * u2 + sp * ay * w2, -s * v2 - sp * ax * w2, g - s * w2 + sp * (ax * v2 - ay * u2)
            u3, v3, w3 = u + 0.5 * h * a2u, v + 0.5 * h * a2v, w + 0.5 * h * a2w
            s = k * math.sqrt(u3 * u3 + v3 * v3 + w3 * w3)
            a3u, a3v, a3w = -s * u3 + sp * ay * w3, -s * v3 - sp * ax * w3, g - s * w3 + sp * (ax * v3 - ay * u3)
            u4, v4, w4 = u + h * a3u, v + h * a3v, w + h * a3w
            s = k * math.sqrt(u4 * u4 + v4 * v4 + w4 * w4)
            a4u, a4v, a4w = -s * u4 + sp * ay * w4, -s * v4 - sp * ax * w4, g - s * w4 + sp * (ax * v4 - ay * u4)
            x += h / 6 * (u + 2 * u2 + 2 * u3 + u4)
            y += h / 6 * (v + 2 * v2 + 2 * v3 + v4)
            z += h / 6 * (w + 2 * w2 + 2 * w3 + w4)
            u += h / 6 * (a1u + 2 * a2u + 2 * a3u + a4u)
            v += h / 6 * (a1v + 2 * a2v + 2 * a3v + a4v)
            w += h / 6 * (a1w + 2 * a2w + 2 * a3w + a4w)
        X[i + 1, 0], X[i + 1, 1], X[i + 1, 2] = x, y, z
        V[i + 1, 0], V[i + 1, 1], V[i + 1, 2] = u, v, w
    hh = abs(h)
    for j in range(q.shape[0]):                             # velocity along q = |t - tr|: V * sgn
        i = min(int(q[j] / hh), n - 1)
        r = (q[j] - i * hh) / hh
        h00, h10 = 2 * r ** 3 - 3 * r ** 2 + 1, r ** 3 - 2 * r ** 2 + r
        h01, h11 = -2 * r ** 3 + 3 * r ** 2, r ** 3 - r ** 2
        for c in range(3):
            out[j, c] = (h00 * X[i, c] + h10 * hh * sgn * V[i, c]
                         + h01 * X[i + 1, c] + h11 * hh * sgn * V[i + 1, c])
    return out


try:                                                        # optional: pip install numba
    import numba
    _traj_dir = numba.njit(cache=True, fastmath=False)(_traj_dir)
except ImportError:
    pass


def traj(p0, v0, tr: float, ts, k: float = DRAG_K, spin: float = 0.0) -> np.ndarray:
    """Ball positions (N, 3) at times ts for a flight that is at p0 with velocity v0 at time tr,
    under gravity and quadratic air drag k (k = 0: the exact parabola). RK4, both directions from
    tr, cubic Hermite interpolation between the steps from positions AND velocities (2026-11-09:
    1/240 s steps with linear interpolation were 0.06 mm off and 3.5x slower; this is 0.0004 mm
    off). The inner loop is _traj_dir (compiled by numba when installed: 2026-11-16, test95's 3D
    fit spent 61 of its 84 s here).
    spin: lift from the ball's spin (Magnus), as an acceleration spin * |V| across the travel in
    the vertical plane of the flight (> 0 backspin, < 0 topspin; no side spin). The spin axis is
    fixed by v0's horizontal direction."""
    ts = np.atleast_1d(np.asarray(ts, float))
    p0 = np.asarray(p0, float); v0 = np.asarray(v0, float)
    hv = math.hypot(v0[0], v0[1])
    ax, ay = (v0[1] / hv, -v0[0] / hv) if hv > 1e-6 else (0.0, 0.0)
    if spin == 0 or hv <= 1e-6:
        spin = 0.0
    if k == 0 and spin == 0:
        dt = ts - tr
        return p0 + np.outer(dt, v0) + 0.5 * np.outer(dt ** 2, G)
    out = np.empty((len(ts), 3))
    for sgn in (1, -1):
        m = (ts >= tr) if sgn == 1 else (ts < tr)
        if not m.any():
            continue
        out[m] = _traj_dir(float(p0[0]), float(p0[1]), float(p0[2]), float(v0[0]), float(v0[1]), float(v0[2]),
                           np.ascontiguousarray(np.abs(ts[m] - tr)), float(k), float(sgn), STEP,
                           float(spin), float(ax), float(ay))
    return out


@dataclass
class Segment:
    """2D observations of one flight (between two contacts)."""
    t: np.ndarray                  # seconds
    uv: np.ndarray                 # (N, 2) pixels
    size: np.ndarray               # (N,) ball diameter in pixels, NaN where unknown
    w: np.ndarray | None = None    # (N,) weights (1 = YOLO-confirmed; less for finder-only points)
    frames: np.ndarray | None = None
    out_t: np.ndarray | None = None  # times when the ball was OUT of the picture (left at an edge
    box: tuple | None = None         # and came back): there the arc must project outside `box`

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.uv = np.asarray(self.uv, float).reshape(-1, 2)
        self.size = np.asarray(self.size, float)
        self.w = np.ones(len(self.t)) if self.w is None else np.asarray(self.w, float)
        self.out_t = np.zeros(0) if self.out_t is None else np.asarray(self.out_t, float)
        # reference time of the parameters: the first frame, so the flight integrates forwards
        # (backwards through drag the speed grows without bound)
        self.tr = float(self.t[0]) if len(self.t) else 0.0


@dataclass
class Link:
    """Segment k ends and segment k+1 starts at time t (a touch), or the ball bounces there."""
    k: int
    t: float
    kind: str = "touch"            # "touch" (same point) or "bounce" (same point, on the floor)
    t_sigma: float | None = None   # how well the touch time is known (s); None = fit_rally's time_sigma


@dataclass
class Fit3D:
    params: list                   # per segment: (p0 (3,), v0 (3,)) at the segment's reference time
    tr: list
    cov: list                      # per segment 6x6 covariance (or None)
    rms_px: float                  # median reprojection error (px): robust to the few wrong 2D points
    seg_rms_px: list
    info: dict = field(default_factory=dict)
    drag: float = DRAG_K
    spin: list | None = None       # per segment: spin strength (1/s), see traj; None = no spin

    def sp(self, k: int) -> float:
        return float(self.spin[k]) if self.spin else 0.0

    def at(self, k: int, t) -> np.ndarray:
        p0, v0 = self.params[k]
        return traj(p0, v0, self.tr[k], t, self.drag, self.sp(k))

    def std(self, k: int, t) -> np.ndarray:
        """1-sigma position uncertainty (N, 3) at times t (fit covariance pushed through the
        trajectory by finite differences)."""
        c = self.cov[k]
        t = np.atleast_1d(np.asarray(t, float))
        if c is None:
            return np.full((len(t), 3), np.nan)
        p0, v0 = self.params[k]
        th = np.r_[p0, v0]
        base = traj(p0, v0, self.tr[k], t, self.drag, self.sp(k))
        J = np.zeros((len(t), 3, 6))
        for i in range(6):
            d = np.zeros(6); d[i] = 1e-4
            q = th + d
            J[:, :, i] = (traj(q[:3], q[3:], self.tr[k], t, self.drag, self.sp(k)) - base) / 1e-4
        return np.sqrt(np.maximum(np.einsum("nij,jk,nik->ni", J, c, J), 0))

    def apex(self, k: int, t0: float | None = None, t1: float | None = None) -> tuple[float, float]:
        """(time, height) of the highest point of flight k between t0 and t1 (default: 1.5 s
        either side of its reference time)."""
        t0 = self.tr[k] - 1.5 if t0 is None else t0
        t1 = self.tr[k] + 1.5 if t1 is None else t1
        ts = np.arange(t0, t1 + STEP, STEP)
        X = self.at(k, ts)
        i = int(np.argmax(X[:, 2]))
        return float(ts[i]), float(X[i, 2])


class _Proj:
    """Fast vectorized projection with the calibrated camera (pinhole + k1)."""

    def __init__(self, cam):
        self.R = cam.R
        self.t = np.asarray(cam.tvec, float)
        self.f, self.cx, self.cy, self.k1 = cam.f, cam.cx, cam.cy, cam.k1
        self.c = cam.position
        self.cam = cam

    def __call__(self, X):
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
        r = 1 + self.k1 * (x * x + y * y)
        return np.c_[self.f * x * r + self.cx, self.f * y * r + self.cy], z


def _init_segment(seg: Segment, P: _Proj, default_depth: float) -> np.ndarray:
    """Initial (p0, v0): each frame's point at the depth its ball size suggests (or a default
    depth), then the best parabola through those points (linear least squares, g known)."""
    c, d = P.cam.rays(seg.uv)
    depth = np.where(np.isfinite(seg.size) & (seg.size > 2), P.f * BALL_D / np.maximum(seg.size, 1e-6), np.nan)
    if np.isfinite(depth).sum() >= 2:
        depth = np.where(np.isfinite(depth), depth, np.nanmedian(depth))
    else:
        depth = np.full(len(seg.t), default_depth)
    # ray distance -> point (depth here is along the optical axis; close enough for a start)
    X = c + d * depth[:, None]
    dt = seg.t - seg.tr
    Y = X - 0.5 * np.outer(dt ** 2, G)
    A = np.c_[np.ones(len(dt)), dt]
    sol, *_ = np.linalg.lstsq(A * np.sqrt(seg.w)[:, None], Y * np.sqrt(seg.w)[:, None], rcond=None)
    return np.r_[sol[0], sol[1] if len(dt) > 1 else np.zeros(3)]


def _rally_problem(segs: list[Segment], links: list[Link], cam, sigma_px: float, size_rel: float,
                    link_sigma: float, bounce_sigma: float, default_depth: float, loss: str,
                    time_sigma: float, drag: float, fit_drag: bool, net_h: float | None,
                    solid_sigma: float, anchors: list | None, spin: list | None):
    """Everything about a rally's least-squares problem that fit_rally and fit_rally_chain must
    build identically: theta0, the resid() closure (with its robust-loss folding and every
    physics/anchor/rules term), and the bookkeeping (K flights, NL links, SI spin indices, D drag
    index, flight() -> parameter indices) each solver needs to assemble its own Jacobian. Neither
    solver may special-case the physics - only how the linear step is solved may differ."""
    P = _Proj(cam)
    K = len(segs)
    theta0 = np.concatenate([_init_segment(s, P, default_depth) for s in segs])
    NL = len(links)
    theta0 = np.r_[theta0, np.zeros(NL)]                  # + one time offset per touch
    SI = {}                                               # flight -> index of its spin number
    for k in range(K):
        if spin and spin[k]:
            SI[k] = len(theta0)
            theta0 = np.r_[theta0, 0.0]
    if fit_drag:
        theta0 = np.r_[theta0, math.log(max(drag, 1e-4))]

    def kd(th):
        return math.exp(th[-1]) if fit_drag else drag

    def unpack(th):
        return [(th[6 * k:6 * k + 3], th[6 * k + 3:6 * k + 6]) for k in range(K)]

    def pos(k, th, t):
        return traj(th[6 * k:6 * k + 3], th[6 * k + 3:6 * k + 6], segs[k].tr, t, kd(th),
                    th[SI[k]] if k in SI else 0.0)

    D = [len(theta0) - 1] if fit_drag else []             # every block depends on the drag parameter
    cols = []                                             # per residual block: the parameters it uses
    # The robust loss covers the 2D points and ball sizes ONLY (a few wrong detections must not
    # drag a flight). The physics terms (flights meeting at a touch, solid floor / net, touch
    # times, player anchors) stay plain least squares: with the robust loss on them too, a short
    # flight could sit metres off along the camera's line of sight and pay little for breaking
    # the path at a touch (test20 717-720: 6.4 m apart, invisible in 2D).
    if loss not in ("soft_l1", "linear"):
        raise ValueError(f"loss {loss!r}: soft_l1 or linear")
    F_SCALE = 2.0

    def flight(*ks):
        return [6 * k + i for k in ks for i in range(6)] + [SI[k] for k in ks if k in SI] + D

    def resid(th, record=False):
        out = []

        def add(r, c, rob=False):
            if rob and loss == "soft_l1":                   # soft-L1 folded into the residual itself:
                z = (r / F_SCALE) ** 2                       # same cost as scipy's soft_l1, but only here
                r = np.sign(r) * F_SCALE * np.sqrt(2 * (np.sqrt(1 + z) - 1))
            out.append(r)
            if record:
                cols.append((len(r), c))
        for k, s in enumerate(segs):
            X = pos(k, th, s.t)
            uv, z = P(X)
            sw = np.sqrt(s.w)
            add(((uv - s.uv) / sigma_px * sw[:, None]).ravel(), flight(k), rob=True)
            ok = np.isfinite(s.size) & (s.size > 2)
            if ok.any():
                pred = P.f * BALL_D / np.maximum(z[ok], 0.1)
                add((pred - s.size[ok]) / (size_rel * s.size[ok]) * sw[ok], flight(k), rob=True)
            if len(s.out_t) and s.box is not None:         # out of the picture: no closer than its edge
                uo, _ = P(pos(k, th, s.out_t))
                x0, y0, x1, y1 = s.box
                inside = np.minimum.reduce([uo[:, 0] - x0, x1 - uo[:, 0], uo[:, 1] - y0, y1 - uo[:, 1]])
                add(np.maximum(inside, 0.0) / sigma_px, flight(k))
        for k, s in enumerate(segs):                     # floor and net are solid
            tg = np.linspace(s.t[0], s.t[-1], max(4, int((s.t[-1] - s.t[0]) * 120) + 2))
            X = pos(k, th, tg)
            add(np.maximum(BALL_D / 2 - X[:, 2], 0.0) / solid_sigma, flight(k))
            if net_h is not None:                       # one value per flight (fixed length)
                x = X[:, 0]
                worst = 0.0
                for i in np.where(np.sign(x[:-1]) * np.sign(x[1:]) < 0)[0]:
                    a = x[i] / (x[i] - x[i + 1])
                    zc = X[i, 2] + a * (X[i + 1, 2] - X[i, 2])
                    yc = X[i, 1] + a * (X[i + 1, 1] - X[i, 1])
                    top = net_h + BALL_D / 2
                    # A free-flight crossing under the top of the net is invalid, including
                    # the open-looking space below the 1 m mesh band: a volleyball cannot pass
                    # under the net. Penalize the full clearance deficit, not only intersections
                    # inside the visible mesh band.
                    if abs(yc) <= NET_HALF_W:
                        worst = max(worst, max(0.0, top - zc))
                add(np.array([worst / solid_sigma]), flight(k))
        for A in anchors or []:                            # rally rules: crossings inside the antennas
            if A.get("kind") != "cross":
                continue
            k = A["k"]
            X = pos(k, th, np.linspace(segs[k].t[0], segs[k].t[-1], max(4, int((segs[k].t[-1] - segs[k].t[0]) * 120) + 2)))
            x = X[:, 0]
            worst = 0.0
            for i in np.where(np.sign(x[:-1]) * np.sign(x[1:]) < 0)[0]:
                a = x[i] / (x[i] - x[i + 1])
                yc = X[i, 1] + a * (X[i + 1, 1] - X[i, 1])
                zc = X[i, 2] + a * (X[i + 1, 2] - X[i, 2])
                worst = max(worst, abs(yc) - ANTENNA_Y_M)
                if net_h is not None:                    # over the tape, wherever it crosses
                    worst = max(worst, net_h + BALL_D / 2 - zc)
            add(np.array([max(0.0, worst) / ANCHOR_SIGMA_M]), flight(k))
        for A in anchors or []:                            # touches made by a seen player
            if A.get("kind") == "cross":
                continue
            x = pos(A["k"], th, [A["t"]])[0]
            side = A.get("side")
            # hands reach over the net only up at the tape (blocks, attacks); a touch lower down
            # (a dig, a pass) is on the player's own side
            reach_over = ANCHOR_OVER_M if net_h is None or x[2] > net_h - NET_REACH_BELOW_M else ANCHOR_UNDER_M
            if side in (-1, 1):
                over = side * (-x[0]) - reach_over              # how far past the net, toward the other side
                r_side = max(0.0, over) / A.get("side_sigma", ANCHOR_SIGMA_M)
            elif side == 0:
                r_side = max(0.0, abs(x[0]) - reach_over) / ANCHOR_SIGMA_M
            else:
                r_side = 0.0
            sp = A.get("spot")
            r_spot = max(0.0, float(np.hypot(x[0] - sp[0], x[1] - sp[1])) - A.get("reach", ANCHOR_REACH_M)) / ANCHOR_SIGMA_M \
                if sp is not None else 0.0
            r_back = r_wide = 0.0
            if A.get("behind") is not None and side in (-1, 1):   # a serve: behind the end line
                r_back = max(0.0, A["behind"] - side * x[0]) / ANCHOR_SIGMA_M
                r_wide = max(0.0, abs(x[1]) - SERVE_SIDE_M) / ANCHOR_SIGMA_M
            add(np.array([r_side, r_spot, r_back, r_wide]), flight(A["k"]))
        for j, L in enumerate(links):
            if not 0 <= L.k < K - 1:
                continue
            tc = L.t + th[6 * K + j]
            a, b = pos(L.k, th, tc)[0], pos(L.k + 1, th, tc)[0]
            add((a - b) / link_sigma, flight(L.k, L.k + 1) + [6 * K + j])
            add(np.array([th[6 * K + j] / (L.t_sigma or time_sigma)]), [6 * K + j])
            if L.kind == "bounce":
                add(np.array([a[2] - BALL_D / 2, b[2] - BALL_D / 2]) / bounce_sigma, flight(L.k, L.k + 1) + [6 * K + j])
        for k, j in SI.items():                            # spin: none unless the picture needs it
            a = th[j] * float(np.linalg.norm(th[6 * k + 3:6 * k + 6]))          # lift, m/s^2 (signed)
            add(np.array([a / SPIN_SIGMA_A, max(0.0, abs(a) - SPIN_MAX_A) / 0.05]), flight(k))
        if fit_drag:                                       # weak prior: the ball's physics value, x/÷ 2
            add(np.array([(th[-1] - math.log(DRAG_K)) / math.log(2)]), D)
        return np.concatenate(out)

    return SimpleNamespace(P=P, K=K, NL=NL, SI=SI, D=D, theta0=theta0, resid=resid, unpack=unpack,
                           pos=pos, flight=flight, kd=kd, cols=cols, segs=segs, links=links)


def fit_rally(segs: list[Segment], links: list[Link], cam, sigma_px: float = 3.0, size_rel: float = 0.15,
              link_sigma: float = 0.05, bounce_sigma: float = 0.05, default_depth: float = 12.0,
              loss: str = "soft_l1", time_sigma: float = 1 / 60, drag: float = DRAG_K,
              fit_drag: bool = False, net_h: float | None = None, solid_sigma: float = SOLID_SIGMA_M,
              anchors: list | None = None, spin: list | None = None) -> Fit3D:
    """All flights of a rally together. sigma_px: 2D position noise; size_rel: relative noise of
    the ball's pixel size; link_sigma (m): how exactly consecutive flights meet at a touch;
    time_sigma (s): how far off a detected touch time may be. Each touch's exact time is solved
    too (at attack speed one frame is ~30 cm, so a touch a frame off would bend both flights).
    drag: air-drag constant k (0 = pure parabola); fit_drag: also fit k (one value for the rally).
    Solid things: a flight can't go through the floor or (net_h given) through the net; a ball
    that meets them is a touch / bounce between flights, never inside one.
    anchors: [{"k": flight, "t": time (s), "side": -1 near / +1 far / 0 both, "spot": (x, y) or
    None}] - a touch made by a player: the ball is on their side of the net (up to
    ANCHOR_OVER_M past it), within ANCHOR_REACH_M (horizontally) of where they stood.
    spin: [bool] per flight: also fit that flight's spin lift (traj), pulled toward none
    (SPIN_SIGMA_A) and kept under SPIN_MAX_A; None = no spin anywhere."""
    from scipy.optimize import least_squares
    pr = _rally_problem(segs, links, cam, sigma_px, size_rel, link_sigma, bounce_sigma, default_depth,
                        loss, time_sigma, drag, fit_drag, net_h, solid_sigma, anchors, spin)
    theta0, resid = pr.theta0, pr.resid

    # Each flight's residuals depend only on its own 6 numbers (+ touch times, drag): the slopes
    # are estimated with all flights nudged at once, not one number at a time (~10-20x fewer
    # evaluations on a long rally; the same finite-difference slopes, the same solver).
    from scipy.optimize._numdiff import approx_derivative, group_columns
    from scipy.sparse import lil_matrix
    resid(theta0, record=True)
    cols = pr.cols
    S = lil_matrix((sum(n for n, _ in cols), len(theta0)), dtype=int)
    row = 0
    for n, c in cols:
        if n:
            S[row:row + n, c] = 1
        row += n
    S = S.tocsr()
    groups = group_columns(S)

    # The Jacobian stays sparse: scipy then solves each step with lsmr instead of a dense SVD, whose
    # cost grows with rows x unknowns^2 (long rallies with many touches). Nov 18: holdout1 154 -> 38 s,
    # holdout2 2850 -> 321 s; same touches, same flights, same reach3d score. Flights that two
    # depths fit equally well (holdout1 855-942) can land on the other one. VV_LSQ=dense: the old way.
    import os
    sparse = os.environ.get("VV_LSQ", "sparse") != "dense"

    def jac(th):
        J = approx_derivative(resid, th, method="2-point", sparsity=(S, groups))
        return J if sparse else J.toarray()

    kw = {"tr_solver": "lsmr", "tr_options": {"regularize": False, "atol": 1e-10, "btol": 1e-10}} if sparse else {}
    r = least_squares(resid, theta0, jac=jac, loss="linear", x_scale="jac", max_nfev=200 * len(theta0), **kw)
    J = r.jac.toarray() if hasattr(r.jac, "toarray") else r.jac
    return _rally_fit3d(pr, r.x, J, r.fun, float(r.cost), int(r.nfev), int(r.status))


def _rally_fit3d(pr, th: np.ndarray, J: np.ndarray, res: np.ndarray, cost: float, nfev: int,
                  status: int) -> Fit3D:
    """Package a converged theta (+ the Jacobian and residual at that point, for the covariance
    estimate) into the Fit3D both solvers return - identical regardless of which one found th."""
    P, K, links, segs = pr.P, pr.K, pr.links, pr.segs
    unpack, pos, kd, SI = pr.unpack, pr.pos, pr.kd, pr.SI
    seg_rms, all_e = [], []
    for k, s in enumerate(segs):
        uv, _ = P(pos(k, th, s.t))
        e = np.hypot(*(uv - s.uv).T)
        seg_rms.append(float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan"))
        all_e.extend(e.tolist())
    covs = [None] * K
    try:
        dof = max(len(res) - len(th), 1)
        s2 = max(float(np.sum(res ** 2)) / dof, 1.0)
        C = np.linalg.pinv(J.T @ J) * s2
        covs = [C[6 * k:6 * k + 6, 6 * k:6 * k + 6] for k in range(K)]
    except Exception:
        pass
    touch_t = [L.t + float(th[6 * K + j]) for j, L in enumerate(links)]
    return Fit3D(unpack(th), [s.tr for s in segs], covs, float(np.median(all_e)) if all_e else float("nan"),
                 seg_rms, {"cost": cost, "nfev": nfev, "status": status,
                           "touch_t": touch_t, "median_px": float(np.median(all_e)) if all_e else None,
                           "drag": kd(th)}, kd(th),
                 [float(th[SI[k]]) if k in SI else 0.0 for k in range(K)] if SI else None)


def fit_rally_chain(segs: list[Segment], links: list[Link], cam, sigma_px: float = 3.0,
                     size_rel: float = 0.15, link_sigma: float = 0.05, bounce_sigma: float = 0.05,
                     default_depth: float = 12.0, loss: str = "soft_l1", time_sigma: float = 1 / 60,
                     drag: float = DRAG_K, net_h: float | None = None,
                     solid_sigma: float = SOLID_SIGMA_M, anchors: list | None = None,
                     spin: list | None = None, max_iter: int = 100) -> Fit3D:
    """Same fit as fit_rally (identical residuals - see its docstring), solved with a
    Levenberg-Marquardt loop whose linear step exploits the chain structure instead of scipy's
    generic sparse lsmr: flight k's parameters only ever appear in a residual alongside flight
    k's own observations or the touch linking it to flight k+1, never any flight further away,
    so the Gauss-Newton normal equations are block-tridiagonal - solved exactly, in one pass over
    the chain, by block_tridiagonal_solve (see core/scene3d/chainsolve.py) instead of iterating.
    No fit_drag: a single drag number shared by every flight would couple the whole chain
    together, breaking the block-tridiagonal structure this solver relies on - fit_rally always
    has that option; the real pipeline never sets it (see its docstring)."""
    from scipy.optimize._numdiff import approx_derivative, group_columns
    from scipy.sparse import lil_matrix

    pr = _rally_problem(segs, links, cam, sigma_px, size_rel, link_sigma, bounce_sigma, default_depth,
                        loss, time_sigma, drag, False, net_h, solid_sigma, anchors, spin)
    K, NL, SI, theta0, resid = pr.K, pr.NL, pr.SI, pr.theta0, pr.resid
    if NL != K - 1:
        raise AssertionError(f"fit_rally_chain: expected one link per adjacent flight pair, got "
                              f"{K} flights and {NL} links")

    # superblock k (k < K-1): flight k's 6 numbers (+ its spin number, if any) + the time offset
    # of the touch right after it. superblock K-1 (the last flight): just its own 6 (+ spin). Two
    # adjacent flights, and the link between them, are the only residual group spanning two
    # superblocks (the touch/bounce term) - everything else is local to one superblock - so
    # putting a link's offset with the flight BEFORE it makes consecutive superblocks couple only
    # to their immediate neighbour, the structure block_tridiagonal_solve needs.
    def block_cols(k):
        c = list(range(6 * k, 6 * k + 6))
        if k in SI:
            c.append(SI[k])
        if k < K - 1:
            c.append(6 * K + k)
        return c
    blocks = [block_cols(k) for k in range(K)]

    resid(theta0, record=True)
    cols = pr.cols
    S = lil_matrix((sum(n for n, _ in cols), len(theta0)), dtype=int)
    row = 0
    for n, c in cols:
        if n:
            S[row:row + n, c] = 1
        row += n
    S = S.tocsr()
    groups = group_columns(S)

    def jac(th):
        # dense: each superblock is only 6-8 columns, so the per-block slicing and matmuls below
        # are plain small numpy arrays - sparse objects would cost more in overhead than they'd
        # save here, unlike the whole-rally matrix scipy's lsmr solves.
        return approx_derivative(resid, th, method="2-point", sparsity=(S, groups)).toarray()

    theta = theta0.copy()
    r = resid(theta)
    cost = float(r @ r) / 2    # scipy's OptimizeResult.cost convention: 0.5 * sum(residual^2)
    J = jac(theta)
    nfev = 2
    lam = 1e-3
    nu = 2.0    # Nielsen (1999)'s damping update: a flat /3 per accept, *5 per reject (what this
                # replaced) overshoots and backtracks repeatedly near convergence on a small/ill-
                # conditioned rally - found by comparing fit_rally_chain's own iteration trace against
                # scipy's trf on the same real rally (holdout1, K=14): both reached a similar cost, but
                # this one took ~2x the evaluations, almost all in a 15-iteration accept/reject
                # oscillation. Tying the update to the gain ratio (actual vs model-predicted cost
                # drop) - standard in the Madsen/Nielsen/Tingleff LM tutorial - only shrinks lambda
                # when a step earns it, and escalates faster on repeated rejects (nu doubling) instead
                # of a fixed factor.
    status = 0
    for _ in range(max_iter):
        Jb = [J[:, c] for c in blocks]
        diag, offdiag, rhs = block_normal_equations(Jb, r)
        rhs = [-b for b in rhs]
        damped, ds = [], []
        for k in range(K):
            d = np.diag(diag[k]).copy()
            d[d <= 0] = 1.0
            ds.append(d)
            damped.append(diag[k] + lam * np.diag(d))
        delta_blocks = block_tridiagonal_solve(damped, offdiag, rhs)
        delta = np.zeros(len(theta))
        for k, c in enumerate(blocks):
            delta[c] = delta_blocks[k]
        theta_new = theta + delta
        r_new = resid(theta_new)
        nfev += 1
        cost_new = float(r_new @ r_new) / 2
        step = float(np.linalg.norm(delta))
        # the model's own predicted drop at this step - L(0) - L(delta) = 0.5 * delta.(lambda*D.delta + rhs)
        predicted = 0.5 * sum(float(delta_blocks[k] @ (lam * ds[k] * delta_blocks[k] + rhs[k])) for k in range(K))
        rho = (cost - cost_new) / predicted if predicted > 0 else (1.0 if cost_new < cost else -1.0)
        if cost_new < cost:
            improved = cost - cost_new
            theta, r, cost = theta_new, r_new, cost_new
            lam = max(lam * max(1 / 3, 1 - (2 * rho - 1) ** 3), 1e-12)
            nu = 2.0
            # only re-linearize (the expensive step) once a step is actually taken - a rejected
            # trial tries again from the same point, so the Jacobian there hasn't changed.
            if improved < 1e-8 * max(cost, 1.0) or step < 1e-8 * (np.linalg.norm(theta) + 1e-10):
                status = 2
                break
            J = jac(theta)
            nfev += 1
        else:
            lam = min(lam * nu, 1e12)
            nu *= 2.0
            if lam >= 1e12:
                status = 1
                break
    else:
        status = 0

    return _rally_fit3d(pr, theta, J, r, cost, nfev, status)


# --- the clip's 2D observations, prepared for the fit -------------------------------------------
# (ball size per frame and its bias, the picture's edge, frames out of the picture, and the
# clean-flight check used in reports)

def _paths():
    from core.common import paths
    return paths


def sizes_for(stem: str, n: int) -> np.ndarray:
    """Ball diameter in pixels per frame: your box where you fixed a frame, else autolabel's
    proposal box (YOLO box at the ball, or the nearby median)."""
    out = np.full(n, np.nan)
    pp = _paths().proposals(stem)
    if pp.exists():
        P = json.load(open(pp))
        for f, fr in enumerate(P["frames"][:n]):
            if fr.get("box"):
                out[f] = float(np.mean(fr["box"]))
    vp = _paths().verified(stem)
    if vp.exists():
        for k, b in json.load(open(vp)).get("boxes", {}).items():
            if int(k) < n and b:
                out[int(k)] = float(np.mean(b))
    return out


def calibrate_size(flights, uv, w, size, fps, cam, min_n: int = 25, max_px: float = 4.0, T=None):
    """(corrected sizes, bias): bias = median over long, clean flights of (depth from gravity
    alone) / (depth from box size alone) = how much bigger the boxes are than the ball."""
    ratios = []
    for fl in flights:
        fr = np.arange(fl["f0"], fl["f1"] + 1)
        fr = fr[np.isfinite(uv[fr, 0])]
        if len(fr) < min_n or np.isfinite(size[fr]).sum() < min_n // 2:
            continue
        tf = (T[fr] if T is not None else fr) / fps
        fit = fit_rally([Segment(tf, uv[fr], np.full(len(fr), np.nan), w[fr])], [], cam)
        if not fit.rms_px <= max_px:
            continue
        dg = float(np.median(cam.depth(fit.at(0, tf))))
        ds = float(np.nanmedian(cam.f * BALL_D / size[fr]))
        if 2 < dg < 60:
            ratios.append(dg / ds)
    bias = float(np.median(ratios)) if len(ratios) >= 3 else 1.0
    return size / bias, bias


def jitter_px(uv) -> float:
    """2D noise of a run of points from their frame-to-frame second differences (a smooth flight
    barely bends in one frame, so what's left is noise): robust sigma / sqrt(6)."""
    d2 = uv[2:] - 2 * uv[1:-1] + uv[:-2]
    if len(d2) < 4:
        return FREE_MIN_PX / FREE_X
    r = np.hypot(d2[:, 0], d2[:, 1])
    return float(np.median(r) / 0.6745 / np.sqrt(6) * 0.85)   # 0.85: 2D radius -> per-axis scale


def free_px(seg, edge) -> float:
    ok = ~edge[seg.frames]
    pts = seg.uv[ok] if ok.sum() >= 6 else seg.uv
    return max(FREE_MIN_PX, FREE_X * jitter_px(pts))


def edge_mask(stem: str, uv, cam, output) -> np.ndarray:
    """Frames whose ball is within one ball-width of the picture's edge (the video area: phone
    clips in a screen recording have dark side bars)."""
    x0, y0, x1, y1 = 0, 0, cam.width, cam.height
    sp = _paths().cache_dir(stem, output) / "sample_dets.json"
    ball = 30.0
    if sp.exists():
        prof = json.load(open(sp)).get("profile") or {}
        x0, y0, x1, y1 = prof.get("content") or (x0, y0, x1, y1)
        ball = float(prof.get("ball_px") or ball)
    x, y = uv[:, 0], uv[:, 1]
    with np.errstate(invalid="ignore"):
        m = np.isfinite(x) & ((x < x0 + ball) | (x > x1 - ball) | (y < y0 + ball) | (y > y1 - ball))
    return m, (x0, y0, x1, y1)


def out_of_picture(fr, seen, edge) -> np.ndarray:
    """Frames of a flight with no ball where it left at an edge and came back at an edge: it was
    out of the picture there (not hidden behind someone)."""
    out = []
    i, n = 0, len(fr)
    while i < n:
        if seen[i]:
            i += 1; continue
        j = i
        while j < n and not seen[j]:
            j += 1
        if i > 0 and j < n and edge[fr[i - 1]] and edge[fr[j]]:
            out.extend(fr[i:j].tolist())
        i = j
    return np.array(out, float)
