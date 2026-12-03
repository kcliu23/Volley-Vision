"""The README figures (no video frames, no faces) -> assets/readme/: rally timeline, receptions by zone,
one rally in 3D.

    python -m tools.readme_figs                                # game and demo outputs in output/
    python -m tools.readme_figs --game sandbox --demo sandbox

The timeline reads output/ (the runs the rally finder is scored on). --game: the folder holding
full_rally_test/ from a fully automatic run (python -m main, then tools.events), for the zone figure. --demo: the folder holding test/ with the 3D from
your labels (tools.ball3d_run videos/test.MP4 --labels), the same rally as the README GIF.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from core.common import paths  # noqa: E402
from evaluation.rallies_eval import truth_rallies  # noqa: E402
from evaluation.rally_split import run  # noqa: E402
from tools.ball3d_run import rally_rows  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--game", default=str(paths.OUTPUT))
ap.add_argument("--demo", default=str(paths.OUTPUT))
A = ap.parse_args()
OUT = Path("assets/readme")
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": BG, "axes.facecolor": BG})
stem = "full_rally_test"
V = json.load(open(paths.verified(stem))); fps = float(V["fps"])

# 1. timeline: your marks vs learned finder (split-half: never trained on the half it's drawn on) vs rule
truth = [(s, d) for s, d in truth_rallies(V["contacts"]) if d is not None]
with contextlib.redirect_stdout(io.StringIO()):
    tot = run(stem, 23700, [f"holdout{i}" for i in range(1, 11)], str(paths.OUTPUT))
learned = sorted(tot["+touch3d"]["rallies"])
rule = [(r["f0"], r["f1"]) for r in rally_rows(paths.OUTPUT / stem, "", stem, rule=True)]
lo, hi = truth[0][0] - 10 * fps, truth[-1][1] + 10 * fps
rows = [("Your marks", truth, INK2), ("Learned finder", learned, BLUE), ("Old rule chain", rule, ORANGE)]
fig, ax = plt.subplots(figsize=(11, 2.6), dpi=150)
for i, (_, R, c) in enumerate(rows):
    y = len(rows) - 1 - i
    for a, b in R:
        if b >= lo and a <= hi:
            ax.add_patch(Rectangle((a / fps / 60, y - 0.32), max((b - a) / fps / 60, 0.02), 0.64, color=c, lw=0))
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1]); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlim(lo / fps / 60, hi / fps / 60); ax.set_xlabel("minutes into the video")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("One full game: each bar is a rally, the gaps are dead time the cut video skips", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "rally_timeline.png"); plt.close(fig)

# 2. receptions by zone (pipeline output), top-down court
E = json.load(open(Path(A.game) / stem / "events.json"))["events"]
rec = [e for e in E if e["type"] == "reception" and e["zone"]]
cnt = {(t, z): sum(1 for e in rec if e["team"] == t and e["zone"] == z) for t in ("near", "far") for z in range(1, 7)}
mx = max(cnt.values()) or 1
ramp = ["#f0efec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]
fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
# court: x along (-9..9, near negative), y across (-4.5..4.5). Zones from each team's view facing the net:
# near team (x<0): right is -y; far team (x>0): right is +y. Front row |x|<=3.
def cell(team, z):
    side = -1 if team == "near" else 1
    lane = {1: "r", 2: "r", 3: "m", 4: "l", 5: "l", 6: "m"}[z]; front = z in (2, 3, 4)
    right_sign = -1 if team == "near" else 1
    y0 = {"r": 1.5, "m": -1.5, "l": -4.5}[lane] if right_sign == 1 else {"r": -4.5, "m": -1.5, "l": 1.5}[lane]
    x0 = (0 if front else 3) if side == 1 else (-3 if front else -9)
    return x0, y0
for t in ("near", "far"):
    for z in range(1, 7):
        x0, y0 = cell(t, z); n = cnt[(t, z)]
        ax.add_patch(Rectangle((x0, y0), 6 if (x0 in (3, -9)) else 3, 3, facecolor=ramp[round(n / mx * (len(ramp) - 1))], edgecolor=BG, lw=3))
        w = 6 if x0 in (3, -9) else 3
        ax.text(x0 + w / 2, y0 + 1.95, f"zone {z}", ha="center", va="center", fontsize=9, color=INK2 if n / mx < 0.6 else "#ffffff")
        ax.text(x0 + w / 2, y0 + 1.0, str(n), ha="center", va="center", fontsize=15, weight="bold", color=INK if n / mx < 0.6 else "#ffffff")
ax.plot([0, 0], [-5.2, 5.2], color=INK, lw=3); ax.text(0, 5.5, "net", ha="center", color=INK2, fontsize=10)
ax.text(-6, -5.6, "near team (camera side)", ha="center", color=INK2); ax.text(6, -5.6, "far team", ha="center", color=INK2)
ax.set_xlim(-9.5, 9.5); ax.set_ylim(-6.2, 6.1); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Serve receptions by zone, one game (pipeline output)", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "receptions_by_zone.png"); plt.close(fig)

# 3. one rally in 3D: side view (along the court vs height) and top view
D = Path(A.demo) / "test"
B = json.load(open(D / "ball3d_labels.json")); fr = {int(k): v["xyz"] for k, v in B["frames"].items()}
T = json.load(open(D / "touches_labels.json"))["touches"]
fps = float(B.get("fps") or 60.0)
best = {"f0": 0, "f1": 321}          # the README demo rally (test), 3D from your checked labels
ks = [f for f in range(best["f0"], best["f1"] + 1) if f in fr]
tc = [t for t in T if best["f0"] <= t["frame"] <= best["f1"] and t.get("xyz")]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4), dpi=150, gridspec_kw={"height_ratios": [1.1, 1]})
segs, cur = [], [ks[0]]
for f in ks[1:]:
    (cur.append(f) if f - cur[-1] <= 3 else (segs.append(cur), cur := [f]))
segs.append(cur)
for sg in segs:
    a1.plot([fr[f][0] for f in sg], [fr[f][2] for f in sg], color=BLUE, lw=2)
    a2.plot([fr[f][0] for f in sg], [fr[f][1] for f in sg], color=BLUE, lw=2)
for t in tc:
    x, y, z = t["xyz"]
    for a, v in ((a1, z), (a2, y)):
        a.plot(x, v, "o", ms=8, color=ORANGE, mec=BG, mew=2, zorder=3)
a1.plot([0, 0], [0, 2.43], color=INK, lw=3); a1.axhline(0, color=GRID, lw=1)
a1.set_ylabel("height (m)"); a1.set_xlim(-12, 12); a1.set_ylim(-0.2, max(fr[f][2] for f in ks) + 0.8)
a1.set_title(f"One rally in 3D ({(best['f1'] - best['f0']) / fps:.0f} s): the ball's flights and the touches between them", loc="left", fontsize=12)
a2.add_patch(Rectangle((-9, -4.5), 18, 9, fill=False, ec=INK2, lw=1.2)); a2.plot([0, 0], [-4.5, 4.5], color=INK, lw=3)
for x in (-3, 3):
    a2.plot([x, x], [-4.5, 4.5], color=GRID, lw=1)
a2.set_xlim(-12, 12); a2.set_ylim(-6, 6); a2.set_aspect("equal"); a2.set_xlabel("along the court (m): near side left, far side right")
a2.set_ylabel("across (m)")
for a in (a1, a2):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.plot([], [], color=BLUE, lw=2, label="ball"); a1.plot([], [], "o", color=ORANGE, ms=8, label="touch"); a1.plot([], [], color=INK, lw=3, label="net")
a1.legend(loc="upper right", frameon=False, ncol=3)
fig.tight_layout(); fig.savefig(OUT / "rally_3d.png"); plt.close(fig)
print("rally for 3d:", best["f0"], best["f1"], len(tc), "touches; zone counts", cnt)
