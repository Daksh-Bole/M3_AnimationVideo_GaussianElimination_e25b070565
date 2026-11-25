#!/usr/bin/env python3
"""
Gaussian Elimination: solving a 3x3 system  (M3 animation video)
Author: Dakshraj Bole (e25b070565)

Every frame is drawn with Matplotlib and piped straight into FFmpeg
(H.264, 1920x1080, 30 fps). Each scene is encoded to its own file, then the
files are joined without re-encoding. All timing comes from narration.py.

Usage
  python gaussian_elimination.py                      # render all scenes -> build/Video_silent.mp4
  python gaussian_elimination.py --preview 12 170.5   # save PNG frames at these times (seconds)
  python gaussian_elimination.py --scenes 4           # re-render only scene 4, then re-join
"""
import argparse
import os
import subprocess
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from narration import build_timeline

plt.rcParams["font.family"] = ["Fira Sans", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["grid.color"] = "#2B3150"
plt.rcParams["grid.linewidth"] = 0.8

W_IN, H_IN, DPI, FPS, CRF = 16, 9, 120, 30, 20          # 16x9 in at 120 dpi = 1920x1080
BG, PANEL, GRID = "#0F1220", "#181C30", "#262B40"
FG, MUTED = "#ECEEF4", "#8C93AB"
BLUE, GREEN, CORAL, GOLD = "#5AA9E6", "#6BD08A", "#FF7A7A", "#FFC857"
ROWC = [BLUE, GREEN, CORAL]                              # colour of row / equation 1, 2, 3

TIMELINE, TOTAL = build_timeline()


# ----------------------------------------------------------------------------- helpers
def ease(x):
    """Smoothstep: 0 -> 1 with gentle start and end."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fade(t, t0, d=0.5):
    """0 before t0, rises to 1 over d seconds."""
    return ease((t - t0) / d)


def window(t, t0, t1, d=0.45):
    """Fades in at t0, fades out so that it is gone at t1."""
    return min(fade(t, t0, d), 1.0 - fade(t, t1 - d, d))


def T(ax, x, y, s, size=26, color=FG, alpha=1.0, ha="center", va="center", weight="normal", z=6):
    if alpha <= 0.01:
        return
    ax.text(x, y, s, fontsize=size, color=color, alpha=min(alpha, 1.0), ha=ha, va=va,
            fontweight=weight, zorder=z)


def num(v):
    return v if isinstance(v, str) else f"${v}$"       # mathtext gives a real minus sign


def rbox(ax, x, y, w, h, ec=None, fc=None, alpha=1.0, lw=3, r=0.12, z=3, ls="-"):
    if alpha <= 0.01:
        return
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc if fc else "none", ec=ec if ec else "none",
                                lw=lw, ls=ls, alpha=min(alpha, 1.0), zorder=z))


def line(ax, xs, ys, color=FG, lw=3, alpha=1.0, ls="-", z=4):
    if alpha <= 0.01:
        return
    ax.plot(xs, ys, color=color, lw=lw, alpha=min(alpha, 1.0), ls=ls, zorder=z,
            solid_capstyle="round", dash_capstyle="round")


def bracket(ax, x, top, bot, side, alpha=1.0, color=FG, lw=3, tick=0.18):
    d = tick if side == "L" else -tick
    line(ax, [x + d, x, x, x + d], [top, top, bot, bot], color, lw, alpha)


def mat_geom(nr, nc, cx, cy, cw=1.15, ch=1.0, aug=False, gap=0.5):
    """Positions of the entries of an nr x nc matrix centred at (cx, cy)."""
    g = gap if aug else 0.0
    width = (nc - 1) * cw + g
    x0 = cx - width / 2
    xs = [x0 + j * cw + (g if (aug and j == nc - 1) else 0.0) for j in range(nc)]
    ys = [cy + (nr - 1) / 2 * ch - i * ch for i in range(nr)]
    return dict(xs=xs, ys=ys, left=xs[0] - cw * 0.6, right=xs[-1] + cw * 0.6,
                top=ys[0] + ch * 0.55, bot=ys[-1] - ch * 0.55,
                bar=(xs[-2] + xs[-1]) / 2 if aug else None, cw=cw, ch=ch)


def mat_frame(ax, g, alpha=1.0, color=FG, lw=3):
    bracket(ax, g["left"], g["top"], g["bot"], "L", alpha, color, lw)
    bracket(ax, g["right"], g["top"], g["bot"], "R", alpha, color, lw)
    if g["bar"] is not None:
        line(ax, [g["bar"]] * 2, [g["top"] - 0.08, g["bot"] + 0.08], MUTED, 2, alpha, ls=(0, (4, 3)))


def mat_row(ax, g, i, vals, alpha=1.0, size=32, color=FG, dx=0.0, dy=0.0):
    for j, v in enumerate(vals):
        T(ax, g["xs"][j] + dx, g["ys"][i] + dy, num(v), size, color, alpha)


def staircase(ax, g, alpha):
    """Gold staircase under the pivots of a 3-row echelon form."""
    xs, ys, cw, ch = g["xs"], g["ys"], g["cw"], g["ch"]
    line(ax, [xs[0] - cw / 2, xs[0] + cw / 2, xs[0] + cw / 2, xs[1] + cw / 2, xs[1] + cw / 2],
         [ys[0] - ch / 2, ys[0] - ch / 2, ys[1] - ch / 2, ys[1] - ch / 2, ys[2] - ch / 2],
         GOLD, 3.5, alpha, z=5)


# The system used throughout:  2x + 3y + z = 11,  x + y + z = 6,  x - y + 2z = 5
EQ_LHS = ["2x + 3y + z", "x + y + z", "x - y + 2z"]
EQ_RHS = [11, 6, 5]


def draw_system(ax, t0, t, ys, xe=4.75, size=36, alpha=1.0, stagger=0.45):
    for k in range(3):
        a = alpha * fade(t, t0 + stagger * k, 0.5)
        T(ax, xe - 0.3, ys[k], f"${EQ_LHS[k]}$", size, ROWC[k], a, ha="right")
        T(ax, xe, ys[k], "$=$", size, ROWC[k], a)
        T(ax, xe + 0.3, ys[k], f"${EQ_RHS[k]}$", size, ROWC[k], a, ha="left")


# ----------------------------------------------------------------------------- scene 1: hook
GUESSES = [(0, 4, 1), (2, 2, 2), (5, 0, 1), (1, 3, 1), (4, 1, 0), (2, 1, 3), (0, 3, 2), (1, 1, 4)]


def eq_val(k, x, y, z):
    return (2 * x + 3 * y + z, x + y + z, x - y + 2 * z)[k]


def eq_sub(k, x, y, z):
    return (f"{2 * x} + {3 * y} + {z}", f"{x} + {y} + {z}", f"{x} - {y} + {2 * z}")[k]


def scene_hook(fig, ax, t, sc):
    B = sc["beat_starts"]
    # opening frame: title, concept, name and ID (fully visible from the first frame)
    a = 1.0 - fade(t, B[1] - 0.6, 0.6)
    if a > 0.01:
        T(ax, 8, 5.6, "Gaussian Elimination", 62, FG, a, weight="bold")
        line(ax, [5.0, 11.0], [4.95, 4.95], GOLD, 3, a)
        T(ax, 8, 4.4, "How row operations solve a 3 × 3 system of linear equations", 26, GOLD, a)
        T(ax, 8, 3.25, "Concept: Gaussian elimination  ·  Linear Algebra (M3)", 20, MUTED, a)
        T(ax, 8, 2.5, "Dakshraj Bole   ·   Student ID: e25b070565", 25, FG, a)
        T(ax, 8, 1.6, "M3 Internal Assessment  ·  Animation Video Project", 16, MUTED, a)
    if t < B[1] - 0.2:
        return
    T(ax, 8, 7.75, "Three equations, three unknowns", 28, MUTED, fade(t, B[1], 0.6))
    ys = (5.7, 4.6, 3.5)
    draw_system(ax, B[1] + 0.3, t, ys, xe=4.75)

    pa = fade(t, B[1] + 2.4, 0.6)
    rbox(ax, 13.3, 4.6, 3.2, 3.6, ec=GRID, fc=PANEL, alpha=pa, lw=2, r=0.2, z=2)
    g, checks, n_tried = None, [0, 0, 0], None
    if B[2] + 1.4 <= t < B[3]:
        g = (3, 1, 2)
        checks = [fade(t, B[2] + 6.0, 0.4), fade(t, B[2] + 7.7, 0.4), fade(t, B[2] + 9.6, 0.4)]
    elif B[3] <= t < B[3] + 0.35 * len(GUESSES):
        k = int((t - B[3]) / 0.35)
        g, checks, n_tried = GUESSES[k], [1, 1, 1], k + 2
    for k, name in enumerate(("x", "y", "z")):
        val = "?" if g is None else str(g[k])
        T(ax, 13.3, ys[k], f"${name} = {val}$", 36, GOLD, pa)
    if n_tried:
        T(ax, 13.3, 2.35, f"guesses tried: {n_tried}", 20, CORAL, 1.0)
    if g is not None:
        for k in range(3):
            if checks[k] <= 0.01:
                continue
            v = eq_val(k, *g)
            ok = v == EQ_RHS[k]
            s = f"${eq_sub(k, *g)} = {v}$" if ok else f"${eq_sub(k, *g)} = {v} \\neq {EQ_RHS[k]}$"
            T(ax, 6.2, ys[k], s, 28, GREEN if ok else CORAL, checks[k], ha="left")
            T(ax, 10.6, ys[k], "✓" if ok else "✗", 34, GREEN if ok else CORAL, checks[k], weight="bold")
    T(ax, 8, 1.6, "Is there a method that always works?", 34, GOLD,
      window(t, B[3] + 3.0, B[4] + 1.7, 0.5), weight="bold")
    T(ax, 8, 1.6, "Yes: Gaussian elimination", 38, GOLD, fade(t, B[4] + 1.9, 0.6), weight="bold")


# ----------------------------------------------------------------------------- scene 2: concept
A3 = [[2, 3, 1], [1, 1, 1], [1, -1, 2]]
M0 = [[2, 3, 1, 11], [1, 1, 1, 6], [1, -1, 2, 5]]


def scene_concept(fig, ax, t, sc):
    B = sc["beat_starts"]
    # beats 0-1: A x = b
    a01 = 1.0 - fade(t, B[2] - 0.1, 0.5)
    if a01 > 0.01:
        T(ax, 8, 7.75, "Notation", 28, MUTED, a01 * fade(t, B[0] + 0.2, 0.5))
        T(ax, 8, 6.7, r"$A\,\mathbf{x} = \mathbf{b}$", 48, FG, a01 * fade(t, B[0] + 3.6, 0.6))
        gA = mat_geom(3, 3, 4.6, 3.9, cw=1.05, ch=0.95)
        aA = a01 * fade(t, B[1] + 0.2, 0.6)
        mat_frame(ax, gA, aA)
        for i in range(3):
            mat_row(ax, gA, i, A3[i], aA, 32)
        T(ax, 4.6, 2.05, "coefficient matrix  $A$", 22, FG, aA)
        gx = mat_geom(3, 1, 7.9, 3.9, cw=1.0, ch=0.95)
        axx = a01 * fade(t, B[1] + 2.1, 0.6)
        mat_frame(ax, gx, axx, GOLD)
        for i, s in enumerate(("x", "y", "z")):
            T(ax, gx["xs"][0], gx["ys"][i], f"${s}$", 32, GOLD, axx)
        T(ax, 7.9, 2.05, r"unknowns  $\mathbf{x}$", 22, GOLD, axx)
        ab = a01 * fade(t, B[1] + 5.0, 0.6)
        T(ax, 9.45, 3.9, "$=$", 36, FG, ab)
        gb = mat_geom(3, 1, 11.0, 3.9, cw=1.0, ch=0.95)
        mat_frame(ax, gb, ab, GREEN)
        for i, v in enumerate((11, 6, 5)):
            T(ax, gb["xs"][0], gb["ys"][i], num(v), 32, GREEN, ab)
        T(ax, 11.0, 2.05, r"right-hand side  $\mathbf{b}$", 22, GREEN, ab)

    # beat 2: augmented matrix
    a2 = window(t, B[2] + 0.3, B[3] + 0.1, 0.5)
    if a2 > 0.01:
        T(ax, 8, 7.75, "Augmented matrix", 28, MUTED, a2)
        ys = (5.4, 4.3, 3.2)
        gM = mat_geom(3, 4, 11.2, 4.3, cw=1.15, ch=1.1, aug=True)
        for i in range(3):
            band = a2 * fade(t, B[2] + 6.0 + 0.6 * i, 0.4)
            rbox(ax, 7.25, ys[i], 13.4, 0.95, fc=ROWC[i], alpha=0.13 * band, r=0.12, z=1)
            T(ax, gM["left"] - 0.55, gM["ys"][i], f"$R_{i + 1}$", 30, ROWC[i],
              a2 * fade(t, B[2] + 9.0 + 0.6 * i, 0.4))
        draw_system(ax, B[2] + 0.4, t, ys, xe=3.9, size=32, alpha=a2, stagger=0.2)
        aa = a2 * fade(t, B[2] + 2.3, 0.6)
        T(ax, 6.3, 4.3, r"$\longrightarrow$", 40, MUTED, aa)
        mat_frame(ax, gM, aa)
        for i in range(3):
            mat_row(ax, gM, i, M0[i], aa, 32)
        T(ax, 11.2, 6.45, r"$[\,A \mid \mathbf{b}\,]$", 34, GOLD, aa)

    # beat 3: the three elementary row operations
    a3 = window(t, B[3] + 0.2, B[4] + 0.1, 0.5)
    if a3 > 0.01:
        T(ax, 8, 7.75, "Elementary row operations", 30, FG, a3, weight="bold")
        cards = [("Swap", r"$R_i \leftrightarrow R_j$", "exchange two rows", B[3] + 4.2),
                 ("Scale", r"$R_i \leftarrow k\,R_i\quad (k \neq 0)$",
                  "multiply a row by a non-zero number", B[3] + 5.4),
                 ("Replace", r"$R_i \leftarrow R_i + c\,R_j$", "add a multiple of another row", B[3] + 8.3)]
        for n, (name, f, note, t0) in enumerate(cards):
            cx = 3.1 + 4.9 * n
            ca = a3 * fade(t, t0, 0.5)
            rbox(ax, cx, 4.5, 4.5, 3.4, ec=ROWC[n], fc=PANEL, alpha=ca, lw=2.5, r=0.25, z=2)
            T(ax, cx, 5.6, name, 30, ROWC[n], ca, weight="bold")
            T(ax, cx, 4.5, f, 30, FG, ca)
            T(ax, cx, 3.35, note, 16, MUTED, ca)
        T(ax, 8, 1.75, "None of these moves changes the solution set.", 24, GOLD,
          a3 * fade(t, B[3] + 10.0, 0.6))

    # beat 4: what echelon form looks like
    a4 = window(t, B[4] + 0.2, B[5] + 0.1, 0.5)
    if a4 > 0.01:
        T(ax, 8, 7.75, "Goal: echelon form", 30, FG, a4, weight="bold")
        g = mat_geom(3, 4, 8.0, 4.4, cw=1.3, ch=1.15, aug=True)
        mat_frame(ax, g, a4)
        pv = a4 * fade(t, B[4] + 6.8, 0.5)
        zr = a4 * fade(t, B[4] + 7.6, 0.5)
        for i in range(3):
            for j in range(4):
                x, y = g["xs"][j], g["ys"][i]
                if j < i:
                    T(ax, x, y, r"$\ast$", 32, MUTED, a4 * (1 - zr / max(a4, 1e-6)))
                    T(ax, x, y, "$0$", 34, GREEN, zr)
                elif j == i:
                    T(ax, x, y, r"$\ast$", 32, MUTED, a4 * (1 - pv / max(a4, 1e-6)))
                    rbox(ax, x, y, 0.56, 0.56, fc=GOLD, alpha=pv * 0.95, r=0.08, z=4)
                else:
                    T(ax, x, y, r"$\ast$", 32, MUTED, a4)
        staircase(ax, g, a4 * fade(t, B[4] + 2.8, 0.8))
        ax.annotate("pivots", xy=(g["xs"][0] - 0.42, g["ys"][0]), xytext=(g["left"] - 1.9, g["ys"][0] + 0.5),
                    color=GOLD, fontsize=24, ha="center", va="center", alpha=pv,
                    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.5, alpha=pv), zorder=6)
        T(ax, 8, 1.75, "zeros below every pivot", 24, GREEN, zr)

    # beat 5: learning objective
    a5 = fade(t, B[5] + 0.3, 0.6)
    if a5 > 0.01:
        rbox(ax, 8, 4.5, 13.2, 4.0, ec=GOLD, fc=PANEL, alpha=a5, lw=3, r=0.3, z=2)
        T(ax, 8, 5.85, "Learning objective", 30, GOLD, a5, weight="bold")
        lines = ["By the end of this video, you will be able to explain how row",
                 "operations turn a 3 × 3 system into echelon form, why they never",
                 "change the solution set, and how back substitution finds the answer."]
        for k, s in enumerate(lines):
            T(ax, 8, 4.85 - 0.72 * k, s, 24, FG, a5)


# ----------------------------------------------------------------------------- scene 3: intuition (2x2)
PX0, PY0, PS = 1.3, 1.1, 1.08                 # screen position of math point (-1, -2), and scale
XR, YR = (-1.0, 5.0), (-2.0, 4.0)


def P(X, Y):
    sx = PX0 + (np.asarray(X, float) - XR[0]) * PS
    sy = PY0 + (np.asarray(Y, float) - YR[0]) * PS
    if sx.ndim == 0:
        return float(sx), float(sy)
    return sx, sy


def plot_grid(ax, a):
    if a <= 0.01:
        return
    for X in range(int(XR[0]), int(XR[1]) + 1):
        (x0, y0), (x1, y1) = P(X, YR[0]), P(X, YR[1])
        line(ax, [x0, x1], [y0, y1], MUTED if X == 0 else GRID, 2.2 if X == 0 else 1.2, a, z=1)
    for Y in range(int(YR[0]), int(YR[1]) + 1):
        (x0, y0), (x1, y1) = P(XR[0], Y), P(XR[1], Y)
        line(ax, [x0, x1], [y0, y1], MUTED if Y == 0 else GRID, 2.2 if Y == 0 else 1.2, a, z=1)
    for X in (1, 2, 3, 4):
        x, y = P(X, 0)
        T(ax, x, y - 0.28, f"${X}$", 16, MUTED, a)
    for Y in (-1, 1, 2, 3):
        x, y = P(0, Y)
        T(ax, x - 0.25, y, f"${Y}$", 16, MUTED, a)
    x, y = P(XR[1], 0)
    T(ax, x + 0.25, y, "$x$", 22, MUTED, a)
    x, y = P(0, YR[1])
    T(ax, x, y + 0.25, "$y$", 22, MUTED, a)


def plot_line(ax, a_, b_, r_, color, alpha=1.0, p=1.0, lw=4, ls="-", z=5):
    """Line a_*x + b_*y = r_ (b_ != 0), drawn left to right up to fraction p."""
    if alpha <= 0.01 or p <= 0.001:
        return
    X = np.linspace(XR[0], XR[0] + (XR[1] - XR[0]) * p, 300)
    Y = (r_ - a_ * X) / b_
    Y = np.where((Y >= YR[0]) & (Y <= YR[1]), Y, np.nan)
    sx, sy = P(X, Y)
    line(ax, sx, sy, color, lw, alpha, ls, z)


def c_of(t, B):
    """Multiplier c in  R2 <- R2 - c R1 : grows 0 -> 1, later goes back to 0 and returns (undo)."""
    t0, t1 = B[3] + 4.6, B[5] + 0.6
    c = ease((t - t0) / (t1 - t0))
    u = (t - (B[7] + 0.6)) / 4.0
    if 0 <= u < 1:
        c = 0.5 + 0.5 * np.cos(2 * np.pi * u)
    return float(c)


def scene_intuition(fig, ax, t, sc):
    B = sc["beat_starts"]
    plot_grid(ax, fade(t, B[0] + 0.3, 0.8))
    T(ax, 12.3, 7.75, "Two equations, two unknowns", 28, MUTED, fade(t, B[0] + 4.8, 0.6))
    c = c_of(t, B)
    plot_line(ax, 1, 1, 3, BLUE, 1.0, ease((t - (B[1] + 2.1)) / 1.2))
    if B[3] < t < B[7]:                                   # faint trail of the swinging line
        for cc in (0.25, 0.5, 0.75):
            if c >= cc:
                plot_line(ax, 1 - cc, -(1 + cc), 1 - 3 * cc, GREEN, 0.22, 1.0, lw=2)
    if c > 0.002:                                         # ghost of the original R2 line
        plot_line(ax, 1, -1, 1, GREEN, 0.35, 1.0, lw=2, ls=(0, (5, 4)))
    plot_line(ax, 1 - c, -(1 + c), 1 - 3 * c, GREEN, 1.0, ease((t - (B[1] + 5.0)) / 1.2))

    pa = fade(t, B[2] + 1.7, 0.4)
    if pa > 0.01:
        px, py = P(2, 1)
        ph = ((t - B[2]) % 1.6) / 1.6
        ax.add_patch(Circle((px, py), 0.13 + 0.35 * ph, fc="none", ec=GOLD, lw=2,
                            alpha=pa * (1 - ph) * 0.8, zorder=7))
        ax.add_patch(Circle((px, py), 0.13, fc=GOLD, ec=BG, lw=2, alpha=pa, zorder=8))
        T(ax, px, py + 0.62, r"$(2,\,1)$", 24, GOLD, fade(t, B[2] + 3.0, 0.5))
    xa = fade(t, B[6] + 4.2, 0.5)
    if xa > 0.01:
        (x0, y0), (x1, y1) = P(2, 1), P(2, 0)
        line(ax, [x0, x1], [y0, y1], GOLD, 2, xa, ls=(0, (4, 3)), z=6)
        T(ax, x1, y1 - 0.68, "$x = 2$", 22, GOLD, xa)

    T(ax, 9.2, 6.7, r"$R_1:\ \ x + y = 3$", 32, BLUE, fade(t, B[1] + 2.1, 0.5), ha="left")
    T(ax, 9.2, 5.9, r"$R_2:\ \ x - y = 1$", 32, GREEN, fade(t, B[1] + 5.0, 0.5), ha="left")
    T(ax, 9.2, 4.95, r"$R_2 \leftarrow R_2 - c\,R_1$", 30, GOLD, fade(t, B[3] + 1.7, 0.5), ha="left")
    live = fade(t, B[3] + 3.5, 0.5)
    rhs = 1 - 3 * c
    rhs = 0.0 if abs(rhs) < 0.005 else rhs
    T(ax, 9.2, 4.15, f"${1 - c:.2f}\\,x - {1 + c:.2f}\\,y = {rhs:.2f}$", 28, GREEN, live, ha="left")
    T(ax, 9.2, 3.35, f"$c = {c:.2f}$", 30, FG, live, ha="left")
    res = 1.0 - fade(t, B[7] - 0.1, 0.5)
    T(ax, 9.2, 2.45, r"$-2y = -2 \;\Rightarrow\; y = 1$", 30, GOLD, res * fade(t, B[5] + 2.9, 0.5), ha="left")
    T(ax, 9.2, 1.65, r"$x + 1 = 3 \;\Rightarrow\; x = 2$", 30, GOLD, res * fade(t, B[6] + 1.2, 0.5), ha="left")
    T(ax, 9.2, 2.45, "Every row operation can be undone", 26, FG, fade(t, B[7] + 0.4, 0.5), ha="left")
    T(ax, 9.2, 1.75, "⇒ no solution is gained or lost", 26, GOLD, fade(t, B[7] + 2.9, 0.5), ha="left")
    T(ax, 9.2, 1.0, "In 3D: lines become planes, same idea.", 22, MUTED, fade(t, B[7] + 5.8, 0.5), ha="left")


# ----------------------------------------------------------------------------- scene 4: worked example
S0 = [[2, 3, 1, 11], [1, 1, 1, 6], [1, -1, 2, 5]]
S1 = [[1, 1, 1, 6], [2, 3, 1, 11], [1, -1, 2, 5]]       # R1 <-> R2
S2 = [[1, 1, 1, 6], [0, 1, -1, -1], [1, -1, 2, 5]]      # R2 <- R2 - 2R1
S3 = [[1, 1, 1, 6], [0, 1, -1, -1], [0, -2, 1, -1]]     # R3 <- R3 - R1
S4 = [[1, 1, 1, 6], [0, 1, -1, -1], [0, 0, -1, -3]]     # R3 <- R3 + 2R2
S5 = [[1, 1, 1, 6], [0, 1, -1, -1], [0, 0, 1, 3]]       # R3 <- (-1) R3
STATES = [S0, S1, S2, S3, S4, S5]
EXG = mat_geom(3, 4, 4.7, 4.5, cw=1.25, ch=1.15, aug=True)
CALC = mat_geom(1, 4, 12.75, 0.0, cw=1.0, ch=0.8, aug=True, gap=0.45)


def ex_transitions(B):
    return [(B[1] + 8.0, 1.4, "swap", (0, 1)),
            (B[3] + 9.5, 0.7, "row", 1),
            (B[4] + 6.9, 0.7, "row", 2),
            (B[7] + 0.2, 0.7, "row", 2),
            (B[7] + 7.0, 0.7, "row", 2)]


def draw_example_matrix(ax, t, B, alpha=1.0):
    g = EXG
    k, active, last = 0, None, None
    for i, (ts, d, kind, info) in enumerate(ex_transitions(B)):
        if t >= ts + d:
            k, last = i + 1, (ts + d, kind, info)
        elif t >= ts:
            active = (i, ease((t - ts) / d), kind, info)
            break
        else:
            break
    mat_frame(ax, g, alpha)
    for i in range(3):
        T(ax, g["left"] - 0.6, g["ys"][i], f"$R_{i + 1}$", 30, ROWC[i], alpha)
    if active is None:
        rows = STATES[k]
        flash = 1.0 - fade(t, last[0], 1.2) if last else 0.0
        for i in range(3):
            mat_row(ax, g, i, rows[i], alpha, 32)
            if flash > 0.01 and ((last[1] == "swap" and i in last[2]) or (last[1] == "row" and i == last[2])):
                mat_row(ax, g, i, rows[i], alpha * flash, 32, GOLD)
    else:
        i_tr, p, kind, info = active
        cur, nxt = STATES[i_tr], STATES[i_tr + 1]
        if kind == "swap":
            r0, r1 = info
            dip = 1.0 - 0.35 * np.sin(np.pi * p)              # rows soften while they cross
            for i in range(3):
                dx, dy, col, a = 0.0, 0.0, FG, alpha
                if i == r0:                                    # moving down -> takes R2's colour
                    dy, dx, col, a = (g["ys"][r1] - g["ys"][r0]) * p, 0.31 * np.sin(np.pi * p), ROWC[r1], alpha * dip
                elif i == r1:                                  # moving up -> takes R1's colour
                    dy, dx, col, a = (g["ys"][r0] - g["ys"][r1]) * p, -0.31 * np.sin(np.pi * p), ROWC[r0], alpha * dip
                mat_row(ax, g, i, cur[i], a, 32, col, dx, dy)
        else:
            for i in range(3):
                if i != info:
                    mat_row(ax, g, i, cur[i], alpha, 32)
                else:
                    mat_row(ax, g, i, cur[i], alpha * (1 - p), 32, FG, 0, 0.3 * p)
                    mat_row(ax, g, i, nxt[i], alpha * p, 32, GOLD, 0, -0.3 * (1 - p))


def cell_box(ax, i, j, color, alpha, ls="-", lw=3):
    rbox(ax, EXG["xs"][j], EXG["ys"][i], 0.95, 0.9, ec=color, alpha=alpha, lw=lw, r=0.14, z=3, ls=ls)


def row_band(ax, i, color, alpha):
    x0, x1 = EXG["left"] - 0.95, EXG["right"] + 0.15
    rbox(ax, (x0 + x1) / 2, EXG["ys"][i], x1 - x0, 0.98, fc=color, alpha=0.14 * alpha, r=0.12, z=1)


def calc_row(ax, y, label, vals, alpha, label_color=FG, reveal=None, color=FG):
    if alpha <= 0.01:
        return
    xs = CALC["xs"]
    left, right = xs[0] - 0.6, xs[-1] + 0.6
    bracket(ax, left, y + 0.33, y - 0.33, "L", alpha, FG, 2.5, 0.12)
    bracket(ax, right, y + 0.33, y - 0.33, "R", alpha, FG, 2.5, 0.12)
    bar = (xs[2] + xs[3]) / 2
    line(ax, [bar, bar], [y + 0.3, y - 0.3], MUTED, 1.8, alpha, ls=(0, (3, 3)))
    T(ax, left - 0.25, y, label, 26, label_color, alpha, ha="right")
    for j, v in enumerate(vals):
        T(ax, xs[j], y, num(v), 28, color, alpha * (reveal[j] if reveal is not None else 1.0))


def calc_block(ax, t, w, op, note, a_lab, a_vals, b_lab, b_vals, r_lab, r_vals,
               t_op, t_a, t_b, t_res, col_windows=(), a_col=FG, b_col=FG, r_col=FG):
    """Right-panel row arithmetic: row a, row b, line, result revealed entry by entry."""
    if w <= 0.01:
        return
    T(ax, 12.2, 6.6, op, 34, GOLD, w * fade(t, t_op, 0.5))
    T(ax, 12.2, 5.95, note, 20, MUTED, w * fade(t, t_op + 0.4, 0.5))
    for (j, s, e) in col_windows:                        # highlight the column being computed
        hw = w * window(t, s, e, 0.25)
        rbox(ax, CALC["xs"][j], 4.2, 0.9, 2.55, fc=GOLD, alpha=hw * 0.16, r=0.12, z=2)
        rbox(ax, CALC["xs"][j], 4.2, 0.9, 2.55, ec=GOLD, alpha=hw * 0.9, lw=2, r=0.12, z=2)
    calc_row(ax, 5.05, a_lab, a_vals, w * fade(t, t_a, 0.5), a_col)
    calc_row(ax, 4.15, b_lab, b_vals, w * fade(t, t_b, 0.5), b_col)
    line(ax, [CALC["xs"][0] - 0.75, CALC["xs"][-1] + 0.75], [3.62, 3.62], FG, 2, w * fade(t, t_b, 0.5))
    rev = [fade(t, tr, 0.35) for tr in t_res]
    calc_row(ax, 3.05, r_lab, r_vals, w * fade(t, min(t_res) - 0.2, 0.4), r_col, reveal=rev, color=GOLD)


def scene_example(fig, ax, t, sc):
    B = sc["beat_starts"]
    D = sc["duration"]
    steps = [(B[0], "The worked example"), (B[1], "Step 1 · Get a pivot of 1"),
             (B[2], "Step 2 · Eliminate x from R2"), (B[4], "Step 3 · Eliminate x from R3"),
             (B[5], "Column 1 cleared · next pivot"), (B[6], "Step 4 · Eliminate y from R3"),
             (B[7], "Step 5 · Scale R3"), (B[8], "Echelon form reached"), (B[9], "Back substitution")]
    for n, (ts, label) in enumerate(steps):
        te = steps[n + 1][0] if n + 1 < len(steps) else D + 1
        T(ax, 8, 8.05, label, 30, FG, window(t, ts + 0.05, te + 0.05, 0.35), weight="bold")

    rbox(ax, 12.2, 4.45, 7.2, 5.9, ec=GRID, fc=PANEL, alpha=fade(t, B[0] + 0.2, 0.5), lw=2, r=0.25, z=0)

    # row bands (row being changed / read)
    for (i, s, e) in [(1, B[2], B[4]), (2, B[4], B[5]), (2, B[6], B[8]),
                      (2, B[9] + 3.0, B[10] + 0.2), (1, B[10] + 0.2, B[11] + 0.2), (0, B[11] + 0.2, D + 1)]:
        row_band(ax, i, ROWC[i], window(t, s, e, 0.3))

    ma = fade(t, B[0] + 2.4, 0.6)
    draw_example_matrix(ax, t, B, ma)

    # pivot boxes
    p1 = fade(t, B[1] + 4.4, 0.4)
    if t < B[5] + 3.6:
        cell_box(ax, 0, 0, GOLD, p1)
    elif t < B[8]:
        cell_box(ax, 0, 0, GOLD, 0.45)
    if B[5] + 3.6 <= t < B[5] + 4.4:                      # pivot moves to row 2, column 2
        p = ease((t - (B[5] + 3.6)) / 0.8)
        x = EXG["xs"][0] + (EXG["xs"][1] - EXG["xs"][0]) * p
        y = EXG["ys"][0] + (EXG["ys"][1] - EXG["ys"][0]) * p
        rbox(ax, x, y, 0.95, 0.9, ec=GOLD, alpha=1, lw=3, r=0.14, z=3)
    elif t >= B[5] + 4.4:
        cell_box(ax, 1, 1, GOLD, 1.0 if t < B[8] or t >= B[8] else 1.0)
    if t >= B[8]:
        cell_box(ax, 0, 0, GOLD, fade(t, B[8], 0.4))
        cell_box(ax, 2, 2, GOLD, fade(t, B[8] + 1.0, 0.4))
    cell_box(ax, 1, 0, GOLD, window(t, B[1] + 3.0, B[1] + 8.0, 0.3), ls=(0, (4, 3)), lw=2.5)
    # entries to eliminate
    cell_box(ax, 1, 0, CORAL, window(t, B[2] + 1.7, B[3] + 9.5, 0.3))
    cell_box(ax, 2, 0, CORAL, window(t, B[4] + 0.9, B[4] + 6.9, 0.3))
    cell_box(ax, 2, 1, CORAL, window(t, B[6] + 0.3, B[7] + 0.2, 0.3))
    # zeros made so far
    for (i, j) in [(1, 0), (2, 0)]:
        cell_box(ax, i, j, GREEN, window(t, B[5] + 1.0, B[6], 0.3))
    for (i, j) in [(1, 0), (2, 0), (2, 1)]:
        cell_box(ax, i, j, GREEN, window(t, B[8] + 2.5, B[9], 0.3))
    staircase(ax, EXG, fade(t, B[8] + 0.8, 0.8))

    # ---- right panel
    w0 = window(t, B[0] + 0.3, B[1] + 0.1, 0.4)
    if w0 > 0.01:
        T(ax, 12.2, 6.6, "The system", 26, MUTED, w0)
        draw_system(ax, B[0] + 0.3, t, (5.4, 4.4, 3.4), xe=12.2, size=32, alpha=w0, stagger=0.3)

    w1 = window(t, B[1] + 0.2, B[2] + 0.1, 0.4)
    if w1 > 0.01:
        T(ax, 12.2, 5.6, "A pivot of 1 keeps the", 26, FG, w1 * fade(t, B[1] + 3.0, 0.5))
        T(ax, 12.2, 5.0, "arithmetic free of fractions", 26, FG, w1 * fade(t, B[1] + 3.0, 0.5))
        T(ax, 12.2, 4.1, "(any non-zero pivot would work)", 20, MUTED, w1 * fade(t, B[1] + 5.0, 0.5))
        T(ax, 12.2, 2.85, r"$R_1 \leftrightarrow R_2$", 40, GOLD, w1 * fade(t, B[1] + 7.6, 0.5))

    calc_block(ax, t, window(t, B[2] + 0.1, B[4], 0.4),
               r"$R_2 \leftarrow R_2 - 2R_1$", "multiplier = 2 ÷ 1 = 2",
               "$R_2$", [2, 3, 1, 11], "$-2R_1$", [-2, -2, -2, -12], r"new $R_2$", [0, 1, -1, -1],
               B[2] + 3.4, B[2] + 4.4, B[2] + 5.0,
               [B[3] + 1.5, B[3] + 3.6, B[3] + 5.8, B[3] + 8.8],
               col_windows=[(0, B[3], B[3] + 2.1), (1, B[3] + 2.1, B[3] + 4.2),
                            (2, B[3] + 4.2, B[3] + 6.7), (3, B[3] + 6.7, B[3] + 9.6)],
               a_col=GREEN, b_col=BLUE, r_col=GREEN)
    calc_block(ax, t, window(t, B[4] + 0.1, B[5] + 0.3, 0.4),
               r"$R_3 \leftarrow R_3 - R_1$", "multiplier = 1 ÷ 1 = 1",
               "$R_3$", [1, -1, 2, 5], "$-R_1$", [-1, -1, -1, -6], r"new $R_3$", [0, -2, 1, -1],
               B[4] + 0.9, B[4] + 1.5, B[4] + 2.0,
               [B[4] + 3.9, B[4] + 4.6, B[4] + 5.2, B[4] + 6.3],
               a_col=CORAL, b_col=BLUE, r_col=CORAL)
    w5 = window(t, B[5] + 0.2, B[6] + 0.1, 0.4)
    if w5 > 0.01:
        T(ax, 12.2, 6.3, "Column 1 is clear  ✓", 30, GREEN, w5 * fade(t, B[5] + 0.8, 0.5))
        T(ax, 12.2, 4.9, "Next pivot:", 26, FG, w5 * fade(t, B[5] + 3.6, 0.5))
        T(ax, 12.2, 4.2, "row 2, column 2", 30, GOLD, w5 * fade(t, B[5] + 3.6, 0.5))
        T(ax, 12.2, 3.0, "(ignore row 1 from now on)", 20, MUTED, w5 * fade(t, B[5] + 5.0, 0.5))
    calc_block(ax, t, window(t, B[6] + 0.1, B[7] + 1.0, 0.4),
               r"$R_3 \leftarrow R_3 + 2R_2$", "multiplier = (−2) ÷ 1 = −2",
               "$R_3$", [0, -2, 1, -1], "$+2R_2$", [0, 2, -2, -2], r"new $R_3$", [0, 0, -1, -3],
               B[6] + 1.0, B[6] + 1.6, B[6] + 2.2,
               [B[6] + 5.4, B[6] + 5.6, B[6] + 8.1, B[6] + 11.2],
               col_windows=[(1, B[6] + 3.4, B[6] + 5.9), (2, B[6] + 5.9, B[6] + 8.4),
                            (3, B[6] + 8.4, B[6] + 11.7)],
               a_col=CORAL, b_col=GREEN, r_col=CORAL)
    w7 = window(t, B[7] + 0.9, B[8] + 0.1, 0.4)
    if w7 > 0.01:
        T(ax, 12.2, 6.6, r"$R_3 \leftarrow (-1)\,R_3$", 34, GOLD, w7 * fade(t, B[7] + 1.2, 0.5))
        T(ax, 12.2, 5.95, "scaling makes the pivot 1", 20, MUTED, w7 * fade(t, B[7] + 1.6, 0.5))
        calc_row(ax, 5.05, "$R_3$", [0, 0, -1, -3], w7 * fade(t, B[7] + 1.8, 0.5), CORAL)
        T(ax, 12.75, 4.15, r"$\times\,(-1)$", 30, GOLD, w7 * fade(t, B[7] + 2.4, 0.5))
        line(ax, [CALC["xs"][0] - 0.75, CALC["xs"][-1] + 0.75], [3.62, 3.62], FG, 2, w7 * fade(t, B[7] + 2.4, 0.5))
        calc_row(ax, 3.05, r"new $R_3$", [0, 0, 1, 3], w7 * fade(t, B[7] + 5.0, 0.4), CORAL,
                 reveal=[fade(t, B[7] + 5.2 + 0.25 * j, 0.3) for j in range(4)], color=GOLD)
    w8 = window(t, B[8] + 0.2, B[9] + 0.1, 0.4)
    if w8 > 0.01:
        T(ax, 12.2, 6.5, "Echelon form  ✓", 32, GOLD, w8 * fade(t, B[8] + 0.4, 0.5), weight="bold")
        T(ax, 9.3, 5.4, "•  zeros below every pivot", 24, FG, w8 * fade(t, B[8] + 2.5, 0.5), ha="left")
        T(ax, 9.3, 4.6, "•  each pivot is to the right", 24, FG, w8 * fade(t, B[8] + 3.5, 0.5), ha="left")
        T(ax, 9.3, 4.05, "    of the pivot above it", 24, FG, w8 * fade(t, B[8] + 3.5, 0.5), ha="left")
        T(ax, 12.2, 2.9, "3 pivots for 3 unknowns", 22, MUTED, w8 * fade(t, B[8] + 4.5, 0.5))
    w9 = fade(t, B[9] + 0.1, 0.4)
    if w9 > 0.01:
        T(ax, 12.2, 6.65, "Back substitution  (bottom → top)", 26, GOLD, w9)
        T(ax, 9.2, 5.85, r"$R_3:\ \ z = 3$", 30, CORAL, fade(t, B[9] + 4.4, 0.5), ha="left")
        T(ax, 9.2, 5.0, r"$R_2:\ \ y - z = -1$", 30, GREEN, fade(t, B[10] + 1.2, 0.5), ha="left")
        T(ax, 9.9, 4.4, r"$\Rightarrow\ y = -1 + 3 = 2$", 30, GREEN, fade(t, B[10] + 3.8, 0.5), ha="left")
        T(ax, 9.2, 3.55, r"$R_1:\ \ x + y + z = 6$", 30, BLUE, fade(t, B[11] + 1.5, 0.5), ha="left")
        T(ax, 9.9, 2.95, r"$\Rightarrow\ x = 6 - 2 - 3 = 1$", 30, BLUE, fade(t, B[11] + 4.8, 0.5), ha="left")
        sa = fade(t, B[11] + 7.6, 0.6)
        rbox(ax, 12.2, 2.05, 5.6, 0.95, ec=GOLD, fc=BG, alpha=sa, lw=3, r=0.2, z=5)
        T(ax, 12.2, 2.05, r"$(x,\ y,\ z) = (1,\ 2,\ 3)$", 32, GOLD, sa, z=7)


# ----------------------------------------------------------------------------- scene 5: interpretation
def style3d(a3):
    a3.set_facecolor((0, 0, 0, 0))
    a3.patch.set_alpha(0)
    for axis in (a3.xaxis, a3.yaxis, a3.zaxis):
        axis.set_pane_color((1, 1, 1, 0.03))
        axis.line.set_color(MUTED)
        axis.label.set_color(FG)
    a3.tick_params(axis="both", colors=MUTED, labelsize=12)
    a3.tick_params(axis="z", colors=MUTED, labelsize=12)
    a3.set_xlim(0, 2)
    a3.set_ylim(1, 3)
    a3.set_zlim(-2, 8)
    a3.set_xticks([0, 1, 2])
    a3.set_yticks([1, 2, 3])
    a3.set_zticks([-2, 0, 2, 4, 6, 8])
    a3.set_xlabel("x", fontsize=18, labelpad=6)
    a3.set_ylabel("y", fontsize=18, labelpad=6)
    a3.set_zlabel("z", fontsize=18, labelpad=6)


def scene_interp(fig, ax, t, sc):
    B = sc["beat_starts"]
    D = sc["duration"]
    a3 = fig.add_axes([0.0, 0.04, 0.53, 0.88], projection="3d", computed_zorder=False)
    style3d(a3)
    a3.set_box_aspect((1, 1, 1.05), zoom=1.0)
    a3.view_init(elev=20 + 5 * np.sin(t / D * np.pi), azim=-68 + 50 * t / D)
    X, Y = np.meshgrid(np.linspace(0, 2, 8), np.linspace(1, 3, 8))
    planes = [11 - 2 * X - 3 * Y, 6 - X - Y, (5 - X + Y) / 2]
    for k in range(3):
        a = 0.42 * fade(t, B[1] + 2.3 + 0.7 * k, 0.6)
        if a > 0.01:
            a3.plot_surface(X, Y, planes[k], color=ROWC[k], alpha=a, linewidth=0,
                            antialiased=False, shade=False, zorder=1 + k)
    pa = fade(t, B[1] + 7.0, 0.5)
    if pa > 0.01:
        a3.plot([1, 1], [2, 2], [-2, 3], color=GOLD, lw=1.6, ls=(0, (4, 3)), alpha=pa * 0.8, zorder=9)
        a3.scatter([1], [2], [3], s=170, color=GOLD, depthshade=False, edgecolors=BG,
                   linewidths=1.5, alpha=pa, zorder=10)
        a3.text(1.08, 2.0, 3.7, "(1, 2, 3)", color=GOLD, fontsize=20, alpha=pa, zorder=11)

    T(ax, 12.3, 7.75, "What the numbers mean", 28, MUTED, fade(t, B[0] + 0.2, 0.5))
    T(ax, 12.3, 6.85, r"$x = 1,\quad y = 2,\quad z = 3$", 38, GOLD, fade(t, B[0] + 2.9, 0.6))

    a1 = window(t, B[1] + 0.2, B[2] + 0.1, 0.4)
    if a1 > 0.01:
        T(ax, 12.3, 6.0, "each equation is a plane", 22, MUTED, a1 * fade(t, B[1] + 1.2, 0.5))
        for k in range(3):
            ak = a1 * fade(t, B[1] + 2.3 + 0.7 * k, 0.5)
            rbox(ax, 9.75, 5.2 - 0.75 * k, 0.34, 0.34, fc=ROWC[k], alpha=ak, r=0.06, z=4)
            T(ax, 10.2, 5.2 - 0.75 * k, f"${EQ_LHS[k]} = {EQ_RHS[k]}$", 28, ROWC[k], ak, ha="left")
        T(ax, 12.3, 2.75, "All three planes meet at one point", 24, FG, a1 * fade(t, B[1] + 7.0, 0.5))
        T(ax, 12.3, 2.05, r"$(1,\ 2,\ 3)$", 34, GOLD, a1 * fade(t, B[1] + 7.0, 0.5))

    a2 = window(t, B[2] + 0.2, B[3] + 0.1, 0.4)
    if a2 > 0.01:
        g = mat_geom(3, 4, 12.3, 4.6, cw=0.85, ch=0.72, aug=True, gap=0.35)
        mat_frame(ax, g, a2, lw=2.5)
        for i in range(3):
            mat_row(ax, g, i, S5[i], a2, 24)
            rbox(ax, g["xs"][i], g["ys"][i], 0.62, 0.6, ec=GOLD, alpha=a2 * fade(t, B[2] + 3.4, 0.5),
                 lw=2.5, r=0.1)
        T(ax, 12.3, 2.85, "a pivot in every variable column", 26, GOLD, a2 * fade(t, B[2] + 3.4, 0.5))
        T(ax, 12.3, 2.2, "⇒ no free variables ⇒ exactly one solution", 21, FG, a2 * fade(t, B[2] + 5.0, 0.5))

    a3_ = window(t, B[3] + 0.2, B[4] + 0.1, 0.4)
    if a3_ > 0.01:
        c1 = a3_ * fade(t, B[3] + 0.3, 0.5)
        c2 = a3_ * fade(t, B[3] + 6.3, 0.5)
        rbox(ax, 12.3, 4.95, 6.6, 1.75, ec=GREEN, fc=PANEL, alpha=c1, lw=2, r=0.2, z=2)
        T(ax, 12.3, 5.4, r"$[\,0\ \ 0\ \ 0\ \mid\ 0\,]$", 28, FG, c1)
        T(ax, 12.3, 4.6, "free variable → infinitely many solutions", 20, GREEN, c1)
        rbox(ax, 12.3, 2.85, 6.6, 1.75, ec=CORAL, fc=PANEL, alpha=c2, lw=2, r=0.2, z=2)
        T(ax, 12.3, 3.3, r"$[\,0\ \ 0\ \ 0\ \mid\ 5\,]$", 28, FG, c2)
        T(ax, 12.3, 2.5, "means 0 = 5, impossible → no solution", 20, CORAL, c2)

    a4 = fade(t, B[4] + 0.2, 0.4)
    if a4 > 0.01:
        T(ax, 12.3, 5.75, "Check in the original equations", 24, MUTED, a4)
        checks = [(r"$2 + 6 + 3 = 11$", BLUE, 1.7, 4.4), (r"$1 + 2 + 3 = 6$", GREEN, 4.6, 7.1),
                  (r"$1 - 2 + 6 = 5$", CORAL, 7.9, 10.4)]
        for k, (s, col, ts, tc) in enumerate(checks):
            y = 4.85 - 0.85 * k
            T(ax, 13.3, y, s, 32, col, fade(t, B[4] + ts, 0.4), ha="right")
            T(ax, 14.0, y, "✓", 34, GREEN, fade(t, B[4] + tc, 0.3), weight="bold")


# ----------------------------------------------------------------------------- scene 6: summary & credits
def scene_summary(fig, ax, t, sc):
    B = sc["beat_starts"]
    T(ax, 8, 8.0, "Three takeaways", 34, FG, fade(t, B[0] + 0.2, 0.5), weight="bold")
    items = [(B[1] + 0.2, ["Write the system as an augmented matrix  [ A | b ]."]),
             (B[2] + 0.2, ["Row operations change the equations, never the solution set:",
                           "every operation can be undone."]),
             (B[3] + 0.2, ["Eliminate below each pivot → echelon form → back-substitute.",
                           "The pivots tell you: one solution, infinitely many, or none."])]
    for n, (ts, lines) in enumerate(items):
        a = fade(t, ts, 0.5)
        y = (6.85, 5.6, 4.2)[n]
        if a > 0.01:
            ax.add_patch(Circle((1.55, y), 0.32, fc=GOLD, ec="none", alpha=a, zorder=3))
        T(ax, 1.55, y, str(n + 1), 24, BG, a, weight="bold")
        for k, s in enumerate(lines):
            T(ax, 2.2, y - 0.55 * k, s, 25 if k == 0 else 23, FG if k == 0 else MUTED, a, ha="left")

    a = fade(t, B[4] + 0.2, 0.6)
    rbox(ax, 8, 1.75, 15.0, 2.5, ec=GRID, fc=PANEL, alpha=a, lw=2, r=0.25, z=1)
    cols = [(1.0, "References", ["G. Strang, Introduction to Linear Algebra",
                                 "D. C. Lay, Linear Algebra and Its Applications"]),
            (6.4, "Made with", ["Python · NumPy · Matplotlib · FFmpeg", "Music: none"]),
            (10.9, "AI disclosure", ["Script, storyboard and animation code",
                                     "made with Claude (Anthropic AI).",
                                     "Narration recorded by Dakshraj Bole."])]
    for x, head, lines in cols:
        T(ax, x, 2.62, head, 19, GOLD, a, ha="left", weight="bold")
        for k, s in enumerate(lines):
            T(ax, x, 2.12 - 0.42 * k, s, 16, FG, a, ha="left")
    T(ax, 8, 0.78, "Dakshraj Bole  ·  e25b070565  ·  Thanks for watching!", 18, MUTED, fade(t, B[4] + 1.0, 0.6))


# ----------------------------------------------------------------------------- frame assembly
SCENE_FUNCS = [scene_hook, scene_concept, scene_intuition, scene_example, scene_interp, scene_summary]
COST = {4: 3.0, 3: 1.2}          # relative cost per second (3D scene is slowest)


def scene_at(Tg):
    for sc in TIMELINE:
        if Tg < sc["start"] + sc["duration"]:
            return sc, Tg - sc["start"]
    sc = TIMELINE[-1]
    return sc, sc["duration"] - 1e-6


def chrome(ax, sc, t):
    B = sc["beat_starts"]
    if not (sc["index"] == 0 and t < B[1]):
        T(ax, 0.45, 8.62, f"{sc['index'] + 1} · {sc['title']}", 16, MUTED, 0.9, ha="left")
        if sc["index"] != 5:
            T(ax, 15.6, 0.3, "Dakshraj Bole · e25b070565", 12, MUTED, 0.7, ha="right")
    line(ax, [0, 16 * (sc["start"] + t) / TOTAL], [0.035, 0.035], GOLD, 3, 0.55)


def draw_frame(fig, sc, t):
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 16, 9, fc=BG, ec="none", zorder=-10))
    SCENE_FUNCS[sc["index"]](fig, ax, t, sc)
    chrome(ax, sc, t)
    f = min(1.0, (sc["duration"] - t) / 0.45)
    if sc["index"] > 0:
        f = min(f, t / 0.45)
    if f < 1.0:                                           # fade to / from background between scenes
        ov = fig.add_axes([0, 0, 1, 1])
        ov.set_xlim(0, 16)
        ov.set_ylim(0, 9)
        ov.axis("off")
        ov.add_patch(Rectangle((0, 0), 16, 9, fc=BG, ec="none", alpha=1.0 - max(f, 0.0)))


def render_scene(args):
    idx, out_dir = args
    sc = TIMELINE[idx]
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=BG)
    w, h = W_IN * DPI, H_IN * DPI
    n = int(round(sc["duration"] * FPS))
    tmp = os.path.join(out_dir, f"scene{idx + 1}.part.mp4")
    final = os.path.join(out_dir, f"scene{idx + 1}.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF), "-pix_fmt", "yuv420p", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(n):
        draw_frame(fig, sc, f / FPS)
        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on scene {idx + 1}")
    os.replace(tmp, final)
    plt.close(fig)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", nargs="*", type=float, help="save PNG frames at these times (s)")
    ap.add_argument("--scenes", nargs="*", type=int, help="1-based scene numbers to re-render")
    ap.add_argument("--out", default="build")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.preview:
        fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=BG)
        for Tg in args.preview:
            sc, t = scene_at(Tg)
            draw_frame(fig, sc, t)
            fig.savefig(os.path.join(args.out, f"preview_{Tg:07.2f}.png"), dpi=DPI, facecolor=BG)
        return

    idxs = [i - 1 for i in args.scenes] if args.scenes else list(range(len(TIMELINE)))
    order = sorted(idxs, key=lambda i: -COST.get(i, 1.0) * TIMELINE[i]["duration"])
    with Pool(args.jobs) as pool:
        for path in pool.imap_unordered(render_scene, [(i, args.out) for i in order]):
            print("done", path, flush=True)

    lst = os.path.join(args.out, "scenes.txt")
    with open(lst, "w") as f:
        for i in range(len(TIMELINE)):
            f.write(f"file 'scene{i + 1}.mp4'\n")
    out = os.path.join(args.out, "Video_silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", "-movflags", "+faststart", out], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
