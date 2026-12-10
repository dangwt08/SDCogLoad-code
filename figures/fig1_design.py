# -*- coding: utf-8 -*-
r"""fig1_v11.py - Fig 1: taller two-line boxes, band labels moved off the edge."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

OUT = r"D:\1 DeepSeek Harness\rppg-hrv\analysis\out\figs_sd"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})

BAND = {"design": "#eef2f6", "acq": "#f7f1e8", "proc": "#eef5ef"}
SLATE = "#5b6b7a"
BLUE, ORANGE, GREEN = "#2f6f9f", "#b5762f", "#4f7f5f"
GREY = "#6b7b8a"
H1, H2 = 0.82, 0.98          # one-line / two-line box heights


def box(ax, x, y, w, h, text, ec=SLATE, fs=6.4, lw=0.8, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.014,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="#22303c", zorder=3, linespacing=1.55)


def arrow(ax, p1, p2, lw=0.9, color=SLATE, scale=6.5):
    """Solid connector with a slim, unfilled-looking head."""
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=scale, lw=lw,
                                 color=color, zorder=3, shrinkA=0, shrinkB=0,
                                 joinstyle="miter", capstyle="butt"))


def dashed_arrow(ax, p1, p2, lw=0.9, color=SLATE, scale=6.5, head=0.26):
    """Dashed shaft plus a SOLID head, so the head never inherits the dash pattern."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / L, dy / L
    xb, yb = x2 - ux * head, y2 - uy * head
    ax.plot([x1, xb], [y1, yb], color=color, lw=lw, ls=(0, (1.9, 2.0)),
            solid_capstyle="butt", zorder=2)
    ax.add_patch(FancyArrowPatch((xb, yb), (x2, y2), arrowstyle="-|>", mutation_scale=scale,
                                 lw=lw, color=color, zorder=3, shrinkA=0, shrinkB=0))


def note(ax, x, y, text, fs=5.5, color=GREY, ha="left", va="center"):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va, zorder=3)


def band(ax, y0, h, label, key):
    ax.add_patch(Rectangle((0.12, y0), 19.76, h, fc=BAND[key], ec="none", zorder=0))
    ax.text(0.58, y0 + h / 2, label, fontsize=7.0, weight="bold", color="#3b4a5a",
            rotation=90, va="center", ha="center")


fig, ax = plt.subplots(figsize=(7.0, 3.6))
ax.set_xlim(0, 20); ax.set_ylim(0, 10.0); ax.axis("off")

# ============ band 1: design (6.60 .. 9.85) ============
band(ax, 6.60, 3.25, "Design", "design")
box(ax, 2.60, 8.42, 3.30, H2, "147 participants")
box(ax, 6.80, 8.42, 4.50, H2, "2 sessions,\n\u2265 1 week apart")
box(ax, 12.20, 8.42, 5.20, H2, "4 n-back levels,\n5 trials per level")
arrow(ax, (5.90, 8.91), (6.80, 8.91))
arrow(ax, (11.30, 8.91), (12.20, 8.91))

tl_y, tl_h, w = 7.38, 0.48, 0.70
for i in range(5):
    x = 6.50 + i * 2 * w
    ax.add_patch(Rectangle((x, tl_y), w, tl_h, fc=BLUE, ec="none", alpha=0.85, zorder=2))
    ax.add_patch(Rectangle((x + w, tl_y), w, tl_h, fc="#cbd5dd", ec="none", zorder=2))
note(ax, 6.30, tl_y + tl_h / 2, "one trial:", fs=6.2, color="#32404c", ha="right")
note(ax, 13.75, tl_y + tl_h / 2, "\u00d7 5 trials", fs=5.8, color="#32404c")
note(ax, 6.50, tl_y - 0.34,
     "60 s task (filled) + 60 s rest (open), repeated 5 times per level", fs=5.3, color=GREY)

# ============ band 2: acquisition (3.40 .. 6.10) ============
band(ax, 3.40, 2.70, "Acquisition", "acq")
box(ax, 2.50, 4.91, 4.70, H2, "Camera\n50 fps, 1920 \u00d7 1200")
box(ax, 2.50, 3.64, 4.70, H2, "7-lead ECG\n250 Hz, contact reference")
box(ax, 7.95, 4.05, 4.00, 1.40, "synchronised\nsegment")
box(ax, 13.25, 4.28, 4.20, H2, "NASA-TLX, POMS\nafter each block", fs=6.0)
arrow(ax, (7.20, 5.42), (7.95, 5.16))
arrow(ax, (7.20, 4.10), (7.95, 4.34))
dashed_arrow(ax, (11.98, 4.75), (13.23, 4.75), scale=6.0)

# ============ band 3: processing (0.25 .. 2.90) ============
band(ax, 0.25, 2.65, "Processing", "proc")
BUS = 2.05
BUS_LW = 0.9
ax.plot([8.45, 8.45, BUS, BUS], [4.05, 3.15, 3.15, 1.03], color=SLATE, lw=BUS_LW,
        solid_joinstyle="round", solid_capstyle="butt", zorder=2)

box(ax, 2.95, 1.81, 4.40, H1, "rPPG \u2192 heart rate", ec=BLUE, fs=6.2)
box(ax, 2.95, 0.54, 4.40, H2, "facial action units,\nblendshapes, blinks", ec=ORANGE, fs=5.9)
arrow(ax, (BUS, 2.22), (2.95, 2.22), scale=6.0)
arrow(ax, (BUS, 1.03), (2.95, 1.03), scale=6.0)

box(ax, 8.10, 0.98, 3.20, 1.20, "61 features", fs=6.6)
box(ax, 12.10, 1.15, 2.70, 0.85, "rest z-score", fs=6.2)
box(ax, 15.60, 0.98, 3.60, 1.20, "4-level\nclassification", ec=GREEN, fs=6.4)
arrow(ax, (7.35, 2.22), (8.10, 1.85))
arrow(ax, (7.35, 1.03), (8.10, 1.25))
arrow(ax, (11.30, 1.58), (12.10, 1.58))
arrow(ax, (14.80, 1.58), (15.60, 1.58))

fig.savefig(os.path.join(OUT, "fig1.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig1.pdf"), bbox_inches="tight")
plt.close(fig)
print("saved fig1.png")
