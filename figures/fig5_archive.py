# -*- coding: utf-8 -*-
r"""fig5_final_v3.py - Fig 5 (style C). The lower-left block is now a naming key."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = r"D:\1 DeepSeek Harness\rppg-hrv\analysis\out\figs_sd"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})

GREEN, AMBER, SLATE = "#4f7f5f", "#b07a3f", "#5b6b7a"
BAND = {"left": "#eef2f6", "right": "#eef5ef"}
MONO = "monospace"

ROWS = [
    (0, "SDCogLoad/", "dir"),
    (1, "README.md   LICENSE.txt   environment.yml", "file"),
    (1, "CHECKSUMS.sha256   manifest.csv", "file"),
    (1, "participants.csv", "file"),
    (1, "questionnaires/", "dir"),
    (2, "nasa_tlx.csv   poms.csv", "file"),
    (1, "features/", "dir"),
    (2, "segment_features.csv", "file"),
    (1, "sub-001 \u2026 sub-153/", "dir"),
    (2, "level-1 \u2026 level-4/", "dir"),
    (3, "seg-01R \u2026 seg-05T/", "dir"),
    (4, "ecg.csv   bvp.csv   au.csv", "file"),
    (4, "performance.txt", "file"),
    (4, "video.mp4  \u2020", "restr"),
]

fig, ax = plt.subplots(figsize=(7.6, 4.3))
ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")

ax.add_patch(Rectangle((0.10, 0.30), 6.15, 9.10, fc=BAND["left"], ec="none", zorder=0))
ax.text(0.28, 9.52, "Directory layout", fontsize=7.2, weight="bold", color="#3b4a5a", va="bottom")

y, x0, dx = 9.15, 0.30, 0.46
for depth, text, kind in ROWS:
    x = x0 + dx * depth
    if depth:
        ax.plot([x - 0.13, x - 0.13], [y + 0.12, y + 0.23], color="#c3ccd4", lw=0.5, zorder=1)
        ax.plot([x - 0.13, x - 0.06], [y + 0.12, y + 0.12], color="#c3ccd4", lw=0.5, zorder=1)
    st = dict(fontsize=6.3, family=MONO, va="center", zorder=3)
    if kind == "dir":
        ax.text(x, y, text, weight="bold", color="#22303c", **st)
    elif kind == "restr":
        ax.text(x, y, text, color=AMBER, **st)
    else:
        ax.text(x, y, text, color="#32404c", **st)
    y -= 0.505

# ---- naming key replaces the old footnote paragraph ----
ax.text(0.30, 2.28, "Identifiers", fontsize=6.2, weight="bold", color="#3b4a5a", va="center")

XK, XD = 0.30, 1.95   # key column / description column
KEYS = [
    ("sub-XXX", "participant code  (147 of 153 codes used)"),
    ("level-N", "n-back difficulty, 1 to 4"),
    ("seg-TT{T,R}", "trial TT (01-05);  T = task, R = rest"),
]
ky = 1.90
for k, desc in KEYS:
    ax.text(XK, ky, k, fontsize=5.8, family=MONO, color="#22303c", va="center", zorder=3)
    ax.text(XD, ky, desc, fontsize=5.6, color="#4a5a6a", va="center", zorder=3)
    ky -= 0.31

ax.plot([0.30, 6.05], [0.98, 0.98], color="#c3ccd4", lw=0.5, zorder=1)
ax.text(XK, 0.74, "segments", fontsize=5.8, family=MONO, color="#22303c", va="center", zorder=3)
ax.text(XD, 0.74, "5,870  (2,930 task + 2,940 rest)", fontsize=5.6, color="#4a5a6a",
        va="center", zorder=3)
ax.text(XK, 0.44, "\u2020", fontsize=5.8, color=AMBER, va="center", zorder=3)
ax.text(XD, 0.44, "restricted record; all else open (CC BY 4.0)", fontsize=5.6,
        color="#4a5a6a", va="center", zorder=3)

# ---------------- right: access tiers ----------------
ax.add_patch(Rectangle((6.45, 0.30), 5.45, 9.10, fc=BAND["right"], ec="none", zorder=0))
ax.text(6.62, 9.52, "Access tiers", fontsize=7.2, weight="bold", color="#3b4a5a", va="bottom")


def card(y, h, title, key):
    ax.add_patch(FancyBboxPatch((6.62, y), 5.12, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                fc="white", ec=key, lw=0.9, zorder=2))
    ax.text(6.78, y + h - 0.24, title, fontsize=6.5, weight="bold", color=key, va="top", zorder=3)


def group(y, label, files, sub=None):
    if label:
        ax.text(6.78, y, label, fontsize=5.6, color="#6b7b8a", va="center", zorder=3)
    ax.text(8.30, y, files, fontsize=5.9, family=MONO, color="#22303c", va="center", zorder=3)
    if sub:
        ax.text(8.30, y - 0.32, sub, fontsize=5.6, family=MONO, color="#32404c", va="center", zorder=3)


card(5.35, 3.90, "Open   \u00b7   CC BY 4.0", GREEN)
group(8.40, "per segment", "ecg.csv    bvp.csv    au.csv")
group(8.05, "", "performance.txt    (task only)")
group(7.45, "tables", "segment_features.csv")
ax.text(11.60, 7.45, "(5,870 \u00d7 85)", fontsize=5.2, color="#6b7b8a",
        ha="right", va="center", zorder=3)
group(7.15, "", "manifest.csv")
group(6.85, "", "participants.csv")
group(6.15, "questionnaires", "nasa_tlx.csv    poms.csv")

card(2.85, 2.30, "Restricted   \u00b7   data use agreement", AMBER)
group(3.95, "per segment", "video.mp4")
group(3.62, "", "(640 \u00d7 400, 25 fps)")
group(3.20, "originals", "1920 \u00d7 1200, 50 fps")

card(1.00, 1.62, "How the files link", SLATE)
ax.text(6.78, 1.85, "every per-segment file carries the same identifier:", fontsize=5.7,
        color="#32404c", va="center", zorder=3)
ax.text(6.78, 1.48, "manifest.segment_id  =  features.window_id", fontsize=5.7,
        family=MONO, color="#22303c", va="center", zorder=3)
ax.text(6.78, 1.18, "e.g.   1-1-1R   \u2192   sub-001/level-1/seg-01R", fontsize=5.7,
        family=MONO, color="#32404c", va="center", zorder=3)

ax.text(6.62, 0.60, "20,549 open files  \u00b7  8.7 GB", fontsize=5.8,
        color="#4a5a6a", va="center")

fig.savefig(os.path.join(OUT, "fig5.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig5.pdf"), bbox_inches="tight")
plt.close(fig)
print("saved fig5.png")
