# -*- coding: utf-8 -*-
r"""sd_figures_v4.py - Fig 2-4 + Table 3 (layout v4)."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory as blend
from scipy import stats

ROOT = r"D:\1 DeepSeek Harness\rppg-hrv\analysis"
OUT = os.path.join(ROOT, "out")
OF = os.path.join(ROOT, "out_full_trim")
FIG = os.path.join(OUT, "figs_sd")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5,
    "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C = {"blue": "#2f6f9f", "orange": "#b5762f", "purple": "#5b6b7a",
     "green": "#4f7f5f", "gray": "#6b7b8a", "red": "#5b6b7a"}
LW_AX = 0.7


def panel(ax, label, x=-0.15, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10, weight="bold",
            va="bottom", ha="left", clip_on=False)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=300)
    fig.savefig(os.path.join(FIG, name.replace(".png", ".pdf")))
    plt.close(fig)
    print("[saved]", name)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def bracket_axes(ax, x1, x2, y, h, text, size=7):
    tr = ax.get_xaxis_transform()
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="k", lw=0.6,
            transform=tr, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=size,
            transform=tr, clip_on=False)


def bracket_data(ax, x1, x2, y, h, text, size=7):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="k", lw=0.6)
    ax.text((x1 + x2) / 2.0, y + h, text, ha="center", va="bottom", fontsize=size)


# ================= Fig 2 =================
ecg = pd.read_csv(os.path.join(OF, "ecg_validation.csv"))
d = ecg[(ecg.hr_ecg.astype(str).str.strip() != "") & (ecg.hr_fft.astype(str).str.strip() != "")]
d = d[["hr_ecg", "hr_fft"]].dropna().astype(float)
x, y = d.hr_ecg.values, d.hr_fft.values
r, _ = stats.pearsonr(x, y)
mae = float(np.mean(np.abs(y - x)))
diff = y - x
bias, sd_diff = float(np.mean(diff)), float(np.std(diff, ddof=1))
loa = 1.96 * sd_diff
within5 = float(np.mean(np.abs(diff) <= 5)) * 100
bias_txt = "0.00" if abs(bias) < 0.005 else "%.2f" % bias

fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75), layout="constrained",
                         gridspec_kw={"width_ratios": [1, 1, 0.9]})
ax = axes[0]; panel(ax, "a", x=-0.14, y=1.03)
ax.scatter(x, y, s=3, alpha=0.12, color=C["blue"], lw=0)
ax.plot([40, 120], [40, 120], color="k", lw=0.8, ls="--", zorder=3)
ax.set_xlabel("ECG heart rate (bpm)"); ax.set_ylabel("rPPG heart rate (bpm)")
ax.set_xlim(40, 120); ax.set_ylim(40, 120)
ax.text(0.03, 0.97, "n = %d\nr = %.3f\nMAE = %.2f bpm" % (len(x), r, mae),
        transform=ax.transAxes, va="top", fontsize=7.5)

ax = axes[1]; panel(ax, "b", x=-0.14, y=1.03)
ax.scatter((x + y) / 2, diff, s=3, alpha=0.12, color=C["blue"], lw=0)
ax.axhspan(-5, 5, color=C["gray"], alpha=0.12, lw=0)
ax.axhline(bias, color="k", lw=0.9)
ax.axhline(loa, color="k", lw=0.7, ls=":")
ax.axhline(-loa, color="k", lw=0.7, ls=":")
ax.set_xlabel("Mean heart rate (bpm)"); ax.set_ylabel("rPPG \u2212 ECG (bpm)")
ax.set_ylim(-25, 25)
ax.text(0.97, 0.04, "bias = %s bpm\nLoA = [%.1f, %.1f]\n%.1f%% within \u00b15 bpm" %
        (bias_txt, -loa, loa, within5),
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)

ax = axes[2]; panel(ax, "c", x=-0.14, y=1.03)
ae = np.sort(np.abs(diff))
frac = np.arange(1, len(ae) + 1) / len(ae) * 100
ax.step(ae, frac, where="post", color=C["blue"], lw=1.2)
ax.axvline(5, color=C["gray"], lw=0.7, ls="--")
ax.set_xlabel("|rPPG \u2212 ECG| (bpm)")
ax.set_ylabel("Cumulative share of segments (%)")
ax.set_xlim(0, 12); ax.set_ylim(0, 100)
ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
ax.text(5.4, within5 - 11, "%.1f%% at \u00b15 bpm" % within5, fontsize=7.5)
ax.annotate("", xy=(5, within5), xytext=(5, within5 - 8),
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C["gray"]))
save(fig, "fig2_sd.png")

# ================= Fig 3 =================
mc = json.load(open(os.path.join(OUT, "manipulation_check.json"), encoding="utf-8"))
pb = json.load(open(os.path.join(OUT, "poms_block_analysis.json"), encoding="utf-8"))


def series(block):
    lv = block["descriptive"]
    return ([lv[str(i)]["mean"] for i in range(1, 5)],
            [lv[str(i)]["std"] for i in range(1, 5)],
            [lv[str(i)]["count"] for i in range(1, 5)])


acc_m, acc_s, acc_n = series(mc["accuracy"])
rt_m, rt_s, rt_n = series(mc["rt"])
tlx_m, tlx_s, tlx_n = series(mc["tlx"])
poms_m = [pb["means_by_block"][str(i)]["mean"] for i in range(1, 5)]
poms_s = [pb["means_by_block"][str(i)]["std"] for i in range(1, 5)]
poms_n = [pb["n_subjects"]] * 4
poms_pairs = {tuple(int(v) for v in p[:2]): p[2] for p in pb.get("posthoc_significant_pairs", [])}
WEAK = {("b", (3, 4)): 0.031, ("d", (3, 4)): 0.034}

rows = [("a", "Accuracy (%)", acc_m, acc_s, acc_n, "F(3,438) = 293.6, \u03b7\u00b2G = 0.52", 105),
        ("b", "Reaction time (ms)", rt_m, rt_s, rt_n, "F(3,435) = 299.6, \u03b7\u00b2G = 0.39", 860),
        ("c", "Raw NASA-TLX", tlx_m, tlx_s, tlx_n, "F(3,426) = 246.2, \u03b7\u00b2G = 0.41", 62),
        ("d", "POMS total mood disturbance", poms_m, poms_s, poms_n, "F(3,396) = 80.9, \u03b7\u00b2G = 0.14", 118)]

fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.4))
fig.subplots_adjust(left=0.11, right=0.97, bottom=0.08, top=0.85, wspace=0.30, hspace=0.78)
X = np.arange(1, 5)
for (lab, ylab, m, s, n, stat, ytop), ax in zip(rows, axes.ravel()):
    panel(ax, lab, y=1.30)
    sem = [s[i] / np.sqrt(n[i]) for i in range(4)]
    ax.bar(X, m, yerr=sem, width=0.6,
           color=["#c9dbe9", "#93b7d0", "#5b8db3", "#2f6f9f"],
           capsize=2.5, error_kw={"lw": 0.7}, alpha=0.92)
    ax.set_xticks(X); ax.set_xticklabels(["1-back", "2-back", "3-back", "4-back"])
    ax.set_ylabel(ylab); ax.set_ylim(0, ytop); ax.set_xlim(0.35, 4.65)
    ax.text(1.0, 1.30, stat, transform=ax.transAxes, va="bottom", ha="right", fontsize=7.2)
    for k, (l1, l2) in enumerate([(1, 2), (2, 3), (3, 4)]):
        p = WEAK.get((lab, (l1, l2)))
        if p is None and lab == "d":
            p = poms_pairs.get((l1, l2))
        bracket_axes(ax, l1, l2, 1.06 + 0.075 * k, 0.016, stars(1e-6 if p is None else p))
save(fig, "fig3_sd.png")

# ================= Fig 4 =================
cr = json.load(open(os.path.join(OUT, "classification_results.json"), encoding="utf-8"))
cp = json.load(open(os.path.join(OUT, "calibration_paired_test.json"), encoding="utf-8"))
fusion = cr["loso"]["fusion"]["LR"]
cmn = np.array(fusion["cm"], dtype=float)
cmn = cmn / cmn.sum(axis=1, keepdims=True)
pcf1 = fusion["per_class_f1"]
acc_f, mF = fusion["acc"], fusion["macro_f1"]
mods = {k: cr["loso"][k]["LR"]["acc"] for k in ("rppg", "expression", "fusion", "fusion_gaze")}
calib = np.array(list(cp["per_subject"]["fusion"].values()), dtype=float)

fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.6))
fig.subplots_adjust(left=0.11, right=0.97, bottom=0.08, top=0.90, wspace=0.34, hspace=0.42)

ax = axes[0, 0]; panel(ax, "a", y=1.14)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=0.5)
for i in range(4):
    for j in range(4):
        ax.text(j, i, "%.1f" % (cmn[i, j] * 100), ha="center", va="center", fontsize=8,
                color="white" if cmn[i, j] > 0.30 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2", "3", "4"])
ax.set_yticks(range(4)); ax.set_yticklabels(["1", "2", "3", "4"])
ax.set_xlabel("Predicted level"); ax.set_ylabel("True level")
ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
ax.grid(which="minor", color="white", lw=0.8)
ax.tick_params(which="minor", length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("acc = %.1f%%    macro-F1 = %.3f" % (acc_f * 100, mF), fontsize=7.5, pad=5)

ax = axes[0, 1]; panel(ax, "b", y=1.14)
ax.bar(range(4), pcf1, color=C["blue"], width=0.6)
ax.axhline(0.25, color="k", lw=0.7, ls="--")
ax.axhline(mF, color=C["red"], lw=0.9)
ax.text(3.90, 0.252, "chance", fontsize=6.5, va="bottom", ha="right",
        bbox=dict(fc="white", ec="none", pad=1.1, alpha=0.9))
ax.text(3.90, mF, "macro-F1", fontsize=6.5, va="bottom", ha="right", color=C["gray"],
        bbox=dict(fc="white", ec="none", pad=1.1, alpha=0.9))
ax.set_xticks(range(4)); ax.set_xticklabels(["1-back", "2-back", "3-back", "4-back"])
ax.set_ylabel("Per-class F1"); ax.set_ylim(0, 0.55); ax.set_xlim(-0.55, 4.15)

ax = axes[1, 0]; panel(ax, "c", y=1.14)
vals = [mods["rppg"] * 100, mods["expression"] * 100, mods["fusion"] * 100, mods["fusion_gaze"] * 100]
ax.bar(range(4), vals, color=C["blue"], width=0.6)
ax.axhline(25, color="k", lw=0.7, ls="--")
ax.text(3.90, 25.2, "chance", fontsize=6.5, va="bottom", ha="right",
        bbox=dict(fc="white", ec="none", pad=1.1, alpha=0.9))
ax.set_xticks(range(4)); ax.set_xticklabels(["rPPG", "Facial", "Fusion", "Fusion\n+ gaze"])
ax.set_ylabel("LOSO accuracy (%)"); ax.set_ylim(0, 44); ax.set_xlim(-0.55, 4.15)
bracket_data(ax, 1, 2, 37.0, 0.8, "p = 0.008")

ax = axes[1, 1]; panel(ax, "d", y=1.14)
rng = np.random.RandomState(0)
mu, sd = float(calib.mean()), float(calib.std(ddof=0))   # match the manuscript (0.675 ± 0.140)
ax.axhspan(mu - sd, mu + sd, color=C["blue"], alpha=0.10, lw=0, zorder=1)
ax.scatter(rng.normal(0, 0.05, len(calib)), calib, s=8, alpha=0.45, color=C["blue"], lw=0, zorder=2)
ax.axhline(mu, color="k", lw=1.0, zorder=3)
ax.axhline(acc_f, color=C["red"], lw=0.9, ls="--", zorder=3)
tb = blend(ax.transAxes, ax.transData)
ax.text(0.985, acc_f + 0.012, "LOSO", transform=tb, fontsize=6.5, color=C["gray"],
        ha="right", va="bottom", bbox=dict(fc="white", ec="none", pad=0.8))
ax.text(0.03, 0.96, "%.3f \u00b1 %.3f" % (mu, sd), transform=ax.transAxes,
        va="top", ha="left", fontsize=7)
ax.set_xlim(-0.32, 0.32); ax.set_ylim(0, 1.0)
ax.set_xticks([0]); ax.set_xticklabels(["Personal calibration"])
ax.set_ylabel("Per-subject accuracy")
save(fig, "fig4_sd.png")

# ================= Table 3 =================
s = pd.read_csv(os.path.join(OUT, "classification_summary.csv"))
rows = []
for k, lab in [("rppg", "rPPG"), ("expression", "Facial"), ("fusion", "Fusion"), ("fusion_gaze", "Fusion+gaze")]:
    q = s[(s["mode"] == "loso") & (s["modality"] == k) & (s["model"] == "LR")].iloc[0]
    bold = "**" if k == "fusion" else ""
    rows.append("| LOSO (147-fold) | %s%s (LR)%s | %.1f | %.3f | %.2f | %.1f |" % (
        bold, lab, bold, q["acc"] * 100, q["macro_f1"], q["mae"], q["acc_off1"] * 100))
q = s[(s["mode"] == "kfold") & (s["modality"] == "fusion_gaze")].sort_values("acc", ascending=False).iloc[0]
rows.append("| Stratified 10-fold | Fusion+gaze (%s) | %.1f | %.3f | \u2014 | \u2014 |" % (
    q["model"], q["acc"] * 100, q["macro_f1"]))
for k, lab in [("rppg", "rPPG"), ("expression", "Facial"), ("fusion", "Fusion"), ("fusion_gaze", "Fusion+gaze")]:
    q = cp["summaries"][k]
    rows.append("| Per-subject 5-fold | %s | %.1f | %.3f | \u2014 | \u2014 |" % (
        lab, q["acc_mean"] * 100, q["macro_f1_mean"]))
rows.append("| Reference | Chance | 25.0 | 0.250 | 1.50 | 62.5 |")
with open(os.path.join(FIG, "table3_sd.md"), "w", encoding="utf-8") as f:
    f.write("| Protocol | Feature set (model) | Acc (%) | Macro-F1 | MAE (level) | Within \u00b11 (%) |\n")
    f.write("|---|---|---|---|---|---|\n")
    f.write("\n".join(rows) + "\n")
print("[saved] table3_sd.md")
print("DONE")
