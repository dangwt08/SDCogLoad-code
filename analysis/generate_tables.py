# -*- coding: utf-8 -*-
"""generate_tables.py — 从分析结果生成论文数据表 (Table 3~8) 并写为 markdown。"""
import json, os, csv
ROOT = r"D:\1 DeepSeek Harness\rppg-hrv\analysis"
OUT = os.path.join(ROOT, "out")
PM = chr(177)  # ±

def f3(x, nd=3):
    if x is None: return "-"
    return ("%." + str(nd) + "f") % x

lines = []
def p(s=""): lines.append(s)

# ---------- Table 3: ECG validation ----------
# 使用裁剪版 ECG 验证汇总 (5,870 段 / 5,789 有效), 与手稿一致
j = json.load(open(os.path.join(ROOT, "out_full_trim", "ecg_validation_summary.json"), encoding="utf-8"))
p("**Table 3. Agreement between rPPG- and ECG-derived cardiac metrics (5,870 segments).**")
p("")
p("| Metric | Condition | n | MAE | Pearson r | Bias | 95% LoA | ±5 bpm (%) |")
p("|---|---|---|---|---|---|---|---|")
def row(name, key, d, unit="bpm", cov=False):
    if d is None:
        p("| %s | %s | - | - | - | - | - |" % (name, key))
        return
    loa = "[%s, %s]" % (f3(d["loa_lo"], 1), f3(d["loa_hi"], 1))
    cov = ("%.1f" % d["cov_5"]) if cov and d.get("cov_5") is not None else "-"
    p("| %s | %s | %d | %s | %s | %s | %s | %s |" % (name, key, d["n"], f3(d["mae"], 2), f3(d["pearson_r"], 3), f3(d["bias"], 2), loa, cov))
row("HR (FFT)", "overall", j["hr_fft_vs_ecg"], cov=True)
row("HR (FFT)", "task", j["by_condition"]["task"]["hr_fft_vs_ecg"], cov=True)
row("HR (FFT)", "rest", j["by_condition"]["rest"]["hr_fft_vs_ecg"], cov=True)
row("HR (peak-interval)", "overall", j["hr_peak_vs_ecg"], cov=True)
row("HR peak std", "overall", j["hr_peak_std_vs_ecg"], cov=True)
row("SDNN (ms)", "overall", j["sdnn_vs_ecg"])
row("RMSSD (ms)", "overall", j["rmssd_vs_ecg"])
p("")

# ---------- Table 4: univariate ----------
rows = []
with open(os.path.join(OUT, "univariate_anova.csv"), encoding="utf-8") as fh:
    rd = csv.DictReader(fh)
    for r in rd:
        rows.append(r)
sig = [r for r in rows if float(r["p_unc"]) < 0.001]
p("**Table 4. Features with significant level effects (RM-ANOVA, p < 0.001; complete list in Supplementary).**")
p("")
p("| Feature | F | p | ng² | Δz (1-back→4-back) | Direction |")
p("|---|---|---|---|---|---|")
for r in sig[:16]:
    dz = float(r["mean_b4"]) - float(r["mean_b1"])
    p("| %s | %.2f | %.2e | %.3f | %+.2f | %s |" % (r["feature"], float(r["F"]), float(r["p_unc"]), float(r["ng2"]), dz, r["direction"]))
p("")

# ---------- Table 5: classification ----------
j = json.load(open(os.path.join(OUT, "classification_results.json"), encoding="utf-8"))
p("**Table 5. Four-level discrimination results (chance = 25%). Within each protocol the model is selected on the fused feature set (LR for LOSO, RF for the stratified reference) and applied to every feature set; the rPPG-only baseline is reported with XGBoost throughout, as in Table 6. The complete classifier × feature-set grid is given in Supplementary S3.**")
p("")
p("*(a) Leave-one-subject-out (primary, subject-independent)*")
p("")
p("| Modality | Model | Acc | Macro-F1 | MAE (levels) | ±1-level tolerance | Spearman ρ |")
p("|---|---|---|---|---|---|---|")
# 手工指定(非指标 argmax): 各协议在融合集上选模并套用到全部特征集; rPPG 基线统一用 XGB
best = {"rppg": "XGB", "expression": "LR", "fusion": "LR", "fusion_gaze": "LR"}
for mod in ["rppg", "expression", "fusion", "fusion_gaze"]:
    m = j["loso"][mod][best[mod]]
    p("| %s | %s | %.3f | %.3f | %.2f | %.3f | %.3f |" % (mod, best[mod], m["acc"], m["macro_f1"], m["mae"], m["acc_off1"], m["spearman"]))
p("")
p("*(b) Stratified 10-fold reference*")
p("")
p("| Modality | Model | Acc | Macro-F1 |")
p("|---|---|---|---|")
bestk = {"rppg": "XGB", "expression": "RF", "fusion": "RF", "fusion_gaze": "RF"}
for mod in ["rppg", "expression", "fusion", "fusion_gaze"]:
    m = j["kfold"][mod][bestk[mod]]
    p("| %s | %s | %.3f | %.3f |" % (mod, bestk[mod], m["acc"], m["macro_f1"]))
p("")
p("*(c) Personal calibration (per-subject 5-fold XGBoost, mean across 147 subjects)*")
p("")
p("| Modality | Acc (mean ± SD) | Macro-F1 (mean ± SD) |")
p("|---|---|---|")
for mod in ["rppg", "expression", "fusion", "fusion_gaze"]:
    m = j["per_subject"][mod]
    p("| %s | %.3f %s %.3f | %.3f %s %.3f |" % (mod, m["acc_mean"], PM, m["acc_sd"], m["macro_f1_mean"], PM, m["macro_f1_sd"]))
p("")
p("*(d) Per-class F1 of the best LOSO model (fusion, LR)*")
p("")
m = j["loso"]["fusion"]["LR"]
p("| 1-back | 2-back | 3-back | 4-back |")
p("|---|---|---|---|")
p("| %.3f | %.3f | %.3f | %.3f |" % tuple(m["per_class_f1"]))
p("")

# ---------- Table 6: deep baseline ----------
j = json.load(open(os.path.join(OUT, "deep_baseline_results.json"), encoding="utf-8"))
p("**Table 6. End-to-end video baseline vs. handcrafted features (subject-grouped 5-fold; n = 147 subjects, 2,940 videos).**")
p("")
p("| Method | Acc (mean ± SD) | Macro-F1 (mean ± SD) |")
p("|---|---|---|")
p("| TSM (ResNet18-TS, raw frames) | %.4f %s %.4f | %.4f %s %.4f |" % (j["tsm"]["acc_mean"], PM, j["tsm"]["acc_std"], j["tsm"]["macro_f1_mean"], PM, j["tsm"]["macro_f1_std"]))
p("| Late fusion (TSM + handcrafted, XGB) | %.4f %s %.4f | %.4f %s %.4f |" % (j["late_fusion"]["acc_mean"], PM, j["late_fusion"]["acc_std"], j["late_fusion"]["macro_f1_mean"], PM, j["late_fusion"]["macro_f1_std"]))
p("| Handcrafted-only (XGB, same folds) | %.4f %s %.4f | %.4f %s %.4f |" % (j["handcrafted"]["acc_mean"], PM, j["handcrafted"]["acc_std"], j["handcrafted"]["macro_f1_mean"], PM, j["handcrafted"]["macro_f1_std"]))
p("")
p("TSM per-class F1 (mean): %.3f / %.3f / %.3f / %.3f (1- to 4-back)." % tuple(j["tsm"]["per_class_f1_mean"]))
p("")

# ---------- Table 7: rest-vs-task ----------
j = json.load(open(os.path.join(OUT, "rest_vs_task.json"), encoding="utf-8"))
p("**Table 7. Rest-vs-task (load presence) detection under LOSO.**")
p("")
p("| Modality | Model | Acc | Macro-F1 | AUC |")
p("|---|---|---|---|---|")
for mod in ["rppg", "expression", "fusion"]:
    m = j[mod]["XGB"]
    p("| %s | XGBoost | %.3f | %.3f | %.3f |" % (mod, m["acc"], m["macro_f1"], m["auc"]))
p("")

# ---------- Table 8: POMS sensitivity ----------
j = json.load(open(os.path.join(OUT, "poms_sensitivity.json"), encoding="utf-8"))
p("**Table 8. Robustness of level effects to baseline mood (linear mixed model: feature ~ level × POMS + (1|subject); n = 133 subjects with POMS).**")
p("")
p("| Feature | Level effect p | Level coef | POMS p |")
p("|---|---|---|---|")
for c in ["hr_fft_bpm", "blink_rate_per_min", "AU04_mean", "AU25_mean", "head_motion_rms_deg_s"]:
    d = j[c]
    if "error" in d:
        p("| %s | error | - | - |" % c)
    else:
        p("| %s | %.2e | %.3f | %.3f |" % (c, d["block_p"], d["block_coef"], d["poms_p"]))
p("")

with open(os.path.join(ROOT, "..", "paper", "09_tables.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("tables written:", len(lines), "lines")