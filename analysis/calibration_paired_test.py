
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calibration_paired_test.py — 个人校准协议下融合 vs 单模态的配对检验。

背景: 摘要报出 "personal calibration … 0.675 vs expression 0.656 / rPPG 0.526"，
      但 classification_results.json 只存了均值/标准差, 无法做配对检验。
      本脚本复现 classify.py 的 per-subject 5-fold 校准流程, 保存逐被试指标,
      并对 fusion vs expression / rPPG / fusion_gaze 做配对 Wilcoxon + 配对 t 检验。

输出: out/calibration_paired_test.json
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _table_guard
import os, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import wilcoxon, ttest_rel, pearsonr
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
TABLE = os.environ.get("DSH_TABLE", r"D:\1 DeepSeek Harness\rppg-hrv\batch_out\all_sessions_features_trimmed.csv")
SEED = 42

BLENDS = ["browDownLeft", "browDownRight", "browInnerUp", "mouthSmileLeft",
          "mouthSmileRight", "mouthOpen", "eyeSquintLeft", "eyeSquintRight",
          "mouthPressLeft", "mouthPressRight"]

feat = pd.read_csv(TABLE)
_table_guard.assert_canonical(feat, "feat")
task = feat[feat.condition == "task"].copy()
task["block"] = task.session_id.str.split("-").str[1].astype(int)
task["subj_id"] = task.subject.str.replace("sub", "").astype(int)
rest = feat[feat.condition == "rest"].copy()
rest["subj_id"] = rest.subject.str.replace("sub", "").astype(int)

rppg_cols = ["hr_fft_bpm", "hr_peak_bpm", "hr_peak_std_bpm", "breathing_bpm"]
face_global = ["blink_rate_per_min", "perclos_pct", "ear_mean", "head_motion_rms_deg_s"]
bs_cols = [c for c in task.columns if any(c.startswith(b + "_") for b in BLENDS)]
au_cols = [c for c in task.columns if c.startswith("AU")]
gaze_cols = [c for c in task.columns if "gaze" in c]
expr_cols = face_global + bs_cols + au_cols
modality_sets = {
    "rppg": rppg_cols,
    "expression": expr_cols,
    "fusion": rppg_cols + expr_cols,
    "fusion_gaze": rppg_cols + expr_cols + gaze_cols,
}
ALL = rppg_cols + expr_cols + gaze_cols

rest_stats = rest.groupby("subj_id")[ALL].agg(["mean", "std"])
t = task[["subj_id", "block"] + ALL].copy()
for c in ALL:
    mu = rest_stats[(c, "mean")]; sd = rest_stats[(c, "std")]
    t[c] = (t[c] - t["subj_id"].map(mu)) / t["subj_id"].map(sd).replace(0, np.nan)
t[ALL] = t[ALL].fillna(0.0).clip(-4, 4)

y = t["block"].values - 1
groups = t["subj_id"].values
subjects = sorted(set(groups))
assert len(t) == 2930, len(t)

per_subj = {m: {"acc": {}, "f1": {}} for m in modality_sets}
t0 = time.time()
for mod, cols in modality_sets.items():
    X = t[cols].values
    for s in subjects:
        idx = np.where(groups == s)[0]
        if len(idx) < 10:
            continue
        preds, truths = [], []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, te in skf.split(idx, y[idx]):
            m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              eval_metric="mlogloss", random_state=SEED, n_jobs=4)
            m.fit(X[idx[tr]], y[idx[tr]])
            preds.append(m.predict(X[idx[te]])); truths.append(y[idx[te]])
        p = np.concatenate(preds); tl = np.concatenate(truths)
        per_subj[mod]["acc"][int(s)] = float(accuracy_score(tl, p))
        per_subj[mod]["f1"][int(s)] = float(f1_score(tl, p, average="macro"))
    a = np.array(list(per_subj[mod]["acc"].values()))
    print("[%s] n=%d acc=%.4f+-%.4f (elapsed %.0fs)" % (mod, len(a), a.mean(), a.std(ddof=1), time.time()-t0), flush=True)

def paired(xk, yk, key="acc"):
    a = np.array([per_subj[xk][key][s] for s in sorted(per_subj[xk][key])])
    b = np.array([per_subj[yk][key][s] for s in sorted(per_subj[yk][key])])
    ss = sorted(set(per_subj[xk][key]) & set(per_subj[yk][key]))
    a = np.array([per_subj[xk][key][s] for s in ss])
    b = np.array([per_subj[yk][key][s] for s in ss])
    d = a - b
    w = wilcoxon(a, b, zero_method="wilcox")
    tt = ttest_rel(a, b)
    r = pearsonr(a, b).statistic if a.std() > 0 and b.std() > 0 else float("nan")
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {
        "n_pairs": int(len(d)),
        "mean_A": float(a.mean()), "mean_B": float(b.mean()),
        "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
        "ci95_diff": [float(d.mean() - 1.96*se), float(d.mean() + 1.96*se)],
        "cohen_dz": float(d.mean()/d.std(ddof=1)) if d.std(ddof=1) > 0 else None,
        "pearson_r_pair": float(r),
        "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue),
        "ttest_t": float(tt.statistic), "ttest_p": float(tt.pvalue),
    }

res = {"seed": SEED, "n_subjects": {m: len(per_subj[m]["acc"]) for m in modality_sets},
       "per_subject": {m: {k: v for k, v in per_subj[m]["acc"].items()} for m in modality_sets},
       "per_subject_macro_f1": {m: per_subj[m]["f1"] for m in modality_sets},
       "summaries": {m: {"acc_mean": float(np.mean(list(per_subj[m]["acc"].values()))),
                         "acc_sd": float(np.std(list(per_subj[m]["acc"].values()), ddof=1)),
                         "macro_f1_mean": float(np.mean(list(per_subj[m]["f1"].values()))),
                         "macro_f1_sd": float(np.std(list(per_subj[m]["f1"].values()), ddof=1))}
                     for m in modality_sets},
       "paired_tests": {}}
for key in ["acc", "f1"]:
    for a, b in [("fusion", "expression"), ("fusion", "rppg"), ("expression", "rppg"), ("fusion_gaze", "fusion")]:
        res["paired_tests"]["%s__%s__%s" % (a, b, key)] = paired(a, b, key)
with open(os.path.join(OUT, "calibration_paired_test.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\n=== summaries ===")
for m, s in res["summaries"].items():
    print("  %-12s acc=%.4f+-%.4f  macroF1=%.4f+-%.4f" % (m, s["acc_mean"], s["acc_sd"], s["macro_f1_mean"], s["macro_f1_sd"]))
print("\n=== paired tests (accuracy) ===")
for k, v in res["paired_tests"].items():
    if k.endswith("__acc"):
        print("  %-30s diff=%+.4f  d_z=%+.3f  Wilcoxon p=%.4g   t-test p=%.4g  (n=%d)" % (k, v["mean_diff"], v["cohen_dz"] or 0, v["wilcoxon_p"], v["ttest_p"], v["n_pairs"]))
