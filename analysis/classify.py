#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
classify.py — 4 级认知负荷判别(1~4-back)核心管线。

设计(与用户确认):
  样本: task 段, session 级一行 (102 被试 x 20 task = 2040)
  预处理: 每特征用该被试 rest 段分布做个体内 z-score; 剩余 NaN 置 0(等价于 rest 均值)
  验证: LOSO(留一被试)主结果 + 10折分层 k-fold 作为上限参考
  模型: LR / SVM-RBF / RF / XGBoost
  基线: rPPG-only / 表情-only / 融合(rPPG+表情) / 融合+gaze
  指标: accuracy, macro-F1, 每类 F1, 混淆矩阵; 随机水平 25%
  解释: SHAP(TreeExplainer on XGBoost) + 特征组消融
输出:
  out/classification_results.json
  out/figs/confusion_fusion.png, ablation.png, shap_summary.png
  out/shap_importance.csv
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _table_guard
import os, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)
TABLE = os.environ.get("DSH_TABLE", r"D:\1 DeepSeek Harness\rppg-hrv\batch_out\all_sessions_features_trimmed.csv")

BLENDS = ["browDownLeft", "browDownRight", "browInnerUp", "mouthSmileLeft",
          "mouthSmileRight", "mouthOpen", "eyeSquintLeft", "eyeSquintRight",
          "mouthPressLeft", "mouthPressRight"]

feat = pd.read_csv(TABLE)
_table_guard.assert_canonical(feat, 'feat')
feat = feat[feat.condition == "task"].copy()
feat["block"] = feat.session_id.str.split("-").str[1].astype(int)
feat["subj_id"] = feat.subject.str.replace("sub", "").astype(int)
rest = pd.read_csv(TABLE)
rest = rest[rest.condition == "rest"].copy()
rest["subj_id"] = rest.subject.str.replace("sub", "").astype(int)

rppg_cols = ["hr_fft_bpm", "hr_peak_bpm", "hr_peak_std_bpm", "breathing_bpm"]
face_global = ["blink_rate_per_min", "perclos_pct", "ear_mean", "head_motion_rms_deg_s"]
bs_cols = [c for c in feat.columns if any(c.startswith(b + "_") for b in BLENDS)]
au_cols = [c for c in feat.columns if c.startswith("AU")]
gaze_cols = [c for c in feat.columns if "gaze" in c]
expr_cols = face_global + bs_cols + au_cols

modality_sets = {
    "rppg": rppg_cols,
    "expression": expr_cols,
    "fusion": rppg_cols + expr_cols,
    "fusion_gaze": rppg_cols + expr_cols + gaze_cols,
}

# ---- 个体内 rest z-score ----
rest_stats = rest.groupby("subj_id")[rppg_cols + expr_cols + gaze_cols].agg(["mean", "std"])
task = feat[["subj_id", "block"] + rppg_cols + expr_cols + gaze_cols].copy()

def apply_rest_zscore(df, stats):
    out = df.copy()
    n_nan_before = out.isna().sum().sum()
    for c in rppg_cols + expr_cols + gaze_cols:
        mu = stats[(c, "mean")]; sd = stats[(c, "std")]
        out[c] = (out[c] - out["subj_id"].map(mu)) / out["subj_id"].map(sd).replace(0, np.nan)
    n_nan_after = out.isna().sum().sum()
    out[rppg_cols + expr_cols + gaze_cols] = out[rppg_cols + expr_cols + gaze_cols].fillna(0.0)
    out[rppg_cols + expr_cols + gaze_cols] = out[rppg_cols + expr_cols + gaze_cols].clip(-4, 4)
    return out, int(n_nan_before), int(n_nan_after)

task_z, nb, na = apply_rest_zscore(task, rest_stats)
print(f"[zscore] NaN before={nb} after={na} (置0=rest均值), rows={len(task_z)}")

X_all = task_z[rppg_cols + expr_cols + gaze_cols].values
y = task_z["block"].values - 1   # 0-based for XGBoost
groups = task_z["subj_id"].values

def make_models(seed=42):
    return {
        "LR": LogisticRegression(max_iter=3000, C=1.0, random_state=seed),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1),
        "XGB": XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                             random_state=seed, n_jobs=4),
    }

def run_cv(X, y, groups, mode="loso", seed=42):
    """返回 {model: {acc, macro_f1, per_class_f1, cm, mae, acc_off1, spearman}}"""
    results = {}
    for name, mdl in make_models(seed).items():
        preds, truths = [], []
        if mode == "loso":
            cv = GroupKFold(n_splits=len(set(groups)))
            splits = cv.split(X, y, groups)
        else:
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            splits = cv.split(X, y)
        for tr, te in splits:
            m = mdl.__class__(**mdl.get_params()) if hasattr(mdl, "get_params") else mdl
            m.fit(X[tr], y[tr])
            preds.append(m.predict(X[te]))
            truths.append(y[te])
        p = np.concatenate(preds); t = np.concatenate(truths)
        from scipy.stats import spearmanr
        results[name] = {
            "acc": float(accuracy_score(t, p)),
            "macro_f1": float(f1_score(t, p, average="macro")),
            "per_class_f1": [float(x) for x in f1_score(t, p, average=None)],
            "cm": confusion_matrix(t, p).tolist(),
            "mae": float(np.mean(np.abs(p - t))),          # 预测等级平均绝对误差(0~3)
            "acc_off1": float(np.mean(np.abs(p - t) <= 1)),  # ±1级容差准确率
            "spearman": float(spearmanr(p, t).statistic),
        }
    return results

report = {"n_rows": int(len(task_z)), "n_subjects": int(len(set(groups))),
          "chance": 0.25, "loso": {}, "kfold": {}, "per_subject": {}}
t0 = time.time()
for mod, cols in modality_sets.items():
    X = task_z[cols].values
    print(f"[{mod}] {len(cols)} features, LOSO...", flush=True)
    report["loso"][mod] = run_cv(X, y, groups, "loso")
    print(f"[{mod}] k-fold reference...", flush=True)
    report["kfold"][mod] = run_cv(X, y, groups, "kfold")
print(f"[cv done] {time.time()-t0:.0f}s")

# ---- 个体校准(per-subject): 每被试内 5 折, 被试间平均 ----
for mod, cols in modality_sets.items():
    X = task_z[cols].values
    accs, mafs = [], []
    for s in sorted(set(groups)):
        idx = np.where(groups == s)[0]
        if len(idx) < 10:
            continue
        preds, truths = [], []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr, te in skf.split(idx, y[idx]):
            m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              eval_metric="mlogloss", random_state=42, n_jobs=4)
            m.fit(X[idx[tr]], y[idx[tr]])
            preds.append(m.predict(X[idx[te]])); truths.append(y[idx[te]])
        p = np.concatenate(preds); t = np.concatenate(truths)
        accs.append(accuracy_score(t, p)); mafs.append(f1_score(t, p, average="macro"))
    report["per_subject"][mod] = {"acc_mean": float(np.mean(accs)),
                                  "acc_sd": float(np.std(accs)),
                                  "macro_f1_mean": float(np.mean(mafs)),
                                  "macro_f1_sd": float(np.std(mafs)),
                                  "n_subjects": len(accs)}
    print(f"[per-subject {mod}] acc={np.mean(accs):.3f}±{np.std(accs):.3f} macroF1={np.mean(mafs):.3f}±{np.std(mafs):.3f}", flush=True)
print(f"[per-subject done] {time.time()-t0:.0f}s")

class_dist = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
report["class_dist"] = class_dist
with open(os.path.join(OUT, "classification_results.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

# ---- 摘要表 ----
rows = []
for mode in ["loso", "kfold"]:
    for mod, rr in report[mode].items():
        for mdl, m in rr.items():
            rows.append({"mode": mode, "modality": mod, "model": mdl,
                         "acc": m["acc"], "macro_f1": m["macro_f1"],
                         "f1_1": m["per_class_f1"][0], "f1_2": m["per_class_f1"][1],
                         "f1_3": m["per_class_f1"][2], "f1_4": m["per_class_f1"][3],
                         "mae": m.get("mae"), "acc_off1": m.get("acc_off1"),
                         "spearman": m.get("spearman")})
sum_df = pd.DataFrame(rows)
sum_df.to_csv(os.path.join(OUT, "classification_summary.csv"), index=False)
print(sum_df.pivot_table(index=["mode", "modality"], columns="model", values="macro_f1").round(3).to_string())

# ---- SHAP (XGB, 全部数据, 解释用) ----
xgb = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                    random_state=42, n_jobs=4)
Xf = task_z[modality_sets["fusion"]].values
xgb.fit(Xf, y)
import shap
explainer = shap.TreeExplainer(xgb)
shap_vals = explainer.shap_values(Xf)
if isinstance(shap_vals, list):
    mean_abs = np.mean([np.abs(sv).mean(0) for sv in shap_vals], 0)
else:
    arr = np.abs(shap_vals)
    mean_abs = arr.mean(axis=(0, 2)) if arr.ndim == 3 else arr.mean(0)
imp = pd.DataFrame({"feature": modality_sets["fusion"], "mean_abs_shap": mean_abs})
imp = imp.sort_values("mean_abs_shap", ascending=False)
imp.to_csv(os.path.join(OUT, "shap_importance.csv"), index=False)
print("SHAP top12:")
print(imp.head(12).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(10, 7))
if isinstance(shap_vals, list):
    shap.summary_plot(shap_vals, task_z[modality_sets["fusion"]],
                      feature_names=modality_sets["fusion"], max_display=15, show=False)
else:
    shap.summary_plot(shap_vals, task_z[modality_sets["fusion"]],
                      feature_names=modality_sets["fusion"], max_display=15, show=False)
fig.savefig(os.path.join(FIG, "shap_summary.png"), dpi=150, bbox_inches="tight")
plt.close("all")

# ---- 混淆矩阵(融合 XGB LOSO) ----
cm = np.array(report["loso"]["fusion"]["XGB"]["cm"])
fig, ax = plt.subplots(figsize=(5, 4.5))
im = ax.imshow(cm, cmap="Blues")
for i in range(4):
    for j in range(4):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(["1-back", "2-back", "3-back", "4-back"])
ax.set_yticklabels(["1-back", "2-back", "3-back", "4-back"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("LOSO confusion matrix (fusion, XGBoost)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "confusion_fusion.png"), dpi=150)
plt.close("all")

# ---- 消融柱状图 ----
los = report["loso"]
mods = list(modality_sets.keys())
xgb_f1 = [los[m]["XGB"]["macro_f1"] for m in mods]
fig, ax = plt.subplots(figsize=(6.5, 4))
bars = ax.bar(mods, xgb_f1, color=["#4C72B0", "#C44E52", "#55A868", "#8172B2"])
ax.axhline(0.25, ls="--", color="gray", lw=1)
ax.text(3.4, 0.26, "chance 25%", color="gray", ha="right")
for b, v in zip(bars, xgb_f1):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1 (LOSO)")
ax.set_title("Modality ablation (XGBoost)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "ablation.png"), dpi=150)
plt.close("all")
print("[done]")
