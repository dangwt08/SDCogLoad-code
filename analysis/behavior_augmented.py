# -*- coding: utf-8 -*-
"""behavior_augmented.py — 行为+生理扩展模型 (补充材料 S1, 参照上限)。
行为特征(正确率/反应时等)作被试内标准化后: behavior-only / fusion / fusion+behavior 三组,
LOSO + 10折参考 + 个体校准。用途仅为 reference ceiling, 不进正文主结果。
输出: out/behavior_augmented.json
"""
import os, json, time, warnings
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _table_guard
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

ROOT = r"D:\1 DeepSeek Harness\rppg-hrv\analysis"
OUT = os.path.join(ROOT, "out")
TABLE = os.environ.get("DSH_TABLE", r"D:\1 DeepSeek Harness\rppg-hrv\batch_out\all_sessions_features_trimmed.csv")
BLENDS = ["browDownLeft", "browDownRight", "browInnerUp", "mouthSmileLeft", "mouthSmileRight",
          "mouthOpen", "eyeSquintLeft", "eyeSquintRight", "mouthPressLeft", "mouthPressRight"]

feat = pd.read_csv(TABLE)
_table_guard.assert_canonical(feat, 'feat')
feat["block"] = feat.session_id.str.split("-").str[1].astype(int)
feat["subj_id"] = feat.subject.str.replace("sub", "").astype(int)
task = feat[feat.condition == "task"].copy()
rppg_cols = ["hr_fft_bpm", "hr_peak_bpm", "hr_peak_std_bpm", "breathing_bpm"]
face_global = ["blink_rate_per_min", "perclos_pct", "ear_mean", "head_motion_rms_deg_s"]
bs_cols = [c for c in feat.columns if any(c.startswith(b + "_") for b in BLENDS)]
au_cols = [c for c in feat.columns if c.startswith("AU")]
expr_cols = face_global + bs_cols + au_cols
behav_cols = ["n_trials", "mean_rt_ms", "rt_sd_ms", "rt_cv", "accuracy_pct", "n_miss", "n_wrong"]

# 生理/表情: rest 分布 z-score (同主管线)
rest = feat[feat.condition == "rest"]
phys_cols = rppg_cols + expr_cols
pstats = rest.groupby("subj_id")[phys_cols].agg(["mean", "std"])
# 行为: 被试内任务分布 z-score
b = task[["subj_id"] + behav_cols].copy()
for c in behav_cols:
    b[c] = pd.to_numeric(b[c], errors="coerce")
bstats = b.groupby("subj_id")[behav_cols].agg(["mean", "std"])

def make_X(grp):
    cols = {"behavior": behav_cols,
            "fusion": phys_cols,
            "fusion_behavior": phys_cols + behav_cols}[grp]
    X = []
    for c in cols:
        if c in phys_cols:
            z = (pd.to_numeric(task[c], errors="coerce") - task["subj_id"].map(pstats[(c, "mean")])) / task["subj_id"].map(pstats[(c, "std")]).replace(0, np.nan)
        else:
            z = (pd.to_numeric(task[c], errors="coerce") - task["subj_id"].map(bstats[(c, "mean")])) / task["subj_id"].map(bstats[(c, "std")]).replace(0, np.nan)
        X.append(z.values)
    X = np.column_stack(X)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(X, -4, 4)

y = (task["block"] - 1).values
groups = task["subj_id"].values

def run_cv(X, mode, seed=42):
    models = {
        "LR": LogisticRegression(max_iter=3000, C=1.0, random_state=seed),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1),
        "XGB": XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="mlogloss", random_state=seed, n_jobs=4),
    }
    res = {}
    for name, mdl in models.items():
        preds, truths = [], []
        if mode == "loso":
            cv = GroupKFold(n_splits=len(set(groups))); splits = cv.split(X, y, groups)
        else:
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed); splits = cv.split(X, y)
        for tr, te in splits:
            m = mdl.__class__(**mdl.get_params())
            m.fit(X[tr], y[tr])
            preds.append(m.predict(X[te])); truths.append(y[te])
        p = np.concatenate(preds); t = np.concatenate(truths)
        res[name] = {"acc": float(accuracy_score(t, p)),
                     "macro_f1": float(f1_score(t, p, average="macro")),
                     "mae": float(np.mean(np.abs(p - t))),
                     "acc_off1": float(np.mean(np.abs(p - t) <= 1)),
                     "spearman": float(spearmanr(p, t).statistic)}
    return res

report = {"n_rows": int(len(task)), "n_subjects": int(len(set(groups))), "groups": {}}
t0 = time.time()
for grp in ["behavior", "fusion", "fusion_behavior"]:
    print("=== group:", grp, "===", flush=True)
    X = make_X(grp)
    report["groups"][grp] = {"loso": run_cv(X, "loso"), "kfold": run_cv(X, "kfold")}
    print(grp, "loso LR/XGB:", round(report["groups"][grp]["loso"]["LR"]["macro_f1"], 3), "/", round(report["groups"][grp]["loso"]["XGB"]["macro_f1"], 3), flush=True)
    # per-subject
    report["groups"][grp]["per_subject"] = {"acc_mean": None, "acc_sd": None}
    accs = []
    for s in sorted(set(groups)):
        ii = np.where(groups == s)[0]
        if len(ii) < 10: continue
        pp, tt = [], []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr, te in skf.split(ii, y[ii]):
            m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, eval_metric="mlogloss", random_state=42, n_jobs=4)
            m.fit(X[ii[tr]], y[ii[tr]])
            pp.append(m.predict(X[ii[te]])); tt.append(y[ii[te]])
        p = np.concatenate(pp); t = np.concatenate(tt)
        accs.append(accuracy_score(t, p))
    report["groups"][grp]["per_subject"] = {"acc_mean": float(np.mean(accs)), "acc_sd": float(np.std(accs))}
    print(grp, "per-subject acc:", round(report["groups"][grp]["per_subject"]["acc_mean"], 3), flush=True)
with open(os.path.join(OUT, "behavior_augmented.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("[done]", round(time.time() - t0), "s")
