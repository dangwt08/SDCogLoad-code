# -*- coding: utf-8 -*-
"""delta_baseline.py — 配对基线扣除方案: Δ=task-paired rest 是否改善跨被试判别。
与 classify.py 同协议: rest-zscore(A) / delta(B) / delta_norm(C), LOSO+kfold+per-subject。
输出: out/delta_results.json (含 A 方案引用值, 便于直接对比)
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
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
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
feat["trial"] = feat.session_id.str.split("-").str[2].str[:-1].astype(int)
feat["subj_id"] = feat.subject.str.replace("sub", "").astype(int)
rppg_cols = ["hr_fft_bpm", "hr_peak_bpm", "hr_peak_std_bpm", "breathing_bpm"]
face_global = ["blink_rate_per_min", "perclos_pct", "ear_mean", "head_motion_rms_deg_s"]
bs_cols = [c for c in feat.columns if any(c.startswith(b + "_") for b in BLENDS)]
au_cols = [c for c in feat.columns if c.startswith("AU")]
gaze_cols = [c for c in feat.columns if "gaze" in c]
expr_cols = face_global + bs_cols + au_cols
all_cols = rppg_cols + expr_cols + gaze_cols
modality_sets = {"rppg": rppg_cols, "expression": expr_cols,
                 "fusion": rppg_cols + expr_cols, "fusion_gaze": all_cols}

# ---- 构造配对表: 每个 task 行与其同 (subject, block, trial) 的 rest 行配对 ----
rest = feat[feat.condition == "rest"][["subj_id", "block", "trial"] + all_cols]
task = feat[feat.condition == "task"].copy()
paired = task.merge(rest, on=["subj_id", "block", "trial"], suffixes=("_T", "_R"), how="inner")
print("task rows:", len(task), "paired:", len(paired))

# ---- 三种特征变换 ----
def make_X(transform):
    if transform == "delta":
        X = np.column_stack([(paired[c + "_T"] - paired[c + "_R"]).values for c in all_cols])
    elif transform == "delta_norm":
        stats = rest.groupby("subj_id")[all_cols].agg("std")
        X = np.column_stack([((paired[c + "_T"] - paired[c + "_R"]) / paired["subj_id"].map(stats[c]).replace(0, np.nan)).values for c in all_cols])
    elif transform == "zscore":
        stats_m = rest.groupby("subj_id")[all_cols].agg("mean")
        stats_s = rest.groupby("subj_id")[all_cols].agg("std")
        X = np.column_stack([((paired[c + "_T"] - paired["subj_id"].map(stats_m[c])) / paired["subj_id"].map(stats_s[c]).replace(0, np.nan)).values for c in all_cols])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -4, 4)
    return X

y = (paired["block"] - 1).values
groups = paired["subj_id"].values

def run_cv(X, y, groups, mode, seed=42):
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

report = {"n_rows": int(len(paired)), "n_subjects": int(len(set(groups))), "transforms": {}}
t0 = time.time()
for trf in ["delta", "delta_norm", "zscore"]:
    print("=== transform:", trf, "===", flush=True)
    Xall = make_X(trf)
    report["transforms"][trf] = {"loso": {}, "kfold": {}}
    for mod, cols in modality_sets.items():
        idx = [all_cols.index(c) for c in cols]
        X = Xall[:, idx]
        report["transforms"][trf]["loso"][mod] = run_cv(X, y, groups, "loso")
        report["transforms"][trf]["kfold"][mod] = run_cv(X, y, groups, "kfold")
        print(trf, mod, "loso LR/XGB macroF1:", round(report["transforms"][trf]["loso"][mod]["LR"]["macro_f1"], 3), "/", round(report["transforms"][trf]["loso"][mod]["XGB"]["macro_f1"], 3), flush=True)
    # per-subject (仅 delta 与 zscore 对比)
    if trf in ["delta", "zscore"]:
        report["transforms"][trf]["per_subject"] = {}
        for mod, cols in modality_sets.items():
            idx = [all_cols.index(c) for c in cols]
            X = Xall[:, idx]
            accs, mafs = [], []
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
                accs.append(accuracy_score(t, p)); mafs.append(f1_score(t, p, average="macro"))
            report["transforms"][trf]["per_subject"][mod] = {"acc_mean": float(np.mean(accs)), "acc_sd": float(np.std(accs)),
                                                              "macro_f1_mean": float(np.mean(mafs)), "macro_f1_sd": float(np.std(mafs))}
            print(trf, mod, "per-subject acc:", round(report["transforms"][trf]["per_subject"][mod]["acc_mean"], 3), flush=True)
with open(os.path.join(OUT, "delta_results.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("[done]", round(time.time() - t0), "s")
