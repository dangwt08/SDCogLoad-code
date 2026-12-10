# -*- coding: utf-8 -*-
"""ordinal_and_auc.py — ① LOSO 下 one-vs-rest macro-AUC; ② 序数逻辑回归对比 (OrderedModel, top-15 SHAP 特征)。
输出: out/ordinal_and_auc.json
"""
import os, json, time, warnings
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _table_guard
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from scipy.stats import spearmanr
from statsmodels.miscmodels.ordinal_model import OrderedModel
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
rest = feat[feat.condition == "rest"]
task = feat[feat.condition == "task"].copy()
rppg_cols = ["hr_fft_bpm", "hr_peak_bpm", "hr_peak_std_bpm", "breathing_bpm"]
face_global = ["blink_rate_per_min", "perclos_pct", "ear_mean", "head_motion_rms_deg_s"]
bs_cols = [c for c in feat.columns if any(c.startswith(b + "_") for b in BLENDS)]
au_cols = [c for c in feat.columns if c.startswith("AU")]
expr_cols = face_global + bs_cols + au_cols
cols = rppg_cols + expr_cols
stats = rest.groupby("subj_id")[cols].agg(["mean", "std"])
t = task[["subj_id", "block"] + cols].copy()
for c in cols:
    t[c] = (t[c] - t["subj_id"].map(stats[(c, "mean")])) / t["subj_id"].map(stats[(c, "std")]).replace(0, np.nan)
t[cols] = t[cols].fillna(0.0).clip(-4, 4)
y = (t["block"] - 1).values
groups = t["subj_id"].values

def metrics(P, T):
    return {"acc": float(accuracy_score(T, P)),
            "macro_f1": float(f1_score(T, P, average="macro")),
            "mae": float(np.mean(np.abs(P - T))),
            "acc_off1": float(np.mean(np.abs(P - T) <= 1)),
            "spearman": float(spearmanr(P, T).statistic)}

# ---------- Part A: macro-AUC (LOSO, one-vs-rest) ----------
report = {"macro_auc": {}, "ordinal": {}}
t0 = time.time()
for name, model, feats in [("fusion_LR", "LR", cols), ("expression_LR", "LR", expr_cols), ("rppg_XGB", "XGB", rppg_cols)]:
    X = t[feats].values
    prob_pool, T_pool = [], []
    fold_aucs = []
    cv = GroupKFold(n_splits=len(set(groups)))
    for tr, te in cv.split(X, y, groups):
        if model == "LR":
            m = LogisticRegression(max_iter=3000, C=1.0, random_state=42)
        else:
            m = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=4)
        m.fit(X[tr], y[tr])
        prob = m.predict_proba(X[te])
        prob_pool.append(prob); T_pool.append(y[te])
        try:
            aucs = [roc_auc_score((y[te] == k).astype(int), prob[:, k]) for k in range(4)]
            fold_aucs.append(float(np.mean(aucs)))
        except Exception:
            pass
    prob_all = np.vstack(prob_pool); T_all = np.concatenate(T_pool)
    auc_pooled = [roc_auc_score((T_all == k).astype(int), prob_all[:, k]) for k in range(4)]
    report["macro_auc"][name] = {"per_class_auc": [float(a) for a in auc_pooled],
                                 "macro_auc_pooled": float(np.mean(auc_pooled)),
                                 "fold_macro_auc_mean": float(np.mean(fold_aucs)),
                                 "fold_macro_auc_sd": float(np.std(fold_aucs))}
    print(name, "macro-AUC pooled:", round(report["macro_auc"][name]["macro_auc_pooled"], 4), flush=True)

# ---------- Part B: 序数逻辑回归 (top-15 SHAP 特征) ----------
shap = pd.read_csv(os.path.join(OUT, "shap_importance.csv"))
top15 = [c for c in shap["feature"].head(15) if c in cols]
print("ordinal features:", len(top15), flush=True)
Xo = t[top15].values

def ordinal_predict(res, X):
    """从 OrderedModel 参数手工计算类别概率。params = [th0, th1, th2, beta...]"""
    params = res.params
    k = 4
    th = params[: k - 1]
    b = params[k - 1:]
    z = X @ b
    def F(v):
        return 1.0 / (1.0 + np.exp(-v))
    probs = np.zeros((len(X), k))
    for j in range(k):
        lo = -np.inf if j == 0 else th[j - 1]
        hi = np.inf if j == k - 1 else th[j]
        Flo = 0.0 if j == 0 else F(lo - z)
        Fhi = 1.0 if j == k - 1 else F(hi - z)
        probs[:, j] = Fhi - Flo
    return probs

preds, truths = [], []
n_ok = 0
cv = GroupKFold(n_splits=len(set(groups)))
for tr, te in cv.split(Xo, y, groups):
    try:
        mod = OrderedModel(y[tr], Xo[tr], distr="logit")
        res = mod.fit(method="bfgs", maxiter=200, disp=False)
        prob = res.model.predict(res.params, Xo[te])
        p = np.argmax(prob, axis=1)
        preds.append(p); truths.append(y[te])
        n_ok += 1
    except Exception as e:
        # 该折拟合失败则跳过
        continue
P = np.concatenate(preds); T = np.concatenate(truths)
report["ordinal"]["ordered_logit_top15"] = metrics(P, T)
report["ordinal"]["n_folds_ok"] = n_ok
print("ordinal:", {k: round(v, 4) for k, v in report["ordinal"]["ordered_logit_top15"].items()}, "folds_ok", n_ok, flush=True)

# 同特征集多分类 LR 对照
preds, truths = [], []
cv = GroupKFold(n_splits=len(set(groups)))
for tr, te in cv.split(Xo, y, groups):
    m = LogisticRegression(max_iter=3000, C=1.0, random_state=42)
    m.fit(Xo[tr], y[tr])
    preds.append(m.predict(Xo[te])); truths.append(y[te])
P = np.concatenate(preds); T = np.concatenate(truths)
report["ordinal"]["multinomial_LR_top15"] = metrics(P, T)
print("multinomial LR top15:", {k: round(v, 4) for k, v in report["ordinal"]["multinomial_LR_top15"].items()}, flush=True)

with open(os.path.join(OUT, "ordinal_and_auc.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("[done]", round(time.time() - t0), "s")
