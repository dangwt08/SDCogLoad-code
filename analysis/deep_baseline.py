# -*- coding: utf-8 -*-
"""deep_baseline.py — TSM video-classification deep baseline for 4-level
cognitive-load (n-back 1-4) discrimination, with late fusion + handcrafted
comparisons.

Pipeline
--------
1. Preprocess task videos -> per-video npz cache (center-crop 70%, resize 96x96,
   8 fps, JPEG q80; 16-frame clips stride 16).
2. TSM (ResNet18 + Temporal Shift, ImageNet init) trained per subject-grouped
   5-fold (GroupKFold on subject), 15 epochs, Adam 1e-3 cosine, batch 64, bf16.
   Training clips are pre-decoded into one contiguous uint8 tensor in RAM per
   fold and batched via fancy indexing (torch.stack is pathologically slow on
   this platform); normalization happens on the GPU.
3. Video-level prediction = mean of clip logits -> argmax.
4. Late fusion: penultimate 512-d features (mean over clips) + rest-zscored
   handcrafted features -> XGBClassifier(n_jobs=4) on the same folds.
5. Handcrafted-only XGB on the same folds (apples-to-apples).
Outputs: analysis/out/deep_baseline_results.json, analysis/out/figs/deep_cm.png.
"""
# 注意: 本脚本**按设计**使用未裁剪表 all_sessions_features_all.csv —— 原始视频对全部
# 2,940 个任务试次均存在, 深度基线以视频级预测, 故不做 <60s 裁剪(手稿 Table 7 表注已说明)。
# 因此这里**不加** _table_guard 的数据版本断言。
from __future__ import annotations

import os, sys, json, time, ssl, gc, argparse, warnings
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", r"D:\1 DeepSeek Harness\rppg-hrv\.mplconfig")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("TORCH_HOME", r"D:\1 DeepSeek Harness\rppg-hrv\.cache\torch")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["TORCH_HOME"], exist_ok=True)

try:
    _unverified = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _unverified

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

from deep_tsm import TSMResNet18
from deep_data import (ClipArrayStore, preprocess_video, save_cache,
                       cache_path_for, video_path_for, CLIP_LEN, SIZE)

ROOT = r"D:\1 DeepSeek Harness\rppg-hrv"
ANALYSIS = os.path.join(ROOT, "analysis")
OUT = os.path.join(ANALYSIS, "out")
FIG = os.path.join(OUT, "figs")
CACHE_DIR = os.path.join(OUT, "deep_cache")
CSV = os.path.join(ROOT, "batch_out", "all_sessions_features_all.csv")
os.makedirs(FIG, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

BLENDS = ["browDownLeft", "browDownRight", "browInnerUp", "mouthSmileLeft",
          "mouthSmileRight", "mouthOpen", "eyeSquintLeft", "eyeSquintRight",
          "mouthPressLeft", "mouthPressRight"]
RPPG_COLS = ["hr_fft_bpm", "hr_peak_bpm", "hr_peak_std_bpm", "breathing_bpm"]
FACE_GLOBAL = ["blink_rate_per_min", "perclos_pct", "ear_mean", "head_motion_rms_deg_s"]


class Logger:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        line = str(msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def make_norm(device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)
    return mean, std


def load_handcrafted_cols(feat_columns):
    bs_cols = [c for c in feat_columns if any(c.startswith(b + "_") for b in BLENDS)]
    au_cols = [c for c in feat_columns if c.startswith("AU")]
    return RPPG_COLS + FACE_GLOBAL + bs_cols + au_cols


def build_task_table(log):
    df = pd.read_csv(CSV)
    task = df[df.condition == "task"].copy()
    task["block"] = task.session_id.str.split("-").str[1].astype(int)
    task["label"] = (task["block"] - 1).astype(int)
    task["subj_id"] = task.subject.str.replace("sub", "").astype(int)

    hcols = load_handcrafted_cols(list(df.columns))

    rest = df[df.condition == "rest"].copy()
    rest["subj_id"] = rest.subject.str.replace("sub", "").astype(int)
    rest_stats = rest.groupby("subj_id")[hcols].agg(["mean", "std"])
    for c in hcols:
        mu = rest_stats[(c, "mean")]
        sd = rest_stats[(c, "std")]
        task[c] = (task[c] - task["subj_id"].map(mu)) / task["subj_id"].map(sd).replace(0, np.nan)
    task[hcols] = task[hcols].fillna(0.0)

    log(f"[data] {len(task)} task rows, {task.subj_id.nunique()} subjects, {len(hcols)} handcrafted features")
    log(f"[data] class distribution: {task.label.value_counts().sort_index().to_dict()}")
    return task, hcols


def build_cache(task, cache_dir, threads, log):
    todo = []
    for sub, sid in zip(task.subject, task.session_id):
        dst = cache_path_for(cache_dir, sub, sid)
        if os.path.exists(dst):
            continue
        src = video_path_for(sub, sid)
        if not os.path.exists(src):
            log(f"[cache] MISSING SOURCE {src}")
            continue
        todo.append((sub, sid, src))
    if not todo:
        log("[cache] nothing to preprocess")
        return
    log(f"[cache] preprocessing {len(todo)} videos with {threads} threads ...")
    t0 = time.time()
    done = 0
    fail = 0

    def work(item):
        sub, sid, src = item
        try:
            jpeg_bytes = preprocess_video(src)
            save_cache(cache_dir, sub, sid, jpeg_bytes)
            return (sub, sid, len(jpeg_bytes), None)
        except Exception as e:
            return (sub, sid, 0, f"{type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=threads) as ex:
        for sub, sid, nf, err in ex.map(work, todo):
            if err is None:
                done += 1
            else:
                fail += 1
                log(f"[cache] FAIL {sub}/{sid}: {err}")
            if (done + fail) % 100 == 0:
                log(f"[cache] {done + fail}/{len(todo)} ...")
    log(f"[cache] done {done} ok / {fail} fail in {time.time() - t0:.1f}s")


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def train_tsm(store, device, epochs, batch_size, log, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TSMResNet18(num_classes=4, n_segment=CLIP_LEN, pretrained=True).to(device)
    clips_t = store.clips_torch
    labels = store.labels
    n = clips_t.shape[0]
    n_steps = n // batch_size
    mean, std = make_norm(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    log(f"    {n} clips, {n_steps} steps/epoch, {epochs} epochs, batch {batch_size}")
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        te = time.time()
        run_loss = 0.0
        for b in range(n_steps):
            sl = perm[b * batch_size:(b + 1) * batch_size]
            idx = torch.from_numpy(sl)
            x = clips_t[idx].to(device, dtype=torch.float32)
            x = x.mul(1.0 / 255.0).sub_(mean).div_(std)
            y = torch.from_numpy(labels[sl]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = crit(logits, y)
            loss.backward()
            opt.step()
            run_loss += loss.item()
        sched.step()
        log(f"    epoch {ep + 1}/{epochs} loss={run_loss / n_steps:.4f} lr={sched.get_last_lr()[0]:.2e} ({time.time() - te:.1f}s)")
    return model


@torch.no_grad()
def extract(store, model, device, batch_size):
    model.eval()
    clips_t = store.clips_torch
    voc = store.video_of_clip
    n = clips_t.shape[0]
    n_videos = len(store.videos)
    mean, std = make_norm(device)
    feat_sum = np.zeros((n_videos, 512), np.float32)
    logit_sum = np.zeros((n_videos, 4), np.float32)
    cnt = np.zeros(n_videos, np.int64)
    for b in range(0, n, batch_size):
        e = min(b + batch_size, n)
        idx = torch.arange(b, e)
        x = clips_t[idx].to(device, dtype=torch.float32)
        x = x.mul(1.0 / 255.0).sub_(mean).div_(std)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = model.forward_features(x)
            lg = model.fc(f)
        f = f.float().cpu().numpy()
        lg = lg.float().cpu().numpy()
        vi = voc[b:e]
        np.add.at(feat_sum, vi, f)
        np.add.at(logit_sum, vi, lg)
        np.add.at(cnt, vi, 1)
    cnt = np.maximum(cnt, 1)
    feats = feat_sum / cnt[:, None]
    logits = logit_sum / cnt[:, None]
    return feats, logits


def fold_metrics(y_true, y_pred):
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3])),
        "per_class_f1": [float(x) for x in f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3])],
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
    }


def aggregate_folds(fold_metrics_list):
    accs = [r["acc"] for r in fold_metrics_list]
    f1s = [r["macro_f1"] for r in fold_metrics_list]
    pcf = np.array([r["per_class_f1"] for r in fold_metrics_list])
    cms = np.array([r["cm"] for r in fold_metrics_list])
    return {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
        "per_class_f1_mean": pcf.mean(0).tolist(),
        "per_class_f1_std": pcf.std(0).tolist(),
        "cm_sum": cms.sum(0).tolist(),
    }


def collect_method(preds_by_fold, truths_by_fold):
    folds = [fold_metrics(t, p) for t, p in zip(truths_by_fold, preds_by_fold)]
    return {"folds": folds, **aggregate_folds(folds)}


def run_xgb_fold(Xtr, ytr, Xte, seed=42, n_jobs=4):
    m = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                      random_state=seed, n_jobs=n_jobs)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--subjects", type=int, default=0, help="0 = all")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=-1, help="-1 = all folds")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--preprocess-only", action="store_true")
    ap.add_argument("--cache-threads", type=int, default=8)
    ap.add_argument("--out-json", default=os.path.join(OUT, "deep_baseline_results.json"))
    ap.add_argument("--fig", default=os.path.join(FIG, "deep_cm.png"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke:
        args.subjects = 3
        args.epochs = 2
        args.folds = 3

    log = Logger(os.path.join(OUT, "deep_baseline.log"))
    log(f"[env] cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    device = get_device()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    t_start = time.time()

    task, hcols = build_task_table(log)

    if args.subjects and args.subjects > 0:
        subj_sorted = sorted(task.subj_id.unique())[:args.subjects]
        task = task[task.subj_id.isin(subj_sorted)].copy()
        log(f"[subset] kept subjects {subj_sorted} -> {len(task)} rows")

    videos = list(zip(task.subject, task.session_id, task.label))
    groups = task.subj_id.values
    y = task.label.values
    Xh = task[hcols].values.astype(np.float32)

    n_subj = len(np.unique(groups))
    n_folds = min(args.folds, n_subj)
    gkf = GroupKFold(n_splits=n_folds)
    splits = list(gkf.split(np.zeros(len(videos)), y, groups))
    log(f"[folds] {n_folds} folds, {n_subj} subjects, {len(videos)} videos")

    if not args.skip_preprocess:
        build_cache(task, CACHE_DIR, args.cache_threads, log)

    if args.preprocess_only:
        log("[preprocess-only] done")
        log.close()
        return

    keep = [i for i, (sub, sid, _l) in enumerate(videos)
            if os.path.exists(cache_path_for(CACHE_DIR, sub, sid))]
    if len(keep) < len(videos):
        log(f"[warn] dropping {len(videos) - len(keep)} videos with missing cache")
    videos = [videos[i] for i in keep]
    y = y[keep]
    groups = groups[keep]
    Xh = Xh[keep]
    if len(keep) < len(task):
        gkf2 = GroupKFold(n_splits=n_folds)
        splits = list(gkf2.split(np.zeros(len(videos)), y, groups))

    fold_range = list(range(n_folds) if args.fold < 0 else [args.fold])

    tsm_preds_by_fold = []
    tsm_truths_by_fold = []
    lf_preds_by_fold = []
    hc_preds_by_fold = []
    truths_by_fold = []
    fold_meta = []
    completed_folds = set()

    # resume: reload already-completed folds (same data -> deterministic splits)
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, "r", encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("n_videos") == len(videos) and prev.get("n_folds") == n_folds:
                tsm_preds_by_fold = [np.array(p) for p in prev.get("tsm_preds_by_fold", [])]
                tsm_truths_by_fold = [np.array(t) for t in prev.get("tsm_truths_by_fold", [])]
                lf_preds_by_fold = [np.array(p) for p in prev.get("lf_preds_by_fold", [])]
                hc_preds_by_fold = [np.array(p) for p in prev.get("hc_preds_by_fold", [])]
                truths_by_fold = [np.array(t) for t in prev.get("truths_by_fold", [])]
                fold_meta = prev.get("fold_meta", [])
                completed_folds = {fm["fold"] for fm in fold_meta}
                log(f"[resume] {len(completed_folds)} folds already done: {sorted(completed_folds)}")
        except Exception as e:
            log(f"[resume] could not load previous results: {e}")
    fold_range = [f for f in fold_range if f not in completed_folds]

    for fi in fold_range:
        tr, te = splits[fi]
        log(f"[fold {fi}] train {len(tr)} / test {len(te)} videos")
        train_videos = [videos[i] for i in tr]
        test_videos = [videos[i] for i in te]

        t0 = time.time()
        store = ClipArrayStore(train_videos, CACHE_DIR, threads=8)
        log(f"    train store {len(store)} clips / {store.total_bytes() / 2**30:.1f} GiB ({time.time() - t0:.1f}s)")

        model = train_tsm(store, device, args.epochs, args.batch_size, log, seed=args.seed)

        train_feats, _ = extract(store, model, device, args.batch_size)
        del store
        gc.collect()

        t0 = time.time()
        tstore = ClipArrayStore(test_videos, CACHE_DIR, threads=8)
        log(f"    test store {len(tstore)} clips / {tstore.total_bytes() / 2**30:.1f} GiB ({time.time() - t0:.1f}s)")
        test_feats, test_logits = extract(tstore, model, device, args.batch_size)
        test_preds = test_logits.argmax(1)
        del tstore
        gc.collect()

        tsm_truths_by_fold.append(y[te])
        tsm_preds_by_fold.append(test_preds)
        truths_by_fold.append(y[te])

        Xtr = np.concatenate([train_feats, Xh[tr]], axis=1)
        Xte = np.concatenate([test_feats, Xh[te]], axis=1)
        lf_pred = run_xgb_fold(Xtr, y[tr], Xte, seed=args.seed, n_jobs=4)
        lf_preds_by_fold.append(lf_pred)

        hc_pred = run_xgb_fold(Xh[tr], y[tr], Xh[te], seed=args.seed, n_jobs=4)
        hc_preds_by_fold.append(hc_pred)

        m = fold_metrics(y[te], test_preds)
        log(f"[fold {fi}] TSM acc={m['acc']:.4f} macroF1={m['macro_f1']:.4f}")
        fold_meta.append({"fold": fi, "n_train": len(tr), "n_test": len(te)})

        del model
        gc.collect()
        torch.cuda.empty_cache()

        _save_results(args.out_json, task, hcols, n_folds, fold_range,
                      tsm_preds_by_fold, tsm_truths_by_fold, lf_preds_by_fold,
                      hc_preds_by_fold, truths_by_fold, fold_meta, t_start)

    tsm = collect_method(tsm_preds_by_fold, tsm_truths_by_fold)
    lf = collect_method(lf_preds_by_fold, truths_by_fold)
    hc = collect_method(hc_preds_by_fold, truths_by_fold)
    log(f"[done folds] TSM acc={tsm['acc_mean']:.4f}+-{tsm['acc_std']:.4f} macroF1={tsm['macro_f1_mean']:.4f}+-{tsm['macro_f1_std']:.4f}")
    log(f"[done folds] LateFusion acc={lf['acc_mean']:.4f}+-{lf['acc_std']:.4f} macroF1={lf['macro_f1_mean']:.4f}+-{lf['macro_f1_std']:.4f}")
    log(f"[done folds] Handcrafted acc={hc['acc_mean']:.4f}+-{hc['acc_std']:.4f} macroF1={hc['macro_f1_mean']:.4f}+-{hc['macro_f1_std']:.4f}")

    _save_results(args.out_json, task, hcols, n_folds, fold_range,
                  tsm_preds_by_fold, tsm_truths_by_fold, lf_preds_by_fold,
                  hc_preds_by_fold, truths_by_fold, fold_meta, t_start)
    _plot_cm(args.fig, tsm, lf, hc)
    log(f"[total] {time.time() - t_start:.1f}s")
    log.close()


def _save_results(path, task, hcols, n_folds, fold_range,
                  tsm_preds_by_fold, tsm_truths_by_fold, lf_preds_by_fold,
                  hc_preds_by_fold, truths_by_fold, fold_meta, t_start):
    report = {
        "n_videos": int(len(task)),
        "n_subjects": int(task.subj_id.nunique()),
        "n_classes": 4,
        "chance": 0.25,
        "class_dist": {int(k): int(v) for k, v in zip(*np.unique(task.label.values, return_counts=True))},
        "n_handcrafted_features": len(hcols),
        "handcrafted_features": hcols,
        "n_folds": n_folds,
        "folds_run": list(fold_range),
        "elapsed_s": time.time() - t_start,
    }
    if tsm_preds_by_fold:
        report["tsm"] = collect_method(tsm_preds_by_fold, tsm_truths_by_fold)
    if lf_preds_by_fold:
        report["late_fusion"] = collect_method(lf_preds_by_fold, truths_by_fold)
    if hc_preds_by_fold:
        report["handcrafted"] = collect_method(hc_preds_by_fold, truths_by_fold)
    report["fold_meta"] = fold_meta
    report["tsm_preds_by_fold"] = [np.asarray(p).tolist() for p in tsm_preds_by_fold]
    report["tsm_truths_by_fold"] = [np.asarray(t).tolist() for t in tsm_truths_by_fold]
    report["lf_preds_by_fold"] = [np.asarray(p).tolist() for p in lf_preds_by_fold]
    report["hc_preds_by_fold"] = [np.asarray(p).tolist() for p in hc_preds_by_fold]
    report["truths_by_fold"] = [np.asarray(t).tolist() for t in truths_by_fold]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _plot_cm(fig_path, tsm, lf, hc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["1-back", "2-back", "3-back", "4-back"]
    methods = [("TSM (deep)", tsm), ("Late fusion", lf), ("Handcrafted", hc)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, m) in zip(axes, methods):
        cm = np.array(m["cm_sum"])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(labels, fontsize=8); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{name}\nacc {m['acc_mean']:.3f} | F1 {m['macro_f1_mean']:.3f}", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Grouped 5-fold confusion matrices (summed over folds)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
