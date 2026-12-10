#!/usr/bin/env python
"""
build_multimodal_table.py — 将 rPPG(HR/HRV)、MediaPipe 面部特征、OpenFace AU
三路模态按时间窗(默认 10s,步长 5s)聚合为统一特征表,用于认知状态判别建模。

用法:
  python build_multimodal_table.py --bvp out_sub1_v2/bvp_signal.csv \
      --face out_faces/face_features.csv \
      --au out_openface/1-1-1R_video.csv \
      --outdir out_multimodal [--window 10] [--stride 5]

输出:
  multimodal_features.csv    窗口特征表(每行一个时间窗)
  multimodal_features.json   窗口数/列说明/特征间相关矩阵(探索性)
  feature_correlation.png    关键特征相关热图
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import signal as ss

import matplotlib
matplotlib.use("Agg")
if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt  # noqa: E402

from hrv_metrics import (  # noqa: E402
    bandpass, clean_nn, detect_peaks_refined, fft_hr,
)
from scipy.ndimage import median_filter  # noqa: E402

KEY_BLENDSHAPES = ["browDownLeft", "browDownRight", "browInnerUp",
                   "mouthSmileLeft", "mouthSmileRight", "mouthOpen",
                   "eyeSquintLeft", "eyeSquintRight", "mouthPressLeft",
                   "mouthPressRight"]
KEY_AUS = ["AU04", "AU06", "AU07", "AU12", "AU14", "AU15", "AU17",
           "AU23", "AU25", "AU26", "AU45"]
EAR_BLINK_THRESHOLD = 0.21


def breathing_rate(bvp: np.ndarray, fs: float) -> float | None:
    """由 BVP 包络估计呼吸率(bpm)。带通 0.1–0.5Hz + Hilbert 包络 + 主峰。"""
    if len(bvp) < int(fs * 4):
        return None
    try:
        x = bandpass(bvp, fs, 0.1, 0.5)
        env = np.abs(ss.hilbert(x))
        env = env - env.mean()
        f, pxx = ss.welch(env, fs=fs, nperseg=min(len(env), int(2 * fs)), nfft=1024)
        m = (f >= 0.1) & (f <= 0.6)
        if not m.any():
            return None
        return float(f[m][np.argmax(pxx[m])] * 60.0)
    except Exception:
        return None


def window_rppg(bvp_t, bvp_v, t0, t1):
    """窗口内 rPPG 特征。"""
    m = (bvp_t >= t0) & (bvp_t < t1)
    x = bvp_v[m]
    if len(x) < max(30, 3 * 30):  # 至少 3s 信号
        return {}
    fs = len(x) / (t1 - t0)
    hr_fft = fft_hr(x, fs)
    peaks = detect_peaks_refined(x, fs)
    nn = clean_nn(np.diff(peaks) / fs)
    out = {"hr_fft_bpm": hr_fft}
    if len(nn) >= 3:
        out.update({
            "hr_peak_bpm": 60.0 / np.median(nn),
            "hr_peak_std_bpm": float(np.std(60.0 / nn, ddof=1)),
            "sdnn_ms": float(np.std(nn, ddof=1) * 1000),
            "rmssd_ms": float(np.sqrt(np.mean(np.diff(nn) ** 2)) * 1000),
            "pnn50": float(np.mean(np.abs(np.diff(nn)) > 0.05) * 100),
        })
    else:
        out.update({"hr_peak_bpm": None, "hr_peak_std_bpm": None,
                    "sdnn_ms": None, "rmssd_ms": None, "pnn50": None})
    out["breathing_bpm"] = breathing_rate(x, fs)
    return out


def window_face(rows, t0, t1, blink_closed):
    """窗口内 MediaPipe 面部特征。"""
    sel = [r for r in rows if t0 <= r["t"] < t1]
    if len(sel) < 5:
        return {}
    t = np.array([r["t"] for r in sel])
    ear = np.nanmean(np.vstack([np.array([r["ear_left"] for r in sel], float),
                                np.array([r["ear_right"] for r in sel], float)]), axis=0)
    valid = np.isfinite(ear)
    if not valid.any():
        return {}
    closed = blink_closed[sel[0]["idx"]:sel[-1]["idx"] + 1] if blink_closed is not None else None
    ear_s = np.nanmean(ear[valid])
    blink_events = 0
    perclos = np.nan
    if closed is not None and len(closed):
        perclos = float(np.mean(closed)) * 100.0
        blink_events = int(np.sum(np.diff(np.concatenate([[0], closed])) == 1))
    dur = t[-1] - t[0] if len(t) > 1 else 0
    blink_rate = blink_events / (dur / 60.0) if dur > 0 else np.nan
    out = {
        "blink_rate_per_min": round(blink_rate, 2) if np.isfinite(blink_rate) else None,
        "perclos_pct": round(perclos, 2) if np.isfinite(perclos) else None,
        "ear_mean": round(ear_s, 4),
    }
    # 头部运动 RMS
    if "roll" in sel[0]:
        ang = np.array([[r["roll"], r["pitch"], r["yaw"]] for r in sel])
        dt = np.diff(t)
        dt = np.where(dt > 0, dt, np.nan)
        vel = np.abs(np.diff(ang, axis=0)) / dt[:, None]
        out["head_motion_rms_deg_s"] = round(float(np.nanmean(
            np.sqrt(np.nansum(vel ** 2, axis=1)))), 3)
    # 关键混合形态系数
    for k in KEY_BLENDSHAPES:
        vals = np.array([r.get(k, 0.0) for r in sel], float)
        out[k + "_mean"] = round(float(vals.mean()), 4)
        out[k + "_std"] = round(float(vals.std()), 4)
    return out


def window_au(rows, t0, t1):
    """窗口内 OpenFace AU 特征。"""
    sel = [r for r in rows if t0 <= r["t"] < t1]
    if len(sel) < 5:
        return {}
    out = {}
    for a in KEY_AUS:
        v = np.array([r.get("au_" + a + "_r", np.nan) for r in sel], float)
        p = np.array([r.get("au_" + a + "_c", 0.0) for r in sel], float)
        v = v[np.isfinite(v)]
        if len(v):
            out[a + "_mean"] = round(float(v.mean()), 4)
            out[a + "_std"] = round(float(v.std()), 4)
            out[a + "_pres"] = round(float(p.mean()) * 100, 2)
        else:
            out[a + "_mean"] = out[a + "_std"] = out[a + "_pres"] = None
    return out


def window_behavior(trials, t0, t1):
    """窗口内行为绩效特征(N-back 试次聚合)。

    RT 单位 ms;正误: -1=漏, 0=错, 1=对, 空=非目标正确无反应。
    正确率 = (正确反应 + 正确无反应) / 窗口内试次数。
    """
    sel = [t for t in trials if t0 * 1000 <= t["time_ms"] < t1 * 1000]
    if not sel:
        return {"n_trials": 0, "mean_rt_ms": None, "rt_sd_ms": None,
                "rt_cv": None, "accuracy_pct": None, "n_miss": 0,
                "n_wrong": 0}
    rts = np.array([t["rt_ms"] for t in sel if t["rt_ms"] is not None], float)
    n = len(sel)
    hit = sum(1 for t in sel if t["resp"] == "1")
    miss = sum(1 for t in sel if t["resp"] == "-1")
    wrong = sum(1 for t in sel if t["resp"] == "0")
    correct_noresp = sum(1 for t in sel if t["resp"] == "")
    return {
        "n_trials": n,
        "mean_rt_ms": round(float(rts.mean()), 1) if len(rts) else None,
        "rt_sd_ms": round(float(rts.std(ddof=1)), 1) if len(rts) > 1 else None,
        "rt_cv": round(float(rts.std(ddof=1) / rts.mean()), 4) if len(rts) > 1 else None,
        "accuracy_pct": round((hit + correct_noresp) / n * 100, 2) if n else None,
        "n_miss": miss,
        "n_wrong": wrong,
    }


def load_behavior(path: str) -> list[dict]:
    """解析 T.txt 行为日志,返回试次列表(time_ms/rt_ms/resp)。"""
    from parse_behavior_log import parse_log
    return parse_log(path)["trials"]


def window_pupil(rows, t0, t1):
    """窗口内注视特征(瞳孔直径无绝对标定且对比度不足,不纳入特征表)。"""
    sel = [r for r in rows if t0 <= r["t"] < t1]
    if len(sel) < 5:
        return {}
    out = {}
    for tag in ["L", "R"]:
        for ax_ in ["x", "y"]:
            v = np.array([r.get(f"gaze_{ax_}_{tag}") for r in sel], float)
            v = v[np.isfinite(v)]
            if len(v):
                out[f"gaze_{ax_}_{tag}_mean"] = round(float(v.mean()), 4)
                out[f"gaze_{ax_}_{tag}_std"] = round(float(v.std()), 4)
            else:
                out[f"gaze_{ax_}_{tag}_mean"] = out[f"gaze_{ax_}_{tag}_std"] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="多模态特征表生成")
    ap.add_argument("--bvp", required=True, help="bvp_signal.csv")
    ap.add_argument("--face", required=True, help="face_features.csv")
    ap.add_argument("--au", required=True, help="OpenFace CSV")
    ap.add_argument("--pupil", default=None, help="pupil_features.csv(可选,加注视特征)")
    ap.add_argument("--behavior", default=None, help="T.txt 行为日志(可选,加 RT/正确率)")
    ap.add_argument("--condition", default="", choices=["", "rest", "task"],
                    help="条件标签: rest=静息基线 / task=任务")
    ap.add_argument("--whole", action="store_true",
                    help="整段聚合:每段视频只生成一行指标(不分时间窗)")
    ap.add_argument("--outdir", default="out_multimodal")
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--stride", type=float, default=5.0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # ── 载入 BVP ────────────────────────────────────────────────────────
    bvp = np.loadtxt(args.bvp, delimiter=",", skiprows=1)
    bvp_t, bvp_v = bvp[:, 0], bvp[:, 1]

    # ── 载入 MediaPipe 面部 ─────────────────────────────────────────────
    face_rows = []
    with open(args.face, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            face_rows.append({"t": float(r["t_s"]),
                              "idx": len(face_rows),
                              "ear_left": float(r["ear_left"]) if r["ear_left"] else np.nan,
                              "ear_right": float(r["ear_right"]) if r["ear_right"] else np.nan,
                              "mar": float(r["mar"]) if r["mar"] else np.nan,
                              "roll": float(r["roll"]) if r.get("roll") else np.nan,
                              "pitch": float(r["pitch"]) if r.get("pitch") else np.nan,
                              "yaw": float(r["yaw"]) if r.get("yaw") else np.nan,
                              **{k: float(r[k]) if r.get(k) else 0.0
                                 for k in KEY_BLENDSHAPES}})
    # 眨眼闭合标记(双侧 EAR 中值滤波)
    ear_l = np.array([r["ear_left"] for r in face_rows], float)
    ear_r = np.array([r["ear_right"] for r in face_rows], float)
    ear_mean = np.nanmean(np.vstack([ear_l, ear_r]), axis=0)
    valid = np.isfinite(ear_mean)
    blink_closed = None
    if valid.any():
        blink_closed = np.zeros(len(face_rows), bool)
        blink_closed[valid] = median_filter(ear_mean[valid], size=5) < EAR_BLINK_THRESHOLD

    # ── 载入 OpenFace AU ────────────────────────────────────────────────
    au_rows = []
    with open(args.au, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {"t": float(r[" timestamp"])}
            for a in KEY_AUS:
                row["au_" + a + "_r"] = r.get(f" {a}_r")
                row["au_" + a + "_c"] = r.get(f" {a}_c", "0")
            au_rows.append(row)

    # ── 载入瞳孔/注视(可选) ─────────────────────────────────────────────
    pupil_rows = []
    if args.pupil and os.path.isfile(args.pupil):
        with open(args.pupil, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                def _f(key):
                    v = r.get(key)
                    try:
                        return float(v) if v not in (None, "") else np.nan
                    except (TypeError, ValueError):
                        return np.nan
                pupil_rows.append({"t": float(r["t_s"]),
                                   "valid_L": r.get("valid_L", "0"),
                                   "valid_R": r.get("valid_R", "0"),
                                   "gaze_x_L": _f("gaze_x_L"),
                                   "gaze_y_L": _f("gaze_y_L"),
                                   "gaze_x_R": _f("gaze_x_R"),
                                   "gaze_y_R": _f("gaze_y_R")})

    # ── 载入行为日志(可选) ─────────────────────────────────────────────
    behavior_trials = []
    if args.behavior and os.path.isfile(args.behavior):
        behavior_trials = load_behavior(args.behavior)
        print(f"      behavior: {len(behavior_trials)} trials")

    # ── 滑窗聚合(默认)或整段单行(--whole) ─────────────────────────────
    t_end = max(bvp_t[-1], face_rows[-1]["t"], au_rows[-1]["t"])
    if args.whole:
        # 每段视频只生成一组数据,不分时间窗
        starts = np.array([0.0])
        win_len = t_end + 1e-6
    else:
        starts = np.arange(0, t_end - args.window + 1e-9, args.stride)
        # 追加末尾不足整窗但 >= 半窗的段
        if t_end - starts[-1] >= args.window * 0.5:
            starts = np.append(starts, t_end - args.window)
        starts = np.unique(np.round(starts, 3))
        win_len = args.window

    header = None
    table = []
    for t0 in starts:
        t1 = t0 + win_len
        f = {"window_id": int(len(table)), "t_start_s": round(t0, 2),
             "t_end_s": round(t1, 2), "condition": args.condition}
        f.update(window_rppg(bvp_t, bvp_v, t0, t1))
        f.update(window_face(face_rows, t0, t1, blink_closed))
        f.update(window_au(au_rows, t0, t1))
        if pupil_rows:
            f.update(window_pupil(pupil_rows, t0, t1))
        # 行为列始终存在(无任务/静息时 n_trials=0,其余为空),保证跨 session 列结构一致
        f.update(window_behavior(behavior_trials, t0, t1))
        table.append(f)
        if header is None:
            header = list(f.keys())

    csv_path = os.path.join(args.outdir, "multimodal_features.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(table)

    # ── 相关性(探索性) ─────────────────────────────────────────────────
    num_keys = [k for k in header if k not in ("window_id", "t_start_s",
                                               "t_end_s", "condition")]
    mat = np.full((len(table), len(num_keys)), np.nan)
    for i, r in enumerate(table):
        for j, k in enumerate(num_keys):
            v = r.get(k)
            try:
                mat[i, j] = float(v)
            except (TypeError, ValueError):
                mat[i, j] = np.nan
    corr = {}
    for i, ki in enumerate(num_keys):
        for j in range(i + 1, len(num_keys)):
            kj = num_keys[j]
            a, b = mat[:, i], mat[:, j]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 6:
                r_ = np.corrcoef(a[m], b[m])[0, 1]
                if np.isfinite(r_):
                    corr[f"{ki}~{kj}"] = round(float(r_), 3)
    top = sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:12]

    summary = {
        "mode": "whole" if args.whole else "window",
        "window_s": args.window, "stride_s": args.stride, "n_windows": len(table),
        "columns": num_keys,
        "top_correlations": [{"pair": k, "r": v} for k, v in top],
    }
    with open(os.path.join(args.outdir, "multimodal_features.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if len(table) < 3:
        print(f"rows={len(table)}  columns={len(header)}")
        print("[info] 行数不足,跳过相关分析与热图")
        print("[done] CSV:", csv_path)
        return 0

    print(f"windows={len(table)}  columns={len(header)}")
    print("top correlations:")
    for k, v in top:
        print(f"   {k}: r={v:+.3f}")

    # ── 相关热图(关键特征) ─────────────────────────────────────────────
    show_keys = ["hr_fft_bpm", "sdnn_ms", "rmssd_ms", "breathing_bpm",
                 "blink_rate_per_min", "perclos_pct", "head_motion_rms_deg_s",
                 "browDownLeft_mean", "mouthSmileLeft_mean",
                 "AU04_mean", "AU12_mean", "AU23_mean", "AU45_mean"]
    idx = [num_keys.index(k) for k in show_keys if k in num_keys]
    sub = mat[:, idx]
    labels = [num_keys[i] for i in idx]
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.ma.masked_invalid(sub), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = sub[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Window-feature correlations (n={len(table)} windows)")
    plt.colorbar(im, shrink=0.8)
    plt.tight_layout()
    png = os.path.join(args.outdir, "feature_correlation.png")
    plt.savefig(png, dpi=150)
    plt.close()
    print("[done] CSV:", csv_path)
    print("[done] JSON:", os.path.join(args.outdir, "multimodal_features.json"))
    print("[done] plot:", png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
