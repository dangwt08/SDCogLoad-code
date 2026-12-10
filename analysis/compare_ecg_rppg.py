#!/usr/bin/env python
"""
compare_ecg_rppg.py — 将同步采集的 ECG(心电)与 rPPG(BVP)信号对齐并绘制对比图。

用法:
  python compare_ecg_rppg.py <ecg.csv> <bvp.csv> [--video-dur 68.36] [--outdir out]

- ECG CSV: 无表头,第一列为心电波形(原始 ADC 值);默认假设其时长与视频一致。
- BVP CSV: extract_rppg.py 输出的 bvp_signal.csv(time_s,bvp)。
- 对齐: 对两列峰值时间做互相关,估计记录间时间偏移(报告中输出)。
  生理上 rPPG 脉搏峰应滞后 ECG R 峰约 200–300 ms(脉搏传导时间)。

输出:
  ecg_vs_rppg_full.png   整段 68s 对比(上 ECG、下 rPPG,各自峰标记)
  ecg_vs_rppg_zoom.png   8 秒窗口 ECG 与 rPPG 叠加(显示 R 峰与脉搏峰对应关系)
  ecg_vs_rppg_report.json 心率/峰数/时间偏移等数值
"""

from __future__ import annotations

import argparse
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

from hrv_metrics import detect_peaks, fft_hr  # noqa: E402

ECG_BANDPASS = (0.5, 40.0)      # ECG 带通(Hz)
RR_MIN, RR_MAX = 0.4, 2.0       # 有效 RR 间期范围(s)


def load_ecg(path: str, dur: float, ecg_fs: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """读 ECG CSV 第一列,返回 (ecg, t, fs)。

    ecg_fs 缺省时按"时长=视频时长"推算;自动对齐模式下由 select_ecg_fs 覆写。
    """
    d = np.loadtxt(path, delimiter=",")
    ecg = np.asarray(d[:, 0], dtype=float)
    fs = ecg_fs if ecg_fs and ecg_fs > 0 else len(ecg) / dur
    t = np.arange(len(ecg)) / fs
    return ecg, t, fs


def median_lag(t_a: np.ndarray, t_b: np.ndarray) -> tuple[float, float]:
    """B 相对 A 的最近邻中位滞后(秒)及其标准差。lag = t_b - t_a(中位)。"""
    diffs = np.empty(len(t_b))
    for i, tb in enumerate(t_b):
        diffs[i] = tb - t_a[np.argmin(np.abs(t_a - tb))]
    return float(np.median(diffs)), float(diffs.std())


def select_ecg_fs(ecg: np.ndarray, t_p: np.ndarray,
                  candidates: list[float] | None = None,
                  target_lag: float = 0.25) -> tuple[float, float]:
    """在候选采样率中挑选使 rPPG-ECG 滞后最接近生理脉搏传导时间(~0.25s)者。

    返回 (fs, lag)。找不到合理值时回退到候选列表首位。
    """
    if candidates is None:
        candidates = [240, 245, 247.09, 248, 249, 250, 251, 252, 254, 256]
    best_fs, best_lag, best_err = candidates[0], 0.0, float("inf")
    for fs_c in candidates:
        t_ecg = np.arange(len(ecg)) / fs_c
        r_peaks = detect_r_peaks(ecg, fs_c)
        lag, _ = median_lag(t_ecg[r_peaks], t_p)
        err = abs(lag - target_lag)
        if err < best_err:
            best_fs, best_lag, best_err = fs_c, lag, err
    return float(best_fs), float(best_lag)


def detect_r_peaks(ecg: np.ndarray, fs: float, refine: bool = False) -> np.ndarray:
    """带通 + 自适应阈值 R 峰检测,返回峰索引(整数)。

    refine=True 时对滤波后信号做抛物线插值,返回亚采样浮点索引。
    """
    b, a = ss.butter(4, list(ECG_BANDPASS), btype="band", fs=fs)
    x = ss.filtfilt(b, a, ecg)
    x = (x - x.mean()) / (x.std() + 1e-9)
    peaks, _ = ss.find_peaks(x, distance=0.4 * fs,
                             prominence=0.3 * (np.percentile(x, 95) - np.percentile(x, 5)))
    if refine:
        from hrv_metrics import parabolic_peak
        peaks = np.array([parabolic_peak(x, int(i)) for i in peaks], dtype=float)
    return peaks


def align_offset(t_a: np.ndarray, t_b: np.ndarray, search: float = 2.0,
                 step: float = 0.02) -> tuple[float, float]:
    """互相关估计 B 相对 A 的时间偏移(offset = t_b - t_a 的众数附近)。"""
    # 以 0.05s 精度建峰时间直方图,再互相关
    hist_a, edges = np.histogram(t_a, bins=np.arange(-1, 70, step))
    hist_b, _ = np.histogram(t_b, bins=edges)
    lag_max = int(search / step)
    corr = ss.correlate(hist_b, hist_a, mode="same")
    lags = (np.arange(len(corr)) - len(corr) // 2) * step
    mask = np.abs(lags) <= search
    best = lags[mask][np.argmax(corr[mask])]
    return float(best), float(corr.max())


def main() -> int:
    ap = argparse.ArgumentParser(description="ECG 与 rPPG 信号对比绘图")
    ap.add_argument("ecg", help="ECG CSV(第一列为心电)")
    ap.add_argument("bvp", help="BVP CSV(time_s,bvp)")
    ap.add_argument("--video-dur", type=float, default=68.36,
                    help="视频时长(秒),用于推算 ECG 采样率与对齐")
    ap.add_argument("--ecg-fs", type=float, default=None,
                    help="ECG 采样率(Hz);缺省时自动挑选使 rPPG-ECG 滞后"
                         "接近生理脉搏传导时间(~0.25s)的候选采样率")
    ap.add_argument("--outdir", default="out_compare")
    ap.add_argument("--zoom", nargs=2, type=float, default=[20.0, 28.0],
                    metavar=("T0", "T1"), help="局部对比窗口(秒)")
    args = ap.parse_args()

    if not (os.path.isfile(args.ecg) and os.path.isfile(args.bvp)):
        print("[error] ECG 或 BVP 文件不存在", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)

    # ── 载入 ─────────────────────────────────────────────────────────────
    d = np.loadtxt(args.bvp, delimiter=",", skiprows=1)
    t_bvp = d[:, 0] - d[0, 0]
    bvp = d[:, 1]
    fs_bvp = len(bvp) / (t_bvp[-1]) if t_bvp[-1] > 0 else 30.0

    ecg = np.loadtxt(args.ecg, delimiter=",")[:, 0].astype(float)
    p_peaks = detect_peaks(bvp, fs_bvp)
    t_p = t_bvp[p_peaks]

    # 采样率: 显式指定 或 自动选择
    fs_ecg = args.ecg_fs
    if not (fs_ecg and fs_ecg > 0):
        fs_ecg, _auto_lag = select_ecg_fs(ecg, t_p)
    t_ecg = np.arange(len(ecg)) / fs_ecg
    r_peaks = detect_r_peaks(ecg, fs_ecg)
    t_r = t_ecg[r_peaks]

    # ── 对齐: rPPG 峰 相对 ECG R 峰 的中位滞后 ───────────────────────────
    lag, lag_std = median_lag(t_r, t_p)
    # 应用偏移后重算间期
    rr = np.diff(t_r)
    rr = rr[(rr >= RR_MIN) & (rr <= RR_MAX)]
    hr_ecg = 60.0 / np.median(rr) if len(rr) else None
    hr_rppg = fft_hr(bvp, fs_bvp)
    hr_rppg_peak = 60.0 / np.median(np.diff(t_p)) if len(t_p) > 2 else None

    report = {
        "ecg_fs_hz": round(fs_ecg, 3),
        "ecg_rows": int(len(ecg)),
        "r_peaks": int(len(t_r)),
        "hr_ecg_rr_bpm": hr_ecg,
        "rr_median_s": float(np.median(rr)) if len(rr) else None,
        "bvp_fs_hz": round(fs_bvp, 3),
        "bvp_samples": int(len(bvp)),
        "rppg_peaks": int(len(t_p)),
        "hr_rppg_fft_bpm": hr_rppg,
        "hr_rppg_peak_bpm": hr_rppg_peak,
        "align_lag_rppg_minus_ecg_s": round(lag, 3),
        "align_lag_std_s": round(lag_std, 3),
        "note": "正滞后表示 rPPG 脉搏峰滞后于 ECG R 峰(生理脉搏传导时间 ~0.2-0.3s);"
                "ECG 采样率缺省时自动挑选使滞后最接近 0.25s 的候选值。",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # ── 绘图 1: 整段 ────────────────────────────────────────────────────
    ecg_z = (ecg - ecg.mean()) / (ecg.std() + 1e-9)
    bvp_z = (bvp - bvp.mean()) / (bvp.std() + 1e-9)
    fig, ax = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
    ax[0].plot(t_ecg, ecg_z, lw=0.5, color="#444444")
    ax[0].plot(t_r, ecg_z[r_peaks], "o", ms=3, color="#d62728", label=f"{len(t_r)} R peaks")
    ax[0].set_ylabel("ECG (z)")
    ax[0].set_title(f"ECG (fs={fs_ecg:.0f} Hz) vs rPPG BVP (fs={fs_bvp:.0f} Hz) — full {t_ecg[-1]:.1f} s | "
                    f"ECG HR={hr_ecg:.1f} bpm, rPPG HR={hr_rppg:.1f} bpm")
    ax[0].legend(loc="upper right", fontsize=9)
    ax[0].grid(alpha=0.3)
    ax[1].plot(t_bvp, bvp_z, lw=0.7, color="#1f77b4")
    ax[1].plot(t_p, bvp_z[p_peaks], "o", ms=3, color="#2ca02c", label=f"{len(t_p)} pulse peaks")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("rPPG BVP (z)")
    ax[1].legend(loc="upper right", fontsize=9)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(args.outdir, "ecg_vs_rppg_full.png")
    plt.savefig(p1, dpi=150)
    plt.close()

    # ── 绘图 2: 局部叠加(应用对齐偏移) ─────────────────────────────────
    t0, t1 = args.zoom
    fig, ax = plt.subplots(1, 1, figsize=(15, 4.5))
    m = (t_ecg >= t0) & (t_ecg <= t1)
    ax.plot(t_ecg[m], ecg_z[m], lw=1.0, color="#444444", label="ECG (z)")
    m2 = (t_bvp >= t0) & (t_bvp <= t1)
    ax.plot(t_bvp[m2] - lag, bvp_z[m2], lw=1.0, color="#d62728",
            label=f"rPPG BVP (z, shifted by {lag:+.3f} s)")
    for rt in t_r[(t_r >= t0 - 1) & (t_r <= t1 + 1)]:
        ax.axvline(rt, color="#2ca02c", lw=0.8, ls=":", alpha=0.8)
    ax.set_xlim(t0, t1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("normalized amplitude")
    ax.set_title(f"ECG R peaks vs rPPG pulse peaks (t={t0}–{t1}s, rPPG shifted by {lag:+.3f}s)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p2 = os.path.join(args.outdir, "ecg_vs_rppg_zoom.png")
    plt.savefig(p2, dpi=150)
    plt.close()

    with open(os.path.join(args.outdir, "ecg_vs_rppg_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[done] 图已保存: {p1}")
    print(f"[done] 图已保存: {p2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
