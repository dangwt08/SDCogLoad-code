#!/usr/bin/env python
"""
hrv_ecg_vs_rppg.py — 同步 ECG 与 rPPG(BVP)的心率(HR)与心率变异性(HRV)对比分析。

对两条同步信号采用完全相同的指标定义:
  - 时间域: meanNN, SDNN, RMSSD, SDSD, NN50, pNN50, CV
  - 频域(Lomb-Scargle, 短时仅供参考): LF, HF, LF/HF, TP
  - 非线性: SD1, SD2, SD1/SD2
并做逐跳配对:
  - 配对 NN 间期相关性( Pearson r )
  - Bland-Altman 一致性(偏差 bias、95% 一致性界限 LoA、MAE、RMSE)

用法:
  python hrv_ecg_vs_rppg.py <ecg.csv> <bvp.csv> [--ecg-fs 250] [--video-dur 68.36]
                            [--lag 0.278] [--outdir out]

输出: hrv_comparison.json + nn_series.png + nn_scatter.png + bland_altman.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats as st

import matplotlib
matplotlib.use("Agg")
if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt  # noqa: E402

from hrv_metrics import (  # noqa: E402
    clean_nn, detect_peaks, detect_peaks_refined, frequency_domain,
    poincare, time_domain,
)
from compare_ecg_rppg import (  # noqa: E402
    detect_r_peaks, median_lag, select_ecg_fs,
)

NN_MIN_S, NN_MAX_S = 0.40, 2.00


def metrics_table(nn: np.ndarray) -> dict:
    """统一的 HRV 指标表(输入: 清洗后的 NN 间期,秒)。"""
    td = time_domain(nn)
    fd = frequency_domain(nn)
    pc = poincare(nn)
    return {
        "n_nn": int(len(nn)),
        "mean_nn_ms": td.get("mean_nn_ms"),
        "mean_hr_bpm": td.get("mean_hr_bpm"),
        "sdnn_ms": td.get("sdnn_ms"),
        "rmssd_ms": td.get("rmssd_ms"),
        "sdsd_ms": td.get("sdsd_ms"),
        "nn50": td.get("nn50"),
        "pnn50": td.get("pnn50"),
        "cv": td.get("cv"),
        "lf_ms2": fd.get("lf_ms2"),
        "hf_ms2": fd.get("hf_ms2"),
        "lf_hf": fd.get("lf_hf"),
        "tp_ms2": fd.get("tp_ms2"),
        "sd1_ms": pc.get("sd1_ms"),
        "sd2_ms": pc.get("sd2_ms"),
        "sd1_sd2": pc.get("sd1_sd2"),
    }


def pair_beats(t_r: np.ndarray, t_p: np.ndarray, lag: float,
               max_dt: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """按滞后对齐后配对 ECG R 峰与 rPPG 脉搏峰,返回配对的峰时间。"""
    t_p_al = t_p - lag
    pairs = []
    for tr in t_r:
        j = int(np.argmin(np.abs(t_p_al - tr)))
        if abs(t_p_al[j] - tr) <= max_dt:
            pairs.append((tr, t_p[j]))
    if len(pairs) < 3:
        return np.array([]), np.array([])
    pairs = np.array(sorted(pairs, key=lambda x: x[0]))
    return pairs[:, 0], pairs[:, 1]


def bland_altman(a: np.ndarray, b: np.ndarray) -> dict:
    """Bland-Altman: b - a 的偏差与 95% 一致性界限。"""
    d = b - a
    bias = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    return {
        "bias_s": round(bias, 5),
        "bias_ms": round(bias * 1000, 2),
        "sd_diff_s": round(sd, 5),
        "loa_lo_ms": round((bias - 1.96 * sd) * 1000, 2),
        "loa_hi_ms": round((bias + 1.96 * sd) * 1000, 2),
        "mae_ms": round(float(np.mean(np.abs(d))) * 1000, 2),
        "rmse_ms": round(float(np.sqrt(np.mean(d ** 2))) * 1000, 2),
        "pearson_r": round(float(st.pearsonr(a, b).statistic), 4) if len(a) > 2 else None,
        "n_pairs": int(len(a)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ECG 与 rPPG 的 HR/HRV 对比分析")
    ap.add_argument("ecg", help="ECG CSV(第一列心电)")
    ap.add_argument("bvp", help="BVP CSV(time_s,bvp)")
    ap.add_argument("--ecg-fs", type=float, default=None, help="ECG 采样率(Hz);缺省自动选择")
    ap.add_argument("--video-dur", type=float, default=68.36, help="视频时长(秒)")
    ap.add_argument("--lag", type=float, default=None,
                    help="rPPG 相对 ECG 的滞后(秒);缺省自动估计")
    ap.add_argument("--outdir", default="out_compare")
    args = ap.parse_args()

    if not (os.path.isfile(args.ecg) and os.path.isfile(args.bvp)):
        print("[error] 文件不存在", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)

    # ── 载入与峰检测 ───────────────────────────────────────────────────
    ecg = np.loadtxt(args.ecg, delimiter=",")[:, 0].astype(float)
    d = np.loadtxt(args.bvp, delimiter=",", skiprows=1)
    t_bvp = d[:, 0] - d[0, 0]
    bvp = d[:, 1]
    fs_bvp = len(bvp) / t_bvp[-1] if t_bvp[-1] > 0 else 30.0

    p_peaks = detect_peaks_refined(bvp, fs_bvp)
    t_p = p_peaks / fs_bvp  # 浮点峰位置 / 采样率 = 时间(秒)

    fs_ecg = args.ecg_fs
    if not (fs_ecg and fs_ecg > 0):
        fs_ecg, _ = select_ecg_fs(ecg, t_p)
    r_peaks = detect_r_peaks(ecg, fs_ecg, refine=True)
    t_r = r_peaks / fs_ecg  # 浮点峰位置 / 采样率 = 时间(秒)

    lag = args.lag if args.lag is not None else median_lag(t_r, t_p)[0]

    # ── HRV 指标(各自全段) ─────────────────────────────────────────────
    nn_ecg = clean_nn(np.diff(t_r))
    nn_rppg = clean_nn(np.diff(t_p))
    m_ecg = metrics_table(nn_ecg)
    m_rppg = metrics_table(nn_rppg)

    # ── 逐跳配对对比 ───────────────────────────────────────────────────
    pr, pp = pair_beats(t_r, t_p, lag)
    ba = {}
    if len(pr) > 3:
        nn_e = clean_nn(np.diff(pr))
        nn_b = clean_nn(np.diff(pp))
        n = min(len(nn_e), len(nn_b))
        if n > 2:
            ba = bland_altman(nn_e[:n], nn_b[:n])

    # ── 指标差异表 ─────────────────────────────────────────────────────
    keys = ["mean_nn_ms", "mean_hr_bpm", "sdnn_ms", "rmssd_ms", "sdsd_ms",
            "pnn50", "lf_ms2", "hf_ms2", "lf_hf", "sd1_ms", "sd2_ms"]
    diff_table = {}
    for k in keys:
        a, b = m_ecg.get(k), m_rppg.get(k)
        diff_table[k] = {
            "ecg": a, "rppg": b,
            "diff_rppg_minus_ecg": (b - a) if (a is not None and b is not None) else None,
            "rel_pct": ((b - a) / a * 100) if (a and b is not None) else None,
        }

    report = {
        "ecg": {"fs_hz": round(fs_ecg, 3), "r_peaks": int(len(t_r)),
                "hrv": m_ecg, "nn_clean": nn_ecg.tolist()},
        "rppg": {"fs_hz": round(fs_bvp, 3), "pulse_peaks": int(len(t_p)),
                 "hrv": m_rppg, "nn_clean": nn_rppg.tolist()},
        "lag_rppg_minus_ecg_s": round(lag, 3),
        "metrics_diff": diff_table,
        "bland_altman_paired_nn": ba,
        "caveats": [
            "频域指标(LF/HF)按 HRV 标准需 ≥5min 记录,68s 结果仅供参考",
            "rPPG 峰检测含噪声,短时 RMSSD/SDSD 通常被高估",
        ],
    }
    with open(os.path.join(args.outdir, "hrv_comparison.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ── 打印摘要 ───────────────────────────────────────────────────────
    print("=" * 66)
    print(f"{'metric':<14}{'ECG':>12}{'rPPG':>12}{'diff':>12}{'rel%':>10}")
    print("-" * 66)
    for k in keys:
        row = diff_table[k]
        a, b = row["ecg"], row["rppg"]
        def fmt(x, nd=2):
            return "-" if x is None else f"{x:.{nd}f}"
        rel = "-" if row["rel_pct"] is None else f"{row['rel_pct']:+.1f}"
        print(f"{k:<14}{fmt(a):>12}{fmt(b):>12}{fmt(row['diff_rppg_minus_ecg']):>12}{rel:>10}")
    print("=" * 66)
    print("paired NN (Bland-Altman):", json.dumps(ba, ensure_ascii=False))

    # ── 绘图 ───────────────────────────────────────────────────────────
    # 1) NN 间期序列
    plt.figure(figsize=(14, 4.5))
    plt.plot(np.arange(1, len(nn_ecg) + 1), nn_ecg * 1000, "o-", ms=3,
             color="#444444", label="ECG NN")
    plt.plot(np.arange(1, len(nn_rppg) + 1), nn_rppg * 1000, "s-", ms=3,
             color="#1f77b4", alpha=0.8, label="rPPG NN")
    plt.xlabel("beat #"), plt.ylabel("NN interval (ms)")
    plt.title("NN interval series: ECG vs rPPG")
    plt.legend(), plt.grid(alpha=0.3), plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "nn_series.png"), dpi=150)
    plt.close()

    # 2) 配对 NN 散点
    if len(pr) > 3 and ba.get("n_pairs"):
        nn_e = clean_nn(np.diff(pr))
        nn_b = clean_nn(np.diff(pp))
        lo = min(nn_e.min(), nn_b.min()) * 1000
        hi = max(nn_e.max(), nn_b.max()) * 1000
        plt.figure(figsize=(6.5, 6.5))
        plt.plot(nn_e * 1000, nn_b * 1000, "o", ms=5, alpha=0.7, color="#2ca02c")
        plt.plot([lo, hi], [lo, hi], "--", color="gray")
        plt.xlabel("ECG NN (ms)"), plt.ylabel("rPPG NN (ms)")
        plt.title(f"Paired NN intervals (n={ba['n_pairs']}, r={ba['pearson_r']})")
        plt.axis("equal"), plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "nn_scatter.png"), dpi=150)
        plt.close()

        # 3) Bland-Altman
        dms = (nn_b - nn_e) * 1000
        mms = (nn_e + nn_b) / 2 * 1000
        bias, sd = ba["bias_ms"], ba["sd_diff_s"] * 1000
        plt.figure(figsize=(9, 5.5))
        plt.scatter(mms, dms, s=25, alpha=0.7, color="#d62728")
        plt.axhline(bias, color="#444444", ls="-", label=f"bias {bias:+.1f} ms")
        plt.axhline(bias + 1.96 * sd, color="#444444", ls="--",
                    label=f"LoA {bias - 1.96 * sd:+.1f} ~ {bias + 1.96 * sd:+.1f} ms")
        plt.axhline(bias - 1.96 * sd, color="#444444", ls="--")
        plt.xlabel("mean NN (ECG, rPPG) (ms)"), plt.ylabel("rPPG - ECG (ms)")
        plt.title(f"Bland-Altman of paired NN intervals (n={ba['n_pairs']})")
        plt.legend(), plt.grid(alpha=0.3), plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "bland_altman.png"), dpi=150)
        plt.close()

    print("[done] 报告:", os.path.join(args.outdir, "hrv_comparison.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
