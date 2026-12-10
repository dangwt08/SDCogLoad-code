#!/usr/bin/env python
"""
ecg_validate.py — rPPG 特征表与同步 ECG 的对比验证。

对特征主表 each session:
  1) 读 E:\已完成实验数据\已上传网盘\{sub}\{session}_ECG.csv (7通道,250Hz,无表头)
  2) 每通道 R 峰检测(带通0.5-40Hz + find_peaks), 选 NN 间期最"生理合理"的通道
  3) 计算 HR=60/median(NN), SDNN, RMSSD
  4) 与特征表的 hr_fft_bpm/hr_peak_bpm/sdnn_ms/rmssd_ms 对比
输出:
  out/ecg_validation.csv        逐 session 明细
  out/ecg_validation_summary.json  总体指标(分 rest/task): MAE/RMSE/r/Bland-Altman/覆盖率
  out/figs/ba_hr.png, ba_rmssd.png, scatter_hr.png
用法:
  python ecg_validate.py [--subs sub1,sub2] [--limit N] [--outdir out]
"""
from __future__ import annotations

import argparse, csv, json, os, sys, time
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)
TABLE = os.path.join(PROJ, "batch_out", "all_sessions_features_all.csv")
ECG_ROOT = "E:/已完成实验数据/已上传网盘"
FS = 250.0

def bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="bandpass")
    return filtfilt(b, a, x)

def detect_peaks_ecg(x, fs=FS):
    """返回 NN 间期数组(s)与峰位置；质量差返回空。"""
    if len(x) < fs * 8:
        return np.array([]), np.array([])
    y = bandpass(x, fs)
    # 自适应阈值: 2s 滑动窗口内 99 分位幅度的 45%
    win = int(fs * 2)
    am = np.abs(y)
    thr = np.array([np.nanpercentile(am[max(0, i - win):i + win], 99) * 0.45
                    for i in range(0, len(y), win)])
    thr_full = np.repeat(thr, win)[:len(y)]
    thr_full = np.maximum(thr_full, np.nanpercentile(am, 95) * 0.3)
    pk, _ = find_peaks(y, height=thr_full, distance=int(0.28 * fs))
    if len(pk) < 4:
        return np.array([]), np.array([])
    nn = np.diff(pk) / fs
    m = (nn >= 0.32) & (nn <= 1.5)   # 40-187 bpm
    return nn[m], pk[np.concatenate([[True], m])]

def analyze_channels(mat, fs=FS):
    """逐通道 R 峰检测。
    HR: 用 NN 标准差最小(检出最干净)的通道。
    HRV: 用所有合格通道 SDNN/RMSSD 的中位数(对通道选择稳健)。
    返回 (ch, nn, pk, sdnn, rmssd, n_ch)"""
    cands = []
    for c in range(mat.shape[1]):
        x = mat[:, c].astype(float)
        if np.all(~np.isfinite(x)):
            continue
        nn, pk = detect_peaks_ecg(x, fs)
        if len(nn) < 8:
            continue
        sdnn = float(np.std(nn, ddof=1) * 1000)
        rmssd = float(np.sqrt(np.mean(np.diff(nn) ** 2)) * 1000)
        cands.append((c, nn, pk, sdnn, rmssd, np.std(nn, ddof=1)))
    if not cands:
        return None, None, None, np.nan, np.nan, 0
    # HR: 最稳定通道
    best = min(cands, key=lambda t: t[5])
    ch, nn, pk = best[0], best[1], best[2]
    # HRV: 各通道中位数
    sdnn_med = float(np.median([t[3] for t in cands]))
    rmssd_med = float(np.median([t[4] for t in cands]))
    return ch, nn, pk, sdnn_med, rmssd_med, len(cands)

def load_ecg(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                vals = [float(v) for v in line.split(",")]
            except ValueError:
                continue
            rows.append(vals)
    if not rows:
        return None
    mat = np.array(rows, float)
    return mat

def hrv_from_nn(nn):
    hr = 60.0 / np.median(nn)
    sdnn = float(np.std(nn, ddof=1) * 1000) if len(nn) > 1 else np.nan
    rmssd = float(np.sqrt(np.mean(np.diff(nn) ** 2)) * 1000) if len(nn) > 1 else np.nan
    return hr, sdnn, rmssd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", default="", help="逗号分隔被试列表, 空=全部")
    ap.add_argument("--limit", type=int, default=0, help="最多处理行数(调试)")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "out"))
    args = ap.parse_args()

    outdir = args.outdir
    figdir = os.path.join(outdir, "figs")
    os.makedirs(figdir, exist_ok=True)

    want = {s.strip() for s in args.subs.split(",") if s.strip()}
    rows = []
    with open(TABLE, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            if want and r["subject"] not in want:
                continue
            rows.append(r)
            if args.limit and len(rows) >= args.limit:
                break
    print(f"[load] {len(rows)} rows from feature table", flush=True)

    out_rows, missing = [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        sub, sid = r["subject"], r["session_id"]
        ecg_path = os.path.join(ECG_ROOT, sub, f"{sid}_ECG.csv")
        rec = {
            "subject": sub, "session_id": sid, "condition": r["condition"],
            "hr_fft": r["hr_fft_bpm"], "hr_peak": r["hr_peak_bpm"],
            "hr_peak_std": r["hr_peak_std_bpm"],
            "sdnn": r["sdnn_ms"], "rmssd": r["rmssd_ms"],
            "ecg_found": 0, "ch": "", "n_nn": 0, "n_ch": 0,
            "hr_ecg": "", "sdnn_ecg": "", "rmssd_ecg": "", "hr_std_ecg": "",
        }
        if not os.path.isfile(ecg_path):
            missing.append(f"{sub}/{sid}")
            out_rows.append(rec)
            continue
        mat = load_ecg(ecg_path)
        if mat is None or mat.shape[0] < FS * 8 or mat.shape[1] < 1:
            out_rows.append(rec)
            continue
        ch, nn, pk, sdnn_med, rmssd_med, n_ch = analyze_channels(mat)
        rec["ecg_found"] = 1
        if ch is not None and len(nn) >= 8:
            hr, _, _ = hrv_from_nn(nn)
            hr_std = float(np.std(60.0 / nn, ddof=1)) if len(nn) > 1 else np.nan
            rec.update(ch=str(ch), n_nn=len(nn), n_ch=n_ch,
                       hr_ecg=f"{hr:.3f}", sdnn_ecg=f"{sdnn_med:.3f}", rmssd_ecg=f"{rmssd_med:.3f}",
                       hr_std_ecg=f"{hr_std:.3f}")
        out_rows.append(rec)
        if (i + 1) % 400 == 0:
            print(f"[{i+1}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)

    out_csv = os.path.join(outdir, "ecg_validation.csv")
    keys = list(out_rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)

    # ---- 汇总对比 ----
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    hr_f, hr_p, hr_e, sd, se, rm, re, hs, hse = [], [], [], [], [], [], [], [], []
    cond = []
    for rec in out_rows:
        if not rec["hr_ecg"]:
            continue
        hf, hp = num(rec["hr_fft"]), num(rec["hr_peak"])
        he, sde, rme = num(rec["hr_ecg"]), num(rec["sdnn_ecg"]), num(rec["rmssd_ecg"])
        sf, rf = num(rec["sdnn"]), num(rec["rmssd"])
        hst = num(rec["hr_peak_std"])
        hse_v = num(rec["hr_std_ecg"])
        hr_f.append(hf); hr_p.append(hp); hr_e.append(he)
        sd.append(sf); se.append(sde); rm.append(rf); re.append(rme)
        hs.append(hst); hse.append(hse_v)
        cond.append(rec["condition"])
    hr_f = np.array(hr_f); hr_p = np.array(hr_p); hr_e = np.array(hr_e)
    sd = np.array(sd); se = np.array(se); rm = np.array(rm); re = np.array(re)
    hs = np.array(hs); hse = np.array(hse)
    cond = np.array(cond)

    def metrics(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = np.isfinite(a) & np.isfinite(b)
        a, b = a[m], b[m]
        if len(a) < 3:
            return None
        err = a - b
        r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else np.nan
        return {
            "n": int(len(a)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "pearson_r": float(r),
            "bias": float(np.mean(err)),
            "loa_lo": float(np.mean(err) - 1.96 * np.std(err, ddof=1)),
            "loa_hi": float(np.mean(err) + 1.96 * np.std(err, ddof=1)),
            "cov_5": float(np.mean(np.abs(err) <= 5) * 100),
        }

    summary = {
        "sessions_checked": len(out_rows),
        "ecg_found": sum(1 for r in out_rows if r["ecg_found"]),
        "ecg_missing": len(missing),
        "missing_list": missing[:50],
        "hr_fft_vs_ecg": metrics(hr_f, hr_e),
        "hr_peak_vs_ecg": metrics(hr_p, hr_e),
        "hr_peak_std_vs_ecg": metrics(hs, hse),
        "sdnn_vs_ecg": metrics(sd, se),
        "rmssd_vs_ecg": metrics(rm, re),
        "by_condition": {
            c: {
                "hr_fft_vs_ecg": metrics(hr_f[cond == c], hr_e[cond == c]),
                "hr_peak_vs_ecg": metrics(hr_p[cond == c], hr_e[cond == c]),
                "hr_peak_std_vs_ecg": metrics(hs[cond == c], hse[cond == c]),
                "sdnn_vs_ecg": metrics(sd[cond == c], se[cond == c]),
                "rmssd_vs_ecg": metrics(rm[cond == c], re[cond == c]),
            } for c in sorted(set(cond))
        },
    }
    with open(os.path.join(outdir, "ecg_validation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(PROJ, ".mplconfig"))
    for name, a, b, unit in [("hr", hr_fft_plot := hr_f, hr_e, "bpm"),
                             ("rmssd", rm, re, "ms")]:
        pass
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, a, b, ttl, unit in [
        (axes[0], hr_f, hr_e, "HR: rPPG(FFT) vs ECG", "bpm"),
        (axes[1], rm, re, "RMSSD: rPPG vs ECG", "ms"),
    ]:
        m = np.isfinite(a) & np.isfinite(b)
        a_, b_ = a[m], b[m]
        if len(a_) < 3:
            ax.set_title(ttl + " (no data)"); continue
        ax.scatter(a_, b_, s=6, alpha=0.4)
        lo, hi = min(a_.min(), b_.min()), max(a_.max(), b_.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="y=x")
        ax.set_xlabel(f"rPPG ({unit})")
        ax.set_ylabel(f"ECG ({unit})")
        ax.set_title(ttl)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "scatter_hr_rmssd.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, a, b, ttl, unit in [
        (axes[0], hr_f, hr_e, "Bland-Altman: HR", "bpm"),
        (axes[1], rm, re, "Bland-Altman: RMSSD", "ms"),
    ]:
        m = np.isfinite(a) & np.isfinite(b)
        a_, b_ = a[m], b[m]
        if len(a_) < 3:
            ax.set_title(ttl + " (no data)"); continue
        d = a_ - b_; mean = (a_ + b_) / 2
        bias = np.mean(d); sd_d = np.std(d, ddof=1)
        ax.scatter(mean, d, s=6, alpha=0.4)
        ax.axhline(bias, color="r", lw=1.5)
        ax.axhline(bias + 1.96 * sd_d, color="r", ls="--", lw=1)
        ax.axhline(bias - 1.96 * sd_d, color="r", ls="--", lw=1)
        ax.set_xlabel(f"mean ({unit})"); ax.set_ylabel(f"rPPG-ECG ({unit})")
        ax.set_title(f"{ttl}: bias={bias:.2f}, LoA=[{bias-1.96*sd_d:.2f},{bias+1.96*sd_d:.2f}]")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "bland_altman.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2)[:3000])
    print(f"[done] {out_csv}; missing={len(missing)}; {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
