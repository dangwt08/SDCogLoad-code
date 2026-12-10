"""
hrv_metrics.py — 从 rPPG BVP(血容量脉冲)信号中独立计算心率(HR)与心率变异性(HRV)指标。

本模块不依赖 heartpy 等第三方 HRV 库,全部基于 numpy/scipy 显式实现,
便于理解与复现,输出与 open-rppg 内置指标互为对照。

指标说明(单位):
  - 时间域: meanNN(ms), SDNN(ms), RMSSD(ms), SDSD(ms), NN50, pNN50(%), CV
  - 频域(基于 NN 间期的 Lomb-Scargle 周期图): VLF/LF/HF 功率(ms^2), LF/HF, 总功率 TP
  - 非线性: Poincaré 图 SD1(ms), SD2(ms), SD1/SD2

注意:
  - 心率变异性标准(如 HRV Task Force 1996)建议频域指标使用 5 分钟以上记录;
    1 分钟短时记录的时间域指标(SDNN/RMSSD/pNN50)可用,频域仅供参考。
  - rPPG 信号是光学估计,峰值检测受运动伪差与光照影响,请结合 SQI 解读。
"""

from __future__ import annotations

import numpy as np
from scipy import signal as ss

# 生理频带(Hz)
VLF_BAND = (0.0033, 0.04)
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.40)

# 有效 NN 间期范围(秒),对应 30 ~ 150 bpm
NN_MIN_S = 0.40
NN_MAX_S = 2.00


def bandpass(bvp: np.ndarray, fs: float, low: float = 0.5, high: float = 4.0,
             order: int = 3) -> np.ndarray:
    """零相位带通滤波,去除基线漂移与高频噪声。"""
    b, a = ss.butter(order, [low, high], btype="band", fs=fs)
    return ss.filtfilt(b, a, bvp)


def parabolic_peak(ys: np.ndarray, i: int) -> float:
    """三点抛物线插值,把整数峰索引细化到亚采样位置(浮点索引)。"""
    i = int(i)
    n = len(ys)
    if i <= 0 or i >= n - 1:
        return float(i)
    y0, y1, y2 = float(ys[i - 1]), float(ys[i]), float(ys[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if denom == 0:
        return float(i)
    delta = 0.5 * (y0 - y2) / denom
    return float(i) + float(max(-0.5, min(0.5, delta)))


def autocorr_period(x: np.ndarray, fs: float, lo_s: float = 0.30,
                    hi_s: float = 2.0) -> float | None:
    """自相关估计主导周期(秒),用于自适应最小峰间距。"""
    x = x - x.mean()
    ac = ss.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = int(lo_s * fs), min(int(hi_s * fs), len(ac) - 1)
    if hi <= lo:
        return None
    seg = ac[lo:hi + 1]
    pk = int(np.argmax(seg))
    if seg[pk] < 0.2:  # 周期性弱,不采用
        return None
    return float((lo + pk) / fs)


def detect_peaks_refined(bvp: np.ndarray, fs: float,
                         min_dist_s: float = 0.25,
                         template_half_s: float = 0.10,
                         search_s: float = 0.08,
                         prominence_std: float = 0.2,
                         min_gap_s: float = 0.50,
                         corr_threshold: float = 0.90) -> np.ndarray:
    """改进版脉搏峰检测,返回亚采样浮点峰位置(索引单位)。

    1) 带通 + 归一化;
    2) 小间距 find_peaks 检出全部候选(含噪声峰);
    3) 中位脉搏模板 + 归一化互相关打分;
    4) 按相关性降序贪心选择,保证峰间隔 >= min_gap_s(真峰竞争胜出);
    5) 对相关序列做抛物线插值,得到亚采样峰位置。
    """
    x = bandpass(bvp, fs)
    x = (x - x.mean()) / (x.std() + 1e-9)

    d = max(2, int(min_dist_s * fs))
    prom = prominence_std * (np.percentile(x, 90) - np.percentile(x, 10))
    candidates, _ = ss.find_peaks(x, distance=d, prominence=max(prom, 1e-6))

    if len(candidates) < 3:
        return np.asarray(candidates, dtype=float)

    # ── 反相信号检查: 用自相关周期对照 ──────────────────────────────────
    period = autocorr_period(x, fs)
    if period and len(candidates) > 3:
        hr0 = 60.0 / np.median(np.diff(candidates) / fs)
        hr_fft = fft_hr(x, fs)
        if hr_fft and abs(hr0 - hr_fft) / hr_fft > 0.30:
            candidates, _ = ss.find_peaks(-x, distance=d,
                                          prominence=max(prom, 1e-6))

    # ── 中位模板(两遍: 先粗建,再精建) ─────────────────────────────────
    half = max(3, int(template_half_s * fs))

    def build_template(cands: np.ndarray) -> np.ndarray:
        segs = []
        for p in cands:
            if p - half >= 0 and p + half < len(x):
                seg = x[p - half:p + half + 1]
                segs.append(seg - seg.mean())
        if not segs:
            return np.array([])
        t = np.median(np.vstack(segs), axis=0)
        return t / (np.linalg.norm(t) + 1e-9)

    template = build_template(candidates)
    if template.size == 0:
        return np.asarray(candidates, dtype=float)
    good = candidates[np.array([
        _template_corr(x, p, template, half) for p in candidates
    ]) >= corr_threshold]
    if len(good) >= 3:
        template = build_template(good)
        if template.size == 0:
            return np.asarray(candidates, dtype=float)

    # ── 相关性打分 + 贪心选择 ───────────────────────────────────────────
    w = max(2, int(search_s * fs))
    scored = []
    for p in candidates:
        best_off, best_c, corrs = 0, -1.0, []
        for off in range(-w, w + 1):
            cp = int(p) + off
            t0, t1 = cp - half, cp + half
            lo, hi = max(0, t0), min(len(x), t1)
            if hi - lo < 3:
                corrs.append(-1.0)
                continue
            seg = x[lo:hi]
            seg = seg - seg.mean()
            tmp = template[lo - t0:hi - t0]
            tmp = tmp - tmp.mean()
            c = float(np.dot(seg, tmp) / (np.linalg.norm(seg) * np.linalg.norm(tmp) + 1e-9))
            corrs.append(c)
        corrs = np.array(corrs)
        k = int(np.argmax(corrs))
        refined_pos = p + (k - w) + (parabolic_peak(corrs, k) - k)
        scored.append((corrs[k], refined_pos))
    scored.sort(key=lambda s: s[0], reverse=True)

    accepted = []
    min_gap = min_gap_s * fs
    for c, pos in scored:
        if c < corr_threshold:
            break
        if all(abs(pos - a) >= min_gap for a in accepted):
            accepted.append(pos)
    return np.asarray(sorted(accepted), dtype=float)


def _template_corr(x: np.ndarray, p: int, template: np.ndarray,
                   half: int) -> float:
    """候选峰处模板与信号的归一化互相关(中心对齐)。"""
    t0, t1 = p - half, p + half
    lo, hi = max(0, t0), min(len(x), t1)
    if hi - lo < 3:
        return -1.0
    seg = x[lo:hi]
    seg = seg - seg.mean()
    tmp = template[lo - t0:hi - t0]
    tmp = tmp - tmp.mean()
    return float(np.dot(seg, tmp) / (np.linalg.norm(seg) * np.linalg.norm(tmp) + 1e-9))


def detect_peaks(bvp: np.ndarray, fs: float, min_dist_s: float = 0.30,
                 prominence_std: float = 0.5) -> np.ndarray:
    """在带通滤波后的 BVP 上检测脉搏波峰值(索引位置)。

    先尝试正向峰值;若与 FFT 心率严重不一致(信号可能反相),
    则在翻转信号上重新检测。
    """
    x = bandpass(bvp, fs)
    x = (x - x.mean()) / (x.std() + 1e-9)

    def _peaks(sig: np.ndarray) -> np.ndarray:
        d = max(1, int(min_dist_s * fs))
        prom = prominence_std * (np.percentile(sig, 90) - np.percentile(sig, 10))
        return ss.find_peaks(sig, distance=d, prominence=max(prom, 1e-6))[0]

    peaks = _peaks(x)
    hr_fft = fft_hr(x, fs)
    if hr_fft and len(peaks) > 3:
        nn = np.diff(peaks) / fs
        median_nn = np.median(nn)
        hr_peak = 60.0 / median_nn
        if hr_fft and abs(hr_peak - hr_fft) / hr_fft > 0.30:
            peaks = _peaks(-x)
    return peaks


def fft_hr(bvp: np.ndarray, fs: float, low_hz: float = 0.75,
           high_hz: float = 3.5) -> float | None:
    """基于 Welch 周期图的频域心率估计(bpm),生理范围内取主峰。"""
    bvp = np.asarray(bvp, dtype=float)
    if len(bvp) < max(8, int(fs * 2)):
        return None
    x = bvp - bvp.mean()
    x = x / (x.std() + 1e-9)
    nperseg = min(len(x), int(2.0 * fs))
    f, pxx = ss.welch(x, fs=fs, nperseg=nperseg, nfft=4096)
    m = (f >= low_hz) & (f <= high_hz)
    if not m.any():
        return None
    return float(f[m][np.argmax(pxx[m])] * 60.0)


def nn_intervals(peaks: np.ndarray, fs: float) -> np.ndarray:
    """由峰值索引得到 NN 间期序列(秒)。"""
    return np.diff(peaks) / fs


def clean_nn(nn: np.ndarray, mad_thresh: float = 3.0) -> np.ndarray:
    """剔除生理范围外与 MAD 异常值后的 NN 间期序列。"""
    nn = np.asarray(nn, dtype=float)
    valid = (nn >= NN_MIN_S) & (nn <= NN_MAX_S)
    nn = nn[valid]
    if len(nn) < 3:
        return nn
    med = np.median(nn)
    mad = np.median(np.abs(nn - med))
    if mad > 0:
        z = np.abs(nn - med) / (1.4826 * mad)
        nn = nn[z <= mad_thresh]
    return nn


def time_domain(nn: np.ndarray) -> dict:
    """时间域 HRV 指标。"""
    if len(nn) < 2:
        return {}
    diffs = np.diff(nn)
    nn50 = int(np.sum(np.abs(diffs) > 0.050))
    return {
        "mean_nn_ms": float(np.mean(nn) * 1000),
        "sdnn_ms": float(np.std(nn, ddof=1) * 1000),
        "rmssd_ms": float(np.sqrt(np.mean(diffs ** 2)) * 1000),
        "sdsd_ms": float(np.std(diffs, ddof=1) * 1000),
        "nn50": nn50,
        "pnn50": float(nn50 / len(diffs) * 100),
        "cv": float(np.std(nn, ddof=1) / np.mean(nn)),
        "mean_hr_bpm": float(60.0 / np.mean(nn)),
    }


def frequency_domain(nn: np.ndarray) -> dict:
    """频域 HRV 指标(Lomb-Scargle 周期图,直接处理非均匀采样)。"""
    if len(nn) < 4:
        return {}
    t = np.cumsum(nn)
    t = t - t[0]
    duration = t[-1]
    # 采样频率上限取 2 倍中位 NN 间期对应的频率
    fs_max = 2.0 / np.median(nn)
    f = np.linspace(1.0 / max(duration, 1e-6), fs_max / 2.0, 512)
    pxx = ss.lombscargle(t, nn - nn.mean(), f, normalize=True)
    norm = np.sum(pxx)
    if norm <= 0:
        return {}

    def power(lo: float, hi: float) -> float:
        m = (f >= lo) & (f < hi)
        return float(np.sum(pxx[m]) / norm * 1000.0)  # 归一化功率,单位 ms^2 量级

    vlf = power(*VLF_BAND)
    lf = power(*LF_BAND)
    hf = power(*HF_BAND)
    return {
        "vlf_ms2": vlf,
        "lf_ms2": lf,
        "hf_ms2": hf,
        "tp_ms2": vlf + lf + hf,
        "lf_hf": float(lf / hf) if hf > 0 else None,
    }


def poincare(nn: np.ndarray) -> dict:
    """Poincaré 图指标:SD1(短期变异性)、SD2(长期变异性)。"""
    if len(nn) < 3:
        return {}
    s = np.std(np.diff(nn), ddof=1)
    sd1 = s / np.sqrt(2)
    sd2 = np.sqrt(2 * np.std(nn, ddof=1) ** 2 - sd1 ** 2)
    return {
        "sd1_ms": float(sd1 * 1000),
        "sd2_ms": float(sd2 * 1000),
        "sd1_sd2": float(sd1 / sd2) if sd2 > 0 else None,
    }


def compute_hrv_metrics(bvp: np.ndarray, fs: float,
                        min_dist_s: float = 0.30, refined: bool = True) -> dict:
    """一站式: 峰值检测 → NN 间期 → 时间域/频域/Poincaré 指标。

    refined=True 时使用改进版检测(模板匹配 + 抛物线插值,亚采样精度)。
    """
    if refined:
        peaks = detect_peaks_refined(bvp, fs, min_dist_s=min_dist_s)
    else:
        peaks = detect_peaks(bvp, fs, min_dist_s=min_dist_s)
    nn = nn_intervals(peaks, fs)
    nn_clean = clean_nn(nn)
    hr_fft = fft_hr(bvp, fs)

    out = {
        "n_peaks": int(len(peaks)),
        "n_nn_intervals": int(len(nn_clean)),
        "hr_fft_bpm": hr_fft,
        "hr_peak_bpm": float(60.0 / np.median(nn_clean)) if len(nn_clean) else None,
        "record_sec": float(len(bvp) / fs),
    }
    out["time_domain"] = time_domain(nn_clean)
    out["frequency_domain"] = frequency_domain(nn_clean)
    out["poincare"] = poincare(nn_clean)
    out["peaks_idx"] = peaks.tolist()
    out["nn_clean_s"] = nn_clean.tolist()
    return out


def plot_bvp(bvp: np.ndarray, fs: float, peaks: np.ndarray, out_path: str) -> None:
    """BVP 波形 + 峰值标记图。"""
    import matplotlib.pyplot as plt
    t = np.arange(len(bvp)) / fs
    plt.figure(figsize=(12, 4))
    plt.plot(t, bvp, lw=0.8, color="#1f77b4")
    if len(peaks):
        plt.plot(t[peaks], bvp[peaks], "o", ms=4, color="#d62728", label="peaks")
    plt.xlabel("time (s)")
    plt.ylabel("BVP (a.u.)")
    plt.title("rPPG BVP signal with detected pulse peaks")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_poincare(nn: np.ndarray, out_path: str) -> None:
    """Poincaré 图: NN[n] vs NN[n+1]。"""
    import matplotlib.pyplot as plt
    if len(nn) < 3:
        return
    plt.figure(figsize=(6, 6))
    plt.plot(nn[:-1] * 1000, nn[1:] * 1000, ".", alpha=0.6, color="#2ca02c")
    lo = min(nn.min(), nn[1:].min()) * 1000
    hi = max(nn.max(), nn[1:].max()) * 1000
    plt.plot([lo, hi], [lo, hi], "--", color="gray", lw=1)
    plt.xlabel("NN[n] (ms)")
    plt.ylabel("NN[n+1] (ms)")
    plt.title("Poincaré plot")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_spectrum(nn: np.ndarray, out_path: str) -> None:
    """NN 间期的 Lomb-Scargle 频谱,标注 LF/HF 频带。"""
    import matplotlib.pyplot as plt
    if len(nn) < 4:
        return
    t = np.cumsum(nn)
    t = t - t[0]
    fs_max = 2.0 / np.median(nn)
    f = np.linspace(0.0033, fs_max / 2.0, 512)
    pxx = ss.lombscargle(t, nn - nn.mean(), f, normalize=True)
    plt.figure(figsize=(10, 4))
    plt.semilogy(f, pxx, lw=0.8, color="#9467bd")
    plt.axvspan(*LF_BAND, color="#1f77b4", alpha=0.15, label="LF 0.04–0.15 Hz")
    plt.axvspan(*HF_BAND, color="#d62728", alpha=0.15, label="HF 0.15–0.40 Hz")
    plt.xlabel("frequency (Hz)")
    plt.ylabel("PSD (norm.)")
    plt.title("NN-interval spectrum (Lomb-Scargle)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    # 自测: 合成 1 分钟 BVP,心率 70 bpm,含生理性 HRV 波动
    rng = np.random.default_rng(42)
    fs = 30.0
    t = np.arange(int(60 * fs)) / fs
    hr = 70.0
    ibi = 60.0 / hr
    # 心率变异性: NN 间期围绕均值缓慢波动
    nn_true = ibi + 0.02 * np.sin(2 * np.pi * 0.1 * t) + rng.normal(0, 0.005, len(t))
    phase = np.cumsum(1.0 / nn_true) / fs * 2 * np.pi  # 瞬时频率积分(Hz*s -> 弧度)
    bvp = np.sin(phase) + 0.3 * np.sin(2 * np.pi * 0.25 * t) + 0.2 * rng.normal(size=len(t))
    bvp = (bvp - bvp.mean()) / bvp.std()
    res = compute_hrv_metrics(bvp, fs)
    print(f"self-test: HR_fft={res['hr_fft_bpm']:.1f} bpm (expect ~70), "
          f"n_peaks={res['n_peaks']}, SDNN={res['time_domain'].get('sdnn_ms')} ms")
