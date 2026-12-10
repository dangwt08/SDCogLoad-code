#!/usr/bin/env python
"""
extract_rppg.py — 从录制的视频中提取 rPPG 信号,并计算心率(HR)与心率变异性(HRV)。

方案: open-rppg(Keras 3 + JAX 后端)预训练深度学习模型 FacePhys.rlap
      (默认;可选 TSCAN/PhysFormer/PhysNet/EfficientPhys/PhysMamba 等),
      配合 MediaPipe BlazeFace(ONNX)人脸检测与卡尔曼跟踪,输出 BVP 信号;
      本脚本进一步独立计算 HR 与 HRV 指标并绘图。

用法:
  python extract_rppg.py 视频文件 [--model FacePhys.rlap] [--outdir out]
                          [--no-plots] [--save-signal]

示例:
  python extract_rppg.py sample/test_video_mjpg.avi
  python extract_rppg.py my_recording.mp4 --model TSCAN.rlap --outdir result

输出(outdir 下):
  report.json          完整指标报告(open-rppg 原始值 + 本脚本独立计算值)
  bvp_signal.csv       BVP 信号(时间, 值)
  bvp_peaks.png        BVP 波形 + 脉搏峰
  nn_intervals.png     NN 间期序列
  poincare.png         Poincaré 图
  spectrum.png         NN 间期频谱(LF/HF 标注)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import av

# matplotlib 无界面后端 + 配置目录指向工作区(避免沙箱拦截用户目录写入)
import matplotlib
matplotlib.use("Agg")
if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt  # noqa: E402

import rppg  # noqa: E402
from hrv_metrics import (  # noqa: E402
    compute_hrv_metrics,
    detect_peaks,
    plot_bvp,
    plot_poincare,
    plot_spectrum,
)

SUPPORTED_MODELS = [
    "FacePhys.rlap", "TSCAN.rlap", "TSCAN.pure", "PhysFormer.rlap",
    "PhysFormer.pure", "PhysNet.rlap", "PhysNet.pure", "EfficientPhys.rlap",
    "EfficientPhys.pure", "PhysMamba.rlap", "PhysMamba.pure",
    "RhythmMamba.rlap", "RhythmMamba.pure", "ME-chunk.rlap", "ME-chunk.pure",
]


def probe_video_fps(path: str) -> float | None:
    """探测视频实际帧率(fps)。

    优先使用容器声明的 average_rate;若缺失或为 0(如 VFR 视频),
    则解码前若干帧,用帧时间戳的中位间隔估计。
    """
    try:
        c = av.open(path)
        s = c.streams.video[0]
        fps = s.average_rate
        if fps and float(fps) > 0:
            c.close()
            return float(fps)
        # VFR/未知: 采样解码前 500 帧估计
        ts = []
        for i, frame in enumerate(c.decode(s)):
            ts.append(float(frame.time))
            if i >= 499:
                break
        c.close()
        if len(ts) >= 3:
            diff = np.diff(ts)
            diff = diff[diff > 0]
            if len(diff) >= 2:
                return float(1.0 / np.median(diff))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] fps probe failed ({e}); 使用模型默认帧率", file=sys.stderr)
    return None


def _json_clean(o):
    """递归将 numpy 标量等转换为 JSON 可序列化类型。"""
    if isinstance(o, dict):
        return {k: _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (bool, int, float, str)) or o is None:
        return o
    return str(o)


def parse_video_statistic(text: str) -> dict:
    out = {}
    for line in (text or "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                out[k.strip()] = int(v.strip())
            except ValueError:
                out[k.strip()] = v.strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="从录制的视频中提取 rPPG 信号并计算 HR / HRV 指标",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("video", help="输入视频文件路径(mp4/avi/mkv 等,正面人脸)")
    ap.add_argument("--model", default="FacePhys.rlap", choices=SUPPORTED_MODELS,
                    help="预训练模型(精度与速度权衡,FacePhys.rlap 为默认通用模型)")
    ap.add_argument("--fps", type=float, default=None, metavar="FPS",
                    help="按指定帧率处理;缺省时自动探测视频实际帧率,"
                         "不做降采样(高帧率视频全帧处理)")
    ap.add_argument("--outdir", default="out", help="输出目录")
    ap.add_argument("--no-plots", action="store_true", help="不生成图表")
    ap.add_argument("--save-signal", action="store_true", help="额外保存 BVP 信号 CSV")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        print(f"[error] 视频文件不存在: {args.video}", file=sys.stderr)
        return 2

    os.makedirs(args.outdir, exist_ok=True)
    report: dict = {
        "video": os.path.abspath(args.video),
        "model": args.model,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ── 1. 加载预训练模型并处理视频 ────────────────────────────────────────
    print(f"[1/4] Loading model {args.model} ...")
    model = rppg.Model(args.model)

    # 帧率: 优先用户显式指定;否则探测视频实际帧率并覆写 model.fps,
    # 使帧推送 cadence、带通滤波、SQI、HR/HRV 全部按实际帧率计算,
    # 高帧率视频不再被降采样到模型默认的 30fps。
    video_fps = args.fps if args.fps and args.fps > 0 else probe_video_fps(args.video)
    model_fps_default = getattr(model, "fps", 30.0)
    if video_fps and video_fps > 0:
        model.fps = float(video_fps)
        report["fps_mode"] = "user" if args.fps else "actual"
        report["video_fps"] = round(float(video_fps), 3)
    else:
        model.fps = float(model_fps_default)
        report["fps_mode"] = "model_default"
        report["video_fps"] = None
    print(f"    fps = {model.fps:.2f} (mode={report['fps_mode']})")

    t0 = time.time()
    print(f"[2/4] Processing video {args.video} ...")
    result = model.process_video(args.video)
    report["processing_elapsed_sec"] = round(time.time() - t0, 2)
    report["video_statistic"] = parse_video_statistic(model.video_statistic)

    # ── 2. 取 BVP 信号与时间戳 ─────────────────────────────────────────────
    bvp, ts = model.bvp()
    if len(bvp) > 0 and len(ts) > 1:
        report["signal_len"] = int(len(bvp))
        report["signal_duration_sec"] = round(float(ts[-1] - ts[0]), 2)
        if args.save_signal:
            sig_path = os.path.join(args.outdir, "bvp_signal.csv")
            np.savetxt(sig_path, np.column_stack([ts, bvp]), delimiter=",",
                       header="time_s,bvp", comments="")
            report["signal_csv"] = sig_path
        # 采样率估计: 信号长度/总时长(对 open-rppg 推送机制下的时间戳
        # 重复/跳变鲁棒;fps 已按视频实际帧率覆写)
        duration = float(ts[-1] - ts[0]) if len(ts) > 2 else 0.0
        fs = float(len(bvp) / duration) if duration > 0 else 30.0
        if not (0 < fs < 120) or not np.isfinite(fs):
            fs = 30.0
        report["estimated_fps"] = round(fs, 3)
    else:
        bvp, ts, fs = np.array([]), np.array([]), 30.0
        report["estimated_fps"] = None

    # ── 3. open-rppg 自带结果(HR / SQI / HRV / latency) ───────────────────
    if result:
        report["open_rppg"] = {
            "hr_bpm": result.get("hr"),
            "sqi": result.get("SQI"),
            "latency_sec": result.get("latency"),
            "hrv": result.get("hrv", {}),
        }
        print(f"    open-rppg: HR={result.get('hr')} bpm, SQI={result.get('SQI')}")
    else:
        report["open_rppg"] = None
        print("[warn] no usable face signal detected", file=sys.stderr)

    # ── 4. 独立 HR/HRV 计算与绘图 ─────────────────────────────────────────
    report["our_analysis"] = None
    if len(bvp) >= max(10, int(fs * 5)):
        print(f"[3/4] Computing HR/HRV independently ({len(bvp)} samples, ~{len(bvp)/fs:.0f}s)...")
        ours = compute_hrv_metrics(bvp, fs)
        report["our_analysis"] = {
            k: v for k, v in ours.items() if k not in ("peaks_idx", "nn_clean_s")
        }
        print(f"    HR(FFT)={ours['hr_fft_bpm']} bpm, "
              f"HR(peak)={ours.get('hr_peak_bpm')} bpm, "
              f"SDNN={ours['time_domain'].get('sdnn_ms')} ms, "
              f"RMSSD={ours['time_domain'].get('rmssd_ms')} ms, "
              f"LF/HF={ours['frequency_domain'].get('lf_hf')}")

        if not args.no_plots:
            print(f"[4/4] Generating plots -> {args.outdir}")
            peaks = detect_peaks(bvp, fs)
            t = np.arange(len(bvp)) / fs
            plt.figure(figsize=(12, 4))
            plt.plot(t, bvp, lw=0.8, color="#1f77b4")
            if len(peaks):
                plt.plot(t[peaks], bvp[peaks], "o", ms=4, color="#d62728",
                         label="peaks")
            plt.xlabel("time (s)"), plt.ylabel("BVP (a.u.)")
            plt.title(f"rPPG BVP signal — {args.model}")
            plt.legend(), plt.tight_layout()
            plt.savefig(os.path.join(args.outdir, "bvp_peaks.png"), dpi=150)
            plt.close()

            nn = np.array(ours.get("nn_clean_s", []))
            if len(nn) >= 3:
                plt.figure(figsize=(12, 4))
                plt.plot(np.arange(len(nn)) + 1, nn * 1000, "o-", ms=3,
                         color="#ff7f0e")
                plt.xlabel("beat #"), plt.ylabel("NN interval (ms)")
                plt.title("NN intervals")
                plt.tight_layout()
                plt.savefig(os.path.join(args.outdir, "nn_intervals.png"),
                            dpi=150)
                plt.close()
                plot_poincare(nn, os.path.join(args.outdir, "poincare.png"))
                plot_spectrum(nn, os.path.join(args.outdir, "spectrum.png"))
    else:
        print("[warn] BVP 信号过短,跳过独立 HR/HRV 计算", file=sys.stderr)

    # ── 5. 写报告 ─────────────────────────────────────────────────────────
    json_path = os.path.join(args.outdir, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(report), f, ensure_ascii=False, indent=2)
    print(f"[done] 报告已保存: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
