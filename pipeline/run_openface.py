#!/usr/bin/env python
"""
run_openface.py — 用 OpenFace FeatureExtraction 提取面部动作单元(AU)并汇总。

OpenFace 输出(每个 AU 两列):
  AUxx_r — 强度(0–5,连续);AUxx_c — 出现与否(0/1)
支持的 AU: 01 内眉上抬, 02 外眉上抬, 04 皱眉(负性/负荷), 05 上睑上抬,
06 颊肌上抬(笑), 07 睑收紧, 09 鼻皱, 10 上唇上抬, 12 嘴角上提(笑),
14 酒窝, 15 嘴角下压(撇嘴), 17 下巴上抬, 20 唇横拉, 23 抿唇(紧张/压力),
25 唇微张, 26 下颌张, 45 眨眼。

用法:
  python run_openface.py <视频> [--outdir out_openface] [--simsize 800]

输出:
  <名>_openface.csv    OpenFace 原始输出(含全部 AU/姿态/注视/关键点)
  au_summary.json      AU 强度/出现率汇总 + 姿态/注视统计
  au_timeseries.png    关键 AU 时间曲线(04/06/12/15/23/25/45)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt  # noqa: E402

_DEFAULT_OF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           ".tools", "OpenFace", "OpenFace_2.2.0_win_x64")
OPENFACE_DIR = os.environ.get("OPENFACE_DIR", _DEFAULT_OF)
FEATURE_EXE = os.path.join(OPENFACE_DIR, "FeatureExtraction.exe")

# 关注 AU 及含义
KEY_AUS = {
    "AU01": "inner brow raise", "AU02": "outer brow raise",
    "AU04": "brow lowerer (negative)", "AU05": "upper lid raise",
    "AU06": "cheek raise (smile)", "AU07": "lid tightener",
    "AU09": "nose wrinkle", "AU10": "upper lip raise",
    "AU12": "lip corner pull (smile)", "AU14": "dimpler",
    "AU15": "lip corner depress (frown)", "AU17": "chin raise",
    "AU20": "lip stretch", "AU23": "lip tightener (stress)",
    "AU25": "lips part", "AU26": "jaw drop", "AU45": "blink",
}


def run_openface(video: str, out_dir: str, simsize: int) -> str:
    """运行 FeatureExtraction,返回输出 CSV 路径。"""
    name = os.path.splitext(os.path.basename(video))[0]
    cmd = [FEATURE_EXE, "-f", video, "-out_dir", out_dir,
           "-simsize", str(simsize), "-quiet"]
    print("[1/3] running OpenFace FeatureExtraction ...")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print(f"      OpenFace exit={r.returncode} in {time.time()-t0:.0f}s")
    if r.returncode != 0:
        print(r.stdout[-2000:], file=sys.stderr)
        raise RuntimeError("OpenFace failed")
    csv_path = os.path.join(out_dir, name + ".csv")
    if not os.path.isfile(csv_path):
        # 可能输出在子目录或不同命名
        for root, _, files in os.walk(out_dir):
            for f in files:
                if f.endswith(".csv"):
                    csv_path = os.path.join(root, f)
                    break
    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenFace AU 提取与汇总")
    ap.add_argument("video")
    ap.add_argument("--outdir", default="out_openface")
    ap.add_argument("--simsize", type=int, default=800,
                    help="跟踪分辨率(越小越快,AU 精度略降)")
    ap.add_argument("--keep-aux", action="store_true",
                    help="保留 aligned 图像与 hog 文件")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        print("[error] 视频不存在", file=sys.stderr)
        return 2
    if not os.path.isfile(FEATURE_EXE):
        print(f"[error] 未找到 OpenFace: {FEATURE_EXE}", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)

    # ── 1. 运行 OpenFace ────────────────────────────────────────────────
    csv_path = run_openface(args.video, args.outdir, args.simsize)

    # 清理辅助产物
    if not args.keep_aux:
        name = os.path.splitext(os.path.basename(args.video))[0]
        for p in [os.path.join(args.outdir, name + ".hog"),
                  os.path.join(args.outdir, name + ".avi"),
                  os.path.join(args.outdir, name + "_aligned")]:
            if os.path.exists(p):
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)

    # ── 2. 解析 CSV ────────────────────────────────────────────────────
    print("[2/3] parsing OpenFace CSV ...")
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("[warn] 空输出", file=sys.stderr)
        return 1

    def col(r, k, dflt=np.nan):
        try:
            v = float(r.get(k, ""))
            return v
        except (TypeError, ValueError):
            return dflt

    t = np.array([col(r, " timestamp") for r in rows])
    if np.isnan(t).all():
        t = np.arange(len(rows)) / 30.0
    success = np.array([col(r, " success", 1.0) for r in rows])
    conf = np.array([col(r, " confidence") for r in rows])

    au_int = {a: np.array([col(r, f" {a}_r") for r in rows]) for a in KEY_AUS}
    au_pres = {a: np.array([col(r, f" {a}_c", 0.0) for r in rows]) for a in KEY_AUS}

    # ── 3. 汇总 ────────────────────────────────────────────────────────
    print("[3/3] summarizing AUs ...")
    valid = success == 1.0
    n_valid = int(valid.sum())
    au_stats = {}
    for a, desc in KEY_AUS.items():
        v = au_int[a]
        p = au_pres[a]
        au_stats[a] = {
            "desc": desc,
            "mean_intensity": round(float(np.nanmean(v[valid])), 4) if n_valid else None,
            "std_intensity": round(float(np.nanstd(v[valid])), 4) if n_valid else None,
            "max_intensity": round(float(np.nanmax(v[valid])), 4) if n_valid else None,
            "presence_pct": round(float(np.nanmean(p[valid])) * 100, 2) if n_valid else None,
        }

    pose = {k: np.array([col(r, f" pose_{k}") for r in rows]) for k in ["Rx", "Ry", "Rz"]}
    head_rms = 0.0
    if n_valid > 2:
        vel = np.abs(np.diff(np.vstack([pose["Rx"][valid], pose["Ry"][valid],
                                        pose["Rz"][valid]]).T, axis=0))
        dt = np.diff(t[valid])
        dt = np.where(dt > 0, dt, np.nan)
        head_rms = float(np.nanmean(np.sqrt(np.nansum((vel / dt[:, None]) ** 2, axis=1))))

    summary = {
        "video": os.path.abspath(args.video),
        "frames": len(rows),
        "face_detected": n_valid,
        "face_detected_ratio": round(n_valid / len(rows), 3),
        "simsize": args.simsize,
        "head_rotation_rms_deg_s": round(head_rms, 3),
        "au": au_stats,
        "note": "AU 强度 0–5;出现率=帧级 AUxx_c=1 的占比。AU45=眨眼。",
    }
    with open(os.path.join(args.outdir, "au_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:3000])

    # ── 绘图: 关键 AU 时间曲线 ─────────────────────────────────────────
    fig, ax = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    panels = [["AU04", "AU23", "AU15"], ["AU06", "AU12", "AU14"],
              ["AU25", "AU26", "AU20"], ["AU45"]]
    colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd"]
    for i, (names, axx) in enumerate(zip(panels, ax)):
        for j, a in enumerate(names):
            axx.plot(t, au_int[a], lw=0.7, color=colors[j % len(colors)],
                     label=f"{a} {KEY_AUS[a]}")
        axx.set_ylabel(f"{', '.join(names)} intensity")
        axx.legend(fontsize=8); axx.grid(alpha=0.3)
    ax[0].set_title(f"OpenFace AU intensities — {os.path.basename(args.video)}")
    ax[-1].set_xlabel("time (s)")
    plt.tight_layout()
    png = os.path.join(args.outdir, "au_timeseries.png")
    plt.savefig(png, dpi=150)
    plt.close()
    print("[done] CSV:", csv_path)
    print("[done] summary:", os.path.join(args.outdir, "au_summary.json"))
    print("[done] plot:", png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
