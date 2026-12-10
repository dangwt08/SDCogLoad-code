#!/usr/bin/env python
"""
extract_face_features.py — 从人脸视频中提取用于认知状态/情感多模态评估的面部特征。

基于 MediaPipe FaceLandmarker(478 关键点 + 52 混合形态系数 + 头部姿态矩阵):

逐帧特征:
  - 混合形态系数 blendshapes(52 项): browDown/InnerUp、eyeBlink/Squint/Wide、
    mouthSmile/Frown/Open/Pucker、cheekSquint/Puff、jawOpen、noseSneer 等
  - 眼特征: EAR(eye aspect ratio,左右)、眨眼事件(时域平滑后按阈值判定)
  - 嘴特征: MAR(mouth aspect ratio)
  - 头部姿态: roll/pitch/yaw(由姿态矩阵分解,度)
  - 运动特征: 相邻帧头部平移/旋转变化量

整段汇总(输出 summary.json):
  - 眨眼率(次/分)、平均/最小 EAR、PERCLOS(闭眼时间占比,疲劳指标)
  - 头部运动 RMS(°/s)、姿态均值/范围
  - 关键表情系数均值(browDown、smile、frown、mouthOpen 等)
  - 特征间简单关系: 嘴部活动度、面部整体活跃度

用法:
  python extract_face_features.py <视频> [--outdir out_faces] [--max-frames N]

输出:
  face_features.csv      逐帧特征(时间、姿态、EAR、MAR、52 blendshape)
  summary.json           整段汇总统计
  face_feature_timeseries.png  关键特征时间曲线(眨眼 EAR、头部运动、brow、smile)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib.pyplot as plt  # noqa: E402

import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "faces", "face_landmarker.task")

# 关键点索引(478 点,含虹膜)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 39, 181, 0, 17]  # 外唇上下左右


def ear(land: np.ndarray, idx: list[int]) -> float:
    """Eye Aspect Ratio: (竖向距离)/(横向距离),闭眼时趋近 0。"""
    p = land[idx]
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return float(v1 + v2) / (2.0 * h + 1e-9)


def mar(land: np.ndarray) -> float:
    """Mouth Aspect Ratio: 嘴张开程度。"""
    p = land[MOUTH]
    v1 = np.linalg.norm(p[1] - p[2])
    v2 = np.linalg.norm(p[3] - p[4])
    h = np.linalg.norm(p[0] - p[5])
    return float(v1 + v2) / (2.0 * h + 1e-9)


def matrix_to_euler(m: np.ndarray) -> tuple[float, float, float]:
    """由 4x4 姿态矩阵提取 roll/pitch/yaw(度)。"""
    R = m[:3, :3]
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return (float(np.degrees(roll)), float(np.degrees(pitch)),
            float(np.degrees(yaw)))


def main() -> int:
    ap = argparse.ArgumentParser(description="从视频提取面部特征(多模态认知状态评估)")
    ap.add_argument("video", help="输入视频")
    ap.add_argument("--outdir", default="out_faces")
    ap.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧(0=全部)")
    ap.add_argument("--ear-threshold", type=float, default=0.21,
                    help="眨眼判定 EAR 阈值")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        print("[error] 视频不存在", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)

    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)

    # ── 逐帧提取 ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("[error] 无法打开视频", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows = []
    n = 0
    t0 = time.time()
    ear_smooth = None
    blendshape_names = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and n >= args.max_frames:
            break
        ts_ms = int(n / fps * 1000)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(img, ts_ms)

        row = {"frame": n, "t_s": round(n / fps, 4)}
        if res.face_landmarks:
            land = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]])
            row["ear_left"] = ear(land, LEFT_EYE)
            row["ear_right"] = ear(land, RIGHT_EYE)
            row["mar"] = mar(land)
            row["face_detected"] = 1
            if res.facial_transformation_matrixes:
                m = np.array(res.facial_transformation_matrixes[0]).reshape(4, 4)
                r_, p_, y_ = matrix_to_euler(m)
                row.update({"roll": r_, "pitch": p_, "yaw": y_})
            # 52 blendshapes
            if res.face_blendshapes:
                cats = res.face_blendshapes[0]
                if blendshape_names is None:
                    blendshape_names = [c.category_name for c in cats]
                for c in cats:
                    row[c.category_name] = round(c.score, 4)
        else:
            row.update({"ear_left": np.nan, "ear_right": np.nan, "mar": np.nan,
                        "face_detected": 0})
        rows.append(row)
        n += 1
        if n % 300 == 0:
            print(f"  ...{n} frames ({time.time()-t0:.0f}s)")
    cap.release()
    print(f"processed {n} frames in {time.time()-t0:.0f}s")

    if not rows:
        print("[warn] 未提取到任何帧", file=sys.stderr)
        return 1

    # ── 汇总 ────────────────────────────────────────────────────────────
    import csv
    csv_path = os.path.join(args.outdir, "face_features.csv")
    # 表头取全部行的字段并集(首帧字段可能不全, 直接取 rows[0] 会因后续帧多字段而崩溃)
    fieldnames = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # 眨眼检测(双侧 EAR 平滑 + 阈值)
    t = np.array([r["t_s"] for r in rows])
    det = np.array([r.get("face_detected", 0) for r in rows])
    ear_l = np.array([r.get("ear_left", np.nan) for r in rows])
    ear_r = np.array([r.get("ear_right", np.nan) for r in rows])
    ear_mean = np.nanmean(np.vstack([ear_l, ear_r]), axis=0)
    if np.any(np.isfinite(ear_mean)):
        valid = np.isfinite(ear_mean)
        x = np.where(valid)[0]
        # 中值滤波平滑(5 帧窗口)
        from scipy.ndimage import median_filter
        ear_s = np.full_like(ear_mean, np.nan)
        ear_s[valid] = median_filter(ear_mean[valid], size=5)
        closed = (ear_s < args.ear_threshold).astype(int)
        # 眨眼 = 闭眼段的起始
        blink_starts = np.where(np.diff(np.concatenate([[0], closed])) == 1)[0]
        blink_rate = len(blink_starts) / (t[-1] / 60.0) if t[-1] > 0 else 0.0
        perclos = float(np.nanmean(closed)) * 100.0
        n_blinks = int(len(blink_starts))
    else:
        blink_rate, perclos, n_blinks, ear_s, closed = 0.0, 0.0, 0, None, None

    # 头部运动 RMS(度/秒)
    if "roll" in rows[0]:
        ang = np.array([[r.get("roll", 0), r.get("pitch", 0), r.get("yaw", 0)]
                        for r in rows])
        dt = np.diff(t)
        dt = np.where(dt > 0, dt, np.nan)
        vel = np.abs(np.diff(ang, axis=0)) / dt[:, None]
        head_rms = float(np.nanmean(np.sqrt(np.nansum(vel ** 2, axis=1))))
    else:
        head_rms = None

    # 表情/肌肉系数均值(挑关键项)
    key_bs = ["browDownLeft", "browDownRight", "browInnerUp",
              "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
              "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
              "mouthFrownRight", "mouthOpen", "jawOpen", "mouthPucker",
              "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight",
              "eyeWideLeft", "eyeWideRight", "mouthPressLeft", "mouthPressRight"]
    bs_stats = {}
    for k in key_bs:
        vals = [r.get(k, 0) for r in rows]
        bs_stats[k + "_mean"] = round(float(np.mean(vals)), 4)
        bs_stats[k + "_std"] = round(float(np.std(vals)), 4)

    summary = {
        "video": os.path.abspath(args.video),
        "frames": n,
        "fps": round(fps, 3),
        "duration_s": round(t[-1], 2),
        "face_detected_ratio": round(float(np.mean(det)), 3),
        "blink": {"n_blinks": n_blinks,
                  "blink_rate_per_min": round(blink_rate, 2),
                  "perclos_pct": round(perclos, 2),
                  "ear_mean": round(float(np.nanmean(ear_mean)), 4),
                  "ear_min": round(float(np.nanmin(ear_mean)), 4)},
        "head": {"rms_deg_s": round(head_rms, 3) if head_rms else None,
                 "roll_mean": round(float(np.nanmean([r.get("roll", np.nan) for r in rows])), 2),
                 "pitch_mean": round(float(np.nanmean([r.get("pitch", np.nan) for r in rows])), 2),
                 "yaw_mean": round(float(np.nanmean([r.get("yaw", np.nan) for r in rows])), 2)},
        "expression": bs_stats,
    }
    with open(os.path.join(args.outdir, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ── 时间曲线图 ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    ax[0].plot(t, ear_mean, lw=0.8, color="#1f77b4", label="EAR (both eyes)")
    if ear_s is not None:
        ax[0].plot(t, ear_s, lw=0.8, color="#d62728", label="EAR smoothed")
        ax[0].axhline(args.ear_threshold, ls="--", color="gray", lw=0.8)
    ax[0].set_ylabel("EAR"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[0].set_title(f"Face features — {os.path.basename(args.video)} "
                    f"| blink rate {blink_rate:.1f}/min | head RMS "
                    f"{head_rms if head_rms is None else round(head_rms,2)} deg/s")
    if "roll" in rows[0]:
        for i, nm in enumerate(["roll", "pitch", "yaw"]):
            ax[1].plot(t, [r.get(nm, 0) for r in rows], lw=0.8, label=nm)
        ax[1].set_ylabel("head pose (deg)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    for nm, color in [("browDownLeft", "#8c564b"), ("mouthSmileLeft", "#2ca02c"),
                      ("mouthOpen", "#ff7f0e"), ("eyeWideLeft", "#9467bd")]:
        vals = [r.get(nm, 0) for r in rows]
        ax[2].plot(t, vals, lw=0.8, label=nm, color=color)
    ax[2].set_ylabel("blendshape"); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
    mar_vals = np.array([r.get("mar", np.nan) for r in rows])
    ax[3].plot(t, mar_vals, lw=0.8, color="#7f7f7f", label="MAR (mouth)")
    ax[3].set_ylabel("MAR"); ax[3].set_xlabel("time (s)")
    ax[3].legend(fontsize=8); ax[3].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "face_feature_timeseries.png"), dpi=150)
    plt.close()
    print("[done] CSV:", csv_path)
    return 0


if __name__ == "__main__":
    import cv2  # noqa: E402
    sys.exit(main())
