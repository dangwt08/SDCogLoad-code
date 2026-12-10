#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""reencode_480p.py - re-encode the raw 1920x1200@50 recordings to a small, public MP4.

Why PyAV: ffmpeg.exe is not installed on this host; PyAV (18.1.0) ships its own
FFmpeg libraries, including libx264.

Geometry: the source frames are 1920 x 1200 (1.6:1), so a literal 640 x 480 target
would squash the face by ~20%. We scale by one third to 640 x 400, which keeps the
aspect ratio and keeps every face landmark where it belongs.

Parallelism: threads, not processes. This sandbox forbids the pipes that
multiprocessing needs, and a parent PowerShell job cannot Wait-Process its children
here. FFmpeg's decode/scale/encode run in C and release the GIL, so threads scale.

Usage
  python reencode_480p.py --threads 4          # full run, resumable
  python reencode_480p.py --probe 3            # 3 files, report speed
"""
from __future__ import annotations
import argparse, csv, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction

import av

RAW = r"E:\已完成实验数据\已上传网盘"
OUT = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\video480"
LOG = os.path.join(OUT, "_manifest_video480.csv")
LOCK = threading.Lock()


def encode(src, dst, w, h, fps_out, crf, preset):
    inp = av.open(src)
    ist = inp.streams.video[0]
    step = max(1, int(round(float(ist.average_rate) / fps_out))) if ist.average_rate else 2
    container = av.open(dst, "w", format="mp4")
    try:
        ost = container.add_stream("libx264", rate=fps_out)
        cc = ost.codec_context
        cc.width = w
        cc.height = h
        cc.pix_fmt = "yuv420p"
        cc.options = {"crf": str(crf), "preset": preset, "profile": "high"}
        n_in = n_out = 0
        for frame in inp.decode(video=0):
            n_in += 1
            if (n_in - 1) % step:
                continue
            fr = frame.reformat(width=w, height=h)
            fr.pts = n_out
            fr.time_base = Fraction(1, fps_out)
            n_out += 1
            for packet in ost.encode(fr):
                container.mux(packet)
        for packet in ost.encode(None):
            container.mux(packet)
    finally:
        container.close()
        inp.close()
    return n_in


def build_jobs():
    jobs = []
    for subj in sorted(os.listdir(RAW)):
        sp = os.path.join(RAW, subj)
        if not os.path.isdir(sp):
            continue
        for fn in sorted(os.listdir(sp)):
            if not fn.endswith("_video.avi"):
                continue
            seg = fn[:-10]
            dst = os.path.join(OUT, subj, seg + ".mp4")
            if os.path.exists(dst) and os.path.getsize(dst) > 100_000:
                continue
            jobs.append((subj, seg, os.path.join(sp, fn), dst))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--shard", default="", help="K/N: only jobs where index %% N == K")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--crf", type=int, default=28)
    ap.add_argument("--preset", default="veryfast")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    jobs = build_jobs()
    if args.shard:
        k, n = [int(x) for x in args.shard.split("/")]
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
    if args.probe:
        jobs = jobs[: args.probe]
    print("[start] pending=%d threads=%d target=%dx%d@%d crf=%d preset=%s"
          % (len(jobs), args.threads, args.width, args.height, args.fps, args.crf, args.preset), flush=True)
    if not jobs:
        return

    new_log = not os.path.exists(LOG)
    fh = open(LOG, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if new_log:
        w.writerow(["subject", "segment", "in_frames", "out_bytes", "elapsed_s", "status"])

    t0 = time.time()
    state = {"ok": 0, "fail": 0, "out": 0}

    def one(job):
        subj, seg, src, dst = job
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = os.path.join(os.path.dirname(dst), seg + "_part.mp4")
        t = time.time()
        try:
            n_in = encode(src, tmp, args.width, args.height, args.fps, args.crf, args.preset)
            os.replace(tmp, dst)
            sz = os.path.getsize(dst)
            return subj, seg, n_in, sz, round(time.time() - t, 1), "ok"
        except Exception as e:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
            return subj, seg, 0, 0, round(time.time() - t, 1), "fail:%s:%s" % (type(e).__name__, str(e)[:80])

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.threads)) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            subj, seg, n_in, sz, el, status = f.result()
            done += 1
            with LOCK:
                w.writerow([subj, seg, n_in, sz, el, status])
                if status == "ok":
                    state["ok"] += 1
                    state["out"] += sz
                else:
                    state["fail"] += 1
                if args.probe or done % 25 == 0:
                    fh.flush()
                    print("[%d/%d] ok=%d fail=%d  %.1fs/file(mean)  %.1f MB/file  elapsed=%.0fs"
                          % (done, len(jobs), state["ok"], state["fail"],
                             (time.time() - t0) / done, state["out"] / max(1, state["ok"]) / 1e6,
                             time.time() - t0), flush=True)
                if status != "ok":
                    print("  FAIL %s/%s %s" % (subj, seg, status), file=sys.stderr, flush=True)
    fh.close()
    dt = time.time() - t0
    print("[done] ok=%d fail=%d total_time=%.0fs (%.1f s/file) total_out=%.2f GB"
          % (state["ok"], state["fail"], dt, dt / max(1, len(jobs)), state["out"] / 1e9), flush=True)


if __name__ == "__main__":
    main()
