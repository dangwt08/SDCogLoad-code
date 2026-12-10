#!/usr/bin/env python
"""
batch_process.py — 批量处理整个实验数据集,每 session 生成一行多模态特征。

对每个 session(如 1-1-1R / 1-1-1T):
  1) extract_rppg.py        → BVP 信号
  2) extract_face_features.py → MediaPipe 面部特征
  3) run_openface.py        → OpenFace AU(随后裁剪大 CSV)
  4) extract_pupil.py       → 注视特征
  5) build_multimodal_table.py --whole → 单行特征(含行为/condition)

最终合并为一个 CSV: 每行一个 session,列含 subject/session_id/condition + 全部指标。

特性:
  - 多工作进程并行(默认 3)
  - 断点续传(已有输出的 session 跳过)
  - 增量写合并 CSV + 状态日志
  - session 失败不影响整体

用法:
  python batch_process.py --root "H:\\已完成实验数据\\已上传网盘" --out-root batch_out \
      --subs sub1            # 指定 sub(逗号分隔);缺省=全部
      --workers 3 --resume --max-sessions 0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PY = sys.executable  # 用当前解释器(迁移后无需改路径)
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
OPENFACE_KEEP = [" timestamp", " success", " pose_Rx", " pose_Ry", " pose_Rz"]
AU_COLS = [f" {a}_{s}" for a in ("AU01", "AU02", "AU04", "AU05", "AU06",
                                 "AU07", "AU09", "AU10", "AU12", "AU14",
                                 "AU15", "AU17", "AU20", "AU23", "AU25",
                                 "AU26", "AU28", "AU45") for s in ("r", "c")]


def run(cmd, timeout=3600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        return False, (r.stdout + r.stderr)[-800:]
    return True, ""


def trim_openface_csv(src, dst):
    """裁剪 OpenFace 大 CSV,只保留时间/姿态/AU 列。"""
    try:
        with open(src, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            keep = [c for c in reader.fieldnames if c in OPENFACE_KEEP or c in AU_COLS]
            with open(dst, "w", newline="", encoding="utf-8") as g:
                w = csv.DictWriter(g, fieldnames=keep)
                w.writeheader()
                for row in reader:
                    w.writerow({k: row.get(k, "") for k in keep})
        return True
    except Exception as e:
        print(f"      trim fail: {e}", file=sys.stderr)
        return False


def process_session(sub, video_name, root, out_root, worker_id):
    session_id = video_name[: -len("_video.avi")]
    cond = "task" if session_id.endswith("T") else "rest"
    sd = os.path.join(out_root, sub, session_id)
    os.makedirs(sd, exist_ok=True)
    video = os.path.join(root, sub, video_name)
    table = os.path.join(sd, "multimodal_features.csv")
    if os.path.isfile(table):
        # 续传: 直接复用已有结果行
        try:
            with open(table, encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            row = {"subject": sub, "session_id": session_id,
                   "condition": cond, **row}
            return session_id, "skip(existing)", None, row
        except Exception:
            return session_id, "skip(no row)", None, None
    log = []
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONHOME"] = ""
    env["PYTHONPATH"] = ""

    def step(name, cmd):
        ok, msg = run(cmd, timeout=5400)
        log.append(f"{name}:{'OK' if ok else 'FAIL'}")
        if not ok:
            log.append(f"  {msg}")
        return ok

    # 1) rPPG
    step("rppg", [PY, os.path.join(SCRIPTS, "extract_rppg.py"), video,
                  "--outdir", os.path.join(sd, "rppg"), "--save-signal"])
    # 2) 面部特征
    step("face", [PY, os.path.join(SCRIPTS, "extract_face_features.py"), video,
                  "--outdir", os.path.join(sd, "face")])
    # 3) OpenFace AU
    step("openface", [PY, os.path.join(SCRIPTS, "run_openface.py"), video,
                      "--outdir", os.path.join(sd, "openface"), "--simsize", "800"])
    of_csv = os.path.join(sd, "openface", session_id + "_video.csv")
    if os.path.isfile(of_csv):
        trim_openface_csv(of_csv, os.path.join(sd, "openface", "au_trimmed.csv"))
        try:  # 裁剪后删除大 CSV,省磁盘
            os.remove(of_csv)
        except OSError:
            pass
    # 4) 注视
    step("pupil", [PY, os.path.join(SCRIPTS, "extract_pupil.py"), video,
                   "--outdir", os.path.join(sd, "pupil")])
    # 5) 单行特征表
    cmd5 = [PY, os.path.join(SCRIPTS, "build_multimodal_table.py"),
            "--bvp", os.path.join(sd, "rppg", "bvp_signal.csv"),
            "--face", os.path.join(sd, "face", "face_features.csv"),
            "--au", os.path.join(sd, "openface", "au_trimmed.csv"),
            "--pupil", os.path.join(sd, "pupil", "pupil_features.csv"),
            "--condition", cond, "--whole", "--outdir", sd]
    txt = os.path.join(root, sub, session_id + ".txt")
    if cond == "task" and os.path.isfile(txt):
        cmd5 += ["--behavior", txt]
    ok5 = step("table", cmd5)
    if not ok5 and not os.path.isfile(table):
        return session_id, "FAIL", "\n".join(log)

    # 读取该 session 的行
    try:
        with open(table, encoding="utf-8") as f:
            row = next(csv.DictReader(f))
    except Exception:
        return session_id, "FAIL(no row)", "\n".join(log)
    row = {"subject": sub, "session_id": session_id, "condition": cond,
           **row}
    return session_id, f"OK({time.time()-t0:.0f}s)", None, row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"H:\已完成实验数据\已上传网盘")
    ap.add_argument("--out-root", default=r"F:\deepseek harness\rppg-hrv\batch_out")
    ap.add_argument("--subs", default="", help="逗号分隔的 sub 列表;缺省=全部")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-sessions", type=int, default=0)
    args = ap.parse_args()

    # 收集 session
    subs = sorted(d for d in os.listdir(args.root)
                  if os.path.isdir(os.path.join(args.root, d)) and d.lower().startswith("sub"))
    if args.subs:
        want = set(args.subs.split(","))
        subs = [s for s in subs if s in want]
    sessions = []
    for s in subs:
        for f in sorted(os.listdir(os.path.join(args.root, s))):
            if f.endswith("_video.avi"):
                sessions.append((s, f))
    if args.max_sessions:
        sessions = sessions[:args.max_sessions]
    print(f"total sessions: {len(sessions)}  (subs={len(subs)})", flush=True)

    merged_path = os.path.join(args.out_root, "all_sessions_features.csv")
    os.makedirs(args.out_root, exist_ok=True)
    lock = threading.Lock()
    header_written = False
    status = {}
    # 已入库的 session_id(续传时避免重复追加)
    done_ids = set()
    if os.path.isfile(merged_path):
        try:
            with open(merged_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("session_id"):
                        done_ids.add(r["session_id"])
        except Exception:
            pass
    print(f"already done in merged CSV: {len(done_ids)}", flush=True)

    def write_row(row):
        nonlocal header_written
        with lock:
            new = not os.path.isfile(merged_path) or os.path.getsize(merged_path) == 0
            with open(merged_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
                w.writerow(row)

    def worker(item):
        s, f = item
        sid0 = f[: -len("_video.avi")]
        if sid0 in done_ids:
            return sid0, "skip(in-csv)", None  # 已在合并 CSV,不再处理
        r = process_session(s, f, args.root, args.out_root, None)
        if r is None:
            return None
        sid, status_, err, row = r[0], r[1], r[2], r[3] if len(r) > 3 else None
        if row is not None:
            write_row(row)
        return sid, status_, err

    t_start = time.time()
    done, fail = 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, item): item for item in sessions}
        for i, fut in enumerate(as_completed(futures), 1):
            item = futures[fut]
            try:
                res = fut.result()
                if res is None:
                    continue
                sid, st, err = res
                status[sid] = st
                if st.startswith("OK"):
                    done += 1
                elif st.startswith("FAIL"):
                    fail += 1
                    print(f"[{i}/{len(sessions)}] {item[0]}/{sid}: {st}", flush=True)
                    if err:
                        print("   " + err.replace("\n", "\n   ")[:500], file=sys.stderr)
                else:
                    print(f"[{i}/{len(sessions)}] {item[0]}/{sid}: {st}", flush=True)
            except Exception as e:
                fail += 1
                print(f"[{i}/{len(sessions)}] {item[0]}: EXC {e}", file=sys.stderr)
            if i % 5 == 0:
                print(f"  ...progress {i}/{len(sessions)} ({time.time()-t_start:.0f}s)", flush=True)

    with open(os.path.join(args.out_root, "batch_status.json"), "w",
              encoding="utf-8") as f:
        json.dump({"sessions": len(sessions), "ok": done, "fail": fail,
                   "elapsed_s": round(time.time() - t_start), "status": status},
                  f, ensure_ascii=False, indent=2)
    print(f"[done] ok={done} fail={fail} elapsed={time.time()-t_start:.0f}s")
    print(f"[done] merged CSV: {merged_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
