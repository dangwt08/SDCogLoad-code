#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""package_sd.py - assemble the Scientific Data release tree (SDCogLoad/).

Sources
  RAW      E:\已完成实验数据\已上传网盘\subN\<s>-<lvl>-<trial><T|R>_{video.avi,ECG.csv,_log,.txt}
  DERIVED  ..\batch_out, ..\batch_out2..7   (openface/au_trimmed.csv, multimodal_features.csv)
  FILL40   ..\sd_release\derived_fill40     (rest segments of sub1/sub2, backfill)
  BVP      ..\sd_release\bvp\<subj>\<seg>_bvp.csv
  VIDEO480 ..\sd_release\video480\<subj>\<seg>.mp4      (produced by the re-encode step)
  FEATS    ..\batch_out\all_sessions_features_trimmed.csv
  TLX raw  ..\data\NASA-TLX（认知与表情）_756_756.xlsx  sheet 原始数据  -> session per (subject, level)

Usage
  python package_sd.py --dry-run          # inventory only, writes packaging_log.csv
  python package_sd.py --copy             # build the tree (no checksums)
  python package_sd.py --copy --checksum  # build + CHECKSUMS.sha256 (I/O heavy)
"""
from __future__ import annotations
import argparse, csv, hashlib, os, re, shutil, sys

PROJ = r"D:\1 DeepSeek Harness\rppg-hrv"
RAW = r"E:\已完成实验数据\已上传网盘"
SHARDS = ["batch_out"] + ["batch_out%d" % i for i in range(2, 8)]
FILL40 = os.path.join(PROJ, "sd_release", "derived_fill40")
BVP = os.path.join(PROJ, "sd_release", "bvp")
V480 = os.path.join(PROJ, "sd_release", "video480")
FEATS = os.path.join(PROJ, "batch_out", "all_sessions_features_trimmed.csv")
OUTROOT = os.path.join(PROJ, "sd_release", "SDCogLoad")
QUES = os.path.join(PROJ, "analysis", "out")
TLX_RAW = os.path.join(PROJ, "data", "NASA-TLX（认知与表情）_756_756.xlsx")

SEG = re.compile(r"^(\d+)-(\d+)-(\d+)([TR])$")


def rel_target(subj, lvl, trial, cond):
    return "sub-%03d/level-%d/seg-%02d%s" % (int(subj), int(lvl), int(trial), cond)


def scan_raw():
    """-> dict seg_key -> {subj, lvl, trial, cond, video, ecg, log, perf}"""
    inv = {}
    for subj in sorted(os.listdir(RAW)):
        sp = os.path.join(RAW, subj)
        if not os.path.isdir(sp):
            continue
        for fn in os.listdir(sp):
            base, ext = os.path.splitext(fn)
            m = None
            if ext == ".avi" and base.endswith("_video"):
                m = SEG.match(base[:-6]); kind = "video"
            elif ext == ".csv" and base.endswith("_ECG"):
                m = SEG.match(base[:-4]); kind = "ecg"
            elif ext == ".txt":
                m = SEG.match(base); kind = "perf"
            elif ext == "" and base.endswith("_log"):
                m = SEG.match(base[:-4]); kind = "log"
            if not m:
                continue
            key = m.group(0)
            e = inv.setdefault(key, {"subj": subj.replace("sub", ""), "dir": subj,
                                      "lvl": m.group(2), "trial": m.group(3), "cond": m.group(4)})
            e[kind] = os.path.join(sp, fn)
    return inv


def scan_derived():
    """-> dict seg_key -> {'au': path, 'feat': path} from all shards (fill40 takes precedence)"""
    d = {}
    for root in [os.path.join(PROJ, s) for s in SHARDS] + [FILL40]:
        if not os.path.isdir(root):
            continue
        for subj in os.listdir(root):
            sp = os.path.join(root, subj)
            if not os.path.isdir(sp):
                continue
            for seg in os.listdir(sp):
                if not SEG.match(seg):
                    continue
                q = os.path.join(sp, seg)
                e = d.setdefault(seg, {})
                au = os.path.join(q, "openface", "au_trimmed.csv")
                fe = os.path.join(q, "multimodal_features.csv")
                if os.path.exists(au):
                    e["au"] = au
                if os.path.exists(fe):
                    e["feat"] = fe
    return d


def scan_bvp():
    d = {}
    if not os.path.isdir(BVP):
        return d
    for subj in os.listdir(BVP):
        sp = os.path.join(BVP, subj)
        if not os.path.isdir(sp):
            continue
        for fn in os.listdir(sp):
            if fn.endswith("_bvp.csv"):
                d[fn[:-8]] = os.path.join(sp, fn)
    return d


def session_map():
    """(subject:int, level:int) -> session:int, from the NASA-TLX raw sheet."""
    try:
        import pandas as pd
        raw = pd.read_excel(TLX_RAW, sheet_name="原始数据")
        raw = raw.rename(columns={"1、您的编号": "subj", "4、实验次数": "session",
                                  "5、您刚刚完成的是哪一种n-back任务？": "cat"})
        raw = raw[raw.cat.isin([2, 3, 4, 5])].copy()
        raw["level"] = raw["cat"] - 1
        m = {}
        for _, r in raw.iterrows():
            try:
                m[(int(r.subj), int(r.level))] = int(r.session)
            except Exception:
                pass
        return m
    except Exception as e:
        print("[warn] session map unavailable:", e, file=sys.stderr)
        return {}


def count_rows(p):
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="actually build the tree")
    ap.add_argument("--checksum", action="store_true", help="write CHECKSUMS.sha256")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-video", action="store_true", help="do not require the 480p mp4")
    ap.add_argument("--include-excluded", action="store_true", help="also inventory the 10 short task segments that are not released")
    args = ap.parse_args()

    raw = scan_raw()
    der = scan_derived()
    bvp = scan_bvp()
    sess = session_map()
    print("[scan] raw segments=%d  derived=%d  bvp=%d  session-map entries=%d"
          % (len(raw), len(der), len(bvp), len(sess)))

    feats = {}
    if os.path.exists(FEATS):
        with open(FEATS, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                feats[row["session_id"]] = row
    print("[scan] feature rows=%d" % len(feats))

    keys = sorted(raw, key=lambda k: (int(raw[k]["subj"]), int(raw[k]["lvl"]), int(raw[k]["trial"]), raw[k]["cond"]))
    if not args.include_excluded:
        keys = [k for k in keys if feats.get(k)]
    if args.limit:
        keys = keys[: args.limit]

    if args.copy:
        os.makedirs(os.path.join(OUTROOT, "features"), exist_ok=True)
        os.makedirs(os.path.join(OUTROOT, "questionnaires"), exist_ok=True)

    logrows = []
    checks = []
    for k in keys:
        e = raw[k]
        subj, lvl, trial, cond = e["subj"], e["lvl"], e["trial"], e["cond"]
        rel = rel_target(subj, lvl, trial, cond)
        dd = der.get(k, {})
        v480 = os.path.join(V480, e.get("dir", "sub" + subj), k + ".mp4")
        row = {
            "segment_id": k, "subject": "sub-%03d" % int(subj), "level": lvl,
            "session": sess.get((int(subj), int(lvl)), ""), "trial": trial, "condition": "task" if cond == "T" else "rest",
            "video": int(os.path.exists(v480)),
            "ecg": int(bool(e.get("ecg"))), "bvp": int(bool(bvp.get(k))),
            "au": int(bool(dd.get("au"))),
            "perf": int(bool(e.get("perf"))), "feature_row": int(bool(feats.get(k))),
            "in_release": int(bool(feats.get(k))),
            "au_rows": count_rows(dd["au"]) if dd.get("au") else 0,
        }
        # the per-segment multimodal_features.csv is not shipped: the release carries one
        # consolidated feature table, so completeness does not depend on that file
        row["complete"] = int(bool(all([row["ecg"], row["bvp"], row["au"], row["feature_row"]]))
                              and bool(row["video"] or args.skip_video))
        logrows.append(row)

        if args.copy:
            dst = os.path.join(OUTROOT, rel)
            os.makedirs(dst, exist_ok=True)
            pairs = []
            if os.path.exists(v480):
                pairs.append((v480, os.path.join(dst, "video.mp4")))
            if e.get("ecg"):
                pairs.append((e["ecg"], os.path.join(dst, "ecg.csv")))
            if bvp.get(k):
                pairs.append((bvp[k], os.path.join(dst, "bvp.csv")))
            if dd.get("au"):
                pairs.append((dd["au"], os.path.join(dst, "au.csv")))
            if e.get("perf"):
                pairs.append((e["perf"], os.path.join(dst, "performance.txt")))
            for s, t in pairs:
                if not os.path.exists(t):
                    shutil.copyfile(s, t)
                if args.checksum:
                    checks.append("%s  %s" % (sha256(t), os.path.relpath(t, OUTROOT).replace("\\", "/")))

    logpath = os.path.join(PROJ, "sd_release", "packaging_log.csv")
    with open(logpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(logrows[0].keys()))
        w.writeheader()
        w.writerows(logrows)
    n = len(logrows)
    comp = sum(r["complete"] for r in logrows)
    print("[log] %s" % logpath)
    print("[summary] segments=%d  complete=%d (%.1f%%)" % (n, comp, 100.0 * comp / max(1, n)))
    for f in ("ecg", "bvp", "au", "feature_row", "perf", "video"):
        have = sum(1 for r in logrows if r[f] not in (0, ""))
        print("   %-12s present=%d" % (f, have))

    if args.copy:
        # manifest / participants / feature table / questionnaires
        with open(os.path.join(OUTROOT, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(logrows[0].keys()))
            w.writeheader()
            w.writerows(logrows)
        if os.path.exists(FEATS):
            shutil.copyfile(FEATS, os.path.join(OUTROOT, "features", "segment_features.csv"))
        for name, dst in [("subject_table.csv", "participants.csv"),
                          ("tlx_by_block.csv", os.path.join("questionnaires", "nasa_tlx.csv")),
                          ("poms_by_block.csv", os.path.join("questionnaires", "poms.csv"))]:
            src = os.path.join(QUES, name)
            if os.path.exists(src):
                tgt = os.path.join(OUTROOT, dst)
                os.makedirs(os.path.dirname(tgt), exist_ok=True)
                shutil.copyfile(src, tgt)
                print("   copied", dst)
        if args.checksum:
            with open(os.path.join(OUTROOT, "CHECKSUMS.sha256"), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(checks) + "\n")
            print("[checksum] %d files" % len(checks))
        print("[done] tree at", OUTROOT)


if __name__ == "__main__":
    main()
