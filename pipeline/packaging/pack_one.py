#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""pack_one.py - put all 5,880 original recordings into a single ZIP64 archive.

Stored, not deflated: the .avi files are already MPEG-4.
The archive is written to a .part file and renamed only on success.
"""
from __future__ import annotations
import hashlib, os, sys, time, zipfile

RAW = r"E:\已完成实验数据\已上传网盘"
OUT = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\package\SDCogLoad_originals.zip"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(4 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    subs = []
    for s in os.listdir(RAW):
        sp = os.path.join(RAW, s)
        if not os.path.isdir(sp):
            continue
        vids = sorted(fn for fn in os.listdir(sp) if fn.endswith("_video.avi"))
        if vids:
            subs.append((int(s.replace("sub", "")), s, sp, vids))
    subs.sort()
    total = sum(os.path.getsize(os.path.join(sp, v)) for _, _, sp, vids in subs for v in vids)
    nvid = sum(len(v) for _, _, _, v in subs)
    print("[scan] subjects=%d videos=%d total=%.1f GB" % (len(subs), nvid, total / 1e9), flush=True)

    tmp = OUT + ".part"
    t0 = time.time()
    written = 0
    done = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for _, s, sp, vids in subs:
            for fn in vids:
                src = os.path.join(sp, fn)
                z.write(src, arcname="SDCogLoad/" + s + "/" + fn)
                written += os.path.getsize(src)
                done += 1
                if done % 300 == 0:
                    el = time.time() - t0
                    print("  %5d/%d  %7.1f GB  %.0fs  %.0f MB/s" %
                          (done, nvid, written / 1e9, el, written / 1e6 / max(1, el)), flush=True)
    os.replace(tmp, OUT)
    sz = os.path.getsize(OUT)
    print("[zip] %s  %.1f GB  %.0f min" % (os.path.basename(OUT), sz / 1e9, (time.time() - t0) / 60), flush=True)
    print("[hash] computing sha256 ...", flush=True)
    h = sha256(OUT)
    print("[sha256] %s  %s" % (h, os.path.basename(OUT)), flush=True)


if __name__ == "__main__":
    main()
