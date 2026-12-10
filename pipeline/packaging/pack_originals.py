#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""pack_originals.py - split the 287 GB of original recordings into upload packs.

Grouping is by target size, not by subject count, because the only hard evidence we
have is that a 12 GB single file uploads successfully. Each pack is kept safely below
that size so a failed upload costs minutes rather than hours.

  --target-gb 10    ~29 packs of 8-11 GB  (default; below the proven 12 GB limit)
  --target-gb 30    ~10 packs of ~29 GB   (only if the platform allows it)

Nothing is compressed: the .avi files are already MPEG-4, so ZIP_STORED is used and the
only gain is fewer files plus one checksum per pack.
"""
from __future__ import annotations
import argparse, hashlib, os, sys, time, zipfile

RAW = r"E:\已完成实验数据\已上传网盘"
OUT = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\package\originals"
PREFIX = "SDCogLoad_originals"


def subjects():
    out = []
    for s in sorted(os.listdir(RAW)):
        sp = os.path.join(RAW, s)
        if not os.path.isdir(sp):
            continue
        vids = [fn for fn in sorted(os.listdir(sp)) if fn.endswith("_video.avi")]
        if vids:
            out.append((s, sp, vids, sum(os.path.getsize(os.path.join(sp, v)) for v in vids)))
    out.sort(key=lambda x: int(x[0].replace("sub", "")))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gb", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    subs = subjects()
    total = sum(s[3] for s in subs)
    print("[scan] subjects=%d videos=%d total=%.1f GB"
          % (len(subs), sum(len(s[2]) for s in subs), total / 1e9), flush=True)

    target = args.target_gb * 1e9
    packs, cur, cur_sz = [], [], 0
    for s in subs:
        if cur and cur_sz + s[3] > target:
            packs.append(cur)
            cur, cur_sz = [], 0
        cur.append(s)
        cur_sz += s[3]
    if cur:
        packs.append(cur)

    print("[plan] packs=%d target=%.0f GB" % (len(packs), args.target_gb), flush=True)
    if args.dry_run:
        for i, p in enumerate(packs, 1):
            print("   %02d  subjects=%2d  files=%3d  %5.1f GB"
                  % (i, len(p), sum(len(x[2]) for x in p), sum(x[3] for x in p) / 1e9))
        return

    os.makedirs(OUT, exist_ok=True)
    manifest = []
    t0 = time.time()
    for i, p in enumerate(packs, 1):
        name = PREFIX + "_part%02d.zip" % i
        dst = os.path.join(OUT, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 5e8:
            print("[skip] %s exists (%.1f GB)" % (name, os.path.getsize(dst) / 1e9), flush=True)
        else:
            tmp = dst + ".part"
            t1 = time.time()
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
                for s, sp, vids, _ in p:
                    for fn in vids:
                        z.write(os.path.join(sp, fn), arcname="SDCogLoad/" + s + "/" + fn)
            os.replace(tmp, dst)
            print("[pack] %-32s %5.1f GB  %.0fs" % (name, os.path.getsize(dst) / 1e9, time.time() - t1), flush=True)
        manifest.append((name, os.path.getsize(dst), sha256(dst), ",".join(s[0] for s in p)))

    mf = os.path.join(OUT, "PACKS.sha256")
    with open(mf, "w", encoding="utf-8", newline="\n") as f:
        for name, sz, h, _ in manifest:
            f.write("%s  %s\n" % (h, name))
    tot = sum(m[1] for m in manifest)
    print("[done] %d packs, %.1f GB, checksums -> %s (%.0f min)"
          % (len(manifest), tot / 1e9, mf, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
