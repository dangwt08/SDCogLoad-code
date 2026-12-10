#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""split_zip.py - cut the archive into upload volumes of a given size.

Byte-split volumes, not independent archives: the parts must be concatenated (or opened
with 7-Zip, which handles .001 natively) before the archive can be unpacked.
"""
from __future__ import annotations
import argparse, hashlib, os, time

SRC = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\package\SDCogLoad_originals.zip"
OUTDIR = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\package\originals"
BUF = 8 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-gb", type=float, default=30.0)
    args = ap.parse_args()

    chunk = int(args.chunk_gb * 1e9)
    total = os.path.getsize(SRC)
    nparts = (total + chunk - 1) // chunk
    print("[split] %s  %.2f GB  -> %d volumes of %.0f GB" % (os.path.basename(SRC), total / 1e9, nparts, args.chunk_gb), flush=True)

    os.makedirs(OUTDIR, exist_ok=True)
    lines = []
    t0 = time.time()
    with open(SRC, "rb") as f:
        for i in range(1, nparts + 1):
            name = "SDCogLoad_originals.zip.%03d" % i
            dst = os.path.join(OUTDIR, name)
            want = min(chunk, total - f.tell())
            h = hashlib.sha256()
            written = 0
            with open(dst, "wb") as g:
                while written < want:
                    buf = f.read(min(BUF, want - written))
                    if not buf:
                        break
                    g.write(buf)
                    h.update(buf)
                    written += len(buf)
            lines.append((h.hexdigest(), name, written))
            print("  %s  %6.2f GB  %s  (%.0fs)" % (name, written / 1e9, h.hexdigest()[:16], time.time() - t0), flush=True)

    with open(os.path.join(OUTDIR, "PARTS.sha256"), "w", encoding="utf-8", newline="\n") as f:
        for h, name, _ in lines:
            f.write("%s  %s\n" % (h, name))
    print("[done] %d volumes, %.0fs" % (len(lines), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
