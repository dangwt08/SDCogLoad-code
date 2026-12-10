#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""make_zips.py - finish CHECKSUMS.sha256 and build the release archives.

Documentation and data are separated: SDCogLoad_docs.zip carries only the
description and verification files, so a reader can fetch 4 MB instead of 15 GB.
"""
from __future__ import annotations
import argparse, hashlib, os, sys, time, zipfile

ROOT = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\SDCogLoad"
OUT = r"D:\1 DeepSeek Harness\rppg-hrv\sd_release\package"
os.makedirs(OUT, exist_ok=True)
CK = os.path.join(ROOT, "CHECKSUMS.sha256")
DOCS = {"README.md", "LICENSE.txt", "environment.yml", "CHECKSUMS.sha256"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def complete_checksums():
    have = set()
    if os.path.exists(CK):
        for line in open(CK, encoding="utf-8"):
            parts = line.strip().split("  ", 1)
            if len(parts) == 2:
                have.add(parts[1].replace("/", os.sep))
    missing = []
    for dp, _, fns in os.walk(ROOT):
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), ROOT)
            if rel == "CHECKSUMS.sha256":
                continue
            if rel not in have:
                missing.append(rel)
    if missing:
        with open(CK, "a", encoding="utf-8", newline="\n") as f:
            for rel in missing:
                f.write("%s  %s\n" % (sha256(os.path.join(ROOT, rel)), rel.replace(os.sep, "/")))
    print("[checksum] added=%d total=%d" % (len(missing), sum(1 for _ in open(CK, encoding="utf-8"))), flush=True)


def classify():
    docs, tables, signals, videos = [], [], [], []
    for dp, _, fns in os.walk(ROOT):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            if fn in DOCS and os.path.dirname(rel) == "":
                docs.append((p, rel))
            elif fn == "video.mp4":
                videos.append((p, rel))
            elif fn in ("au.csv", "ecg.csv", "bvp.csv", "performance.txt"):
                signals.append((p, rel))
            else:
                tables.append((p, rel))
    return docs, tables, signals, videos


def build(name, items, method, compresslevel=None):
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        os.remove(dst)
    t0 = time.time()
    with zipfile.ZipFile(dst, "w", compression=method, compresslevel=compresslevel, allowZip64=True) as z:
        for p, rel in items:
            z.write(p, arcname="SDCogLoad/" + rel)
    print("[zip] %-28s files=%6d  %7.2f GB  %.0fs" % (name, len(items), os.path.getsize(dst) / 1e9, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list: docs,tables,signals,videos")
    args = ap.parse_args()
    complete_checksums()
    docs, tables, signals, videos = classify()
    print("[plan] docs=%d tables=%d signals=%d videos=%d" % (len(docs), len(tables), len(signals), len(videos)), flush=True)
    want = set(x.strip() for x in args.only.split(",") if x.strip()) or {"docs", "tables", "signals", "videos"}
    if "docs" in want:
        build("SDCogLoad_docs.zip", docs, zipfile.ZIP_DEFLATED, 9)
    if "tables" in want:
        build("SDCogLoad_tables.zip", tables, zipfile.ZIP_DEFLATED, 9)
    if "signals" in want:
        build("SDCogLoad_signals.zip", signals, zipfile.ZIP_DEFLATED, 1)
    if "videos" in want:
        build("SDCogLoad_videos.zip", videos, zipfile.ZIP_STORED)
    print("[done] packages in", OUT, flush=True)


if __name__ == "__main__":
    main()
