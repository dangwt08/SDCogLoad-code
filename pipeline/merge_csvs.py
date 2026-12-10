# -*- coding: utf-8 -*-
"""合并多个 all_sessions_features.csv（按 subject+session_id 去重）。

用法:
    run.bat merge_csvs.py <csv1> <csv2> [<csv3> ...] <输出.csv>

行为:
    - 表头取第一个文件的，其余文件表头必须一致
    - 按 (subject, session_id) 去重，重复行保留先出现的
    - 输出 UTF-8 无 BOM
"""
import csv
import sys


def merge(files: list[str], out: str) -> None:
    header = None
    seen: set[tuple[str, ...]] = set()
    rows: list[list[str]] = []

    for f in files:
        with open(f, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            h = next(reader, None)
            if h is None:
                continue
            if header is None:
                header = h
            elif h != header:
                raise SystemExit(f"表头不一致: {f}")
            for row in reader:
                if not row:
                    continue
                key = (row[0], row[1]) if len(row) > 1 else (row[0],)
                if key not in seen:
                    seen.add(key)
                    rows.append(row)

    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"merged {len(rows)} rows -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    merge(sys.argv[1:-1], sys.argv[-1])
