#!/usr/bin/env python
"""
parse_behavior_log.py — 解析任务行为日志(T.txt),输出认知负荷行为指标。

日志格式(UTF-8,制表符分隔):
  第1行: 任务参数(N/字符大小/组数/组内题数/组内目标字符数/呈现时间/字符间隔/组间隔)
  第2行: 表头 Index/组号/题号/时间(ms)/字符/反应时(ms)/正误
  其余:   试次记录。正误: 空=无反应(非目标), -1=漏(目标未响应), 0=错, 1=对

输出指标(行为层面,认知负荷的直接度量):
  n_trials, n_targets, mean_rt(ms), rt_sd(ms), rt_cv,
  accuracy(正确/总试次), hit_rate(目标命中率), miss_rate, false_alarm_rate

用法:
  python parse_behavior_log.py <T.txt> [--outdir out_behavior]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np


def parse_log(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    if len(lines) < 3:
        raise ValueError("日志行数不足")
    params = {}
    m = re.findall(r"([\u4e00-\u9fffA-Za-z（）()]+)[:：]\s*([\d.]+)", lines[0])
    for k, v in m:
        params[k.strip()] = float(v) if "." in v else int(v)

    trials = []
    for ln in lines[2:]:
        parts = ln.split("\t")
        if len(parts) < 7:
            continue
        try:
            idx, grp, trial = int(parts[0]), int(parts[1]), int(parts[2])
            t_ms = int(parts[3])
            char = parts[4].strip()
            rt = float(parts[5]) if parts[5].strip() else None
            resp = parts[6].strip()
        except (ValueError, IndexError):
            continue
        trials.append({"index": idx, "group": grp, "trial": trial,
                       "time_ms": t_ms, "char": char, "rt_ms": rt,
                       "resp": resp})

    rts = np.array([t["rt_ms"] for t in trials if t["rt_ms"] is not None], float)
    n = len(trials)
    n_resp = len(rts)
    n_target = sum(1 for t in trials if t["resp"] in ("1", "-1", "0"))
    hit = sum(1 for t in trials if t["resp"] == "1")
    miss = sum(1 for t in trials if t["resp"] == "-1")
    wrong = sum(1 for t in trials if t["resp"] == "0")
    correct_noresp = sum(1 for t in trials if t["resp"] == "")

    return {
        "params": params,
        "n_trials": n,
        "n_targets": n_target,
        "n_response": n_resp,
        "mean_rt_ms": round(float(rts.mean()), 1) if len(rts) else None,
        "rt_sd_ms": round(float(rts.std(ddof=1)), 1) if len(rts) > 1 else None,
        "rt_cv": round(float(rts.std(ddof=1) / rts.mean()), 4) if len(rts) > 1 else None,
        "rt_median_ms": round(float(np.median(rts)), 1) if len(rts) else None,
        "accuracy_pct": round((hit + correct_noresp) / n * 100, 2) if n else None,
        "hit_rate_pct": round(hit / n_target * 100, 2) if n_target else None,
        "miss_rate_pct": round(miss / n_target * 100, 2) if n_target else None,
        "false_alarm_rate_pct": round(wrong / max(n - n_target, 1) * 100, 2) if n else None,
        "correct_noresp": correct_noresp,
        "trials": trials,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="任务行为日志解析")
    ap.add_argument("log", help="T.txt 行为日志")
    ap.add_argument("--outdir", default="out_behavior")
    args = ap.parse_args()

    if not os.path.isfile(args.log):
        print("[error] 文件不存在", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)

    res = parse_log(args.log)
    print(json.dumps({k: v for k, v in res.items() if k != "trials"},
                     ensure_ascii=False, indent=2))
    name = os.path.splitext(os.path.basename(args.log))[0]
    with open(os.path.join(args.outdir, f"{name}_behavior.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("[done]", os.path.join(args.outdir, f"{name}_behavior.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
