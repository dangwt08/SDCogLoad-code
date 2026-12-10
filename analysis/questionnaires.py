#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
questionnaires.py — 问卷数据导入与对齐。

映射(用户确认):
  NASA-TLX 任务类别: 1=实验前基线, 2=1-back, 3=2-back, 4=3-back, 5=4-back
  视频 block: 1~4 = 1~4-back  →  block = 类别 - 1 (类别2~5)
  POMS 任务类别: 同上
输出:
  out/subject_table.csv        被试级: 人口学 + POMS基线 + TLX基线
  out/tlx_by_block.csv         被试×block: TLX总分+六维度 (长表)
  out/poms_by_block.csv        被试×block: POMS总分 (长表, 备用)
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _table_guard
import os, argparse
import numpy as np
import pandas as pd

BASE = r"D:\1 DeepSeek Harness\rppg-hrv\data"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

def load_tlx():
    tlx = pd.read_excel(os.path.join(BASE, "NASA-TLX（认知与表情）_756_756.xlsx"), sheet_name="Sheet1")
    tlx = tlx.rename(columns={
        "编号": "subject", "任务类别": "cat", "总分": "tlx_total",
        "6、脑力需求": "tlx_mental", "7、体力需求": "tlx_physical",
        "8、时间需求": "tlx_temporal", "9、绩效水平": "tlx_perf",
        "10、努力程度": "tlx_effort", "11、受挫程度": "tlx_frust",
    })
    # NASA-TLX 计分: 本实现的绩效量表方向与标准相反(标准锚点为 Perfect->Failure), 需反向;
    # 总分采用 RTLX = 六项均值, 由 1-21 线性换算到 0-100
    tlx["tlx_perf_rev"] = 22 - pd.to_numeric(tlx["tlx_perf"], errors="coerce")
    six = ["tlx_mental", "tlx_physical", "tlx_temporal", "tlx_perf_rev", "tlx_effort", "tlx_frust"]
    for c in six:
        tlx[c] = pd.to_numeric(tlx[c], errors="coerce")
    tlx["tlx_rtlx"] = (tlx[six].mean(axis=1) - 1) / 20 * 100
    tlx["tlx_mental100"] = (tlx["tlx_mental"] - 1) / 20 * 100
    cols = ["subject", "cat", "tlx_total", "tlx_mental", "tlx_physical",
            "tlx_temporal", "tlx_perf", "tlx_perf_rev", "tlx_effort", "tlx_frust",
            "tlx_rtlx", "tlx_mental100"]
    return tlx[cols]

# POMS 计分: 0-4 重编码后, TMD = Σ(30 个负性条目) - Σ(10 个活力条目) + 100
VIGOR_ITEMS = [5, 12, 14, 19, 25, 27, 32, 34, 39, 40]   # Vigor-Activity 分量表

def load_poms():
    poms = pd.read_excel(os.path.join(BASE, "POMS（认知与表情）_751_750.xlsx"))
    item_cols = [c for c in poms.columns if isinstance(c, str) and c.split(".")[0].isdigit()]
    items = poms[item_cols].apply(pd.to_numeric, errors="coerce")
    vigor = [c for c in item_cols if int(c.split(".")[0]) in VIGOR_ITEMS]
    negative = [c for c in item_cols if c not in vigor]
    poms = poms.rename(columns={
        "您的编号": "subject", "您刚刚完成的是哪一种认知任务": "cat", "总分": "poms_total",
        "提交答卷时间": "submitted"})
    poms["poms_tmd"] = ((items[negative].sum(axis=1) - len(negative))
                        - (items[vigor].sum(axis=1) - len(vigor)) + 100.0)
    return poms[["subject", "cat", "poms_total", "poms_tmd", "submitted"]]

def load_demo():
    bi = pd.read_excel(os.path.join(BASE, "基本信息登记（认知与表情）_157_153.xlsx"))
    bi = bi.rename(columns={
        "1、编号": "subject", "4、性别": "sex",
        "5、请输入您的出生日期：": "birth",
        "7、身高（cm）": "height", "8、体重（Kg）": "weight"})
    bd = pd.to_datetime(bi["birth"], errors="coerce")
    ref = pd.Timestamp("2024-06-01")
    age = (ref - bd).dt.days / 365.25
    age = age.where((age > 10) & (age < 80))  # 清理错误出生日期
    demo = pd.DataFrame({
        "subject": bi["subject"], "sex": bi["sex"], "age": age,
        "height": pd.to_numeric(bi["height"], errors="coerce"),
        "weight": pd.to_numeric(bi["weight"], errors="coerce")})
    return demo

def main():
    tlx, poms, demo = load_tlx(), load_poms(), load_demo()
    # 清理越界编号(被试编号应为 1..153; TLX 中存在 154, 属问卷填写错误)
    MAXID = 153
    bad_ids = sorted({int(x) for d_ in (tlx, poms, demo) for x in d_.subject
                      if pd.notna(x) and (int(x) < 1 or int(x) > MAXID)})
    if bad_ids:
        print("剔除越界编号(问卷填写错误):", bad_ids)
    tlx = tlx[~tlx.subject.isin(bad_ids)]
    poms = poms[~poms.subject.isin(bad_ids)]
    demo = demo[~demo.subject.isin(bad_ids)]
    # 同一被试多份登记(如 sub25 两行)取第一条有效
    demo = demo.sort_values("age").groupby("subject", as_index=False).first()

    # TLX 基线(类别1) 与 分block(类别2~5 → block 1~4)
    tlx_base = tlx[tlx.cat == 1][["subject", "tlx_total", "tlx_rtlx"]].rename(
        columns={"tlx_total": "tlx_base_total", "tlx_rtlx": "tlx_base_rtlx"})
    tlx_blk = tlx[tlx.cat.isin([2, 3, 4, 5])].copy()
    tlx_blk["block"] = tlx_blk["cat"] - 1
    tlx_blk = tlx_blk[["subject", "block", "tlx_total", "tlx_mental", "tlx_mental100",
                       "tlx_physical", "tlx_temporal", "tlx_perf", "tlx_perf_rev",
                       "tlx_effort", "tlx_frust", "tlx_rtlx"]].sort_values(["subject", "block"])

    # 基线问卷: 同一被试重复提交时保留最早一条(按提交时间), 避免重复行
    pb = poms[poms.cat == 1].copy()
    pb["submitted"] = pd.to_datetime(pb["submitted"], errors="coerce")
    n_dup_poms = int(pb.subject.duplicated().sum())
    dup_ids_poms = sorted(pb.subject[pb.subject.duplicated()].unique().tolist())
    # poms_base_total 现存放 TMD(0-4 重编码, 负性-活力+100)
    poms_base = (pb.sort_values(["subject", "submitted"]).groupby("subject", as_index=False).first()
                 [["subject", "poms_tmd"]].rename(columns={"poms_tmd": "poms_base_total"}))
    n_dup_tlx = int(tlx_base.subject.duplicated().sum())
    tlx_base = tlx_base.groupby("subject", as_index=False).first()

    # 被试集合 = 人口学 ∪ POMS ∪ TLX: 问卷有记录但缺人口学者不再被静默丢弃
    all_ids = sorted(set(demo.subject) | set(poms_base.subject) | set(tlx_base.subject))
    roster = pd.DataFrame({"subject": all_ids})
    subj = (roster.merge(demo, on="subject", how="left")
                  .merge(poms_base, on="subject", how="left")
                  .merge(tlx_base, on="subject", how="left")
                  .sort_values("subject"))

    tlx_blk.to_csv(os.path.join(OUT, "tlx_by_block.csv"), index=False, encoding="utf-8-sig")
    poms_blk = poms[poms.cat.isin([2, 3, 4, 5])].copy()
    poms_blk["block"] = poms_blk["cat"] - 1
    # 列为兼容下游沿用 poms_total 名称, 内容为 TMD
    (poms_blk[["subject", "block", "poms_tmd"]].rename(columns={"poms_tmd": "poms_total"})
     .sort_values(["subject", "block"]).to_csv(
        os.path.join(OUT, "poms_by_block.csv"), index=False, encoding="utf-8-sig"))
    subj.to_csv(os.path.join(OUT, "subject_table.csv"), index=False, encoding="utf-8-sig")

    # 视频特征表中的被试与问卷覆盖情况
    feat = pd.read_csv(r"D:\1 DeepSeek Harness\rppg-hrv\batch_out\all_sessions_features_trimmed.csv",
                       usecols=["subject"])
    _table_guard.assert_canonical(feat, 'feat')
    vsubs = sorted(set(feat["subject"].str.replace("sub", "").astype(int)))
    qsubs = sorted(set(tlx["subject"].astype(int)))
    missing_in_q = [s for s in vsubs if s not in qsubs]
    print("视频特征表被试数:", len(vsubs))
    print("TLX 覆盖被试数:", len(qsubs))
    print("特征表有但问卷缺 TLX 的被试:", missing_in_q)
    print("TLX 分block行数:", len(tlx_blk), "| 被试×block 完整:", tlx_blk.groupby("subject").size().eq(4).sum(), "/", tlx_blk.subject.nunique())
    print("subject_table:", subj.shape, "| 性别:", subj.sex.value_counts().to_dict(),
          "| 年龄 mean=%.1f sd=%.1f" % (subj.age.mean(), subj.age.std()))
    print("基线去重: POMS 重复行 %d (%s), TLX 重复行 %d" % (n_dup_poms, dup_ids_poms, n_dup_tlx))
    print("被试集合(并集):", len(subj), "| 其中有人口学:", int(subj.sex.notna().sum()),
          "| 有 POMS 基线:", int(subj.poms_base_total.notna().sum()),
          "| 有 TLX 基线:", int(subj.tlx_base_total.notna().sum()))
    no_demo = sorted(subj.loc[subj.sex.isna(), "subject"].tolist())
    no_poms = [s for s in vsubs if s not in set(subj.loc[subj.poms_base_total.notna(), "subject"])]
    print("缺人口学的编号:", no_demo)
    print("视频被试中无 POMS 基线的编号 (%d):" % len(no_poms), no_poms)
    print("[done]")

if __name__ == "__main__":
    main()
