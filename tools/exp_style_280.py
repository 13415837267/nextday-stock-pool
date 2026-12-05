# -*- coding: utf-8 -*-
"""第280轮: 大小盘风格 —— 2017 年为什么是唯一零收益年。

事实: 3200 日 727 笔, 2017 年 35 笔单笔 +0.113%(全样本 1.587%)。
2017 是"漂亮50"年 —— 小盘股全年阴跌, 大盘股单边上涨。
策略买的是小盘股的"深跌反弹", 小盘整体走弱时, 个股反弹会被系统性卖压压住。

本脚本构造一个只用 T 日及之前数据的风格因子:
    circ_mv = amount / turnover_rate  (第129轮验证过, 与交易所口径一致)
    每日按 circ_mv 分五组, style = 最小20%组等权涨幅 - 最大20%组等权涨幅
    style_ma20 = 风格差的 20 日均值
然后看 727 笔按 style_ma20 分档的期望, 以及分半窗是否稳定。

用法: python3 tools/exp_style_280.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def main() -> None:
    files = sorted(glob.glob("data/panel/*.csv.gz"))[-3400:]
    rows = []
    for f in files:
        d = pd.read_csv(f, usecols=["ts_code", "trade_date", "pct", "amount",
                                    "turnover_rate", "is_paused", "is_st"],
                        dtype={"ts_code": "str", "trade_date": "str"})
        d = d[(d["is_paused"] == 0) & (d["turnover_rate"] > 0) & (d["amount"] > 0)]
        if len(d) < 100:
            continue
        d["mv"] = d["amount"] / (d["turnover_rate"] / 100) / 1e8
        q = pd.qcut(d["mv"], 5, labels=False, duplicates="drop")
        g = d.groupby(q)["pct"].mean()
        if 0 in g.index and 4 in g.index:
            rows.append({"trade_date": d["trade_date"].iloc[0],
                         "small": g.loc[0], "big": g.loc[4],
                         "style": g.loc[0] - g.loc[4], "n": len(d)})
    s = pd.DataFrame(rows).set_index("trade_date").sort_index()
    s["style_ma20"] = s["style"].rolling(20).mean()
    s["style_ma5"] = s["style"].rolling(5).mean()
    print(f"风格序列 {len(s)} 日  style 均值 {s['style'].mean():+.3f}%  std {s['style'].std():.3f}")
    print("最低 5 日:", s.nsmallest(5, "style_ma20")[["style", "style_ma20"]].round(2).to_dict("index"))
    print("最高 5 日:", s.nlargest(5, "style_ma20")[["style", "style_ma20"]].round(2).to_dict("index"))

    tr = pd.read_parquet("out/tr280.parquet")
    r = tr[tr["ret_pct"].notna()].copy()
    r["sty"] = r["signal_date"].map(s["style_ma20"])
    r["sty5"] = r["signal_date"].map(s["style_ma5"])
    r["half"] = np.where(r["signal_date"].astype(str) < "20200101", "A13-19", "B20-26")
    r["y"] = r["signal_date"].astype(str).str[:4]
    r = r.dropna(subset=["sty"])
    print(f"\n成交 {len(r)} 笔有风格值")

    print("\n=== 按 style_ma20 五档 ===")
    r["sb"] = pd.qcut(r["sty"], 5, duplicates="drop")
    print(r.groupby("sb", observed=True).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda x: (x > 0).mean() * 100)).round(3).to_string())

    print("\n=== 五档 × 分半 ===")
    print(r.pivot_table(index="sb", columns="half", values="ret_pct",
                        aggfunc=["size", "mean"], observed=True).round(2).to_string())

    print("\n=== 按年: 风格均值 vs 策略单笔 ===")
    yy = r.groupby("y").agg(n=("ret_pct", "size"), mean=("ret_pct", "mean"),
                            style=("sty", "mean"))
    print(yy.round(3).to_string())

    print("\n=== 若 style_ma20 < 阈值 则不做 ===")
    for thr in [-1.0, -0.5, 0.0, 0.5]:
        d = r[r["sty"] < thr]
        keep = r[r["sty"] >= thr]
        print(f"  <{thr:+.1f}: 剔除 {len(d):3d} 笔 (均值 {d['ret_pct'].mean():+.3f}%)  "
              f"保留 {len(keep):3d} 笔 (均值 {keep['ret_pct'].mean():+.3f}%)")

    print("\n=== 2017 年逐笔 ===")
    print(r[r["y"] == "2017"][["signal_date", "code", "ret_pct", "sty", "gap_pct", "pool_n"]]
          .to_string(index=False))
    s.to_csv("out/style_daily_280.csv")


if __name__ == "__main__":
    main()
