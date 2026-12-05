# -*- coding: utf-8 -*-
"""第280轮: 市场压力极值 —— T 日跌停家数, 一条从没进过模型的风控维度。

已用过的市场状态: 指数/MA20、宽度(站上MA20比例)、20日波动率、全市场中位涨跌。
没用过的: **跌停家数**(以及跌停/涨停比)。它与宽度不同 —— 宽度是"趋势位置",
跌停家数是"当天有没有出现流动性危机"。2015-08-24、2024-02-05 这类日子,
宽度不一定最低(前几天更低), 但跌停家数是全周期极值。

用法: python3 tools/exp_limit_280.py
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
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=["ts_code", "trade_date", "close", "low_limit",
                                    "high_limit", "pre_close", "is_paused"],
                        dtype={"ts_code": "str", "trade_date": "str"})
        frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    p = p[(p["is_paused"] == 0) & (p["low_limit"] > 0) & (p["pre_close"] > 0)]
    p["dn"] = (p["close"] <= p["low_limit"] + 0.005).astype("int8")
    p["up"] = (p["close"] >= p["high_limit"] - 0.005).astype("int8")
    g = p.groupby("trade_date").agg(n=("dn", "size"), dn=("dn", "sum"), up=("up", "sum"))
    g["dn_ratio"] = g["dn"] / g["n"] * 100
    g["up_ratio"] = g["up"] / g["n"] * 100
    print("跌停家数分位:", g["dn"].describe(percentiles=[.5, .9, .95, .99]).round(1).to_dict())
    print("跌停家数 top8 日:")
    print(g.nlargest(8, "dn")[["n", "dn", "up", "dn_ratio"]].to_string())

    tr = pd.read_parquet("out/tr280.parquet")
    r = tr[tr["ret_pct"].notna()].copy()
    r["dn"] = r["signal_date"].map(g["dn"])
    r["up"] = r["signal_date"].map(g["up"])
    r["dnr"] = r["signal_date"].map(g["dn_ratio"])
    r["half"] = np.where(r["signal_date"].astype(str) < "20200101", "A13-19", "B20-26")
    print(f"\n成交 {len(r)} 笔")

    print("\n=== 按 T 日跌停家数分档 ===")
    r["db"] = pd.cut(r["dn"], [-1, 2, 5, 10, 20, 50, 100, 9999])
    print(r.groupby("db", observed=True).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda s: (s > 0).mean() * 100),
        worst=("ret_pct", "min")).round(3).to_string())

    print("\n=== 按 T 日跌停占比分档 ===")
    r["rb"] = pd.cut(r["dnr"], [-0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 100])
    print(r.groupby("rb", observed=True).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    print("\n=== 极端日(跌停>=50) 明细 ===")
    x = r[r["dn"] >= 50]
    print(x[["signal_date", "code", "ret_pct", "dn", "up", "gap_pct", "pos_frac"]]
          .sort_values("signal_date").to_string(index=False))

    print("\n=== 极端日(跌停>=20) 分半 ===")
    x = r[r["dn"] >= 20]
    print(x.groupby("half").agg(n=("ret_pct", "size"), mean=("ret_pct", "mean"),
                                win=("ret_pct", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    print("\n=== 跌停>=20 且 仓位<1 的笔 ===")
    print(x[x["pos_frac"].astype(float) < 0.99][["signal_date", "code", "ret_pct", "dn", "pos_frac"]].to_string(index=False))

    g.to_csv("out/limit_daily_280.csv")


if __name__ == "__main__":
    main()
