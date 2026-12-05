# -*- coding: utf-8 -*-
"""第280轮: 风控日被承接线挡掉的 1598 条计划, 虚拟收益如何分布。

思路: 风控日(T 日 trade_ok=False)要求 T+1 缺口 <= -2.5% 才买, 否则空仓。
      但"风控"是 T 日收盘的判断, T+1 开盘时市场可能已经反转 ——
      9:25 集合竞价给出的是**当天全市场的开盘价**, 这是决策时点已知的信息。
      若"T+1 全市场高开"的日子虚拟收益显著更高, 说明风控可以用开盘宽度修正。

数据: out/tr280.parquet 的 skip 记录 + data/panel 的价格。
用法: python3 tools/exp_riskopen_280.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def load_px(days: int = 3400) -> pd.DataFrame:
    files = sorted(glob.glob("data/panel/*.csv.gz"))[-days:]
    frames = [pd.read_csv(f, usecols=["ts_code", "trade_date", "open", "close", "pre_close",
                                      "pct", "factor", "is_paused"],
                          dtype={"ts_code": "str", "trade_date": "str"}) for f in files]
    p = pd.concat(frames, ignore_index=True)
    return p


def main() -> None:
    tr = pd.read_parquet("out/tr280.parquet")
    sk = tr[tr["ret_pct"].isna()].copy()
    sk = sk[sk["note"].astype(str).str.contains("未达承接线", na=False)].copy()
    sk["gap"] = sk["gap_pct"].astype(float)
    print(f"风控日承接线跳过 {len(sk):,} 条  {sk['signal_date'].min()} ~ {sk['signal_date'].max()}")

    p = load_px()
    p = p[p["is_paused"] == 0]
    # 全市场次日开盘涨跌幅中位数(相对前收) —— T+1 开盘 9:25 即可见
    p["og"] = (p["open"] / p["pre_close"].replace(0, np.nan) - 1) * 100
    mo = p.groupby("trade_date")["og"].median().rename("mkt_open")
    # 全市场次日涨跌中位数(T 日收盘可见, 作对照)
    mr = p.groupby("trade_date")["pct"].median().rename("mkt_ret")

    # 复权: 同票同 k
    lastf = p.groupby("ts_code", sort=False)["factor"].last()
    p["k"] = p["factor"] / p["ts_code"].map(lastf)
    p["oa"] = p["open"] * p["k"]
    p["ca"] = p["close"] * p["k"]
    g = p.groupby("ts_code", sort=False)
    p["n1open"] = g["oa"].shift(-1)
    p["n2close"] = g["ca"].shift(-2)
    # 买入日 = signal_date 的下一交易日; 用 signal_date 索引 shift 出来的就是次日
    px = p[["ts_code", "trade_date", "oa", "ca", "n1open", "n2close"]].copy()
    # 需要 signal_date 当日的行, 其 n1open = T+1 开盘, n2close = T+2 收盘
    sk["code6"] = sk["code"].astype(str).str[:6]
    px["code6"] = px["ts_code"].str[:6]
    m = sk.merge(px[["code6", "trade_date", "n1open", "n2close"]],
                 left_on=["code6", "signal_date"], right_on=["code6", "trade_date"],
                 how="left", suffixes=("", "_px"))
    m["vret"] = (m["n2close"] / m["n1open"] - 1) * 100
    m = m.dropna(subset=["vret"])
    # 市场开盘涨幅的日期对齐: signal_date 的下一交易日, 这里用 shift 后的映射
    dates = sorted(p["trade_date"].unique())
    nxt = {d: dates[i + 1] for i, d in enumerate(dates[:-1])}
    m["mkt_open"] = m["signal_date"].map(lambda d: mo.get(nxt.get(d, ""), np.nan))
    m["mkt_ret"] = m["signal_date"].map(mr)
    print(f"可算虚拟收益 {len(m):,} 条  均值 {m['vret'].mean():+.3f}%  胜率 {(m['vret']>0).mean()*100:.1f}%")

    print("\n=== 按缺口分档 ===")
    m["gb"] = pd.cut(m["gap"], [-99, -2.5, -2.0, -1.0, 0, 1.0, 99])
    print(m.groupby("gb", observed=True).agg(
        n=("vret", "size"), mean=("vret", "mean"),
        win=("vret", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    print("\n=== 按 T+1 全市场开盘涨幅分档 ===")
    m["mb"] = pd.cut(m["mkt_open"], [-99, -1.0, -0.3, 0.3, 1.0, 99])
    print(m.groupby("mb", observed=True).agg(
        n=("vret", "size"), mean=("vret", "mean"),
        win=("vret", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    print("\n=== 缺口 × 市场开盘 交叉 ===")
    print(m.pivot_table(index="gb", columns="mb", values="vret",
                        aggfunc=["size", "mean"], observed=True).round(2).to_string())

    print("\n=== 只看缺口 > -1 的浅口票, 按市场开盘分档 ===")
    s = m[m["gap"] > -1.0]
    print(s.groupby("mb", observed=True).agg(
        n=("vret", "size"), mean=("vret", "mean"),
        win=("vret", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    print("\n=== 分半窗(按市场开盘 > +0.5%) ===")
    m["half"] = np.where(m["signal_date"] < "20200101", "A13-19", "B20-26")
    m["hot"] = m["mkt_open"] > 0.5
    print(m.groupby(["half", "hot"], observed=True).agg(
        n=("vret", "size"), mean=("vret", "mean"),
        win=("vret", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    m.to_parquet("out/skip280.parquet")


if __name__ == "__main__":
    main()
