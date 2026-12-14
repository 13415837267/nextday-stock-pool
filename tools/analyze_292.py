"""第二百九十二轮: 口径内的分档与条件搜索。

口径: T+1 开买 -> T+2 开卖, 单票满仓, 复利连乘(与页面台账一致), 净收益扣 0.1%。
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

FEE = 0.10  # 佣金双边 2.5bp*2 + 印花 5bp = 10bp


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    n = len(r)
    if n == 0:
        return dict(n=0, avg=np.nan, win=np.nan, comp=np.nan, cagr=np.nan, mdd=np.nan, yrs=np.nan)
    net = (r - FEE) / 100.0
    eq = np.cumprod(1 + net.to_numpy())
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq - peak) / peak).min() * 100)
    yrs = 13.16
    return dict(n=n, avg=float(r.mean()), win=float((r > 0).mean() * 100),
                comp=float((eq[-1] - 1) * 100), cagr=float((eq[-1] ** (1 / yrs) - 1) * 100),
                mdd=mdd, yrs=yrs)


def line(d: pd.DataFrame, lab: str) -> None:
    s = stats(d.ret_open)
    if s["n"] < 30:
        return
    print(f"  {lab:26s} n={s['n']:5d} 单笔{s['avg']:+6.3f}% 胜率{s['win']:5.1f}% "
          f"年化{s['cagr']:+7.1f}% 回撤{s['mdd']:6.1f}%")


def binq(d: pd.DataFrame, col: str, q: int = 5, lab: str | None = None) -> None:
    if col not in d or d[col].notna().sum() < 100:
        return
    try:
        b = pd.qcut(d[col], q, duplicates="drop")
    except ValueError:
        return
    print(f"\n-- {lab or col} (分 {q} 档) --")
    for k, g in d.groupby(b, observed=True):
        line(g, str(k))


def main() -> None:
    d = pd.read_parquet("out/feat_292.parquet").dropna(subset=["ret_open"]).copy()
    d = d.sort_values("signal_date").reset_index(drop=True)
    d["dow"] = pd.to_datetime(d.signal_date).dt.dayofweek
    d["year"] = d.signal_date.str[:4].astype(int)
    print(f"样本 {len(d)} 条 {d.signal_date.min()}~{d.signal_date.max()}")
    line(d, "全部计划")
    print("\n== 按未买原因 ==")
    for k in ("exec", "gap", "pool", "score", "other"):
        line(d[d.cat == k], k)

    for c in ("score", "gap_pct", "pool_n", "breadth", "mkt_dev20", "pct_t", "clv",
              "amp", "turn", "mom5", "mom20", "vr5", "dist20", "ma20_dev", "mcap_ln"):
        binq(d, c)

    print("\n-- 星期 --")
    for k, g in d.groupby("dow"):
        line(g, f"周{k + 1}")
    print("\n-- 是否涨停收盘 --")
    for k, g in d.groupby("limit_up"):
        line(g, f"limit_up={k}")

    print("\n== 逐年 ==")
    for y, g in d.groupby("year"):
        s = stats(g.ret_open)
        print(f"  {y} n={s['n']:4d} 单笔{s['avg']:+6.3f}% 胜率{s['win']:5.1f}% 年复利{s['comp']:+7.1f}%")

    # ---- 二维交叉: score x gap ----
    print("\n== score x gap 交叉(单笔均值/胜率/n) ==")
    d["s_bin"] = pd.cut(d.score, [0, 0.8, 1.0, 1.3, 1.6, 3.0])
    d["g_bin"] = pd.cut(d.gap_pct, [-11, -3, -2, -1, 0, 1, 4])
    pv = d.pivot_table(index="s_bin", columns="g_bin", values="ret_open",
                       aggfunc=["mean", "count"], observed=True)
    print(pv.round(3).to_string())


if __name__ == "__main__":
    main()
