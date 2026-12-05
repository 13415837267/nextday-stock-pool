# -*- coding: utf-8 -*-
"""第280轮: 全史成交归因 —— 钱从哪里来, 从哪里漏。

输入 out/tr280.parquet (bt_save_280.py 产出, 含 skip 记录)。
用法: python3 tools/attr_280.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def sec(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main() -> None:
    tr = pd.read_parquet("out/tr280.parquet")
    print(f"记录 {len(tr):,} 条, 列: {list(tr.columns)}")
    real = tr[tr["ret_pct"].notna()].copy()
    skip = tr[tr["ret_pct"].isna()].copy()
    print(f"成交 {len(real):,}  跳过 {len(skip):,}")
    print(f"区间 {tr['signal_date'].min()} ~ {tr['signal_date'].max()}")

    sec("A. 跳过原因分布")
    sk = skip.copy()

    def cat(n):
        if not isinstance(n, str):
            return "其他"
        if "评分" in n:
            return "评分门"
        if "承接线" in n:
            return "风控日承接线"
        if "高开" in n:
            return "高开>10%"
        if "缺口" in n:
            return "其他缺口"
        if "领先" in n:
            return "领先度门"
        if "停牌" in n or "一字" in n:
            return "不可成交"
        if "资金" in n:
            return "资金不足"
        return "其他"

    sk["cat"] = sk["note"].map(cat)
    g = sk.groupby("cat").size().sort_values(ascending=False)
    print(g.to_string())
    print("\n逐条原因 top12:")
    print(sk["note"].map(lambda x: str(x)[:24] if isinstance(x, str) else x)
          .value_counts().head(12).to_string())

    sec("B. 成交按年")
    real["y"] = real["signal_date"].astype(str).str[:4]
    gy = real.groupby("y").agg(n=("ret_pct", "size"), mean=("ret_pct", "mean"),
                               win=("ret_pct", lambda s: (s > 0).mean() * 100),
                               tot=("ret_pct", "sum"))
    print(gy.round(3).to_string())

    sec("C. 成交按入场缺口")
    real["gap"] = real["gap_pct"].astype(float)
    bins = [-20, -5, -3, -2, -1, 0, 1, 3, 20]
    real["gb"] = pd.cut(real["gap"], bins)
    print(real.groupby("gb", observed=True).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda s: (s > 0).mean() * 100),
        geo=("ret_pct", lambda s: np.expm1(np.log1p(s / 100).mean()) * 100)).round(3).to_string())

    sec("D. 成交按池深")
    real["pn"] = pd.to_numeric(real["pool_n"], errors="coerce")
    real["pb"] = pd.cut(real["pn"], [0, 10, 15, 20, 30, 40, 60, 9999])
    print(real.groupby("pb", observed=True).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    sec("E. 成交按评分")
    real["sc"] = pd.to_numeric(real["score"], errors="coerce")
    real["sb"] = pd.qcut(real["sc"], 5, duplicates="drop")
    print(real.groupby("sb", observed=True).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    sec("F. 成交按仓位")
    real["pf"] = pd.to_numeric(real["pos_frac"], errors="coerce")
    print(real.groupby(real["pf"].round(2)).agg(
        n=("ret_pct", "size"), mean=("ret_pct", "mean"),
        win=("ret_pct", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    sec("G. 最差 20 笔")
    cols = [c for c in ["signal_date", "code", "name", "buy_date", "sell_date",
                        "ret_pct", "gap_pct", "pool_n", "score", "pos_frac", "note"]
            if c in real.columns]
    print(real.nsmallest(20, "ret_pct")[cols].to_string(index=False))

    sec("H. 最好 10 笔")
    print(real.nlargest(10, "ret_pct")[cols].to_string(index=False))

    sec("I. 是否补位")
    if "_fillin" in real.columns:
        print(real.groupby("_fillin").agg(
            n=("ret_pct", "size"), mean=("ret_pct", "mean"),
            win=("ret_pct", lambda s: (s > 0).mean() * 100)).round(3).to_string())

    sec("J. 卖出 note 里的特殊路径")
    sn = real["note"].map(lambda x: str(x)[:20] if isinstance(x, str) else "")
    print(sn.value_counts().head(12).to_string())


if __name__ == "__main__":
    main()
