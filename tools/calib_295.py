"""第二百九十五轮: 全史校准跨池规则。

第 294 轮的"池深>=41 用 dip / 21-41 momentum / <21 oversold"是从 1500 日(2020 起)
挖出来的, 属于样本内。本轮用 3200 日候选集(cand_294 3200 版)做样本外检查:
  - 每个池深档, 四个池的 top1 谁最好
  - 规则在全史 / 前后半段 / 逐年是否同向
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEE = 0.10


def stat(r: np.ndarray, yrs: float) -> str:
    if len(r) == 0:
        return "n=0"
    net = (r - FEE) / 100
    eq = np.cumprod(1 + net)
    mdd = float(((eq / np.maximum.accumulate(eq)) - 1).min() * 100)
    cagr = float((eq[-1] ** (1 / yrs) - 1) * 100)
    return (f"n={len(r):4d} 单笔 {r.mean():+.3f}% 胜率 {(r > 0).mean()*100:4.1f}% "
            f"年化 {cagr:+6.1f}% 回撤 {mdd:6.1f}%")


def main() -> None:
    t = pd.read_parquet("out/cand_294.parquet")
    c = t[(t["mode"] != "__dip_n__") & (t["rank"] == 1)].copy()
    dn = t[t["mode"] == "__dip_n__"].set_index("date").pool_n.rename("pn")
    p = c.pivot_table(index="date", columns="mode", values="ret", aggfunc="first").join(dn)
    p["y"] = p.index.str[:4]
    yrs = len(p) / 244
    print(f"日期 {p.index.min()}~{p.index.max()} 共 {len(p)} 天")

    print("\n== 按池深分组: 四池 top1 ==")
    edges = [0, 6, 11, 16, 21, 26, 31, 41, 61, 99999]
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = p[(p.pn >= lo) & (p.pn < hi)]
        if len(g) < 40:
            continue
        row = f"  [{lo:3d},{hi:5d}) n={len(g):4d} |"
        for m in ("dip", "momentum", "oversold", "pullback"):
            v = g[m].dropna()
            row += f" {m[:4]} {v.mean():+6.2f}%" if len(v) else f" {m[:4]}   n/a "
        print(row)

    print("\n== 半段验证: 每档最优池 ==")
    for lab, sub in (("2013-2019", p[p.y < "2020"]), ("2020-2026", p[p.y >= "2020"])):
        print(f"-- {lab} --")
        for lo, hi in ((0, 21), (21, 31), (31, 41), (41, 99999)):
            g = sub[(sub.pn >= lo) & (sub.pn < hi)]
            if len(g) < 30:
                continue
            row = f"  [{lo:3d},{hi:5d}) n={len(g):4d}"
            for m in ("dip", "momentum", "oversold"):
                v = g[m].dropna()
                if len(v):
                    row += f" {m[:4]} {v.mean():+6.2f}%"
            print(row)

    print("\n== 候选规则全史对比 ==")

    def ev(fn, lab):
        r, hs = [], {"A": [], "B": []}
        for d, row in p.iterrows():
            v = fn(row)
            if v is None or pd.isna(v):
                continue
            r.append(v)
            hs["A" if row.y < "2020" else "B"].append(v)
        r = np.array(r)
        a, b = np.array(hs["A"]), np.array(hs["B"])
        print(f"  {lab:34s} {stat(r, yrs)}")
        print(f"      A {a.mean():+.3f}% (n={len(a)}) | B {b.mean():+.3f}% (n={len(b)})")

    ev(lambda r: r.dip, "纯 dip top1")
    ev(lambda r: r.dip if r.pn >= 41 else r.oversold, ">=41 dip / <41 oversold")
    ev(lambda r: r.dip if r.pn >= 41 else (r.momentum if r.pn >= 21 else r.oversold),
       ">=41 dip / 21-41 mom / <21 over (现役)")
    ev(lambda r: r.dip if r.pn >= 31 else r.oversold, ">=31 dip / <31 oversold")
    ev(lambda r: r.dip if r.pn >= 31 else (r.momentum if r.pn >= 21 else r.oversold),
       ">=31 dip / 21-31 mom / <21 over")
    ev(lambda r: r.dip if r.pn >= 61 else r.oversold, ">=61 dip / <61 oversold")
    ev(lambda r: r.dip if r.pn >= 41 else (r.momentum if r.pn >= 31 else r.oversold),
       ">=41 dip / 31-41 mom / <31 over")
    ev(lambda r: r.momentum if r.pn >= 21 else r.oversold, ">=21 momentum / <21 oversold")


if __name__ == "__main__":
    main()
