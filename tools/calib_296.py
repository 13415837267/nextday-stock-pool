"""第二百九十六轮: 五池候选 —— 新增 trend 池, 看能否挤进跨池规则。"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEE = 0.10


def stat(r: np.ndarray, yrs: float) -> str:
    net = (r - FEE) / 100
    eq = np.cumprod(1 + net)
    mdd = float(((eq / np.maximum.accumulate(eq)) - 1).min() * 100)
    cagr = float((eq[-1] ** (1 / yrs) - 1) * 100)
    return (f"n={len(r):4d} 单笔 {r.mean():+.3f}% 胜率 {(r > 0).mean()*100:4.1f}% "
            f"年化 {cagr:+6.1f}% 回撤 {mdd:6.1f}%")


def main() -> None:
    t = pd.read_parquet("out/cand_294.parquet")
    modes = [m for m in t["mode"].unique() if m != "__dip_n__"]
    c = t[(t["mode"] != "__dip_n__") & (t["rank"] == 1)].copy()
    dn = t[t["mode"] == "__dip_n__"].set_index("date").pool_n.rename("pn")
    p = c.pivot_table(index="date", columns="mode", values="ret", aggfunc="first").join(dn)
    p["y"] = p.index.str[:4]
    yrs = len(p) / 244
    print("池:", modes, "天数", len(p))

    print("\n各池 top1 单独:")
    for m in modes:
        v = p[m].dropna()
        if len(v) > 100:
            print(f"  {m:9s} {stat(v.to_numpy(), yrs)}")

    print("\n按池深分组:")
    for lo, hi in ((0, 11), (11, 21), (21, 31), (31, 41), (41, 99999)):
        g = p[(p.pn >= lo) & (p.pn < hi)]
        if len(g) < 40:
            continue
        row = f"  [{lo:3d},{hi:5d}) n={len(g):4d} |"
        for m in modes:
            if m in g:
                v = g[m].dropna()
                if len(v):
                    row += f" {m[:4]} {v.mean():+6.2f}%"
        print(row)

    cur = lambda r: r.dip if r.pn >= 41 else (r.momentum if r.pn >= 21 else r.oversold)
    print("\n规则对比:")
    candidates = {"现役三档": cur,
                  "现役+trend(>=41)": lambda r: r.trend if r.pn >= 41 else cur(r),
                  "trend<21替代over": lambda r: r.trend if r.pn < 21 else cur(r),
                  "21-41用trend": lambda r: r.trend if (21 <= r.pn < 41) else cur(r),
                  "trend全天候": lambda r: r.trend}
    for lab, fn in candidates.items():
        rs, hs = [], {"A": [], "B": []}
        for d, row in p.iterrows():
            try:
                v = fn(row)
            except Exception:  # noqa: BLE001
                continue
            if v is None or pd.isna(v):
                continue
            rs.append(v)
            hs["A" if row.y < "2020" else "B"].append(v)
        r = np.array(rs)
        if len(r) < 100:
            continue
        a, b = np.array(hs["A"]), np.array(hs["B"])
        print(f"  {lab:20s} {stat(r, yrs)} | A {a.mean():+.3f}% B {b.mean():+.3f}%")


if __name__ == "__main__":
    main()
