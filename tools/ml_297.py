"""第二百九十七轮: 用模型替代人工评分排序。

约束不变: 每天一只, T+1 开买 T+2 开卖; 只改"选哪只"。
输入 out/feat_297.parquet (10 池 rank1-5 候选 + 11 个特征)。
做法: 滚动训练(每年用之前全部数据训练, 预测下一年), 在池深规则选定的池里
      挑模型预测收益最高的那只, 与现有 score top1 对比。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEE = 0.10
FEATS = ["pct_t", "clv", "amp", "turn", "mom5", "mom20", "dist20",
         "ma20_dev", "vr5", "mcap_ln", "breadth", "mkt_dev20", "score"]


def stat(r: np.ndarray, yrs: float) -> str:
    net = (r - FEE) / 100
    eq = np.cumprod(1 + net)
    mdd = float(((eq / np.maximum.accumulate(eq)) - 1).min() * 100)
    cagr = float((eq[-1] ** (1 / yrs) - 1) * 100)
    return (f"n={len(r):4d} 单笔 {r.mean():+.3f}% 胜率 {(r > 0).mean()*100:4.1f}% "
            f"年化 {cagr:+6.1f}% 回撤 {mdd:6.1f}%")


def main() -> None:
    d = pd.read_parquet("out/feat_297.parquet").dropna(subset=["ret"]).copy()
    t = pd.read_parquet("out/cand_294.parquet")
    dn = t[t["mode"] == "__dip_n__"].set_index("date").pool_n
    d["pn"] = d["date"].map(dn)
    d["y"] = d["date"].str[:4].astype(int)
    d = d.sort_values(["date", "mode", "rank"])
    print(f"候选 {len(d)} 条, 年份 {d.y.min()}~{d.y.max()}")

    # 每天每个池的 rank1 (baseline = 现役 score 排序)
    def cur_mode(pn):
        return "dip" if pn >= 41 else ("momentum" if pn >= 21 else "oversold")

    d["pick_mode"] = d["pn"].map(cur_mode)
    base = d[(d["rank"] == 1) & (d["mode"] == d["pick_mode"])].set_index("date")["ret"]

    # 滚动训练
    preds = []
    for year in range(2016, d.y.max() + 1):
        tr = d[d.y < year]
        te = d[d.y == year]
        if len(tr) < 5000 or len(te) < 100:
            continue
        Xtr = tr[FEATS].astype(float)
        ytr = tr["ret"].astype(float)
        m = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.05,
                                          min_samples_leaf=50, random_state=42)
        m.fit(Xtr, ytr)
        te = te.copy()
        te["pred"] = m.predict(te[FEATS].astype(float))
        sel = te[te["mode"] == te["pick_mode"]]
        if sel.empty:
            continue
        best = sel.sort_values("pred").groupby("date").head(1).set_index("date")["ret"]
        for dt, v in best.items():
            preds.append({"date": dt, "ret": v, "y": year})
    pr = pd.DataFrame(preds).set_index("date")["ret"]
    yrs = len(base) / 244
    print(f"\nbaseline(score top1): {stat(base.to_numpy(), yrs)}")
    print(f"模型选票           : {stat(pr.to_numpy(), len(pr) / 244)}")
    print(f"重合度: {len(set(pr.index) & set(base.index))} 天")

    # 年度对比
    print("\n逐年:")
    for y in range(2016, d.y.max() + 1):
        b = base[base.index.str[:4] == str(y)]
        p = pr[pr.index.str[:4] == str(y)]
        if len(b) < 30:
            continue
        print(f"  {y} baseline {b.mean():+.3f}% ({len(b)})  模型 {p.mean():+.3f}% ({len(p)})  差 {(p.mean()-b.mean()):+.3f}pp")


if __name__ == "__main__":
    main()
