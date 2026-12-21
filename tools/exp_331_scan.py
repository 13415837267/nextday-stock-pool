# -*- coding: utf-8 -*-
"""第331轮: 扩池变体与复合条件筛选(逐笔近似, 在330规则之上叠加评估)。

基线仓位 = 329 实际 pos_frac 先套 330 扩池 x1.5(封顶1), 再评估候选增量规则。
候选: 相对扩池、缩池折扣、扩池x池档交互、连续扩池、池深动量、宽度变化等。
采纳标准: 3200/末1500/A半/B半 卡玛同升 + 置换检验 + 平台, 缺一不采纳。
"""
import numpy as np
import pandas as pd

df = pd.read_csv("output/exp_330_trades.csv")
df = df.sort_values("signal_date").reset_index(drop=True)
df["prev_pool"] = df.pool_n.shift(1)
df["pool_chg"] = df.pool_n - df.prev_pool
df["chg_rel"] = df.pool_chg / df.prev_pool.clip(lower=1)
df["chg3"] = df.pool_n - df.pool_n.shift(3)
df["expand_yday"] = (df.pool_chg.shift(1) >= 15)
df["breadth_chg"] = df.sig_breadth_close - df.sig_breadth_close.shift(1)
df["pool_rate_chg"] = df.pool_rate - df.pool_rate.shift(1)

# 330 基线仓位
pos330 = np.where(df.pool_chg >= 15, np.minimum(df.pos_frac * 1.5, 1.0), df.pos_frac)


def metrics(pos):
    r = pos * df.ret_pct.values / 100 + (1 - pos) * 0.015 / 242
    out = {}
    for name, sl in [("3200", slice(None)), ("1500", slice(-1500, None)),
                     ("A", df.signal_date.values < 20200101), ("B", df.signal_date.values >= 20200101)]:
        rr = r[sl] if isinstance(sl, slice) else r[sl]
        nav = np.cumprod(1 + rr)
        dd = (nav / np.maximum.accumulate(nav) - 1).min() * 100
        ann = (nav[-1] ** (252 / len(rr)) - 1) * 100
        out[name] = (ann, dd, ann / abs(dd))
    return out


base = metrics(pos330)
print("330基线近似:", {k: tuple(round(x, 2) for x in v) for k, v in base.items()})

CANDS = {
    "相对扩池>=50% x1.5": (df.chg_rel >= 0.5, 1.5),
    "相对扩池>=100% x1.5": (df.chg_rel >= 1.0, 1.5),
    "缩池<=-15 x0.5": (df.pool_chg <= -15, 0.5),
    "缩池<=-25 x0.5": (df.pool_chg <= -25, 0.5),
    "缩池<=-15 x0.7": (df.pool_chg <= -15, 0.7),
    "扩池且21-41档 x1.33(叠330)": ((df.pool_chg >= 15) & (df.pool_n >= 21) & (df.pool_n < 41), 1.33),
    "连续扩池 x1.5": ((df.pool_chg >= 15) & df.expand_yday.fillna(False), 1.5),
    "3日扩池>=30 x1.5": (df.chg3 >= 30, 1.5),
    "3日缩池<=-30 x0.5": (df.chg3 <= -30, 0.5),
    "宽度骤升>=0.2 x1.5": (df.breadth_chg >= 0.2, 1.5),
    "宽度骤降<=-0.2 x1.5": (df.breadth_chg <= -0.2, 1.5),
    "池占比升>=0.003 x1.5": (df.pool_rate_chg >= 0.003, 1.5),
    "扩池且平静带 x1.5": ((df.pool_chg >= 15) & (df.sig_mkt_med_close.abs() <= 0.5), 1.5),
    "扩池且恐慌 x1.5": ((df.pool_chg >= 15) & (df.sig_mkt_med_close <= -2.0), 1.5),
    "极端扩池>=40 x1.5(叠330)": (df.pool_chg >= 40, 1.5),
    "极端扩池>=60 x2(叠330)": (df.pool_chg >= 60, 2.0),
}

for name, (mask, mult) in CANDS.items():
    m = mask.fillna(False).values
    pos = np.where(m, np.minimum(pos330 * mult, 1.0), pos330)
    met = metrics(pos)
    d = {k: round(met[k][2] - base[k][2], 3) for k in met}
    sub = df[m]
    print(f"{name:28s} n={m.sum():4d} 单笔{sub.ret_pct.mean():+.3f}% "
          f"A{sub[sub.signal_date<20200101].ret_pct.mean():+.3f} B{sub[sub.signal_date>=20200101].ret_pct.mean():+.3f} "
          f"Δ卡玛 {d} 3200年化{met['3200'][0]:.2f} 回撤{met['3200'][1]:.2f}")
