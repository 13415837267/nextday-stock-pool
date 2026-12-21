# -*- coding: utf-8 -*-
"""第333轮: 二维复合条件扫描(在330基线仓位之上, 逐笔近似筛选)。

单条件空间已在322-332轮测到噪声天花板附近, 本轮系统扫"条件A 且 条件B"
的复合仓位规则。判据不变: 3200/末1500/A/B 四窗口卡玛同升、n>=100。
多重检验警告: 网格越大假阳性越多, 优胜者必须过置换+平台+机制三关。
只用信号日收盘与买入日9:25可见字段, 禁用 buy_*_close 全天字段。
"""
import itertools

import numpy as np
import pandas as pd

df = pd.read_csv("output/exp_330_trades.csv").sort_values("signal_date").reset_index(drop=True)
df["pool_chg"] = df.pool_n - df.pool_n.shift(1)
df["idio_pct"] = df.sig_sig_pct - df.sig_mkt_med_close
pos330 = np.where(df.pool_chg >= 15, np.minimum(df.pos_frac * 1.5, 1.0), df.pos_frac)


def calmar_all(pos):
    r = pos * df.ret_pct.values / 100 + (1 - pos) * 0.015 / 242
    out = []
    for sl in [slice(None), slice(-1500, None),
               df.signal_date.values < 20200101, df.signal_date.values >= 20200101]:
        rr = r[sl]
        nav = np.cumprod(1 + rr)
        dd = (nav / np.maximum.accumulate(nav) - 1).min() * 100
        ann = (nav[-1] ** (252 / len(rr)) - 1) * 100
        out.append((ann, dd, ann / abs(dd)))
    return out


BASE = calmar_all(pos330)
print("330基线:", [(round(a, 2), round(d, 2), round(c, 2)) for a, d, c in BASE])

CONDS = {
    "扩池>=15": df.pool_chg >= 15,
    "池深>=41": df.pool_n >= 41,
    "池深21-41": (df.pool_n >= 21) & (df.pool_n < 41),
    "池深<21": df.pool_n < 21,
    "恐慌<=-2": df.sig_mkt_med_close <= -2.0,
    "平静带": df.sig_mkt_med_close.abs() <= 0.5,
    "市场跌<=-1": df.sig_mkt_med_close <= -1.0,
    "市场涨>=1": df.sig_mkt_med_close >= 1.0,
    "宽度<=0.3": df.sig_breadth_close <= 0.3,
    "宽度>=0.7": df.sig_breadth_close >= 0.7,
    "vsVWAP<=-2": df.vs_vwap <= -2.0,
    "vsVWAP>=0": df.vs_vwap >= 0,
    "自身缺口<=-2": df.gap_pct <= -2.0,
    "自身缺口>=0": df.gap_pct >= 0,
    "全市场开盘缺口<=-1": df.buy_mkt_gap_med <= -1.0,
    "全市场开盘缺口>=0.3": df.buy_mkt_gap_med >= 0.3,
    "特异缺口<=-2": df.idio_gap <= -2.0,
    "特异跌<=-3": df.idio_pct <= -3.0,
    "信号日跌<=-5": df.sig_sig_pct <= -5.0,
    "收盘位置<=0.3": df.close_pos <= 0.3,
    "收盘位置>=0.7": df.close_pos >= 0.7,
    "振幅>=6": df.amp_sig >= 6.0,
    "换手>=8": df.sig_sig_turnover >= 8.0,
    "换手<=3": df.sig_sig_turnover <= 3.0,
    "市值>=300亿": df.circ_mv_yi >= 300,
    "市值<=50亿": df.circ_mv_yi <= 50,
    "评分>=2": df.score >= 2.0,
    "评分<1.5": df.score < 1.5,
    "开盘跌停占比高": df.buy_open_limit_down_frac >= df.buy_open_limit_down_frac.quantile(0.9),
    "缺口排名低": df.buy_gap_rank_pct <= 0.1,
    "缺口排名高": df.buy_gap_rank_pct >= 0.9,
}

results = []
for (na, ma), (nb, mb) in itertools.combinations(CONDS.items(), 2):
    mask = (ma & mb).fillna(False).values
    n = int(mask.sum())
    if n < 100:
        continue
    for mult in (1.5, 0.5):
        pos = np.where(mask, np.minimum(pos330 * mult, 1.0), pos330)
        met = calmar_all(pos)
        d = [met[i][2] - BASE[i][2] for i in range(4)]
        results.append((min(d), na, nb, mult, n, df.ret_pct.values[mask].mean(), d, met[0]))

results.sort(reverse=True)
print(f"\n共评估 {len(results)} 个复合规则, 四窗口同升: {sum(1 for r in results if r[0] > 0)}")
for mind, na, nb, mult, n, mean, d, m0 in results[:20]:
    print(f"{na} 且 {nb} x{mult}: n={n} 单笔{mean:+.3f}% Δ卡玛 "
          f"{[round(x, 3) for x in d]} 3200年化{m0[0]:.2f} 回撤{m0[1]:.2f}")
