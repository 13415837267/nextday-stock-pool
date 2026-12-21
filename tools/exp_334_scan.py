# -*- coding: utf-8 -*-
"""第334轮: 三维复合条件扫描(333基线仓位之上, 逐笔近似筛选)。

333 基线 = 330 仓位 + 强势市场日复合(宽度>=0.65 且 vsVWAP>=0 x1.5, 封顶)。
本轮扫三条件 AND 仓位规则, n>=80, 四窗口(3200/末1500/A/B)卡玛同升。
多重检验警告: 组合数数千, 优胜者必须过置换+平台+机制三关, 且不得是
333 规则的简单子集重复计数(与333命中重叠率>80% 的单独标注)。
只用信号日收盘与买入日 9:25 可见字段。
"""
import itertools

import numpy as np
import pandas as pd

df = pd.read_csv("output/exp_330_trades.csv").sort_values("signal_date").reset_index(drop=True)
df["pool_chg"] = df.pool_n - df.pool_n.shift(1)
df["idio_pct"] = df.sig_sig_pct - df.sig_mkt_med_close
pos330 = np.where(df.pool_chg >= 15, np.minimum(df.pos_frac * 1.5, 1.0), df.pos_frac)
hit333 = ((df.sig_breadth_close >= 0.65) & (df.vs_vwap >= 0)).fillna(False).values
pos333 = np.where(hit333, np.minimum(pos330 * 1.5, 1.0), pos330)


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


BASE = calmar_all(pos333)
print("333基线(近似):", [(round(a, 2), round(d, 2), round(c, 2)) for a, d, c in BASE])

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
    "宽度>=0.65": df.sig_breadth_close >= 0.65,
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
CONDS = {k: v.fillna(False).values for k, v in CONDS.items()}

results = []
for combo in itertools.combinations(CONDS.items(), 3):
    mask = combo[0][1] & combo[1][1] & combo[2][1]
    n = int(mask.sum())
    if n < 80:
        continue
    overlap = float((mask & hit333).sum()) / n
    for mult in (1.5, 0.5):
        pos = np.where(mask, np.minimum(pos333 * mult, 1.0), pos333)
        met = calmar_all(pos)
        d = [met[i][2] - BASE[i][2] for i in range(4)]
        results.append((min(d), " 且 ".join(c[0] for c in combo), mult, n,
                        df.ret_pct.values[mask].mean(), d, met[0], overlap))

results.sort(reverse=True)
print(f"\n共评估 {len(results)} 个三维规则, 四窗口同升: {sum(1 for r in results if r[0] > 0)}")
for mind, name, mult, n, mean, d, m0, ov in results[:25]:
    print(f"{name} x{mult}: n={n} 单笔{mean:+.3f}% Δ卡玛 {[round(x, 3) for x in d]} "
          f"3200年化{m0[0]:.2f} 回撤{m0[1]:.2f} 与333重叠{ov:.0%}")
