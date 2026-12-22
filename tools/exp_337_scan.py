# -*- coding: utf-8 -*-
"""第337轮: 执行期竞价分布特征复合扫描(334基线仓位之上, 逐笔近似筛选)。

竞价分布 = 买入日 9:25 可见的全市场开盘横截面: 缺口 IQR/偏度、
深跌开盘占比、高开占比、开盘涨/跌停占比、个股缺口横截面分位。
与信号日条件做二维复合, n>=100, 四窗口卡玛同升。
相对化: 分布特征用滚动 250 日分位标准化, 防时代漂移(330轮 IQR 绝对值
曾被证伪为时代代理)。只用开盘横截面, 无未来函数。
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
hit334 = ((df.sig_breadth_close <= 0.30) & (df.vs_vwap >= 0)).fillna(False).values
pos334 = np.where(hit334, pos333 * 0.5, pos333)

# 竞价分布特征滚动分位(仅用历史, shift 后再 rank 防当期泄漏到标准化)
for col in ["buy_gap_iqr", "buy_gap_down2_frac", "buy_gap_up_frac",
            "buy_open_limit_up_frac", "buy_open_limit_down_frac"]:
    df[col + "_rank"] = (df[col].shift(1).rolling(250, min_periods=60)
                         .apply(lambda x: (x < x.iloc[-1]).mean(), raw=False))
df["buy_gap_skew"] = df.buy_mkt_gap_mean - df.buy_mkt_gap_med
df["buy_gap_skew_rank"] = (df["buy_gap_skew"].shift(1).rolling(250, min_periods=60)
                           .apply(lambda x: (x < x.iloc[-1]).mean(), raw=False))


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


BASE = calmar_all(pos334)
print("334基线(近似):", [(round(a, 2), round(d, 2), round(c, 2)) for a, d, c in BASE])

AUCTION = {
    "缺口IQR高分位": df.buy_gap_iqr_rank >= 0.8,
    "缺口IQR低分位": df.buy_gap_iqr_rank <= 0.2,
    "深跌开盘多": df.buy_gap_down2_frac_rank >= 0.8,
    "深跌开盘少": df.buy_gap_down2_frac_rank <= 0.2,
    "高开占比高": df.buy_gap_up_frac_rank >= 0.8,
    "高开占比低": df.buy_gap_up_frac_rank <= 0.2,
    "开盘涨停多": df.buy_open_limit_up_frac_rank >= 0.8,
    "开盘跌停多": df.buy_open_limit_down_frac_rank >= 0.8,
    "缺口右偏": df.buy_gap_skew_rank >= 0.8,
    "缺口左偏": df.buy_gap_skew_rank <= 0.2,
    "自身缺口分位低": df.buy_gap_rank_pct <= 0.1,
    "自身缺口分位高": df.buy_gap_rank_pct >= 0.9,
}
OTHER = {
    "扩池>=15": df.pool_chg >= 15,
    "池深>=41": df.pool_n >= 41,
    "池深<21": df.pool_n < 21,
    "恐慌<=-2": df.sig_mkt_med_close <= -2.0,
    "宽度<=0.3": df.sig_breadth_close <= 0.3,
    "宽度>=0.65": df.sig_breadth_close >= 0.65,
    "vsVWAP<=-2": df.vs_vwap <= -2.0,
    "vsVWAP>=0": df.vs_vwap >= 0,
    "自身缺口<=-2": df.gap_pct <= -2.0,
    "全市场开盘缺口<=-1": df.buy_mkt_gap_med <= -1.0,
    "特异跌<=-3": df.idio_pct <= -3.0,
    "评分<1.5": df.score < 1.5,
    "市值>=300亿": df.circ_mv_yi >= 300,
}
AUCTION = {k: v.fillna(False).values for k, v in AUCTION.items()}
OTHER = {k: v.fillna(False).values for k, v in OTHER.items()}

results = []
for (na, ma), (nb, mb) in itertools.product(AUCTION.items(), OTHER.items()):
    mask = ma & mb
    n = int(mask.sum())
    if n < 100:
        continue
    for mult in (1.5, 0.5):
        pos = np.where(mask, np.minimum(pos334 * mult, 1.0), pos334)
        met = calmar_all(pos)
        d = [met[i][2] - BASE[i][2] for i in range(4)]
        results.append((min(d), na, nb, mult, n, df.ret_pct.values[mask].mean(), d, met[0]))
# 竞价单条件
for na, ma in AUCTION.items():
    n = int(ma.sum())
    if n < 100:
        continue
    for mult in (1.5, 0.5):
        pos = np.where(ma, np.minimum(pos334 * mult, 1.0), pos334)
        met = calmar_all(pos)
        d = [met[i][2] - BASE[i][2] for i in range(4)]
        results.append((min(d), na, "(单)", mult, n, df.ret_pct.values[ma].mean(), d, met[0]))

results.sort(reverse=True)
print(f"\n共评估 {len(results)} 个规则, 四窗口同升: {sum(1 for r in results if r[0] > 0)}")
for mind, na, nb, mult, n, mean, d, m0 in results[:20]:
    print(f"{na} 且 {nb} x{mult}: n={n} 单笔{mean:+.3f}% Δ卡玛 {[round(x, 3) for x in d]} "
          f"3200年化{m0[0]:.2f} 回撤{m0[1]:.2f}")
