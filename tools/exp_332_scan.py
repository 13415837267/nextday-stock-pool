# -*- coding: utf-8 -*-
"""第332轮: 回撤感知仓位 / 市场波动率 regime / 日历效应 / 个股波动流动性分档。

在 330 基线仓位(pos_frac 套扩池>=15 x1.5 封顶1)之上评估增量规则, 逐笔近似。
判据: 3200/末1500/A半(2013-19)/B半(2020-26) 四窗口卡玛同升、命中>=100、
阈值平台; 优胜者做置换检验。只筛选, 不改 config。

时滞说明(回撤感知): 信号日 T 收盘时, 上一笔(signal T-1, 买 T, 卖 T+1 开盘)
尚未结算; 最近已结算的是 signal T-2 那笔。故所有自身绩效特征用 ret_pct
shift(2) 构造, 净值回撤同样滞后 2 笔, 无未来函数。
泄漏纪律: 不用 buy_*_close / buy_sig_* 全天字段(买入日收盘才知道)。
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(332)
df = pd.read_csv("output/exp_330_trades.csv").sort_values("signal_date").reset_index(drop=True)
df["pool_chg"] = df.pool_n - df.pool_n.shift(1)
pos330 = np.where(df.pool_chg >= 15, np.minimum(df.pos_frac * 1.5, 1.0), df.pos_frac)
ret = df.ret_pct.values
sig = pd.to_datetime(df.signal_date.astype(str))
buy = pd.to_datetime(df.buy_date.astype(str))
sell = pd.to_datetime(df.sell_date.astype(str))

# ---- (1) 回撤感知(已结算, shift2) ----
settled = df.ret_pct.shift(2)
df["trail20_mean"] = settled.rolling(20).mean()
df["trail20_win"] = (settled > 0).rolling(20).mean()
df["trail5_mean"] = settled.rolling(5).mean()
# 连亏: 已结算序列尾部连续 ret<=0 长度
loss = (settled <= 0).fillna(False).values
streak = np.zeros(len(df), int)
for i in range(len(df)):
    streak[i] = streak[i - 1] + 1 if loss[i] else 0
df["loss_streak"] = streak
# 策略净值回撤深度(近似日收益, 滞后2笔)
r330 = pos330 * ret / 100 + (1 - pos330) * 0.015 / 242
nav = np.cumprod(1 + r330)
dd_series = nav / np.maximum.accumulate(nav) - 1
df["equity_dd"] = pd.Series(dd_series).shift(2) * 100  # %

# ---- (2) 市场波动率 regime(信号日收盘已知) ----
df["mkt_vol20"] = df.sig_mkt_med_close.rolling(20).std()
df["mkt_vol_rel"] = df.mkt_vol20 / df.mkt_vol20.rolling(250).median()
df["mkt_abs5"] = df.sig_mkt_med_close.abs().rolling(5).mean()

# ---- (3) 日历效应 ----
df["buy_weekday"] = buy.dt.weekday          # 0=周一
df["sig_weekday"] = sig.dt.weekday
df["gap_cal"] = (buy - sig).dt.days          # >3 ≈ 节前信号/长假后买入
df["sell_gap_cal"] = (sell - buy).dt.days
month = sig.dt.to_period("M")
df["month_end3"] = month != month.shift(-3)  # 本月最后3个信号日(近似)
df["month_start3"] = month != month.shift(3)

# ---- (4) 个股波动/流动性(信号日已知) ----
df["abs_pct"] = df.sig_sig_pct.abs()
df["log_amount"] = np.log10(df.sig_sig_amount.clip(lower=1))


def metrics(pos):
    r = pos * ret / 100 + (1 - pos) * 0.015 / 242
    out = {}
    for name, sl in [("3200", slice(None)), ("1500", slice(-1500, None)),
                     ("A", df.signal_date.values < 20200101),
                     ("B", df.signal_date.values >= 20200101)]:
        rr = r[sl]
        nv = np.cumprod(1 + rr)
        dd = (nv / np.maximum.accumulate(nv) - 1).min() * 100
        ann = (nv[-1] ** (252 / len(rr)) - 1) * 100
        out[name] = (ann, dd, ann / abs(dd))
    return out


base = metrics(pos330)
print("330基线近似:", {k: tuple(round(x, 2) for x in v) for k, v in base.items()},
      "均敞口", round(pos330.mean(), 4))

CANDS = {
    # (1) 回撤感知
    "近20笔均值<=-0.5% x0.5": (df.trail20_mean <= -0.5, 0.5),
    "近20笔均值<=-1% x0.5": (df.trail20_mean <= -1.0, 0.5),
    "近20笔均值<=-0.5% x0.7": (df.trail20_mean <= -0.5, 0.7),
    "近20笔均值>=0.5% x1.5": (df.trail20_mean >= 0.5, 1.5),
    "近20笔胜率<=40% x0.5": (df.trail20_win <= 0.4, 0.5),
    "近5笔均值<=-1% x0.5": (df.trail5_mean <= -1.0, 0.5),
    "连亏>=3 x0.5": (df.loss_streak >= 3, 0.5),
    "连亏>=4 x0.5": (df.loss_streak >= 4, 0.5),
    "连亏>=3 x1.5(逆势)": (df.loss_streak >= 3, 1.5),
    "净值回撤<=-8% x0.5": (df.equity_dd <= -8, 0.5),
    "净值回撤<=-12% x0.5": (df.equity_dd <= -12, 0.5),
    "净值回撤<=-8% x1.5(逆势)": (df.equity_dd <= -8, 1.5),
    "净值回撤>=-2% x1.5": (df.equity_dd >= -2, 1.5),
    # (2) 市场波动率
    "市场波动20>=1.2 x0.5": (df.mkt_vol20 >= 1.2, 0.5),
    "市场波动20>=1.2 x1.5": (df.mkt_vol20 >= 1.2, 1.5),
    "市场波动20<=0.7 x1.5": (df.mkt_vol20 <= 0.7, 1.5),
    "市场波动20<=0.7 x0.5": (df.mkt_vol20 <= 0.7, 0.5),
    "相对波动>=1.5 x0.5": (df.mkt_vol_rel >= 1.5, 0.5),
    "相对波动>=1.5 x1.5": (df.mkt_vol_rel >= 1.5, 1.5),
    "相对波动<=0.7 x1.5": (df.mkt_vol_rel <= 0.7, 1.5),
    "5日市场|涨跌|>=1% x1.5": (df.mkt_abs5 >= 1.0, 1.5),
    # (3) 日历
    "周一买入 x1.5": (df.buy_weekday == 0, 1.5),
    "周一买入 x0.5": (df.buy_weekday == 0, 0.5),
    "周五买入 x0.5": (df.buy_weekday == 4, 0.5),
    "周五买入 x1.5": (df.buy_weekday == 4, 1.5),
    "节后买入(间隔>3天) x1.5": (df.gap_cal > 3, 1.5),
    "节后买入(间隔>3天) x0.5": (df.gap_cal > 3, 0.5),
    "持仓跨长假(卖间隔>3) x0.5": (df.sell_gap_cal > 3, 0.5),
    "月末3日 x0.5": (df.month_end3, 0.5),
    "月末3日 x1.5": (df.month_end3, 1.5),
    "月初3日 x1.5": (df.month_start3, 1.5),
    # (4) 个股波动/流动性
    "振幅>=8% x0.5": (df.amp_sig >= 8, 0.5),
    "振幅>=8% x1.5": (df.amp_sig >= 8, 1.5),
    "振幅<=3% x1.5": (df.amp_sig <= 3, 1.5),
    "|信号日涨跌|>=5% x0.5": (df.abs_pct >= 5, 0.5),  # 选股器已封顶 pct<7/换手<12
    "换手>=10% x0.5": (df.sig_sig_turnover >= 10, 0.5),
    "换手<=3% x1.5": (df.sig_sig_turnover <= 3, 1.5),
    "成交额>=20亿 x1.5": (df.sig_sig_amount >= 2e9, 1.5),
    "成交额<=2亿 x0.5": (df.sig_sig_amount <= 2e8, 0.5),
    "流通市值<=30亿 x1.5": (df.circ_mv_yi <= 30, 1.5),
    "流通市值>=300亿 x1.5": (df.circ_mv_yi >= 300, 1.5),
    "流通市值>=300亿 x0.5": (df.circ_mv_yi >= 300, 0.5),
}

results = {}
for name, (mask, mult) in CANDS.items():
    m = mask.fillna(False).values if hasattr(mask, "fillna") else np.asarray(mask)
    pos = np.where(m, np.minimum(pos330 * mult, 1.0), pos330)
    met = metrics(pos)
    d = {k: met[k][2] - base[k][2] for k in met}
    sub = df[m]
    a = sub[sub.signal_date < 20200101].ret_pct.mean()
    b = sub[sub.signal_date >= 20200101].ret_pct.mean()
    results[name] = (m, mult, d)
    flag = " ★四窗口同升" if all(v > 0 for v in d.values()) and m.sum() >= 100 else ""
    print(f"{name:26s} n={m.sum():4d} 单笔{sub.ret_pct.mean():+.3f}% A{a:+.3f} B{b:+.3f} "
          f"Δ卡玛 " + " ".join(f"{k}{v:+.3f}" for k, v in d.items()) +
          f" 3200年化{met['3200'][0]:.2f} 回撤{met['3200'][1]:.2f}{flag}")

# 连续型回撤感知: pos *= clip(1 + k*trail20_mean, 0.3, 1.5)
for k in (0.3, 0.5):
    scale = np.clip(1 + k * df.trail20_mean.fillna(0).values, 0.3, 1.5)
    pos = np.minimum(pos330 * scale, 1.0)
    met = metrics(pos)
    d = {kk: met[kk][2] - base[kk][2] for kk in met}
    print(f"{'连续缩放 k=' + str(k):26s} n=  全 单笔  -    Δ卡玛 " +
          " ".join(f"{kk}{v:+.3f}" for kk, v in d.items()) +
          f" 3200年化{met['3200'][0]:.2f} 回撤{met['3200'][1]:.2f} 均敞口{pos.mean():.4f}")

# 优胜者置换检验(四窗口同升且 n>=100): 随机抽同样数量日子套同一乘数
print("\n== 置换检验(1000次) ==")
for name, (m, mult, d) in results.items():
    if not (all(v > 0 for v in d.values()) and m.sum() >= 100):
        continue
    obs = d["3200"]
    cnt = 0
    for _ in range(1000):
        sel = rng.choice(len(df), size=int(m.sum()), replace=False)
        mm = np.zeros(len(df), bool); mm[sel] = True
        pos = np.where(mm, np.minimum(pos330 * mult, 1.0), pos330)
        if metrics(pos)["3200"][2] - base["3200"][2] >= obs:
            cnt += 1
    print(f"{name}: Δ卡玛3200={obs:+.3f} 置换p={(cnt + 1) / 1001:.3f}")
print("(无输出=无候选过四窗口判据)")

# 优胜者平台/年代检查: 流通市值大票折扣
print("\n== 流通市值折扣平台 ==")
for thr in (150, 200, 250, 300, 400, 500):
    for mult in (0.4, 0.5, 0.7):
        m = (df.circ_mv_yi >= thr).values
        pos = np.where(m, np.minimum(pos330 * mult, 1.0), pos330)
        met = metrics(pos)
        d = {k: met[k][2] - base[k][2] for k in met}
        print(f"市值>={thr}亿 x{mult}: n={m.sum()} Δ卡玛 " +
              " ".join(f"{k}{v:+.3f}" for k, v in d.items()))
sub = df[df.circ_mv_yi >= 300]
print("市值>=300亿 分年 n/单笔:")
print(sub.groupby(sub.signal_date // 10000).ret_pct.agg(["count", "mean"]).round(3).to_string())
print("市值>=300亿 A半n", int((sub.signal_date < 20200101).sum()),
      "B半n", int((sub.signal_date >= 20200101).sum()))
# 相对市值(当日横截面分位近似: 用滚动250日分位)防年代通胀
df["mv_pctile"] = df.circ_mv_yi.rolling(250).apply(lambda x: (x <= x.iloc[-1]).mean(), raw=False)
for thr in (0.9, 0.95):
    m = (df.mv_pctile >= thr).fillna(False).values
    pos = np.where(m, np.minimum(pos330 * 0.5, 1.0), pos330)
    met = metrics(pos)
    d = {k: met[k][2] - base[k][2] for k in met}
    print(f"市值滚动分位>={thr} x0.5: n={m.sum()} Δ卡玛 " +
          " ".join(f"{k}{v:+.3f}" for k, v in d.items()))
