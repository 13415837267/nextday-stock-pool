"""第二百九十三轮: 日频单票探针 —— 每天必须买一只, 各因子的口径内表现。

用户口径: 每日计划 = 每天一只, T+1 开盘满仓买入, T+2 开盘卖出。
所以"空仓"不是选项, 唯一能做文章的是**选哪一只**。

本脚本不做回测, 只做一件事: 在"基础可交易池"(非ST/非停牌/价格/成交额/换手/上市天数)
里, 每天按单个因子排序取第 1 名, 算 T+1开 -> T+2开 的收益。

如果连最好的单因子都跑不赢全市场等权基准(+0.08%), 那"每天买"这条路就不成立;
如果有明显超额, 再谈多因子与打分器。

    python3 tools/probe_293.py 1500
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import prepare_context  # noqa: E402
from src.config import load_config  # noqa: E402

FEE = 0.10  # 佣金双边 2.5bp*2 + 印花 5bp

# 因子: (列名, True=取最小)
FACTORS = {
    "pct_low": ("pct", True),
    "pct_high": ("pct", False),
    "mom3_low": ("mom3", True),
    "mom3_high": ("mom3", False),
    "mom20_high": ("mom20", False),
    "mom20_low": ("mom20", True),
    "bias20_low": ("bias20", True),
    "volratio_high": ("vol_ratio", False),
    "turn_high": ("turnover_rate", False),
    "closepos_low": ("close_pos", True),
    "lowtail_low": ("low_tail", True),
    "amp_high": ("amp_pct", False),
    "amount_high": ("amount", False),
    "vwapdev_low": ("vwap_dev", True),
    "rs20_high": ("rs20", False),
    "rngpos_low": ("rng_pos20", True),
    "disthigh_low": ("dist_high20", False),
    "disthigh_high": ("dist_high20", True),
}


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    cfg = load_config()
    u = cfg["universe"]
    ctx = prepare_context(cfg, days)
    dates, by_date, per_code = ctx["main_dates"], ctx["by_date"], ctx["per_code"]
    print(f"面板 {len(dates)} 日 {dates[0]}~{dates[-1]}")

    res: dict[str, list[dict]] = {k: [] for k in FACTORS}
    base: list[float] = []

    for i in range(len(dates) - 2):
        d, bd, sd = dates[i], dates[i + 1], dates[i + 2]
        df = by_date.get(d)
        if df is None or df.empty:
            continue
        m = ((df["is_paused"] == 0) & (df["is_st"] == 0)
             & df["close"].between(u["price_min"], u["price_max"])
             & (df["amount"] >= u["amount_min_yi"] * 1e8)
             & (df["turnover_rate"] >= u["turnover_min"])
             & (df["bars"] >= u["listed_min_bars"]))
        sub = df[m]
        if len(sub) < 100:
            continue

        for name, (col, asc) in FACTORS.items():
            if col not in sub.columns:
                continue
            s = sub[col]
            if s.notna().sum() < 50:
                continue
            idx = s.idxmin() if asc else s.idxmax()
            code = sub.loc[idx, "ts_code"]
            pc = per_code.get(code)
            if pc is None or bd not in pc.index or sd not in pc.index:
                continue
            b, sr = pc.loc[bd], pc.loc[sd]
            if b["is_paused"] == 1 or sr["is_paused"] == 1 or b["open_adj"] <= 0:
                continue
            if float(b["open"]) >= float(b["high_limit"]) - 1e-9:
                continue
            res[name].append({"d": d, "code": code,
                              "ret": (float(sr["open_adj"]) / float(b["open_adj"]) - 1) * 100})

    b = np.array([0.080])   # 全市场等权同口径基准(第 292 轮实测 +0.080%)
    yrs = len(dates) / 244
    print(f"\n== 基准: 全市场等权同口径 +0.080%/笔 (第292轮 2276 条实测) ==")
    print(f"\n{'因子':16s} {'笔数':>5} {'单笔':>8} {'胜率':>7} {'年化':>8} {'回撤':>8} {'超额':>8}")
    rows = []
    for name in FACTORS:
        v = pd.DataFrame(res[name])
        if len(v) < 100:
            continue
        r = v.ret
        net = (r - FEE) / 100
        eq = np.cumprod(1 + net.to_numpy())
        peak = np.maximum.accumulate(eq)
        mdd = float(((eq - peak) / peak).min() * 100)
        cagr = float((eq[-1] ** (1 / yrs) - 1) * 100)
        rows.append((name, len(v), r.mean(), (r > 0).mean() * 100, cagr, mdd, r.mean() - b.mean()))
    for t in sorted(rows, key=lambda x: -x[6]):
        print(f"{t[0]:16s} {t[1]:5d} {t[2]:+8.3f} {t[3]:7.1f} {t[4]:+8.1f} {t[5]:8.1f} {t[6]:+8.3f}")


if __name__ == "__main__":
    main()
