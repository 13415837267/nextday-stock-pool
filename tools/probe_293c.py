"""第二百九十三轮 c: 日频单票 —— 卖点决定生死。

日频探针(293/293b)的结论: 每天买 dip 第 1 名, 毛利 +0.088%/笔, 而费用 0.1%/笔。
也就是说"每天买"能不能成立, 完全取决于这 0.1% 的毛利差距从哪补 —— 卖点。

本支只做一件事: 同一批成交(每天 dip 第 1 名), 分别按
    A. T+2 开盘卖 (网页口径)
    B. T+2 收盘卖 (旧回测口径)
结算, 看毛利差多少、扣费后差多少。

    python3 tools/probe_293c.py 1500
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import prepare_context  # noqa: E402
from src.config import load_config  # noqa: E402
from src.selector import _select_one  # noqa: E402

FEE = 0.10


def stat(r: np.ndarray, yrs: float) -> str:
    net = (r - FEE) / 100
    eq = np.cumprod(1 + net)
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq - peak) / peak).min() * 100)
    cagr = float((eq[-1] ** (1 / yrs) - 1) * 100)
    return (f"n={len(r):4d} 毛利 {r.mean():+.3f}% 胜率 {(r > 0).mean()*100:5.1f}% "
            f"年化 {cagr:+7.1f}% 回撤 {mdd:6.1f}%")


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    cfg = load_config()
    cfg["selection"]["fallbacks"] = []
    ctx = prepare_context(cfg, days)
    dates, by_date, per_code = ctx["main_dates"], ctx["by_date"], ctx["per_code"]
    yrs = len(dates) / 244
    print(f"面板 {len(dates)} 日 {dates[0]}~{dates[-1]}")

    rec = []
    for i in range(len(dates) - 2):
        d, bd, sd = dates[i], dates[i + 1], dates[i + 2]
        df = by_date.get(d)
        if df is None or df.empty:
            continue
        picks, st = _select_one(d, df, cfg, names=None, top_n=1, name_filter=False)
        if not picks:
            continue
        p = picks[0]
        pc = per_code.get(p["code"])
        if pc is None or bd not in pc.index or sd not in pc.index:
            continue
        b, s = pc.loc[bd], pc.loc[sd]
        if b["is_paused"] == 1 or b["open_adj"] <= 0:
            continue
        if float(b["open"]) >= float(b["high_limit"]) - 1e-9:
            continue
        bo = float(b["open_adj"])
        rec.append({
            "d": d, "pool_n": float(st.get("scored") or 0),
            "score": float(p.get("score") or 0),
            "r_open": (float(s["open_adj"]) / bo - 1) * 100 if s["is_paused"] == 0 else np.nan,
            "r_close": (float(s["close_adj"]) / bo - 1) * 100 if s["is_paused"] == 0 else np.nan,
        })

    import pandas as pd
    t = pd.DataFrame(rec).dropna(subset=["r_open", "r_close"])
    print(f"\n成交样本 {len(t)} 笔")
    print(f"  A 每天买 / T+2 开盘卖: {stat(t.r_open.to_numpy(), yrs)}")
    print(f"  B 每天买 / T+2 收盘卖: {stat(t.r_close.to_numpy(), yrs)}")
    print(f"  两口径差: 毛 {(t.r_close - t.r_open).mean():+.3f}pp/笔")

    print("\n== 加池深门槛后 ==")
    for thr in (0, 21, 31, 41):
        g = t[t.pool_n >= thr]
        if len(g) < 60:
            continue
        print(f"  池深>={thr:3d} 开盘卖: {stat(g.r_open.to_numpy(), yrs)}")
        print(f"  池深>={thr:3d} 收盘卖: {stat(g.r_close.to_numpy(), yrs)}")

    print("\n== 按年: 收盘卖(每天买) ==")
    t["y"] = t.d.str[:4]
    for y, g in t.groupby("y"):
        r = g.r_close.to_numpy()
        print(f"  {y} n={len(r):3d} 毛利 {r.mean():+6.3f}% 胜率 {(r > 0).mean()*100:5.1f}% "
              f"年内复利 {(np.prod(1 + (r - FEE) / 100) - 1) * 100:+8.1f}%")


if __name__ == "__main__":
    main()
