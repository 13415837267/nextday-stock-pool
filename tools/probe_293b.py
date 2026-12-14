"""第二百九十三轮 b: 日频分散探针 —— 每天买 dip 池前 N 名, 等权。

上一支探针证明"每天买全市场最极端的一只"是负的(单因子年化全负)。
本支回答另一个问题: 把"每天一只"换成"每天 N 只等权", 波动拖累能否救回来。
口径不变: T+1 开盘买, T+2 开盘卖, 扣 0.1% 费用。

    python3 tools/probe_293b.py 1500
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import prepare_context  # noqa: E402
from src.config import load_config  # noqa: E402
from src.selector import _select_one  # noqa: E402

FEE = 0.10


def stat(r: np.ndarray, yrs: float) -> tuple:
    net = (r - FEE) / 100
    eq = np.cumprod(1 + net)
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq - peak) / peak).min() * 100)
    cagr = float((eq[-1] ** (1 / yrs) - 1) * 100)
    return len(r), float(r.mean()), float((r > 0).mean() * 100), cagr, mdd


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    cfg = load_config()
    cfg["selection"]["fallbacks"] = []
    ctx = prepare_context(cfg, days)
    dates, by_date, per_code = ctx["main_dates"], ctx["by_date"], ctx["per_code"]
    yrs = len(dates) / 244
    print(f"面板 {len(dates)} 日 {dates[0]}~{dates[-1]}")

    books = {1: [], 2: [], 3: [], 5: []}
    pooln = []
    empty = 0
    cache: list[tuple] = []   # (pool_n, [rets...]) 供第二段复用, 避免重复选股

    for i in range(len(dates) - 2):
        d, bd, sd = dates[i], dates[i + 1], dates[i + 2]
        df = by_date.get(d)
        if df is None or df.empty:
            continue
        picks, st = _select_one(d, df, cfg, names=None, top_n=5, name_filter=False)
        pooln.append(float(st.get("scored") or 0))
        if not picks:
            empty += 1
            continue
        rets = []
        for p in picks[:5]:
            pc = per_code.get(p["code"])
            if pc is None or bd not in pc.index or sd not in pc.index:
                continue
            b, s = pc.loc[bd], pc.loc[sd]
            if b["is_paused"] == 1 or s["is_paused"] == 1 or b["open_adj"] <= 0:
                continue
            if float(b["open"]) >= float(b["high_limit"]) - 1e-9:
                continue
            rets.append((float(s["open_adj"]) / float(b["open_adj"]) - 1) * 100)
        cache.append((float(st.get("scored") or 0), rets))
        for k in books:
            if len(rets) >= k:
                books[k].append(float(np.mean(rets[:k])))

    pn = np.array(pooln)
    print(f"dip 池: 有票 {len(pn) - empty} 天 / 空池 {empty} 天; "
          f"池深中位 {np.median(pn):.0f}, >=31 占 {(pn >= 31).mean()*100:.1f}%")

    print(f"\n{'方案':>14} {'笔数':>5} {'单笔':>8} {'胜率':>7} {'年化':>8} {'回撤':>8}")
    for k in (1, 2, 3, 5):
        r = np.array(books[k])
        n, avg, win, cagr, mdd = stat(r, yrs)
        print(f"{'每日'+str(k)+'只等权':>14} {n:5d} {avg:+8.3f} {win:7.1f} {cagr:+8.1f} {mdd:8.1f}")

    # 池深 >= N 的子集
    print("\n== 每日 3 只, 但只在池深达标日买入 ==")
    for thr in (11, 21, 31, 41):
        r = [float(np.mean(v[:3])) for pn_, v in cache if pn_ >= thr and len(v) >= 3]
        if len(r) < 50:
            continue
        n, avg, win, cagr, mdd = stat(np.array(r), yrs)
        print(f"  池深>={thr:3d}: {n:4d} 天  单笔 {avg:+.3f}  胜率 {win:.1f}%  年化 {cagr:+.1f}%  回撤 {mdd:.1f}%")


if __name__ == "__main__":
    main()
