"""第二百九十四轮: 每日候选集 —— 四个策略池, 每天各出 topN。

硬性约束(用户裁定): 每天必须给一只计划票, T+1 开盘买 T+2 开盘卖。
所以"不买"不是选项, 唯一能做的是"选哪一只"。

本脚本把每天四个池(dip / momentum / oversold / pullback)的候选全部拉出来,
算好 T+1开 -> T+2开 的收益, 存 out/cand_294.parquet, 供跨池选优的分析使用。

    python3 tools/cand_294.py 1500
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

MODES = ["dip", "momentum", "oversold", "pullback", "trend", "reversal", "squeeze", "vcp", "limitup", "spike"]


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    cfg = load_config()
    ctx = prepare_context(cfg, days)
    dates, by_date, per_code = ctx["main_dates"], ctx["by_date"], ctx["per_code"]
    print(f"面板 {len(dates)} 日 {dates[0]}~{dates[-1]}")

    rows = []
    for i in range(len(dates) - 2):
        d, bd, sd = dates[i], dates[i + 1], dates[i + 2]
        df = by_date.get(d)
        if df is None or df.empty:
            continue
        for mode in MODES:
            sub = {**cfg, "selection": {**cfg["selection"], "mode": mode, "fallbacks": []}}
            try:
                picks, st = _select_one(d, df, sub, names=None, top_n=5, name_filter=False)
            except Exception:  # noqa: BLE001
                continue
            for rk, p in enumerate(picks, 1):
                pc = per_code.get(p["code"])
                if pc is None or bd not in pc.index or sd not in pc.index:
                    continue
                b, s = pc.loc[bd], pc.loc[sd]
                if b["is_paused"] == 1 or s["is_paused"] == 1 or b["open_adj"] <= 0:
                    continue
                if float(b["open"]) >= float(b["high_limit"]) - 1e-9:
                    ret = np.nan
                else:
                    ret = (float(s["open_adj"]) / float(b["open_adj"]) - 1) * 100
                rows.append({
                    "date": d, "mode": mode, "rank": rk, "code": p["code"],
                    "score": float(p.get("score") or 0), "ret": ret,
                    "pool_n": int(st.get("scored") or 0),
                    "pct": float(p.get("pct") or 0),
                })
            if mode == "dip":
                rows.append({"date": d, "mode": "__dip_n__", "rank": 0, "code": "",
                             "score": 0.0, "ret": np.nan, "pool_n": int(st.get("scored") or 0),
                             "pct": 0.0})

    t = pd.DataFrame(rows)
    t.to_parquet("out/cand_294.parquet")
    print(f"写入 {len(t)} 行")


if __name__ == "__main__":
    main()
