# -*- coding: utf-8 -*-
"""第280轮: 资金周转 vs 卖价 —— sell_full_on_rebuy 在当前口径(sf=0)下的第一次实测。

背景: 现行 execution.sell_open_frac=0, T+2 全仓收盘卖, 卖出款收盘后回笼,
      次日开盘才可用于买入。于是"T+2 当天也有信号"的日子, 资金被锁,
      只能跳过 —— 这是复利链条上唯一还没被定价的断点。

      execution.sell_full_on_rebuy 的本意是"今天有买入计划就开盘清仓腾钱",
      但它在第 115 轮把 sf 从 0.10 降到 0.00 之后, 逻辑上等价于"把收盘卖改成开盘卖",
      从此没人再测过。本轮补测。

口径: 3200 日(2013-10 ~ 2026-12), 与 output/backtest.json 存档逐位对齐。

用法: python3 tools/exp_rebuy_280.py --days 3200
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import sys

os.environ.setdefault("BT_FULL_TRADES", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src import backtest, data_api
from src.config import load_config

KEYS = ("年化收益率%", "最大回撤%", "卡玛比率", "夏普比率", "交易次数",
        "胜率%", "平均单笔收益%", "空仓天数")


def _trade_days(n: int) -> list[str]:
    files = sorted(glob.glob(os.path.join("data", "panel", "*.csv.gz")))
    return [os.path.basename(f)[:8] for f in files]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3200)
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    data_api.ZZClient.trade_days = lambda self, days=800: _trade_days(args.days)
    cfg0 = load_config()
    ctx = backtest.prepare_context(cfg0, args.days)
    print("context ready", flush=True)

    variants = {
        "A 基线 (sf=0, 收盘卖)": {},
        "B 有买入计划即开盘全卖": {"sell_full_on_rebuy": True},
    }
    rows, alltr = [], {}
    for name, patch in variants.items():
        cfg = copy.deepcopy(cfg0)
        cfg["execution"].update(patch)
        res = backtest.run_backtest(cfg, args.days, ctx=ctx)
        m = res["metrics"]
        rows.append({"变体": name, **{k: m.get(k) for k in KEYS}})
        alltr[name] = pd.DataFrame(res.get("trades_all") or [])
        print(name, {k: m.get(k) for k in KEYS}, flush=True)

    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))

    os.makedirs("out", exist_ok=True)
    for name, t in alltr.items():
        tag = "base" if name.startswith("A") else "rebuy"
        t.to_parquet(f"out/tr280_{tag}.parquet")

    # 差异: 有多少卖出日被改成开盘卖, 新增/消失的成交
    a = alltr["A 基线 (sf=0, 收盘卖)"]
    b = alltr["B 有买入计划即开盘全卖"]
    ka = set(a[a["ret_pct"].notna()]["signal_date"].astype(str) + "_" + a[a["ret_pct"].notna()]["code"].astype(str))
    kb = set(b[b["ret_pct"].notna()]["signal_date"].astype(str) + "_" + b[b["ret_pct"].notna()]["code"].astype(str))
    print(f"\n基线成交 {len(ka)}  变体成交 {len(kb)}  共有 {len(ka & kb)}  "
          f"仅基线 {len(ka - kb)}  仅变体 {len(kb - ka)}")


if __name__ == "__main__":
    main()
