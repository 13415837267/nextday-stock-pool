# -*- coding: utf-8 -*-
"""第280轮: 跑一次全史回测, 把全部成交落盘, 供归因分析使用。

用法: python3 tools/bt_save_280.py --days 3200 --out out/tr280.parquet
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

os.environ.setdefault("BT_FULL_TRADES", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src import backtest, data_api
from src.config import load_config


def _trade_days(n: int) -> list[str]:
    """忽略请求长度, 直接返回本地全部可用交易日(调用方自己截取尾部)。"""
    files = sorted(glob.glob(os.path.join("data", "panel", "*.csv.gz")))
    return [os.path.basename(f)[:8] for f in files]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3200)
    ap.add_argument("--out", default="out/tr280.parquet")
    args = ap.parse_args()

    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_api.ZZClient.trade_days = lambda self, days=800: _trade_days(args.days)
    cfg = load_config()
    res = backtest.run_backtest(cfg, args.days)
    print("metrics:", {k: res["metrics"][k] for k in
                       ("年化收益率%", "最大回撤%", "卡玛比率", "交易次数",
                        "平均单笔收益%", "胜率%")})
    tr = pd.DataFrame(res.get("trades_all") or [])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tr.to_parquet(args.out)
    print(f"成交 {len(tr):,} 条 -> {args.out}")
    print("区间", res["meta"]["start"], "~", res["meta"]["end"], res["meta"]["days"], "日")


if __name__ == "__main__":
    main()
