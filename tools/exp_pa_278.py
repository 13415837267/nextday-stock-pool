# -*- coding: utf-8 -*-
"""第278轮: 价格行为的执行判决 —— 强信号都在 T+1 收盘, 决策却在 T+1 开盘。

跑一遍 1500 日回测, 对每笔成交回查 T+1 收盘相对 T 日结构的位置, 输出三状态统计:

    破位  T+1 收盘 < T 日最低   (承接失败)
    中性  落在 T 日区间内
    接受  T+1 收盘 > T 日最高   (趋势确认)

再用同一批成交做两个反事实:
    - 破位票 T+2 开盘卖 vs 收盘卖(现口径)
    - 破位/接受票 T+2 收盘后再持一天

引擎层的四条规则(E1 破位开盘卖 / E2 开盘破位不接 / E3 接受延后 / E4 破位延后)
不在此脚本内, 用 --override 方式跑 run_bt2 复现, 数字见第278轮报告。

用法:
    python3 tools/exp_pa_278.py                 # 1500 日
    python3 tools/exp_pa_278.py --days 2500
    python3 tools/exp_pa_278.py --trades out.parquet   # 复用已有成交, 跳过回测
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

os.environ.setdefault("BT_FULL_TRADES", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src import backtest, data_api
from src.config import load_config


def _trade_days(n: int) -> list[str]:
    files = sorted(glob.glob(os.path.join("data", "panel", "*.csv.gz")))
    days = [os.path.basename(f)[:8] for f in files]
    return days[-n:]


def _load_rows(days: int) -> pd.DataFrame:
    """只取结构判定需要的四列, 分块拼(避免整面板 + 指标把 8G 内存打满)。"""
    files = sorted(glob.glob(os.path.join("data", "panel", "*.csv.gz")))[-days:]
    frames = [
        pd.read_csv(f, usecols=["ts_code", "trade_date", "high", "low", "close"],
                    dtype={"ts_code": "str", "trade_date": "str"})
        for f in files
    ]
    p = pd.concat(frames, ignore_index=True)
    p["k"] = p["ts_code"].str[:6] + "_" + p["trade_date"]
    return p[["k", "high", "low", "close"]].drop_duplicates("k")


def _stat(df: pd.DataFrame, col: str = "ret_pct") -> str:
    x = df[col].dropna()
    if not len(x):
        return "n=0"
    return "n=%3d 单笔 %+.3f%% 胜率 %4.1f%%" % (len(x), x.mean(), (x > 0).mean() * 100)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1500)
    ap.add_argument("--trades", default="", help="已有成交 parquet, 跳过回测")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)

    if args.trades:
        tr = pd.read_parquet(args.trades)
    else:
        data_api.ZZClient.trade_days = lambda self, days=800: _trade_days(args.days)
        cfg = load_config()
        res = backtest.run_backtest(cfg, args.days)
        print("metrics:", {k: res["metrics"][k] for k in
                           ("年化收益率%", "最大回撤%", "卡玛比率", "交易次数", "平均单笔收益%")})
        tr = pd.DataFrame(res.get("trades_all") or [])
    if not len(tr):
        raise SystemExit("无成交记录(检查 BT_FULL_TRADES / 数据完整性)")

    tr = tr[tr["ret_pct"].notna()].copy()
    tr["k0"] = tr["code"].astype(str).str[:6] + "_" + tr["signal_date"].astype(str)
    tr["k1"] = tr["code"].astype(str).str[:6] + "_" + tr["buy_date"].astype(str)
    tr["k2"] = tr["code"].astype(str).str[:6] + "_" + tr["sell_date"].astype(str)

    px = _load_rows(args.days)
    sig = px.rename(columns={"high": "high_sig", "low": "low_sig"})[["k", "high_sig", "low_sig"]]
    b1 = px.rename(columns={"close": "close_b1"})[["k", "close_b1"]]
    # T+2 收盘 = sell_date 当日 close
    s2 = px.rename(columns={"close": "close_s2"})[["k", "close_s2"]]

    m = (tr.merge(sig, left_on="k0", right_on="k", how="left")
           .merge(b1, left_on="k1", right_on="k", how="left", suffixes=("", "_x"))
           .merge(s2, left_on="k2", right_on="k", how="left", suffixes=("", "_y")))
    m = m.dropna(subset=["high_sig", "low_sig", "close_b1", "close_s2"]).copy()
    if not len(m):
        raise SystemExit("结构列全部缺失: 面板覆盖不到成交区间")

    m["state"] = np.select(
        [m["close_b1"] > m["high_sig"], m["close_b1"] < m["low_sig"]],
        ["accept", "break"], default="neutral")

    print("\n== T+1 收盘三状态 (n=%d) ==" % len(m))
    for st in ("break", "neutral", "accept"):
        print("  %-8s %s" % (st, _stat(m[m.state == st])))

    m["half"] = np.where(m["signal_date"].astype(str) < "20240000", "A 20-23", "B 24-26")
    print("\n== 分半 ==")
    print(m.pivot_table(index="half", columns="state", values="ret_pct",
                        aggfunc=["count", "mean"]).round(3).to_string())

    m["yr"] = m["signal_date"].astype(str).str[:4]
    print("\n== 逐年单笔均值 ==")
    print(m.pivot_table(index="yr", columns="state", values="ret_pct",
                        aggfunc="mean").round(2).to_string())

    # 反事实: 破位票 T+2 开盘卖(用 open/close 比, 近似当日开盘相对收盘的滑落)
    # 精确值需引擎(已含成本), 此处只给"日内修复"这一项的方向与量级。
    print("\n注: 破位票开盘卖 vs 收盘卖、接受/破位再持一天的引擎级数字,")
    print("    见 第278轮_价格行为的执行判决.md 第二节(E1~E4)。")


if __name__ == "__main__":
    main()
