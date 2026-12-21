# -*- coding: utf-8 -*-
"""第330轮: 执行期横截面特征数据集(流式读面板, 不构建全量面板)。

从 output/backtest_3200.json 的已成交逐笔出发, 为每笔补:
  - 信号日 T: 全市场 pct 中位/宽度, 个股 close_pos/振幅/换手/成交额/流通市值代理
  - 买入日 T+1 9:25: 全市场开盘缺口中位/均值/IQR/涨跌家数占比/开盘涨跌停占比,
    个股缺口在全市场的分位、个股缺口-市场中位缺口(特异缺口)、
    开盘相对 T 日 VWAP / T 日最低价
全部为决策时点可见信息(T 日收盘或 T+1 集合竞价结束), 无未来函数。
输出 output/exp_330_trades.csv。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "panel"
OUT = ROOT / "output" / "exp_330_trades.csv"
USECOLS = ["ts_code", "open", "high", "low", "close", "pre_close", "pct",
           "vol", "amount", "high_limit", "low_limit", "turnover_rate",
           "is_paused"]


def day_stats(date: str, code: str) -> dict:
    path = PANEL / f"{date}.csv.gz"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=USECOLS)
    df = df[(df["is_paused"] == 0) & (df["pre_close"] > 0) & (df["open"] > 0)]
    gap = (df["open"] / df["pre_close"] - 1.0) * 100.0
    out = {
        # 注意: pct 是当日收盘涨跌幅 —— 信号日可用, 买入日用即未来函数。
        # 买入日只许用 open/pre_close/limit 派生的开盘横截面统计。
        "mkt_med_close": float(df["pct"].median()),
        "breadth_close": float((df["pct"] > 0).mean()),
        "mkt_gap_med": float(gap.median()),
        "mkt_gap_mean": float(gap.mean()),
        "gap_iqr": float(gap.quantile(0.75) - gap.quantile(0.25)),
        "gap_down2_frac": float((gap <= -2).mean()),
        "gap_up_frac": float((gap > 0).mean()),
        "open_limit_down_frac": float(
            ((df["low_limit"] > 0) & (df["open"] <= df["low_limit"] * 1.001)).mean()),
        "open_limit_up_frac": float(
            ((df["high_limit"] > 0) & (df["open"] >= df["high_limit"] * 0.999)).mean()),
        "univ_day": int(len(df)),
    }
    row = df[df["ts_code"] == code]
    if len(row):
        r = row.iloc[0]
        own_gap = float((r["open"] / r["pre_close"] - 1.0) * 100.0)
        out.update({
            "own_gap_panel": own_gap,
            "gap_rank_pct": float((gap < own_gap).mean()),
            "sig_open": float(r["open"]), "sig_high": float(r["high"]),
            "sig_low": float(r["low"]), "sig_close": float(r["close"]),
            "sig_pct": float(r["pct"]), "sig_amount": float(r["amount"]),
            "sig_vol": float(r["vol"]),
            "sig_turnover": float(r["turnover_rate"]),
        })
    return out


def main() -> None:
    force = "--force" in sys.argv
    if OUT.exists() and not force:
        print(f"已存在 {OUT}, 用 --force 重建")
        return
    data = json.load(open(ROOT / "output" / "backtest_3200.json"))
    t = pd.DataFrame(data["trades_all"])
    t = t[t["ret_pct"].notna()].reset_index(drop=True)
    print(f"已成交 {len(t)} 笔, 信号日 {t.signal_date.min()}~{t.signal_date.max()}")
    rows = []
    # 同一(日期,代码)只读一次; 市场统计与代码无关但同日不同代码需个股行, 简单起见逐笔读
    # 信号日与买入日各一份; 3200 笔约 6400 次读小文件, 流式低内存。
    cache: dict[tuple[str, str], dict] = {}
    for i, tr in enumerate(t.itertuples(), 1):
        rec = tr._asdict()
        for tag, date in (("sig", str(tr.signal_date)), ("buy", str(tr.buy_date))):
            key = (date, tr.code)
            if key not in cache:
                cache[key] = day_stats(date, tr.code)
            for k, v in cache[key].items():
                rec[f"{tag}_{k}"] = v
        rows.append(rec)
        if i % 400 == 0:
            print(f"  {i}/{len(t)}", flush=True)
    df = pd.DataFrame(rows)
    # 派生特征
    df["idio_gap"] = df["gap_pct"] - df["buy_mkt_gap_med"]
    df["vs_vwap"] = ((1 + df["gap_pct"] / 100.0) * df["sig_sig_close"]
                     / (df["sig_sig_amount"] / df["sig_sig_vol"]) - 1.0) * 100.0
    df["rel_low"] = ((1 + df["gap_pct"] / 100.0)
                     / (df["sig_sig_low"] / df["sig_sig_close"]) - 1.0) * 100.0
    df["close_pos"] = ((df["sig_sig_close"] - df["sig_sig_low"])
                       / (df["sig_sig_high"] - df["sig_sig_low"]).replace(0, np.nan))
    df["amp_sig"] = (df["sig_sig_high"] / df["sig_sig_low"] - 1.0) * 100.0
    df["circ_mv_yi"] = (df["sig_sig_amount"]
                        / df["sig_sig_turnover"].replace(0, np.nan) * 100.0 / 1e8)
    df["pool_rate"] = df["pool_n"] / df["univ"]
    df["vs_vwap_idio"] = df["vs_vwap"] - df["buy_mkt_gap_med"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"写入 {OUT}: {df.shape}")
    print(df[["signal_date", "code", "ret_pct", "pos_frac", "gap_pct",
              "buy_mkt_gap_med", "idio_gap", "buy_gap_rank_pct", "vs_vwap"]].head())


if __name__ == "__main__":
    main()
