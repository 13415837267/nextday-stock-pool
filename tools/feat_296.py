"""第二百九十六轮: 给四池 top1 补特征, 找池内还能加的条件。

上一轮只试了"收紧"(把涨幅上限压小), 结果 1500 日好、全史差。
这一轮换方向: 先看 2766 条 top1 在 T 日特征上的分布, 找**放宽或换条件**能用的切口。

输入: out/cand_294.parquet (3200 日四池候选, rank=1)
输出: out/feat_296.parquet
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PANEL = Path("data/panel")
COLS = ["ts_code", "open", "high", "low", "close", "pre_close", "pct", "vol",
        "amount", "factor", "high_limit", "turnover_rate", "is_paused"]


def main() -> None:
    c = pd.read_parquet("out/cand_294.parquet")
    c = c[(c["mode"] != "__dip_n__") & (c["rank"] == 1)].dropna(subset=["ret"]).copy()
    print(f"top1 样本 {len(c)}")
    need = set(c["code"])
    files = sorted(glob.glob(str(PANEL / "*.csv.gz")))
    dates = [os.path.basename(f)[:8] for f in files]

    keep = []
    mkt_rows = []
    for f, d in zip(files, dates):
        t = pd.read_csv(f, usecols=COLS)
        t = t[t["is_paused"] == 0]
        if t.empty:
            continue
        t["trade_date"] = d
        pct = t["pct"].to_numpy()
        mkt_rows.append({"date": d, "breadth": float((pct > 0).mean()),
                         "mkt_ret": float(np.nanmean(pct))})
        sub = t[t["ts_code"].isin(need)]
        if len(sub):
            keep.append(sub)
    long = pd.concat(keep, ignore_index=True)
    print(f"long {long.shape}")
    long["close_adj"] = long["close"] * long["factor"]
    long["high_adj"] = long["high"] * long["factor"]
    long = long.set_index(["ts_code", "trade_date"]).sort_index()
    g = long.groupby(level=0)
    feat = pd.DataFrame({
        "pct_t": long["pct"],
        "clv": (long["close"] - long["low"]) / (long["high"] - long["low"]).replace(0, np.nan),
        "amp": (long["high"] - long["low"]) / long["pre_close"].replace(0, np.nan) * 100,
        "turn": long["turnover_rate"],
        "amt": long["amount"],
        "limit_up": (long["close"] >= long["high_limit"] - 1e-6).astype(int),
        "mom5": g["close_adj"].pct_change(5) * 100,
        "mom20": g["close_adj"].pct_change(20) * 100,
        "vr5": long["vol"] / g["vol"].transform(lambda s: s.rolling(5).mean()),
        "dist20": long["close_adj"] / g["high_adj"].transform(lambda s: s.rolling(20).max()) * 100 - 100,
        "ma20_dev": long["close_adj"] / g["close_adj"].transform(lambda s: s.rolling(20).mean()) * 100 - 100,
    }).reset_index()
    feat["mcap_ln"] = np.log((long["amount"].to_numpy()
                              / (long["turnover_rate"].to_numpy() / 100.0)).clip(1e6))
    feat["mcap_ln"] = feat["mcap_ln"].replace([np.inf, -np.inf], np.nan)

    mk = pd.DataFrame(mkt_rows)
    lv = (1 + mk.mkt_ret.fillna(0) / 100).cumprod()
    mk["mkt_dev20"] = (lv / lv.rolling(20, min_periods=5).mean() - 1) * 100

    out = (c.merge(feat.rename(columns={"trade_date": "date", "ts_code": "code"}),
                   on=["date", "code"], how="left")
            .merge(mk.rename(columns={"date": "date"}), on="date", how="left"))
    out.to_parquet("out/feat_296.parquet")
    print(f"合并 {len(out)} 行, 列 {len(out.columns)}")
    print(out.groupby("mode")["ret"].agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
