# -*- coding: utf-8 -*-
"""第280轮 EDA: T 日这根阴线是怎么跌的 —— 隔夜跳空 vs 日内阴跌。

背景: 现行 dip 只约束"跌 3~6% + 缩量 + 收盘在当日下沿 32%"。
      同样一根 -4% 阴线, 有两种完全不同的形成方式:
        A 低开 -3.8%, 日内横盘 (+0.2%)  -> 利空在隔夜一次性定价, 盘中已有承接
        B 平开 0%, 日内 -4.0%           -> 盘中单边出货, 收盘即最低
      现行 close_pos<=0.32 把 B 类留下了, 但把"日内 V 反"的票挡掉;
      A 类若收盘仍在下沿(低开后横盘不动), 是能进池的。

本脚本只做分档观察, 不改任何代码逻辑。
用法: python tools/exp_k_shape_280.py --days 1660
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.config import ROOT, board_of, load_config
from src.selector import build_indicators

F32 = "float32"
COLS = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "pct",
        "amount", "turnover_rate", "low_limit", "high_limit", "factor",
        "vol_ratio", "mom20", "bias20", "dist_low20", "close_pos", "low_tail",
        "amp_pct", "amp20", "ma5", "ma20", "close_adj"]


def load_panel(days: int) -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data" / "panel" / "*.csv.gz")))[-days:]
    frames = [pd.read_csv(f, dtype={"ts_code": "str"}) for f in files]
    p = pd.concat(frames, ignore_index=True)
    for c in p.columns:
        if c not in ("ts_code", "trade_date"):
            p[c] = p[c].astype(F32)
    print(f"面板 {len(p):,} 行  {p['trade_date'].min()} ~ {p['trade_date'].max()}")
    return p


def dip_mask(p: pd.DataFrame, cfg: dict):
    u, s = cfg["universe"], cfg["selection"]
    m = p["is_paused"].eq(0) & p["is_st"].eq(0)
    m &= p["ts_code"].map(board_of).isin(u["boards"]).to_numpy()
    m &= p["close"].between(u["price_min"], u["price_max"])
    m &= p["amount"] >= u["amount_min_yi"] * 1e8
    m &= p["turnover_rate"].between(u["turnover_min"], u["turnover_max"])
    m &= p["bars"] >= u["listed_min_bars"]
    m &= p["pct"].between(s["dip_pct_min"], s["dip_pct_max"])
    m &= p["close"] < p["open"]
    m &= p["close"] > p["low_limit"]
    m &= p["low"] < p["high"]
    m &= p["vol_ratio"] <= s["dip_vol_ratio_max"]
    m &= p["mom20"].between(s["dip_mom20_min"], s["dip_mom20_max"])
    m &= p["bias20"] <= s["bias20_max"]
    if s.get("dip_close_pos_max") is not None:
        m &= p["close_pos"] <= s["dip_close_pos_max"]
    if s.get("dip_dist_low20_min") is not None:
        m &= p["dist_low20"] >= s["dip_dist_low20_min"]
    return m


def add_fwd(p: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    gg = p.groupby("ts_code", sort=False)
    k = p["factor"] / gg["factor"].transform("last")
    px = pd.DataFrame({
        "ts_code": p["ts_code"].to_numpy(), "trade_date": p["trade_date"].to_numpy(),
        "oa": (p["open"] * k).astype(F32).to_numpy(),
        "ca": (p["close"] * k).astype(F32).to_numpy(),
    })
    g2 = px.groupby("ts_code", sort=False)
    px["nopen"] = g2["oa"].shift(-1)
    px["n2close"] = g2["ca"].shift(-2)
    out = c.merge(px[["ts_code", "trade_date", "nopen", "n2close"]],
                  on=["ts_code", "trade_date"], how="left")
    out["ret"] = (out["n2close"] / out["nopen"] - 1) * 100
    return out[out["ret"].notna()].copy()


def show(x: pd.DataFrame, feat: str, q: int = 5) -> None:
    d = x[[feat, "ret"]].dropna()
    if d.empty:
        print(f"\n{feat}: 无样本")
        return
    try:
        b = pd.qcut(d[feat], q, duplicates="drop", labels=False)
    except ValueError:
        b = pd.cut(d[feat], q, duplicates="drop", labels=False)
    g = d.groupby(b)["ret"].agg(["count", "mean"])
    g["win%"] = d.groupby(b)["ret"].apply(lambda s: (s > 0).mean() * 100)
    g["lo"] = d.groupby(b)[feat].min()
    g["hi"] = d.groupby(b)[feat].max()
    print(f"\n{feat}  corr={d[feat].corr(d['ret']):+.3f}  n={len(d):,}")
    print(g.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1660)
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    cfg = load_config()
    p = load_panel(args.days)
    p = build_indicators(p)
    c = p.loc[dip_mask(p, cfg), COLS].copy()

    pc = p["pre_close"].replace(0, pd.NA)
    c["t_gap"] = (c["open"] / c["pre_close"] - 1) * 100          # 隔夜跳空
    c["t_intra"] = (c["close"] / c["open"] - 1) * 100            # 日内实体(必<0)
    c["gap_share"] = c["t_gap"] / c["pct"]                        # 跳空占跌幅比 (1=全跳空)
    c["open_pos"] = ((c["open"] - c["low"]) / (c["high"] - c["low"])).clip(0, 1)
    c["limit_room"] = (c["close"] / c["low_limit"].replace(0, pd.NA) - 1) * 100
    c["open_limit_room"] = (c["open"] / c["low_limit"].replace(0, pd.NA) - 1) * 100
    c["amp_rel"] = c["amp_pct"] / c["amp20"].replace(0, pd.NA)
    c["effort"] = (c["amount"] / 1e8) / (-c["pct"].replace(0, pd.NA))   # 每跌1%耗多少亿
    c["body_share"] = c["t_intra"].abs() / c["pct"].abs()          # 日内实体占跌幅比
    c = add_fwd(p, c)
    print(f"\n候选 {len(c):,} 个  {c['trade_date'].min()} ~ {c['trade_date'].max()}")
    print(f"次日收益 均值 {c['ret'].mean():+.3f}%  胜率 {(c['ret'] > 0).mean() * 100:.1f}%")
    print("\n--- T日形态描述 ---")
    print(c[["pct", "t_gap", "t_intra", "gap_share", "open_pos", "limit_room",
             "amp_rel", "effort"]].describe().round(3).to_string())

    for feat in ("t_gap", "t_intra", "gap_share", "open_pos", "limit_room",
                 "amp_rel", "effort"):
        show(c, feat)

    if args.save:
        c.to_parquet(args.save)
        print(f"\n已存 {args.save}")


if __name__ == "__main__":
    main()
