# -*- coding: utf-8 -*-
"""第277轮: 价格行为十四条的候选层证据。

假设: 《价格行为的思想与知识》里的结构 / 努力-结果 / 接受-拒绝 / 相对强弱,
      在 dip 候选池上能形成单调分档, 值得成为门槛。

做法: 直接从 data/panel 逐日 csv.gz 读面板(不依赖网络), 复用 selector.build_indicators
      算出第277轮新增的五列, 套用现行 dip 硬条件得到候选, 再看各特征的分档收益。
      标签 = T+1 开盘买 → T+2 收盘卖(与主策略持仓口径一致, 复权, 不含费用)。

结论(2020-09~2026-12, 34103 个候选):
  · swing_low 破位 0 个 —— dist_low20>=6% 已隐含排除结构破位;
  · rs20 越弱次日越弹(Q1 越弱档最高), 与"只买强票"相反;
  · ud_vol20 在全候选上无单调性; reject10>=3 才明显走低;
  · 当日龙虎榜 80 个(0.2%), 次日 -1.195%, 但只有 3 个能进执行集。
  → 全部只做观察, 不进 config(判据见第277轮报告与 docs/价格行为纲领.md)。

用法:
  python tools/exp_pa_277.py --days 1660
  python tools/exp_pa_277.py --days 1660 --no-lhb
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
BASE_COLS = ["ts_code", "trade_date", "close", "low", "factor", "pct", "amount", "turnover_rate",
             "vol_ratio", "mom20", "bias20", "dist_low20", "close_pos", "low_tail",
             "swing_low", "ud_vol20", "reject10", "accept10", "rng_pos20", "rs20"]


def load_panel(days: int) -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data" / "panel" / "*.csv.gz")))[-days:]
    if not files:
        raise SystemExit("data/panel 为空: 先跑 backfill")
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
    """T+1 开盘 → T+2 收盘, 复权口径(价格 * factor / 末次 factor)。"""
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
    print(f"\n{feat}  corr={d[feat].corr(d['ret']):+.3f}  n={len(d):,}")
    print(g.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1660, help="读最近 N 个交易日面板")
    ap.add_argument("--no-lhb", action="store_true", help="跳过龙虎榜统计")
    args = ap.parse_args()

    cfg = load_config()
    p = load_panel(args.days)
    p = build_indicators(p)
    c = p.loc[dip_mask(p, cfg), BASE_COLS].copy()
    # 结构破位必须用复权价对比: swing_low 是复权口径, 直接用未复权 low 比会把
    # 除权票误判成破位(实测 28/34103 全是口径混用, 修正后 0)。
    lastf = p.groupby("ts_code", sort=False)["factor"].last()
    c["low_adj"] = c["low"] * c["factor"] / c["ts_code"].map(lastf)
    c = add_fwd(p, c)
    print(f"\n候选 {len(c):,} 个  {c['trade_date'].min()} ~ {c['trade_date'].max()}")
    print(f"次日收益 均值 {c['ret'].mean():+.3f}%  胜率 {(c['ret'] > 0).mean() * 100:.1f}%")

    brk = int((c["low_adj"] < c["swing_low"]).sum())
    print(f"\n结构破位(T 日最低 < 前波段低点): {brk} / {len(c):,}")
    for feat in ("rng_pos20", "ud_vol20", "reject10", "accept10", "rs20"):
        show(c, feat)

    if not args.no_lhb:
        fp = ROOT / "data" / "lhb_hist.parquet"
        if fp.exists():
            l = pd.read_parquet(fp)
            l["d"] = l["date"].astype(str)
            l["code"] = l["code"].astype(str).str.zfill(6)
            g = (l.groupby(["d", "code"])
                 .agg(net_buy=("net_buy", "sum"))
                 .reset_index().assign(on_lhb=1))
            c["code"] = c["ts_code"].str[:6]
            c["d"] = c["trade_date"].astype(str)
            x = c.merge(g, on=["d", "code"], how="left")
            x["on_lhb"] = x["on_lhb"].fillna(0).astype(int)
            print(f"\n当日龙虎榜: {int(x['on_lhb'].sum())} / {len(x):,}")
            print(x.groupby("on_lhb")["ret"].agg(["count", "mean"]).round(3).to_string())
            if x["on_lhb"].any():
                x["net_sign"] = x["net_buy"].map(lambda v: "净买" if v and v > 0 else "净卖")
                print(x[x["on_lhb"] == 1].groupby("net_sign")["ret"]
                      .agg(["count", "mean"]).round(3).to_string())
        else:
            print("\n无 data/lhb_hist.parquet, 跳过龙虎榜")


if __name__ == "__main__":
    main()
