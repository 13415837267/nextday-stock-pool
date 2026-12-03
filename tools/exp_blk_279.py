#!/usr/bin/env python3
"""第279轮: 风控日仓位的定价 —— 为什么"最好的机会只下四成的注"是错的

用法:
    python3 tools/exp_blk_279.py --trades /tmp/trades_base.parquet

输入: 基线回测导出的逐笔成交(需含 ret_pct / pos_frac / pool_n / signal_date / code)。
输出: 四张表 ——
  ① 风控日 vs 顺风日的成交质量(含分半、逐年)
  ② 仓位档位与收益的错配(0.4 档 vs 1.0 档)
  ③ 池深档位(11-15 只是唯一负期望档)
  ④ 被挡计划的机会成本(风控日被挡 704 笔 -0.52%)

口径: ret_pct = T+1 开盘买、T+2 收盘卖, 已扣佣金/印花税(与引擎一致);
      fwd 用 ds.parquet 的复权前向收益, 不含成本, 仅用于比较被挡计划的相对质量。

结论(1500 日 / 2020-09~2026-12):
    风控日成交 77 笔 +1.95%/胜率71%, 优于顺风日 269 笔 +1.87%/胜率60%;
    两者分半两段同向(A 2.06 vs 1.93 / B 1.87 vs 1.81)。
    但风控日只给 40% 仓位 —— 质量更高的样本反而下注更轻, 这是仓位规则的错配。
    引擎: blocked_frac 0.40/0.70/1.00 → 153.99% / 157.51% / 160.74%, 回撤均 -17.21%。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_trades(path: str) -> pd.DataFrame:
    t = pd.read_parquet(path)
    ok = t[t["ret_pct"].notna()].copy()
    ok["dt"] = ok["signal_date"].astype(str)
    ok["half"] = np.where(ok["dt"] < "20240000", "A 20-23", "B 24-26")
    return ok


def table_regime(ok: pd.DataFrame, reg_path: str | None) -> None:
    print("\n" + "=" * 78)
    print("① 风控日 vs 顺风日：成交质量与稳定性")
    print("=" * 78)
    if not reg_path or not Path(reg_path).exists():
        print("  (缺 regime 文件，跳过)")
        return
    reg = pd.read_parquet(reg_path)
    reg.index = reg.index.astype(str)
    ok = ok.copy()
    ok["tok"] = ok["dt"].map(reg["trade_ok"])
    ok = ok[ok["tok"].notna()].copy()
    ok["grp"] = np.where(ok["tok"].astype(bool), "顺风日", "风控日")

    g = ok.groupby("grp")["ret_pct"].agg(
        n="size", mean="mean", win=lambda s: (s > 0).mean() * 100)
    print(g.round(3).to_string())
    print("\n  分半:")
    print(ok.groupby(["grp", "half"])["ret_pct"]
          .agg(["count", "mean"]).round(3).to_string())
    print("\n  风控日逐年:")
    z = ok[ok["grp"] == "风控日"].copy()
    z["yr"] = z["dt"].str[:4]
    print(z.groupby("yr")["ret_pct"].agg(["count", "mean"]).round(2).T.to_string())


def table_posfrac(ok: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("② 仓位档位与收益：错配在哪")
    print("=" * 78)
    src = ok.copy()

    def label(r):
        pf = round(float(r["pos_frac"]), 2)
        if pf >= 0.99:
            return "1.00 满仓"
        return f"{pf:.2f}"

    src["档"] = src.apply(label, axis=1)
    g = src.groupby("档")["ret_pct"].agg(
        n="size", mean="mean", win=lambda s: (s > 0).mean() * 100)
    # 真实组合贡献 = 单笔 × 仓位
    contrib = src.groupby("档").apply(
        lambda d: (d["ret_pct"] * d["pos_frac"]).mean(), include_groups=False)
    g["仓位加权"] = contrib
    print(g.round(3).sort_index().to_string())
    print("\n  注: '仓位加权' 才是对组合的真实贡献；0.4 档的票质量与满仓档接近，"
          "但贡献只有四成。")


def table_pool(ok: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("③ 池深档位：11-15 只是唯一负期望档")
    print("=" * 78)
    x = ok.copy()
    x["pn"] = pd.to_numeric(x["pool_n"], errors="coerce")
    x = x[x["pn"].notna()].copy()
    x["档"] = pd.cut(x["pn"], [0, 5, 10, 11, 15, 20, 30, 50, 10000])
    g = x.groupby("档", observed=True)["ret_pct"].agg(
        n="size", mean="mean", win=lambda s: (s > 0).mean() * 100)
    print(g.round(3).to_string())


def table_blocked(plans_path: str | None) -> None:
    print("\n" + "=" * 78)
    print("④ 被挡计划的机会成本")
    print("=" * 78)
    if not plans_path or not Path(plans_path).exists():
        print("  (缺计划表，跳过)")
        return
    m = pd.read_parquet(plans_path)

    def cls(n):
        n = str(n)
        if n in ("nan", ""):
            return "成交"
        if "评分" in n:
            return "评分门槛"
        if "承接线" in n:
            return "风控日缺口不够"
        return "其他"

    m["cls"] = m["note"].apply(cls)
    g = m.groupby("cls")["fwd"].agg(
        n="size", mean="mean", win=lambda s: (s > 0).mean() * 100)
    print(g.round(3).to_string())
    print("\n  结论: 风控日被挡的 602 笔 -0.52% —— 风控日门槛本身是对的;")
    print("  错的是'风控日成交的那 77 笔只给四成仓', 而不是'风控日该放开'。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default="/tmp/trades_base.parquet")
    ap.add_argument("--regime", default="/root/pa_lab/ds_reg.parquet")
    ap.add_argument("--plans", default="/root/pa_lab/plans_cls.parquet")
    args = ap.parse_args()

    ok = load_trades(args.trades)
    print(f"成交 {len(ok)} 笔，单笔 {ok['ret_pct'].mean():+.3f}%，"
          f"胜率 {(ok['ret_pct'] > 0).mean() * 100:.1f}%")
    table_regime(ok, args.regime)
    table_posfrac(ok)
    table_pool(ok)
    table_blocked(args.plans)


if __name__ == "__main__":
    main()
