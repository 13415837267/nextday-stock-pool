"""第二百九十一轮: 复盘 —— 这个"每日计划涨跌"模式为什么亏。

背景
----
用户在页面上看到"至今总复利 −24.17%"(36 笔满仓、T+1 开买 T+2 开卖), 要求复盘并优化。
第一件要弄清的事: **这 36 笔里, 有多少是系统真的会买的?**

做法
----
把 3200 日回测的**全部计划**(3138 条, 含未成交的 skip 记录)按同一模式算一遍
(T+1 开盘买 -> T+2 开盘卖), 再按"当日为什么没买"分组:

    exec    成交
    pool    池深不足(仓位被乘成 0)
    score   评分 < 门槛
    gap     风控日开盘缺口没到 -2.5%
    other   停牌/一字/顺延

如果被闸门挡掉的那几组在这个模式下确实是负的, 那 −24% 的答案就是"这模式在买系统不买的票";
如果挡掉的组反而更好, 说明闸门在伤害这个模式, 那才需要改选股。

口径: 开盘价(未复权)直接算毛涨跌, 不含费用; 卖出日 = 买入日的下一个交易日。
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PANEL = Path("data/panel")


def main() -> None:
    df = pd.read_parquet("out/trades_all_286.parquet")
    main_df = df[df.pool == "main"].copy()
    print(f"主池计划 {len(main_df)} 条, 其中成交 {main_df.ret_pct.notna().sum()}")

    dates = sorted(os.path.basename(f)[:8] for f in glob.glob(str(PANEL / "*.csv.gz")))
    nxt = {d: dates[i + 1] for i, d in enumerate(dates[:-1])}
    cache: dict[str, pd.DataFrame] = {}

    def bar(d: str, code: str):
        if d not in cache:
            p = PANEL / f"{d}.csv.gz"
            try:
                cache[d] = pd.read_csv(p, usecols=["ts_code", "open"]) if p.exists() else None
            except Exception:  # noqa: BLE001
                cache[d] = None
        t = cache[d]
        if t is None:
            return None
        r = t[t.ts_code == code]
        return float(r.iloc[0]["open"]) if len(r) else None

    def cat(note: str, pn, gate: float) -> str:
        n = str(note or "")
        if not n:
            return "exec"
        if pn is not None and 0 < float(pn) < 11:
            return "pool"
        if "未达承接线" in n:
            return "gap"
        if "top1评分" in n:
            return "score"
        return "other"

    rows = []
    for _, r in main_df.iterrows():
        sig = str(r["signal_date"])
        bd = str(r["buy_date"]) if isinstance(r["buy_date"], str) and r["buy_date"] else nxt.get(sig)
        sd = nxt.get(bd) if bd else None
        if not (bd and sd):
            continue
        code = r["code"]
        bo, so = bar(bd, code), bar(sd, code)
        if bo is None or so is None or bo <= 0:
            continue
        rows.append({
            "signal_date": sig, "code": code, "name": r.get("name", ""),
            "cat": cat(r.get("note"), r.get("pool_n"), 1.0),
            "ret_open": round((so / bo - 1) * 100, 3),
            "gap_pct": r.get("gap_pct"), "pool_n": r.get("pool_n"), "score": r.get("score"),
            "exec": r["ret_pct"] is not None,
        })
    out = pd.DataFrame(rows)
    print(f"可计算 {len(out)} 条 (覆盖 {out.signal_date.min()}~{out.signal_date.max()})")
    out.to_parquet("out/postmortem_291.parquet")

    def show(g: pd.DataFrame, lab: str) -> None:
        if not len(g):
            return
        print(f"  {lab:8s} n={len(g):5d}  平均 {g.ret_open.mean():+7.3f}%  "
              f"胜率 {(g.ret_open > 0).mean() * 100:5.1f}%  中位 {g.ret_open.median():+7.3f}%")

    print("\n=== 按「为什么没买」分组 (T+1开 -> T+2开, 毛) ===")
    for k in ("exec", "pool", "score", "gap", "other"):
        show(out[out.cat == k], k)
    show(out, "全部")

    print("\n=== 分半验证(前 2013-2019 / 后 2020-2026) ===")
    out["half"] = out.signal_date.where(out.signal_date < "20200101", "B")
    out.loc[out.signal_date < "20200101", "half"] = "A"
    for h in ("A", "B"):
        print(f"-- {h} --")
        for k in ("exec", "pool", "score", "gap"):
            show(out[(out.cat == k) & (out.half == h)], k)

    print("\n=== 最近三个月(2026-10-01 起) ===")
    recent = out[out.signal_date >= "20261001"]
    for k in ("exec", "pool", "score", "gap", "other"):
        show(recent[recent.cat == k], k)
    show(recent, "全部")

    json.dump({"total": len(out)}, open("out/postmortem_291.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
