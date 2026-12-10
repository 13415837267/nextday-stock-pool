# -*- coding: utf-8 -*-
"""第二百八十一轮: 实盘台账 vs 回测对账。

问题来源
--------
实盘 paper.json 从 2026-11-02 到 12-09 共 28 期只成交 1 笔, 而回测口径是
3200 日 727 笔(约每 4.4 个交易日 1 笔)。差 6 倍 —— 要么近期市场确实特殊,
要么实盘与回测的判定口径已经分叉。这个脚本把两边按 signal_date 逐日对齐。

用法
----
  python3 tools/recon_281.py --days 400
  python3 tools/recon_281.py --days 400 --out out/recon_281.json

输出三类:
  both   两边都成交 —— 对比 code / 仓位 / 收益是否一致
  live   只有实盘成交 —— 回测漏了(通常是回测面板缺当天数据)
  bt     只有回测成交 —— 实盘漏了(口径分叉, 需要查 paper_tape 的判定)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backtest import run_backtest
from src.config import load_config


def _d(x: str) -> str:
    return str(x).replace("-", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--paper", default="output/paper.json")
    ap.add_argument("--out", default="out/recon_281.json")
    args = ap.parse_args()

    paper = json.loads(open(args.paper, encoding="utf-8").read())
    prs = [r for r in (paper.get("records") or []) if r.get("signal_date")]
    print(f"实盘台账 {len(prs)} 期: {prs[0]['signal_date']} ~ {prs[-1]['signal_date']}")

    os.environ["BT_FULL_TRADES"] = "1"
    cfg = load_config()
    res = run_backtest(cfg, args.days)
    tr = [t for t in (res.get("trades_all") or []) if t.get("ret_pct") is not None]
    print(f"回测 {res['meta']['start']} ~ {res['meta']['end']}: 成交 {len(tr)} 笔")

    bt = {_d(t["signal_date"]): t for t in tr}
    # 第二百八十一轮修正: 只有 state=closed 才算"实盘成交"; 原先把所有有 signal_date 的
    # 记录都当成成交, 于是 void(空仓) 也会出现在 only_live 里, 对账结果失真。
    live = {_d(r["signal_date"]): r for r in prs if r.get("state") == "closed"}
    live_all = {_d(r["signal_date"]): r for r in prs}
    start = min(live)
    both, only_live, only_bt = [], [], []
    for d in sorted(set(live_all) | set(bt)):
        if d < start:
            continue
        l, b = live_all.get(d), bt.get(d)
        if l and l.get("state") == "closed" and b:
            both.append({"date": d, "live": l, "bt": b,
                         "same_code": _d(l.get("code", "")) == _d(b.get("code", ""))})
        elif l and l.get("state") == "closed":
            only_live.append({"date": d, "live": l})
        else:
            only_bt.append({"date": d, "bt": b})

    print(f"\n=== 对账（{start} 之后）===")
    print(f"  两边都成交   {len(both)}")
    print(f"  只有实盘成交 {len(only_live)}")
    print(f"  只有回测成交 {len(only_bt)}")

    if both:
        print("\n两边都成交的明细:")
        for x in both:
            l, b = x["live"], x["bt"]
            print(f"  {x['date']} 实盘 {l.get('name')} pos={l.get('plan_pos_pct')} ret={l.get('ret_net_pct')} | "
                  f"回测 {b.get('code')} pos={b.get('position_pct')} ret={b.get('ret_pct')} | 同票={x['same_code']}")
    if only_bt:
        print("\n只有回测成交（实盘漏单，需查 paper_tape 判定）:")
        for x in only_bt[:12]:
            b = x["bt"]
            print(f"  {x['date']} {b.get('code')} {b.get('name')} pos={b.get('position_pct')} ret={b.get('ret_pct')}")
    if only_live:
        print("\n只有实盘成交（回测面板缺数据或口径更严）:")
        for x in only_live[:12]:
            l = x["live"]
            print(f"  {x['date']} {l.get('name')} state={l.get('state')} pos={l.get('plan_pos_pct')}")

    json.dump({"both": both, "only_live": only_live, "only_bt": only_bt,
               "bt_window": [res["meta"]["start"], res["meta"]["end"]],
               "bt_trades": len(tr)},
              open(args.out, "w"), ensure_ascii=False, indent=1, default=str)
    print(f"\n明细写入 {args.out}")


if __name__ == "__main__":
    main()
