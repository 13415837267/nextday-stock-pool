"""第二百九十一轮: 用"T+1开 -> T+2开"这个口径, 重测入场缺口门槛。

背景
----
用户要求"在这个模式下做到盈利"。这个模式 = T+1 开盘买、T+2 开盘卖、满仓。

复盘(tools/postmortem_291.py)已经证明: 2285 条主池计划里, 成交组 +0.746%/60.0%、
池深被挡组 -0.237%/46.6% —— 亏损主要来自"买了系统不买的票"。剩下能改的只有成交组本身。

成交组内部, 入场缺口在开盘口径下**严格单调**:
    <=-3%  +2.475%/71.0%   -3~-2 +1.418/50.0   -2~-1 +0.854/62.9
    -1~0   +0.563/60.4     >0    +0.418/56.3
而现行 buy_gap_below=0 的语义是"不设缺口门槛"(0 在代码里是假值), 也就是说
浅低开和高开的票照买不误。

本脚本把门槛设成 -0.5% / -1.0%, 跑两个窗口, 同时输出:
  - 引擎口径(收盘卖)的总收益/回撤/卡玛
  - 本模式口径(开盘卖)的单笔均值、胜率、满仓复利
以判断"收紧缺口"能不能让这个模式盈利, 以及代价有多大。

用法(分开跑, 8G 内存):
    python3 tools/exp_gapfloor_291.py --days 1500
    python3 tools/exp_gapfloor_291.py --days 3200
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["BT_FULL_TRADES"] = "1"

from src.backtest import prepare_context, run_backtest  # noqa: E402
from src.config import load_config  # noqa: E402

KEYS = ["总收益率%", "年化收益率%", "最大回撤%", "卡玛比率", "交易次数", "胜率%", "平均单笔收益%"]


def open_mode(trades: list[dict]) -> dict:
    """T+1 开 -> T+2 开, 满仓复利。"""
    rets = []
    for t in trades:
        if t.get("ret_pct") is None:
            continue
        b, s = t.get("buy_px"), t.get("sell_px_open")
        if not b or not s:
            continue
        rets.append((float(s) / float(b) - 1) * 100)
    if not rets:
        return {"n": 0}
    c = 1.0
    for r in rets:
        c *= (1 + r / 100)
    return {"n": len(rets), "mean": round(sum(rets) / len(rets), 3),
            "win": round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1),
            "compound": round((c - 1) * 100, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, required=True)
    ap.add_argument("--floors", type=float, nargs="+", default=[0.0, -0.5, -1.0])
    ap.add_argument("--out", default="out/gapfloor291.json")
    args = ap.parse_args()

    base = load_config()
    t0 = time.time()
    ctx = prepare_context(base, args.days)
    print(f"[prepare] {args.days} 日 -> {ctx['main_dates'][0]}~{ctx['main_dates'][-1]} "
          f"({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for fl in args.floors:
        cfg = copy.deepcopy(base)
        cfg["execution"]["buy_gap_below"] = fl
        t = time.time()
        res = run_backtest(cfg, None, ctx)
        m = res["metrics"]
        om = open_mode(res.get("trades_all") or [])
        rows.append({"days": args.days, "floor": fl, **{k: m[k] for k in KEYS}, "open_mode": om})
        print(f"  floor={fl:+.1f}%  收盘口径 年化 {m['年化收益率%']:7.2f}% 回撤 {m['最大回撤%']:7.2f}% "
              f"卡玛 {m['卡玛比率']:5.2f} 笔数 {m['交易次数']:4d}", flush=True)
        print(f"              开盘口径 笔数 {om.get('n')} 单笔 {om.get('mean')}% "
              f"胜率 {om.get('win')}% 满仓复利 {om.get('compound')}%  ({time.time() - t:.0f}s)", flush=True)

    p = Path(args.out)
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    old = [r for r in old if r.get("days") != args.days] + rows
    p.write_text(json.dumps(old, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"SAVED {p}")


if __name__ == "__main__":
    main()
