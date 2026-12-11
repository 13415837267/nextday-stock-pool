"""第二百八十一轮(补记): 池深 11-15 档乘数在真实口径下的重测。

起因
----
未来函数修正后重做归因(666 笔), 池深分档变成:

    <=10   24 笔  -0.181%  胜率 37.5%
    11-15  64 笔  +0.226%  胜率 42.2%   <- 唯一接近零的正档, 却给了 50% 仓
    16-20  69 笔  +0.673%  胜率 56.5%
    21-30 100 笔  +1.120%
    31-40  67 笔  +0.820%
    41-60  64 笔  +1.344%
    60+   118 笔  +2.044%

11-15 与 16-20 之间的跳变(0.226 -> 0.673, 胜率 42% -> 57%)比旧口径更明显。
第 279 轮测过 11-15 -> 0(全史 -0.88pp), 但那是在**含未来函数**的口径下,
而未来函数恰恰会美化弱市里的弱信号(能提前躲开当天要跌的), 所以必须重测。

设计
----
只动一个参数: execution.pool_n_tiers 里 min=11 档的 mult。
  0.50(现行) / 0.25 / 0.00
两个窗口都跑: 1500 日(约 6.6 年) 与 3200 日(全史), 因为"短窗口正、全史负"
已经应验五次, 只看 1500 日必然误判。

口径: config.yaml 现状(fillin 关, buy_use_prev_day 开, blocked_frac 0.4)。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import prepare_context, run_backtest  # noqa: E402
from src.config import load_config  # noqa: E402

KEYS = ["总收益率%", "年化收益率%", "最大回撤%", "卡玛比率", "交易次数", "胜率%", "平均单笔收益%"]


def with_pool_mult(cfg: dict, mult: float) -> dict:
    c = copy.deepcopy(cfg)
    tiers = c["execution"]["pool_n_tiers"]
    hit = False
    for t in tiers:
        if int(t["min"]) == 11:
            t["mult"] = mult
            hit = True
    if not hit:
        raise RuntimeError(f"pool_n_tiers 里没有 min=11 的档: {tiers}")
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[1500, 3200])
    ap.add_argument("--mults", type=float, nargs="+", default=[0.5, 0.25, 0.0])
    ap.add_argument("--out", default="out/pool1115_281.json")
    args = ap.parse_args()

    base = load_config()
    rows = []
    for days in args.days:
        t0 = time.time()
        ctx = prepare_context(base, days)
        print(f"[prepare] {days} 日 -> {ctx['main_dates'][0]}~{ctx['main_dates'][-1]} "
              f"({time.time() - t0:.0f}s)", flush=True)
        for m in args.mults:
            cfg = base if m == 0.5 else with_pool_mult(base, m)
            t = time.time()
            res = run_backtest(cfg, None, ctx)
            met = res["metrics"]
            rows.append({"days": days, "mult": m, **{k: met[k] for k in KEYS}})
            print(f"  days={days} mult={m:.2f}  "
                  f"年化 {met['年化收益率%']:7.2f}%  回撤 {met['最大回撤%']:7.2f}%  "
                  f"卡玛 {met['卡玛比率']:5.2f}  笔数 {met['交易次数']:4d}  "
                  f"单笔 {met['平均单笔收益%']:.3f}%  ({time.time() - t:.0f}s)", flush=True)
            json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=1, default=float)
        del ctx


if __name__ == "__main__":
    main()
