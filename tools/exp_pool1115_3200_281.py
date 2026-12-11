"""第二百八十一轮(补记): 全史 3200 日 —— 基准存档 + 池深 11-15 档重测, 一次跑完。

为什么合并
----------
prepare_context(3200) 要 6GB 左右, 容器 8GB 下只能独占跑一次;
所以同一个 ctx 里既产出**真实口径的全史基准存档**(output/backtest_3200.json, 含 equity
净值曲线, 供页面"你可能经历什么"读取), 又顺带跑 11-15 档的两个候选乘数。

口径: config.yaml 现状(fillin 关, buy_use_prev_day 开, blocked_frac 0.4, leverage 1.0)。
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import prepare_context, run_backtest, save_result  # noqa: E402
from src.config import load_config  # noqa: E402

KEYS = ["总收益率%", "年化收益率%", "最大回撤%", "卡玛比率", "交易次数", "胜率%", "平均单笔收益%"]


def with_pool_mult(cfg: dict, mult: float) -> dict:
    c = copy.deepcopy(cfg)
    for t in c["execution"]["pool_n_tiers"]:
        if int(t["min"]) == 11:
            t["mult"] = mult
    return c


def main() -> None:
    base = load_config()
    t0 = time.time()
    ctx = prepare_context(base, 3200)
    print(f"[prepare] 3200 日 -> {ctx['main_dates'][0]}~{ctx['main_dates'][-1]} "
          f"({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for m in (0.5, 0.25, 0.0):
        cfg = base if m == 0.5 else with_pool_mult(base, m)
        t = time.time()
        res = run_backtest(cfg, None, ctx)
        met = res["metrics"]
        if m == 0.5:
            p = save_result(res, "output/backtest_3200.json")
            print(f"  基准存档 -> {p}", flush=True)
        rows.append({"days": 3200, "mult": m, **{k: met[k] for k in KEYS}})
        print(f"  mult={m:.2f}  年化 {met['年化收益率%']:7.2f}%  回撤 {met['最大回撤%']:7.2f}%  "
              f"卡玛 {met['卡玛比率']:5.2f}  笔数 {met['交易次数']:4d}  "
              f"单笔 {met['平均单笔收益%']:.3f}%  ({time.time() - t:.0f}s)", flush=True)
        json.dump(rows, open("out/pool1115_3200_281.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
