"""第二百八十八轮: 评分门槛在真实口径下的重测。

为什么重测
----------
`min_top1_score` 决定"今天要不要参与", 第 286 轮的归因里它单独挡掉 236 个交易日(7.4%)。
但历史上对它的所有结论都来自**含未来函数**的口径:

  - 第 96 轮 1.5 -> 1.0 (当时的依据)
  - 第 5577 行 0.85/1.0/1.15/1.3 -> 峰值在 1.0
  - 第 10100 行 1.06: 1500 日 +1454pp / 全史 -21% (窗口效应, 否决)

未来函数修正后(第 281 轮), 样本里的日子换了, 门槛的边际含义也跟着变 —— 与池深档
(第 282 轮) 同理, 必须重测。只动这一个参数, 其余全部取现状。

用法
----
    python3 tools/exp_gate_288.py --days 1500 --gates 1.0 0.9 0.8
    python3 tools/exp_gate_288.py --days 3200 --gates 1.0 0.9 0.8

两次分开跑: 8G 容器里 3200 日的 prepare 需要独占内存。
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


def with_gate(cfg: dict, gate: float) -> dict:
    c = copy.deepcopy(cfg)
    c["execution"]["min_top1_score"] = gate
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, required=True)
    ap.add_argument("--gates", type=float, nargs="+", default=[1.0, 0.9, 0.8])
    ap.add_argument("--out", default="out/gate288.json")
    args = ap.parse_args()

    base = load_config()
    t0 = time.time()
    ctx = prepare_context(base, args.days)
    print(f"[prepare] {args.days} 日 -> {ctx['main_dates'][0]}~{ctx['main_dates'][-1]} "
          f"({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for g in args.gates:
        cfg = base if abs(g - 1.0) < 1e-9 else with_gate(base, g)
        t = time.time()
        met = run_backtest(cfg, None, ctx)["metrics"]
        rows.append({"days": args.days, "gate": g, **{k: met[k] for k in KEYS}})
        print(f"  gate={g:.2f}  年化 {met['年化收益率%']:7.2f}%  回撤 {met['最大回撤%']:7.2f}%  "
              f"卡玛 {met['卡玛比率']:5.2f}  笔数 {met['交易次数']:4d}  "
              f"单笔 {met['平均单笔收益%']:.3f}%  ({time.time() - t:.0f}s)", flush=True)

    p = Path(args.out)
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    old = [r for r in old if r.get("days") != args.days] + rows
    p.write_text(json.dumps(old, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"SAVED {p}")


if __name__ == "__main__":
    main()
