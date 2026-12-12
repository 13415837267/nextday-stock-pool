"""全史"系统日常"分布 —— 3200 个交易日里, 系统每天到底在做什么。

为什么要这个
------------
用户反复问"怎么不交易"。等待期读数只回答了"多久没成交", 没回答"这正常吗"。
把 3200 个交易日按当日最终状态归类, 就能给出一个硬数字:
**81% 的交易日系统不下手**。

★ 第二百八十六轮修正: 原先按代码判定顺序(note 字段)归类, 缺口判定在最前面, 于是
"池深 3 只、缺口也没到"的日子被记成"缺口没到", 把 41% 算成"在等缺口"。实际上那些天
即使缺口到了也不会买。给未成交记录补上 pool_n / score 之后, 改按**最根本的那道闸**
归类, 结果变成: 池深不足 36.4% / 无候选 17.0% / 缺口 18.5% / 评分 7.4%。

口径
----
- 逐笔记录来自 run_backtest(BT_FULL_TRADES=1) 的 trades_all:
  每个"计划"(信号日 x 候选)一条, `note` 写明未成交原因。
- 按**信号日**归并: 当天有任何一笔成交 -> exec; 否则取该日出现最多的拒绝原因。
- 分母用回测实际窗口的交易日数(不是 3200 这个名义值)。

产出
----
output/activity_stats.json  (页面"系统日常"卡直接读它)
output/backtest_3200.json   (顺带刷新全史基准存档, 保持同一口径)

约 7 分钟(6.6GB 内存, 8G 容器下必须独占跑)。
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["BT_FULL_TRADES"] = "1"

from src.backtest import run_backtest, save_result  # noqa: E402
from src.config import load_config  # noqa: E402

KEYS = ["总收益率%", "年化收益率%", "最大回撤%", "卡玛比率", "交易次数", "胜率%", "平均单笔收益%"]


def _cat_day(recs: list[dict], gate: float, pool_dead: int) -> str:
    """按"最根本的那道闸"归类, 不按代码判定顺序。

    代码里缺口判定在最前面, 所以"池深 3 只、缺口也没到"的日子会被记成"缺口没到",
    可实际上即使缺口到了也不会买(仓位被池深乘成 0)。第二百八十六轮给未成交记录补了
    pool_n / score 之后, 才能按真正卡住它的那一条归类:
      池深 < 11  ->  pool   (第一道闸: 连一手都不给)
      评分 < 门槛 ->  score
      缺口没到   ->  gap
    """
    if any(str(r.get("note") or "") == "" and r.get("ret_pct") is not None for r in recs):
        return "exec"
    main = [r for r in recs if r.get("pool") == "main"] or recs
    pns = [int(r["pool_n"]) for r in main if r.get("pool_n") not in (None, "")]
    if pns and 0 < max(pns) < pool_dead:
        return "pool"
    scs = [float(r["score"]) for r in main if r.get("score") not in (None, "")]
    if scs and max(scs) < gate:
        return "score"
    for r in main:
        if "未达承接线" in str(r.get("note") or ""):
            return "gap"
    return "other"


def main() -> None:
    cfg = load_config()
    res = run_backtest(cfg, 3200)
    trades = res.get("trades_all") or []
    if not trades:
        raise SystemExit("trades_all 为空 —— 检查 BT_FULL_TRADES 是否被 run_backtest 读取")
    print(f"[activity] 逐笔记录 {len(trades)} 条")
    # 落一份本地全量(不入库), 供"机会供给"这类纵向分析复用, 免得每次都重跑 8 分钟
    try:
        import pandas as pd
        pd.DataFrame(trades).to_parquet("out/trades_all_286.parquet")
        print("[activity] 逐笔明细 -> out/trades_all_286.parquet")
    except Exception as e:  # noqa: BLE001
        print(f"[activity] 明细落盘失败(不影响结果): {e}")

    ex = cfg.get("execution") or {}
    gate = float(ex.get("min_top1_score") or 1.0)
    _alive = [int(t["min"]) for t in (ex.get("pool_n_tiers") or [])
              if float(t.get("mult", 1)) > 0]
    pool_dead = min(_alive) if _alive else 11

    per_day: dict[str, list[dict]] = {}
    for t in trades:
        d = str(t.get("signal_date") or "")
        if d:
            per_day.setdefault(d, []).append(t)

    days = len(per_day)
    cnt: Counter[str] = Counter()
    for d, recs in per_day.items():
        cnt[_cat_day(recs, gate, pool_dead)] += 1

    # 分母: 回测主窗口的交易日数(equity 长度), 它包含"一个候选都没有"的日子
    total_days = len(res.get("equity") or []) or days
    n_exec_days = cnt["exec"]
    n_trades = sum(1 for t in trades if t.get("ret_pct") is not None)

    labels = {
        "exec": "成交",
        "gap": "风控日 · 开盘缺口没到 −2.5%",
        "score": "评分不足（首选 < 门槛 1.0）",
        "pool": "池深不足（达标 < 11 只）",
        "other": "其他（停牌 / 一字板 / 跌停顺延）",
    }
    rows = []
    for k in ("exec", "pool", "score", "gap", "other"):
        if cnt.get(k):
            rows.append({"key": k, "label": labels[k], "days": cnt[k],
                         "pct": round(cnt[k] / total_days * 100, 1)})
    idle = total_days - days
    if idle > 0:
        rows.append({"key": "none", "label": "全市场无候选", "days": idle,
                     "pct": round(idle / total_days * 100, 1)})

    # 机会供给(第287轮): 各年"池深达标"的交易日占比 —— 回答"是不是市场越来越没机会"
    try:
        from tools.supply_287 import compute as _supply
        _cal = [str(r["d"]).replace("-", "") for r in (res.get("equity") or [])]
        _sup = _supply(trades, _cal, ex)
    except Exception as e:  # noqa: BLE001
        print(f"[activity] 机会供给失败(不影响主表): {e}")
        _sup = None

    out = {
        "window": {"start": res["meta"]["start"], "end": res["meta"]["end"], "days": total_days},
        "plans": len(trades),
        "trades": n_trades,
        "rows": rows,
        "note": (f"全史 {total_days} 个交易日里，只有 {n_exec_days} 天真的下手"
                 f"（{n_exec_days / total_days * 100:.1f}%），共 {n_trades} 笔。"),
    }
    if _sup:
        out["supply"] = _sup
    p = Path("output/activity_stats.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[activity] SAVED {p}")

    bp = save_result(res, "output/backtest_3200.json")
    met = res["metrics"]
    print(f"[backtest] SAVED {bp}")
    print({k: met[k] for k in KEYS})
    for r in rows:
        print(f"  {r['label']:28s} {r['days']:5d} 天  {r['pct']:5.1f}%")


if __name__ == "__main__":
    main()
