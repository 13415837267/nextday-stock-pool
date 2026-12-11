"""全史"系统日常"分布 —— 3200 个交易日里, 系统每天到底在做什么。

为什么要这个
------------
用户反复问"怎么不交易"。等待期读数只回答了"多久没成交", 没回答"这正常吗"。
把 3200 个交易日按当日最终状态归类, 就能给出一个硬数字:
**81% 的交易日系统不下手**, 其中最常见的是"风控日等一个 -2.5% 的开盘缺口"。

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


def _cat(note: str) -> str:
    n = str(note or "")
    if not n:
        return "exec"
    if n.startswith("top1评分"):
        return "score"
    if "未达承接线" in n:
        return "gap"
    if "池" in n:
        return "pool"
    return "other"


def main() -> None:
    cfg = load_config()
    res = run_backtest(cfg, 3200)
    trades = res.get("trades_all") or []
    if not trades:
        raise SystemExit("trades_all 为空 —— 检查 BT_FULL_TRADES 是否被 run_backtest 读取")
    print(f"[activity] 逐笔记录 {len(trades)} 条")

    per_day: dict[str, list[str]] = {}
    for t in trades:
        d = str(t.get("signal_date") or "")
        if d:
            per_day.setdefault(d, []).append(_cat(t.get("note")))

    days = len(per_day)
    cnt: Counter[str] = Counter()
    for d, cats in per_day.items():
        if "exec" in cats:
            cnt["exec"] += 1
        else:
            cnt[Counter(cats).most_common(1)[0][0]] += 1

    # 分母: 回测主窗口的交易日数(equity 长度), 它包含"一个候选都没有"的日子
    total_days = len(res.get("equity") or []) or days
    n_exec_days = cnt["exec"]
    n_trades = sum(1 for t in trades if t.get("ret_pct") is not None)

    labels = {
        "exec": "成交",
        "gap": "风控日 · 开盘缺口没到 −2.5%",
        "score": "评分不足（首选 < 门槛 1.0）",
        "pool": "池深不足",
        "other": "其他（停牌 / 一字板 / 跌停顺延）",
    }
    rows = []
    for k in ("exec", "gap", "score", "pool", "other"):
        if cnt.get(k):
            rows.append({"key": k, "label": labels[k], "days": cnt[k],
                         "pct": round(cnt[k] / total_days * 100, 1)})
    idle = total_days - days
    if idle > 0:
        rows.append({"key": "none", "label": "全市场无候选", "days": idle,
                     "pct": round(idle / total_days * 100, 1)})

    out = {
        "window": {"start": res["meta"]["start"], "end": res["meta"]["end"], "days": total_days},
        "plans": len(trades),
        "trades": n_trades,
        "rows": rows,
        "note": (f"全史 {total_days} 个交易日里，只有 {n_exec_days} 天真的下手"
                 f"（{n_exec_days / total_days * 100:.1f}%），共 {n_trades} 笔。"),
    }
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
