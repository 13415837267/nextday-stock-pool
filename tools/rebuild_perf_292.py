"""第二百九十二轮: 重建成交台账(output/perf.json)。

背景
----
页面第三张卡("每日计划股票涨跌计算")原来把**每一期计划都记进统计**, 包括那天
系统根本没买的票。第 291 轮复盘已证明:  这些票的平均收益是负的, 于是"至今总复利"
显示 -24%, 而同期系统真实成交只有 1 笔。用户裁定: 这个口径要成为策略本身 ----
那么台账就只能记"真的买了的"。

做法
----
用 3200 日回测(BT_FULL_TRADES=1 存档)的成交记录重建台账, 从 2026-01-01 起:
  - 只取 ret_pct 非空的成交单
  - signal_date/buy_date/sell_date/买卖价/涨跌 全部来自回测成交记录(与面板一致)
  - sys_state=closed / sys_pos=pos_frac*100, 让页面"系统"列与台账同源
之后每天的 daily_run 会在这份台账上追加实盘记录(同样只追加成交的)。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "perf.json"
START = "20260101"


def _fmt(d: str) -> str:
    s = str(d or "")
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) >= 8 else s


def main() -> None:
    data = json.load(open(ROOT / "output" / "backtest_3200.json", encoding="utf-8"))
    trades = data.get("trades_all") or []
    recs = []
    for t in trades:
        if t.get("ret_pct") is None:
            continue
        sig = str(t.get("signal_date") or "")
        if sig < START:
            continue
        recs.append({
            "signal_date": _fmt(sig),
            "buy_date": _fmt(t.get("buy_date")),
            "sell_date": _fmt(t.get("sell_date")),
            "code": t.get("code"),
            "name": t.get("name") or t.get("code"),
            "buy_px": (round(float(t["buy_px"]), 2) if t.get("buy_px") else None),
            "sell_px": (round(float(t["sell_px"]), 2) if t.get("sell_px") else None),
            "ret_pct": round(float(t["ret_pct"]), 2),
            "state": "已结算",
            "sys_state": "closed",
            "sys_pos": (None if t.get("pos_frac") is None else round(float(t["pos_frac"]) * 100, 1)),
            "src": "replay",
        })
    recs.sort(key=lambda x: x["signal_date"])
    OUT.write_text(json.dumps({"records": recs}, ensure_ascii=False, indent=1), encoding="utf-8")

    import numpy as np
    r = np.array([x["ret_pct"] for x in recs], dtype=float)
    comp = float(np.prod(1 + r / 100) - 1)
    print(f"写入 {len(recs)} 笔 -> {OUT}")
    print(f"区间 {recs[0]['signal_date']} ~ {recs[-1]['signal_date']}")
    print(f"平均 {r.mean():+.3f}%  胜率 {(r > 0).mean() * 100:.1f}%  满仓复利 {comp * 100:+.2f}%")
    by = {}
    for x in recs:
        by.setdefault(x["signal_date"][:7], []).append(x["ret_pct"])
    for m in sorted(by):
        v = np.array(by[m])
        print(f"  {m} {len(v):2d} 笔 平均 {v.mean():+6.2f}% 胜率 {(v > 0).mean() * 100:5.1f}% "
              f"复利 {(np.prod(1 + v / 100) - 1) * 100:+7.2f}%")


if __name__ == "__main__":
    main()
