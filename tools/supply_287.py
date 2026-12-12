"""机会供给 —— 池深达标的交易日在各年占比。

回答的问题
----------
"池深不足"占了不下手原因的 36.4%(第 286 轮)。那是不是市场越来越不给机会了?
把 3200 个交易日按年拆开看: **不是, 机会在变多。**

    2013-2019  达标的交易日占 25.0%
    2020-2026  达标的交易日占 42.7%
    2026       48.7%(历史最高)

所以"没票"主要发生在 2013-2019; 2020 年之后市场给的合格回调明显变多,
成交频率却没同步上去 —— 卡点从"没票"转移到了"风控/缺口"。

口径
----
- 交易日历取回测主窗口(equity 的日期序列, 与成交/空仓同源);
- "达标" = 当日主池 scored 数 >= 11(pool_n_tiers 里第一个能拿到仓位的档);
- 无记录的日子算不达标。
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _pool_dead(exec_cfg: dict) -> int:
    alive = [int(t["min"]) for t in (exec_cfg.get("pool_n_tiers") or [])
             if float(t.get("mult", 1)) > 0]
    return min(alive) if alive else 11


def compute(records: list[dict], calendar: list[str], exec_cfg: dict) -> dict:
    """records: trades_all(逐笔, 含 pool/pool_n/signal_date); calendar: 交易日 YYYYMMDD 列表。"""
    dead = _pool_dead(exec_cfg)
    best: dict[str, int] = {}
    for r in records:
        if r.get("pool") != "main":
            continue
        d = str(r.get("signal_date") or "")
        pn = r.get("pool_n")
        if not d or pn in (None, ""):
            continue
        best[d] = max(best.get(d, 0), int(pn))

    by_year: dict[str, dict] = {}
    for d in calendar:
        y = d[:4]
        b = by_year.setdefault(y, {"y": y, "days": 0, "ok": 0})
        b["days"] += 1
        if best.get(d, 0) >= dead:
            b["ok"] += 1
    rows = []
    for y in sorted(by_year):
        b = by_year[y]
        rows.append({"y": y, "days": b["days"], "ok": b["ok"],
                     "pct": round(b["ok"] / b["days"] * 100, 1) if b["days"] else 0.0})

    def _agg(lo: str, hi: str, label: str) -> dict:
        sel = [r for r in rows if lo <= r["y"] <= hi]
        days = sum(r["days"] for r in sel)
        ok = sum(r["ok"] for r in sel)
        return {"label": label, "days": days, "ok_days": ok,
                "ok_pct": round(ok / days * 100, 1) if days else 0.0}

    return {
        "threshold": dead,
        "early": _agg("2013", "2019", "2013–2019"),
        "late": _agg("2020", "2026", "2020–2026"),
        "by_year": rows,
        "peak": max(rows, key=lambda r: r["pct"]),
    }


def main() -> None:
    import pandas as pd
    from src.config import load_config

    pq = Path("out/trades_all_286.parquet")
    if not pq.exists():
        raise SystemExit("缺 out/trades_all_286.parquet —— 先跑 tools/activity_285.py")
    recs = pd.read_parquet(pq).to_dict("records")
    cal = sorted(os.path.basename(f)[:8] for f in glob.glob("data/panel/*.csv.gz")
                 if os.path.basename(f)[:8] >= "20131018")

    sup = compute(recs, cal, load_config().get("execution") or {})
    p = Path("output/activity_stats.json")
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data["supply"] = sup
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SAVED", p)
    print(f"  达标线 {sup['threshold']} 只")
    print(f"  {sup['early']['label']}: {sup['early']['ok_pct']}%  "
          f"{sup['late']['label']}: {sup['late']['ok_pct']}%  "
          f"峰值 {sup['peak']['y']} {sup['peak']['pct']}%")


if __name__ == "__main__":
    main()
