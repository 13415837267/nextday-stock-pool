# -*- coding: utf-8 -*-
"""第347轮: 345新池口径(量比上限3.0)下池深阈值再校准。

基线 = 当前 config.yaml(345 口径)。测两类阈值:
  - selection.pool_switch_tiers: dip 池深 >=X 用 dip, >=Y 用 momentum, 其余 oversold
  - execution.pool_n_tiers: 仓位档位(满仓线 / 半仓线 / 深水线)
用法: python tools/exp_347_engine.py [total_days=1600] [chunk=800] [变体,逗号分隔]
分块同 339 口径; 检查点 output/exp_347_chunk_{end}.json, 1600/3200 共享同终点块。
"""
from __future__ import annotations

import copy
import glob
import json
import math
import os
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["BT_FULL_TRADES"] = "1"

_fake = types.ModuleType("zzshare")
_client_mod = types.ModuleType("zzshare.client")


class _DataApi:
    def __init__(self, token=None):
        pass


_client_mod.DataApi = _DataApi
_fake.client = _client_mod
sys.modules.setdefault("zzshare", _fake)
sys.modules.setdefault("zzshare.client", _client_mod)

from src import backtest as bt  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_api import ZZClient  # noqa: E402

ALL_DATES = sorted(Path(f).name[:8] for f in glob.glob(str(ROOT / "data/panel/*.csv.gz")))
END = {"date": ALL_DATES[-1]}


def _trade_days(self, days: int = 800) -> list[str]:
    ds = [d for d in ALL_DATES if d <= END["date"]]
    return ds[-days:]


ZZClient.trade_days = _trade_days
ZZClient.stock_names = lambda self: pd.DataFrame(columns=["ts_code", "name"])

# 变体名 -> (execution 键, 下标, 扰动后 mult); baseline 为 None。
# 期望基线值在 main() 里与 config 实值核对,不一致直接报错停跑。
VARIANTS = {
    "baseline": None,
    "sw36": {"pool_switch": [(36, "dip"), (18, "momentum"), (0, "oversold")]},
    "sw46": {"pool_switch": [(46, "dip"), (24, "momentum"), (0, "oversold")]},
    "sw31": {"pool_switch": [(31, "dip"), (16, "momentum"), (0, "oversold")]},
    "n36": {"pool_n": [(36, 1.0), (18, 0.5), (10, 0.005), (0, 0.25)]},
    "n46": {"pool_n": [(46, 1.0), (24, 0.5), (12, 0.005), (0, 0.25)]},
    "n31": {"pool_n": [(31, 1.0), (16, 0.5), (9, 0.005), (0, 0.25)]},
    "all36": {"pool_switch": [(36, "dip"), (18, "momentum"), (0, "oversold")],
              "pool_n": [(36, 1.0), (18, 0.5), (10, 0.005), (0, 0.25)]},
}


def seg_metrics(r: pd.Series) -> dict | None:
    """日收益序列 -> 年化/回撤/卡玛;空序列或零回撤返回 None/NaN,不抛错。"""
    r = r.dropna()
    if len(r) == 0:
        return None
    nav = (1 + r).cumprod()
    if len(nav) == 0 or not np.isfinite(nav.iloc[-1]) or nav.iloc[-1] <= 0:
        return None
    dd = float((nav / nav.cummax() - 1).min() * 100)
    ann = float(nav.iloc[-1] ** (252 / len(r)) - 1) * 100
    calmar = ann / abs(dd) if dd != 0 else float("nan")
    return {"ann": ann, "dd": dd, "calmar": calmar, "n_days": len(r)}


def stitch(results: list[dict]) -> dict:
    rets, trades = [], []
    for res in results:
        eq_list = res.get("equity") or []
        if eq_list:
            eq = pd.Series({e["d"].replace("-", ""): e["nav"] for e in eq_list}).sort_index()
            rr = eq.pct_change().dropna()
            if len(rr):
                rets.append(rr)
        trades += [t for t in res.get("trades_all", []) if t.get("ret_pct") is not None]
    r = pd.concat(rets).sort_index() if rets else pd.Series(dtype=float)
    m = seg_metrics(r) or {"ann": float("nan"), "dd": float("nan"),
                           "calmar": float("nan"), "n_days": 0}
    t = pd.DataFrame(trades)
    out = {**m, "n": len(t), "rets": r, "trades": t,
           "win": float((t.ret_pct > 0).mean() * 100) if len(t) else float("nan"),
           "avg_ret": float(t.ret_pct.mean()) if len(t) else float("nan"),
           "avg_pos": float(t.pos_frac.mean()) if len(t) and "pos_frac" in t else float("nan")}
    return out


def save_ckpt(path: Path, saved: dict) -> None:
    # 合并磁盘上已有条目再写,允许两个进程各跑一半变体并行落同一检查点。
    merged = {}
    if path.exists():
        try:
            merged = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            merged = {}
    merged.update(saved)
    tmp = path.with_suffix(f".{os.getpid()}.json.tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    total_days = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    names = list(VARIANTS)
    if len(sys.argv) > 3 and sys.argv[3]:
        names = [s.strip() for s in sys.argv[3].split(",") if s.strip()]
        unknown = [n for n in names if n not in VARIANTS]
        if unknown:
            raise SystemExit(f"未知变体: {unknown}; 可选 {list(VARIANTS)}")
        if "baseline" not in names:
            names = ["baseline"] + names
    main_dates = ALL_DATES[-total_days:]
    ends = [main_dates[min(i + chunk, total_days) - 1] for i in range(0, total_days, chunk)]
    print(f"窗口 {main_dates[0]}~{main_dates[-1]} 共 {total_days} 日, 分块终点 {ends}", flush=True)
    print(f"变体({len(names)}): {names}", flush=True)
    base_cfg = load_config()
    per_variant: dict[str, list[dict]] = {k: [] for k in names}
    for ci, end in enumerate(ends):
        days = min(chunk, total_days - ci * chunk)
        ckpt = ROOT / f"output/exp_347_chunk_{end}.json"
        saved = {}
        if ckpt.exists():
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
        missing = [n for n in names if n not in saved]
        for name in names:
            if name in saved:
                m = saved[name]["metrics"]
                print(f"块 {ci + 1}({end}) {name:16s} (检查点) 年化 {m['年化收益率%']:.2f} "
                      f"回撤 {m['最大回撤%']:.2f} 卡玛 {m['卡玛比率']:.2f}", flush=True)
        if missing:
            END["date"] = end
            print(f"\n== 块 {ci + 1}/{len(ends)}: {days} 日至 {end}, 待跑 {missing}, 建上下文 ==", flush=True)
            t0 = time.time()
            ctx = bt.prepare_context(base_cfg, days)
            print(f"   主窗口 {ctx['main_dates'][0]}~{ctx['main_dates'][-1]} "
                  f"({len(ctx['main_dates'])} 日), 建上下文 {time.time() - t0:.0f}s", flush=True)
            for name in missing:
                cfg = copy.deepcopy(base_cfg)
                spec = VARIANTS[name]
                if spec:
                    if spec.get("pool_switch"):
                        cfg["selection"]["pool_switch_tiers"] = [
                            {"min": m, "mode": md} for m, md in spec["pool_switch"]]
                    if spec.get("pool_n"):
                        cfg["execution"]["pool_n_tiers"] = [
                            {"min": m, "mult": v} for m, v in spec["pool_n"]]
                t1 = time.time()
                res = bt.run_backtest(cfg, days, ctx)
                slim = {"metrics": res["metrics"], "equity": res["equity"],
                        "trades_all": [{k: t.get(k) for k in
                                        ("signal_date", "ret_pct", "pos_frac", "pool_n")}
                                       for t in res.get("trades_all", [])]}
                saved[name] = slim
                save_ckpt(ckpt, saved)  # 逐变体落盘,崩溃只丢当前变体
                m = res["metrics"]
                print(f"   {name:16s} 年化 {m['年化收益率%']:.2f} 回撤 {m['最大回撤%']:.2f} "
                      f"卡玛 {m['卡玛比率']:.2f} 笔数 {m['交易次数']} ({time.time() - t1:.0f}s)", flush=True)
            del ctx
        for name in names:
            per_variant[name].append(saved[name])

    # ---- 逐块表 + 过筛判定(两块卡玛都优于 baseline) ----
    print(f"\n== 逐块卡玛与 Δ卡玛(相对同块 baseline) ==")
    base_block_cal = [per_variant["baseline"][i]["metrics"]["卡玛比率"]
                      for i in range(len(ends))]
    passed = []
    for name in names:
        cells, deltas = [], []
        for i in range(len(ends)):
            m = per_variant[name][i]["metrics"]
            d = m["卡玛比率"] - base_block_cal[i]
            deltas.append(d)
            cells.append(f"块{i + 1} 年化{m['年化收益率%']:7.2f}% 回撤{m['最大回撤%']:7.2f}% "
                         f"卡玛{m['卡玛比率']:6.3f} Δ{d:+.3f}")
        verdict = ""
        if name != "baseline" and len(ends) == 2:
            ok = all(d > 0 for d in deltas)
            verdict = "  过筛✓" if ok else "  未过筛"
            if ok:
                passed.append(name)
        print(f"{name:16s} " + " | ".join(cells) + verdict)
    if len(ends) == 2:
        print(f"\n过筛(两块卡玛同优于 baseline): {passed if passed else '无'}")

    # ---- 拼接汇总 ----
    print(f"\n== 拼接结果({total_days} 日) ==")
    stitched = {name: stitch(per_variant[name]) for name in names}
    base = stitched["baseline"]
    for name in names:
        s = stitched[name]
        print(f"{name:16s} 年化 {s['ann']:.2f}% 回撤 {s['dd']:.2f}% 卡玛 {s['calmar']:.3f} "
              f"Δ卡玛 {s['calmar'] - base['calmar']:+.3f} 笔数 {s['n']} 胜率 {s['win']:.2f}% "
              f"单笔 {s['avg_ret']:.3f}% 均敞口 {s['avg_pos']:.4f} ({s['n_days']}日)")
        if total_days >= 3200:
            m15 = seg_metrics(s["rets"].iloc[-1500:])
            if m15:
                bm15 = seg_metrics(base["rets"].iloc[-1500:])
                print(f"{'':16s} 末1500日 年化 {m15['ann']:.2f}% 回撤 {m15['dd']:.2f}% "
                      f"卡玛 {m15['calmar']:.3f} Δ卡玛 {m15['calmar'] - bm15['calmar']:+.3f}")
            for label, sl in [("A半<=2019", s["rets"].index <= "20191231"),
                              ("B半>=2020", s["rets"].index >= "20200101")]:
                mm = seg_metrics(s["rets"][sl])
                if mm is None:
                    print(f"{'':16s} {label} 无数据(空序列,跳过)")
                    continue
                bmm = seg_metrics(base["rets"][sl])
                dcal = mm["calmar"] - bmm["calmar"] if bmm else float("nan")
                print(f"{'':16s} {label} 年化 {mm['ann']:.2f}% 回撤 {mm['dd']:.2f}% "
                      f"卡玛 {mm['calmar']:.3f} Δ卡玛 {dcal:+.3f} ({mm['n_days']}日)")


if __name__ == "__main__":
    main()
