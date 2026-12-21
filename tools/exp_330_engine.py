# -*- coding: utf-8 -*-
"""第330轮真引擎分块验证: 候选池扩张加仓 pool_expand_tiers。

3200 日全量 prepare_context 峰值内存超本机上限, 按 4x800 日分块:
每块独立建上下文(预热 160 日), 同一块内基线与各变体共用 ctx,
净值按块内日收益拼接。块边界日 pool_chg 未知(不加仓), 对变体略保守。
离线运行: 面板全部命中 data/panel 缓存, 交易日历取缓存文件名, 不联网。
"""
from __future__ import annotations

import copy
import glob
import json
import os
import sys
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["BT_FULL_TRADES"] = "1"

# zzshare 未安装且本机离线: 注入空壳, ZZClient 只走本地缓存路径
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

VARIANTS = {
    "baseline": [],
    "expand10x1.5": [{"chg_min": 10, "mult": 1.5}],
    "expand15x1.25": [{"chg_min": 15, "mult": 1.25}],
    "expand15x1.5": [{"chg_min": 15, "mult": 1.5}],
    "expand15x2": [{"chg_min": 15, "mult": 2.0}],
    "expand20x1.5": [{"chg_min": 20, "mult": 1.5}],
}


def stitch(results: list[dict]) -> dict:
    rets, trades = [], []
    for res in results:
        eq = pd.Series({e["d"].replace("-", ""): e["nav"] for e in res["equity"]}).sort_index()
        rets.append(eq.pct_change().dropna())
        trades += [t for t in res.get("trades_all", []) if t.get("ret_pct") is not None]
    r = pd.concat(rets).sort_index()
    nav = (1 + r).cumprod()
    dd = float((nav / nav.cummax() - 1).min() * 100)
    ann = float(nav.iloc[-1] ** (252 / len(r)) - 1) * 100
    t = pd.DataFrame(trades)
    return {"ann": ann, "dd": dd, "calmar": ann / abs(dd), "n": len(t),
            "win": float((t.ret_pct > 0).mean() * 100), "avg_ret": float(t.ret_pct.mean()),
            "avg_pos": float(t.pos_frac.mean()), "rets": r, "trades": t}


def main() -> None:
    total_days = int(sys.argv[1]) if len(sys.argv) > 1 else 3200
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    main_dates = ALL_DATES[-total_days:]
    ends = [main_dates[min(i + chunk, total_days) - 1] for i in range(0, total_days, chunk)]
    print(f"窗口 {main_dates[0]}~{main_dates[-1]} 共 {total_days} 日, 分块终点 {ends}", flush=True)
    base_cfg = load_config()
    per_variant: dict[str, list[dict]] = {k: [] for k in VARIANTS}
    for ci, end in enumerate(ends):
        days = min(chunk, total_days - ci * chunk)
        ckpt = ROOT / f"output/exp_330_chunk{ci}_{end}.json"
        if ckpt.exists():
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            for name in VARIANTS:
                per_variant[name].append(saved[name])
                m = saved[name]["metrics"]
                print(f"块 {ci + 1} {name:16s} (检查点) 年化 {m['年化收益率%']:.2f} "
                      f"回撤 {m['最大回撤%']:.2f} 卡玛 {m['卡玛比率']:.2f}", flush=True)
            continue
        END["date"] = end
        print(f"\n== 块 {ci + 1}/{len(ends)}: {days} 日至 {end}, 建上下文 ==", flush=True)
        ctx = bt.prepare_context(base_cfg, days)
        print(f"   主窗口 {ctx['main_dates'][0]}~{ctx['main_dates'][-1]} ({len(ctx['main_dates'])} 日)", flush=True)
        saved = {}
        for name, tiers in VARIANTS.items():
            cfg = copy.deepcopy(base_cfg)
            cfg["execution"]["pool_expand_tiers"] = tiers
            res = bt.run_backtest(cfg, days, ctx)
            slim = {"metrics": res["metrics"], "equity": res["equity"],
                    "trades_all": [{k: t.get(k) for k in
                                    ("signal_date", "ret_pct", "pos_frac", "pool_n", "pool_chg")}
                                   for t in res.get("trades_all", [])]}
            saved[name] = slim
            per_variant[name].append(slim)
            m = res["metrics"]
            print(f"   {name:16s} 年化 {m['年化收益率%']:.2f} 回撤 {m['最大回撤%']:.2f} "
                  f"卡玛 {m['卡玛比率']:.2f} 笔数 {m['交易次数']}", flush=True)
        ckpt.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        print(f"   检查点已写 {ckpt.name}", flush=True)
        del ctx
    print(f"\n== 拼接结果({total_days} 日) ==")
    for name, results in per_variant.items():
        s = stitch(results)
        print(f"{name:16s} 年化 {s['ann']:.2f}% 回撤 {s['dd']:.2f}% 卡玛 {s['calmar']:.2f} "
              f"笔数 {s['n']} 胜率 {s['win']:.2f}% 单笔 {s['avg_ret']:.3f}% 均敞口 {s['avg_pos']:.4f}")
        if total_days >= 3200:
            r15 = s["rets"].iloc[-1500:]
            nav = (1 + r15).cumprod(); dd = float((nav / nav.cummax() - 1).min() * 100)
            ann = float(nav.iloc[-1] ** (252 / len(r15)) - 1) * 100
            print(f"{'':16s} 末1500日(拼接子段) 年化 {ann:.2f}% 回撤 {dd:.2f}% 卡玛 {ann / abs(dd):.2f}")


if __name__ == "__main__":
    main()
