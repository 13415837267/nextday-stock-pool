# -*- coding: utf-8 -*-
"""第340轮既有规则阈值扰动复核(339基线)。

基线 = 当前 config(含第330轮扩池加仓)。变体在基线之上叠加大市值折扣
(封顶后最终仓位 x mult, 与逐笔筛选口径一致)。
3200 日 4x800 分块, 同块共用 ctx, 净值按块内日收益拼接; 离线跑缓存面板。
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

# 注: 首跑含 mv300x0.4/mv400x0.5 两变体, 前两块结果已落检查点
# (块1: mv300x0.4 卡玛7.29/mv400x0.5 7.17; 块2: 2.33/2.35; 块3 mv300x0.4 2.72),
# 平台形状与逐笔近似一致, 续跑只保留三变体以省时。
VARIANTS = {
    "baseline": {},
    "expand10": {'pool_expand_tiers': [{'chg_min': 10, 'mult': 1.5}]},
    "expand20": {'pool_expand_tiers': [{'chg_min': 20, 'mult': 1.5}]},
    "strong60": {'strong_breadth_tiers': [{'breadth_min': 0.6, 'vwap_above': 0.0, 'mult': 1.5}]},
    "strong70": {'strong_breadth_tiers': [{'breadth_min': 0.7, 'vwap_above': 0.0, 'mult': 1.5}]},
    "weak25": {'weak_breadth_tiers': [{'breadth_max': 0.25, 'vwap_above': 0.0, 'mult': 0.5}]},
    "weak35": {'weak_breadth_tiers': [{'breadth_max': 0.35, 'vwap_above': 0.0, 'mult': 0.5}]},
    "vwap-1.5": {'open_structure_tiers': [{'vwap_below': -1.5, 'gap_above': -4.0, 'mult': 2.5}, {'vwap_above': 0.0, 'low_above': 1.0, 'low_below': 5.0, 'mult': 0.4}]},
    "vwap-2.5": {'open_structure_tiers': [{'vwap_below': -2.5, 'gap_above': -4.0, 'mult': 2.5}, {'vwap_above': 0.0, 'low_above': 1.0, 'low_below': 5.0, 'mult': 0.4}]},
    "panic-1.5": {'mkt_boost_tiers': [{'mkt_below': -1.5, 'mult': 2.0}, {'mkt_above': -0.5, 'mkt_below': 0.5, 'mult': 0.5, 'pool_below': 41, 'skip_if_open_below': -1.0}]},
    "panic-2.5": {'mkt_boost_tiers': [{'mkt_below': -2.5, 'mult': 2.0}, {'mkt_above': -0.5, 'mkt_below': 0.5, 'mult': 0.5, 'pool_below': 41, 'skip_if_open_below': -1.0}]},
    "opengap-0.8": {'mkt_open_boost_tiers': [{'open_below': -0.8, 'mult': 2.0}]},
    "opengap-1.2": {'mkt_open_boost_tiers': [{'open_below': -1.2, 'mult': 2.0}]},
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
        ckpt = ROOT / f"output/exp_340_chunk{ci}_{end}.json"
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
            cfg["execution"].update(tiers)
            res = bt.run_backtest(cfg, days, ctx)
            slim = {"metrics": res["metrics"], "equity": res["equity"],
                    "trades_all": [{k: t.get(k) for k in
                                    ("signal_date", "ret_pct", "pos_frac", "pool_n",
                                     "pool_chg", "circ_mv_yi")}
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
    base = None
    for name, results in per_variant.items():
        s = stitch(results)
        if base is None:
            base = s
        print(f"{name:16s} 年化 {s['ann']:.2f}% 回撤 {s['dd']:.2f}% 卡玛 {s['calmar']:.2f} "
              f"笔数 {s['n']} 胜率 {s['win']:.2f}% 单笔 {s['avg_ret']:.3f}% 均敞口 {s['avg_pos']:.4f} "
              f"Δ卡玛 {s['calmar'] - base['calmar']:+.3f}")
        if total_days >= 3200:
            r15 = s["rets"].iloc[-1500:]
            nav = (1 + r15).cumprod(); dd = float((nav / nav.cummax() - 1).min() * 100)
            ann = float(nav.iloc[-1] ** (252 / len(r15)) - 1) * 100
            print(f"{'':16s} 末1500日(拼接子段) 年化 {ann:.2f}% 回撤 {dd:.2f}% 卡玛 {ann / abs(dd):.2f}")
        # A/B 半窗(按收益日期切分拼接序列)
        for label, sl in [("A半<=2019", s["rets"].index <= "20191231"),
                          ("B半>=2020", s["rets"].index >= "20200101")]:
            rr = s["rets"][sl]
            nav = (1 + rr).cumprod(); dd = float((nav / nav.cummax() - 1).min() * 100)
            ann = float(nav.iloc[-1] ** (252 / len(rr)) - 1) * 100
            print(f"{'':16s} {label} 年化 {ann:.2f}% 回撤 {dd:.2f}% 卡玛 {ann / abs(dd):.2f} ({len(rr)}日)")
        hit = s["trades"][s["trades"].circ_mv_yi >= 300] if "circ_mv_yi" in s["trades"] else []
        if len(hit):
            print(f"{'':16s} 市值>=300亿成交 {len(hit)} 笔 单笔 {hit.ret_pct.mean():+.3f}% "
                  f"均仓 {hit.pos_frac.mean():.3f}")


if __name__ == "__main__":
    main()
