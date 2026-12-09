# -*- coding: utf-8 -*-
"""第二百八十一轮: 参数空间联合搜索 —— 回答"参数能不能进化出更好收益+更低回撤"。

与前几轮的单参数扰动不同, 这里做三件事:
  1) 联合随机搜索: 12 个参数同时变, 检验"单参数不可辨识"是否在交互层被推翻
  2) 帕累托前沿: 只保留"收益不低于基线 且 回撤不深于基线"的点(严格支配关系)
  3) 前推验证: 在前半段(<=2019)搜索, 拿到最优参数后在后半段(>=2020)复跑
     —— 参数进化的唯一合法检验, 不是全样本最优

用法:
  python3 tools/evolve_281.py --mode time --days 3200
  python3 tools/evolve_281.py --mode search --n 60 --days 3200 --out out/search281.csv
  python3 tools/evolve_281.py --mode wf --n 40 --days 3200
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import random
import time

import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.backtest import prepare_context, run_backtest

# ── 参数空间 ────────────────────────────────────────────────────────────
# 只放"有金融含义、且历史上被人为定过值"的参数; 每个候选值都贴着一个假设。
SPACE = {
    # 选股层: 什么样的回调算"错杀"
    "dip_pct_min":        [-7.0, -6.5, -6.0, -5.5],
    "dip_close_pos_max":  [0.25, 0.32, 0.40],
    "dip_vol_ratio_max":  [3.0, 4.0, 6.0],
    "bias20_max":         [8.0, 11.4, 15.0],
    "dip_mom20":          [(3.0, 20.0), (5.0, 25.0), (8.0, 30.0)],
    # 风控层: 什么时候不参与
    "breadth_min":        [0.20, 0.25, 0.30],
    "market_ma":          [15, 20, 25],
    "vol_max":            [1.8, 2.2, 2.8],
    # 仓位层: 参与时下多重
    "blocked_frac":       [0.0, 0.3, 0.4, 0.5, 0.7, 1.0],
    "min_top1_score":     [0.9, 1.0, 1.1],
    "pool_1115_mult":     [0.0, 0.25, 0.5, 1.0],
    "gap_above_mult":     [0.4, 0.6, 0.8, 1.0],
}


def apply_point(cfg: dict, point: dict) -> dict:
    c = copy.deepcopy(cfg)
    sel, reg, ex = c["selection"], c["regime"], c["execution"]
    sel["dip_pct_min"] = point["dip_pct_min"]
    sel["dip_close_pos_max"] = point["dip_close_pos_max"]
    sel["dip_vol_ratio_max"] = point["dip_vol_ratio_max"]
    sel["bias20_max"] = point["bias20_max"]
    sel["dip_mom20_min"], sel["dip_mom20_max"] = point["dip_mom20"]
    reg["breadth_min"] = point["breadth_min"]
    reg["market_ma"] = point["market_ma"]
    reg["vol_max"] = point["vol_max"]
    ex["blocked_frac"] = point["blocked_frac"]
    ex["min_top1_score"] = point["min_top1_score"]
    # 池深 11-15 档: 只改这一档的乘数, 保留档位结构
    tiers = [dict(t) for t in ex.get("pool_n_tiers") or []]
    for t in tiers:
        if int(t.get("min", 0)) == 11:
            t["mult"] = point["pool_1115_mult"]
    ex["pool_n_tiers"] = tiers
    # 高开降仓档 (above 0.5): 只改乘数
    ga = [dict(t) for t in ex.get("gap_above_tiers") or []]
    for t in ga:
        if float(t.get("above", -1)) == 0.5:
            t["mult"] = point["gap_above_mult"]
    ex["gap_above_tiers"] = ga
    return c


def metrics_of(res: dict) -> dict:
    m = res["metrics"]
    return {
        "ret": float(m["总收益率%"]),
        "mdd": float(m["最大回撤%"]),
        "calmar": float(m["卡玛比率"] or 0.0),
        "trades": int(m["交易次数"]),
        "win": float(m["胜率%"]),
        "avg": float(m["平均单笔收益%"]),
    }


def slice_ctx(ctx: dict, lo: str | None, hi: str | None) -> dict:
    """按日期区间裁 main_dates, 复用同一套面板(选股只用当日及历史, 无未来数据)。"""
    dates = [d for d in ctx["main_dates"] if (lo is None or d >= lo) and (hi is None or d <= hi)]
    sub = dict(ctx)
    sub["main_dates"] = dates
    return sub


# ── 并行执行(fork 后子进程共享只读面板, 不复制内存) ──────────────────────
_G: dict = {}


def _init_worker(base_cfg, ctx):
    _G["base"] = base_cfg
    _G["ctx"] = ctx


def _run_one(job):
    p, lo, hi = job
    try:
        cfg = apply_point(_G["base"], p)
        c = slice_ctx(_G["ctx"], lo, hi)
        return metrics_of(run_backtest(cfg, None, c))
    except Exception as e:  # noqa: BLE001 单点失败不拖垮整轮
        return {"err": f"{type(e).__name__}: {e}"}


def _exec(jobs, base_cfg, ctx, workers=1):
    """jobs=[(point, lo, hi)]; 返回等长结果列表(err 键表示失败)。"""
    if workers <= 1 or len(jobs) <= 1:
        _init_worker(base_cfg, ctx)
        return [_run_one(j) for j in jobs]
    import multiprocessing as mp
    results: list = [None] * len(jobs)
    with mp.get_context("fork").Pool(workers, initializer=_init_worker,
                                     initargs=(base_cfg, ctx)) as pool:
        for i, m in enumerate(pool.imap(_run_one, jobs, chunksize=1)):
            results[i] = m
            if isinstance(m, dict) and "err" in m:
                print(f"  [job {i}] ERR {m['err']}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="time", choices=["time", "search", "wf", "sweep"])
    ap.add_argument("--days", type=int, default=3200)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=281)
    ap.add_argument("--out", default="out/search281.csv")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    base_cfg = load_config()
    base_point = {
        "dip_pct_min": -6.0, "dip_close_pos_max": 0.32, "dip_vol_ratio_max": 4.0,
        "bias20_max": 11.4, "dip_mom20": (5.0, 25.0),
        "breadth_min": 0.25, "market_ma": 20, "vol_max": 2.2,
        "blocked_frac": 0.40, "min_top1_score": 1.0,
        "pool_1115_mult": 0.5, "gap_above_mult": 0.6,
    }

    t0 = time.time()
    ctx = prepare_context(base_cfg, args.days)
    print(f"[prepare] {time.time()-t0:.1f}s  dates={len(ctx['main_dates'])}  "
          f"{ctx['main_dates'][0]}~{ctx['main_dates'][-1]}", flush=True)

    if args.mode == "time":
        for i in range(3):
            cfg = apply_point(base_cfg, base_point) if i else base_cfg
            t = time.time()
            res = run_backtest(cfg, None, ctx)
            m = metrics_of(res)
            print(f"  run{i} {time.time()-t:6.1f}s  ret={m['ret']:8.2f}%  mdd={m['mdd']:.2f}%  "
                  f"calmar={m['calmar']:.2f}  n={m['trades']}", flush=True)
        return

    # ── 采样 ──
    rng = random.Random(args.seed)
    keys = list(SPACE)
    pts = [base_point]
    seen = set()
    while len(pts) < args.n:
        p = {k: rng.choice(SPACE[k]) for k in keys}
        sig = json.dumps({k: str(v) for k, v in p.items()}, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        pts.append(p)

    # ── 搜索模式: 全史 ──
    if args.mode == "search":
        rows = []
        jobs = [(p, None, None) for p in pts]
        for i, m in enumerate(_exec(jobs, base_cfg, ctx, args.workers)):
            if m is None:
                continue
            p = pts[i]
            row = {**p, **m, "idx": i}
            rows.append(row)
            print(f"  [{i:3d}] ret={m['ret']:8.2f}% mdd={m['mdd']:7.2f}% "
                  f"cal={m['calmar']:5.2f} n={m['trades']:4d}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
        return

    # ── 单参数响应曲线: 每次只动一个参数, 其余保持基线 ──
    if args.mode == "sweep":
        combos = []
        for key, vals in SPACE.items():
            for v in vals:
                p = dict(base_point)
                p[key] = v
                combos.append((key, v, p))
        rows = []
        jobs = [(p, None, None) for _, _, p in combos]
        for i, m in enumerate(_exec(jobs, base_cfg, ctx, args.workers)):
            if m is None:
                continue
            key, v, _ = combos[i]
            rows.append({"param": key, "value": str(v), **m})
            print(f"  {key:20s}={str(v):16s} ret={m['ret']:8.2f}% mdd={m['mdd']:7.2f}% "
                  f"cal={m['calmar']:5.2f} n={m['trades']:4d}", flush=True)
            pd.DataFrame(rows).to_csv("out/sweep281.csv", index=False)
        return

    # ── 前推验证: 前半搜索 -> 后半复跑 ──
    dates = ctx["main_dates"]
    mid = dates[len(dates) // 2]
    print(f"[wf] 分界 {mid}: 前半 {dates[0]}~{mid} / 后半 {mid}~{dates[-1]}", flush=True)

    # 基线 A/B 必须串行: 两次回测各持一份逐票索引, 并行会撞 8G 容器上限(实测被 OOM 杀掉)
    ba, bb = None, None
    for m in _exec([(base_point, None, mid), (base_point, mid, None)], base_cfg, ctx, 1):
        if ba is None:
            ba = m
            print(f"[wf] 基线前段 ret={m['ret']:8.2f}% mdd={m['mdd']:7.2f}% cal={m['calmar']:5.2f} n={m['trades']}", flush=True)
        else:
            bb = m
            print(f"[wf] 基线后段 ret={m['ret']:8.2f}% mdd={m['mdd']:7.2f}% cal={m['calmar']:5.2f} n={m['trades']}", flush=True)

    rows = []
    jobs = [(p, None, mid) for p in pts]
    for i, m in enumerate(_exec(jobs, base_cfg, ctx, args.workers)):
        if m is None:
            continue
        rows.append({**pts[i], **{f"a_{k}": v for k, v in m.items()}, "idx": i})
        pd.DataFrame(rows).to_csv("out/wf281_a.csv", index=False)
    print(f"[wf] 前段完成 {len(rows)}/{len(pts)}", flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        print("无有效候选")
        return
    # 前段挑选: 帕累托(收益>=基线 且 回撤<=基线) 中 calmar 最高; 若无, 取 calmar 最高
    dom = df[(df["a_ret"] >= ba["ret"]) & (df["a_mdd"] <= ba["mdd"])]
    print(f"\n[wf] 前段帕累托候选 {len(dom)}/{len(df)}", flush=True)
    pool = dom if len(dom) else df
    pool = pool.sort_values("a_calmar", ascending=False)
    top = pool.head(3)
    print("[wf] 前段 top3:", flush=True)
    print(top[["a_ret", "a_mdd", "a_calmar", "a_trades"]].to_string(index=False))

    out = []
    for k, (_, r) in enumerate(top.iterrows()):
        p = {kk: r[kk] for kk in keys}
        if isinstance(p["dip_mom20"], str):
            p["dip_mom20"] = eval(p["dip_mom20"])
        print(f"\n[wf] 后段复跑 idx={int(r['idx'])}:", flush=True)
        for m in _exec([(p, mid, None)], base_cfg, ctx, 1):
            print(f"  B ret={m['ret']:8.2f}% mdd={m['mdd']:7.2f}% cal={m['calmar']:5.2f} n={m['trades']}", flush=True)
            out.append({"idx": int(r["idx"]), "point": p,
                        "A": {"ret": r["a_ret"], "mdd": r["a_mdd"], "calmar": r["a_calmar"], "trades": r["a_trades"]},
                        "B": m, "baseA": ba, "baseB": bb})
    json.dump(out, open("out/wf281_b.json", "w"), ensure_ascii=False, indent=1, default=str)
    print("\n[wf] 基线前段 %.2f%%/%.2f%% 后段 %.2f%%/%.2f%%" % (ba["ret"], ba["mdd"], bb["ret"], bb["mdd"]))


if __name__ == "__main__":
    main()
