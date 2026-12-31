# -*- coding: utf-8 -*-
"""第351轮: 抓取 3200 日样本的信号日分钟线并计算日内结构特征(可断点续跑)。

来源: output/backtest_3200.json 的已成交逐笔(3192 笔, 2013-10~2026-12)。
每笔取信号日 T 的 240 根 1 分钟 K, 计算 24 个日内特征(全部 T 日收盘已知, 无未来函数),
写入 output/exp_351_mins.csv。已存在的 (code, signal_date) 自动跳过, 支持中断后续跑。
用法: python tools/mins_351.py [limit]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "exp_351_mins.csv"
COLS = ["code", "signal_date", "r_first30", "r_last30", "r_last60", "r_afternoon", "r_morning",
        "r_first5", "r_last5", "vwap_dev", "rvol", "ret_min", "ret_max", "down_frac",
        "skew", "kurt", "low_time", "high_time", "vol_first30", "vol_last30",
        "vol_last_first", "tail_vol_z", "intraday_dd", "close_low", "close_high",
        "vwap_below_frac", "amt_last30"]


def calc_feats(m: pd.DataFrame) -> dict:
    m = m.copy()
    m["trade_time"] = m["trade_time"].astype(str)
    m = m.sort_values("trade_time").reset_index(drop=True)
    if len(m) < 60:
        return {}
    o = m["open"].astype(float).to_numpy()
    h = m["high"].astype(float).to_numpy()
    l = m["low"].astype(float).to_numpy()
    c = m["close"].astype(float).to_numpy()
    v = m["vol"].astype(float).to_numpy()
    a = m["amount"].astype(float).to_numpy()
    n = len(c)
    ret = np.diff(c) / np.where(c[:-1] == 0, np.nan, c[:-1]) * 100.0
    ret = ret[np.isfinite(ret)]
    tot_v, tot_a = v.sum(), a.sum()
    vwap = tot_a / tot_v if tot_v > 0 else np.nan
    def _ret(i0: int, i1: int) -> float:
        return (c[i1] / c[i0] - 1.0) * 100.0 if c[i0] > 0 else np.nan
    i30 = min(29, n - 3)
    i_last30 = max(n - 30, 1)
    i60 = max(n - 60, 1)
    i5 = min(4, n - 2)
    ilast5 = max(n - 5, 1)
    # 30 分钟滚动成交量 z: 尾盘 30 分钟量 / 之前每个 30 分钟窗口均量 - 1
    w = max(10, n // 8)
    blocks = [v[i:i + w].sum() for i in range(0, n - w + 1, w)]
    prev_mean = float(np.mean(blocks[:-1])) if len(blocks) > 2 else np.nan
    tail_v = float(v[-w:].sum()) if len(v) >= w else np.nan
    vol_lf = (float(v[-w:].sum()) / float(v[:w].sum())) if float(v[:w].sum()) > 0 else np.nan
    # 日内最大回撤(分钟收盘)
    peak = np.maximum.accumulate(c)
    dd = float((c / np.where(peak == 0, np.nan, peak) - 1).min() * 100.0)
    below = float((c < vwap).mean()) if np.isfinite(vwap) else np.nan
    return {
        "r_first30": _ret(0, i30),
        "r_last30": _ret(i_last30, n - 1),
        "r_last60": _ret(i60, n - 1),
        "r_afternoon": _ret(n // 2, n - 1),
        "r_morning": _ret(0, n // 2),
        "r_first5": _ret(0, i5),
        "r_last5": _ret(ilast5, n - 1),
        "vwap_dev": (c[-1] / vwap - 1.0) * 100.0 if np.isfinite(vwap) else np.nan,
        "rvol": float(np.std(ret)) if len(ret) else np.nan,
        "ret_min": float(np.min(ret)) if len(ret) else np.nan,
        "ret_max": float(np.max(ret)) if len(ret) else np.nan,
        "down_frac": float((ret < 0).mean()) if len(ret) else np.nan,
        "skew": float(pd.Series(ret).skew()) if len(ret) > 5 else np.nan,
        "kurt": float(pd.Series(ret).kurt()) if len(ret) > 5 else np.nan,
        "low_time": float(np.argmin(c) / max(n - 1, 1)),
        "high_time": float(np.argmax(c) / max(n - 1, 1)),
        "vol_first30": float(v[:min(30, n)].sum() / tot_v) if tot_v > 0 else np.nan,
        "vol_last30": float(v[-min(30, n):].sum() / tot_v) if tot_v > 0 else np.nan,
        "vol_last_first": vol_lf,
        "tail_vol_z": (tail_v / prev_mean - 1.0) if prev_mean and np.isfinite(prev_mean) and prev_mean > 0 else np.nan,
        "intraday_dd": dd,
        "close_low": (c[-1] / float(l.min()) - 1.0) * 100.0 if l.min() > 0 else np.nan,
        "close_high": (c[-1] / float(h.max()) - 1.0) * 100.0 if h.max() > 0 else np.nan,
        "vwap_below_frac": below,
        "amt_last30": float(a[-min(30, n):].sum() / tot_a) if tot_a > 0 else np.nan,
    }


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
    d = json.load(open(ROOT / "output" / "backtest_3200.json", encoding="utf-8"))
    t = pd.DataFrame(d["trades_all"])
    t = t[t["ret_pct"].notna()].copy()
    t["signal_date"] = t["signal_date"].astype(str)
    jobs = sorted({(str(c), str(s)) for c, s in zip(t["code"], t["signal_date"])})
    done = set()
    if OUT.exists():
        old = pd.read_csv(OUT, dtype={"code": str, "signal_date": str}, usecols=["code", "signal_date"])
        done = set(zip(old["code"], old["signal_date"]))
    todo = [j for j in jobs if j not in done]
    if limit and limit < len(todo):
        # 均匀抽样(覆盖 2013-2026 全时段), 而非只取前 N 个
        idx = sorted(set(int(round(x)) for x in np.linspace(0, len(todo) - 1, limit)))
        todo = [todo[i] for i in idx]
        print(f"均匀抽样 {len(todo)} 个(覆盖全时段)", flush=True)
    print(f"共 {len(jobs)} 个(票,信号日), 已完成 {len(done)}, 待抓 {len(todo)}", flush=True)
    if not todo:
        return
    from zzshare.client import DataApi
    api = DataApi()
    buf = []
    bad, t0 = [], time.time()
    for k, (code, day) in enumerate(todo, 1):
        fd = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        got = None
        for _ in range(3):
            try:
                got = api.stk_mins(ts_code=code, start_time=f"{fd} 09:30:00",
                                   end_time=f"{fd} 15:00:00", freq="1min")
                if got is not None and len(got):
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.6)
        if got is None or not len(got):
            bad.append((code, day))
            continue
        f = calc_feats(got)
        if f:
            buf.append({"code": code, "signal_date": day, **f})
        if len(buf) >= 25:
            pd.DataFrame(buf, columns=COLS).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            buf = []
        if k % 100 == 0:
            el = time.time() - t0
            print(f"{k}/{len(todo)} 失败{len(bad)} 已用{el/60:.1f}min 预计还需{el/k*(len(todo)-k)/60:.1f}min",
                  flush=True)
        time.sleep(0.1)
    if buf:
        pd.DataFrame(buf, columns=COLS).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
    print(f"完成: 新增 {k - len(bad)} 条, 失败 {len(bad)}, 总耗时 {(time.time()-t0)/60:.1f}min", flush=True)
    if bad:
        print("失败样例:", bad[:10], flush=True)


if __name__ == "__main__":
    main()
