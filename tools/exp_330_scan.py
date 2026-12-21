# -*- coding: utf-8 -*-
"""第330轮扫描: 执行期横截面特征 -> 仓位乘数(逐笔近似复利, 只作筛选)。

判据(沿用项目纪律): 3200 与末1500 双窗口同向、A(2013-19)/B(2020-26) 两半
同向、阈值平台而非尖点、命中笔数>=100。真引擎验证另行进行。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "output" / "exp_330_trades.csv")
df["year"] = df["signal_date"].astype(str).str[:4].astype(int)
df["half"] = np.where(df["year"] < 2020, "A", "B")

FEATS = ["buy_gap_iqr", "buy_gap_down2_frac", "buy_open_limit_down_frac",
         "buy_gap_up_frac", "idio_gap", "buy_gap_rank_pct", "vs_vwap_idio",
         "close_pos", "amp_sig", "sig_sig_turnover", "circ_mv_yi",
         "pool_rate", "sig_breadth_close"]


def metrics(pos: np.ndarray, ret: np.ndarray) -> tuple[float, float, float]:
    r = pos * ret / 100.0 + (1 - pos) * 0.015 / 242.0
    nav = np.cumprod(1 + r)
    dd = float((nav / np.maximum.accumulate(nav) - 1).min() * 100)
    ann = float(nav[-1] ** (242.0 / len(r)) - 1) * 100
    return ann, dd, ann / abs(dd) if dd else 0.0


def evaluate(mask: np.ndarray, mult: float) -> dict:
    pos0 = df["pos_frac"].to_numpy(float)
    ret = df["ret_pct"].to_numpy(float)
    pos = np.where(mask, np.minimum(1.0, pos0 * mult), pos0)
    out = {}
    for name, sl in (("3200", slice(None)), ("1500", slice(-1500, None)),
                     ("A", df["half"].to_numpy() == "A"),
                     ("B", df["half"].to_numpy() == "B")):
        if isinstance(sl, slice):
            a0 = metrics(pos0[sl], ret[sl]); a1 = metrics(pos[sl], ret[sl])
        else:
            a0 = metrics(pos0[sl], ret[sl]); a1 = metrics(pos[sl], ret[sl])
        out[name] = (a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2], a1)
    return out


def main() -> None:
    pos0 = df["pos_frac"].to_numpy(float); ret = df["ret_pct"].to_numpy(float)
    print("基线近似 3200 ann/dd/calmar:", [round(x, 2) for x in metrics(pos0, ret)],
          "末1500:", [round(x, 2) for x in metrics(pos0[-1500:], ret[-1500:])],
          "均敞口", round(pos0.mean(), 4))
    print("\n== 五分位桶(单笔均值%, A/B) ==")
    for f in FEATS:
        try:
            q = pd.qcut(df[f], 5, duplicates="drop")
        except Exception:
            continue
        g = df.groupby(q, observed=True)["ret_pct"].agg(["count", "mean"])
        ga = df[df.half == "A"].groupby(pd.qcut(df[df.half == "A"][f], 5, duplicates="drop"), observed=True)["ret_pct"].mean()
        gb = df[df.half == "B"].groupby(pd.qcut(df[df.half == "B"][f], 5, duplicates="drop"), observed=True)["ret_pct"].mean()
        print(f"{f:28s} 全 {[round(x,3) for x in g['mean']]} A {[round(x,3) for x in ga]} B {[round(x,3) for x in gb]}")

    print("\n== 乘数规则扫描(双窗口+A/B 卡玛增量>0 才列) ==")
    rows = []
    for f in FEATS:
        s = df[f].to_numpy(float)
        for q in [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]:
            thr = float(np.nanquantile(s, q))
            for side, mask in (("<=", s <= thr), (">=", s >= thr)):
                n = int(mask.sum())
                if n < 100 or n > 2000:
                    continue
                for mult in [0.4, 0.5, 1.5, 2.0]:
                    ev = evaluate(mask, mult)
                    if all(ev[k][2] > 0 for k in ("3200", "1500", "A", "B")):
                        rows.append((ev["3200"][2] + ev["1500"][2], f, side, thr, q, mult, n,
                                     df.loc[mask, "ret_pct"].mean(),
                                     df.loc[mask & (df.half == "A"), "ret_pct"].mean(),
                                     df.loc[mask & (df.half == "B"), "ret_pct"].mean(),
                                     ev))
    rows.sort(reverse=True, key=lambda x: x[0])
    for score, f, side, thr, q, mult, n, m, ma, mb, ev in rows[:40]:
        print(f"{f} {side} {thr:.4g} (q{q}) x{mult} n={n} 单笔 {m:.3f} A {ma:.3f} B {mb:.3f} | "
              f"3200 Δann {ev['3200'][0]:+.2f} Δdd {ev['3200'][1]:+.2f} Δcal {ev['3200'][2]:+.3f} | "
              f"1500 Δann {ev['1500'][0]:+.2f} Δdd {ev['1500'][1]:+.2f} Δcal {ev['1500'][2]:+.3f} | "
              f"A Δcal {ev['A'][2]:+.3f} B Δcal {ev['B'][2]:+.3f}")


if __name__ == "__main__":
    main()
