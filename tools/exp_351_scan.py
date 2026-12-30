# -*- coding: utf-8 -*-
"""第351轮: 信号日分钟级特征与次日(T+1开→T+2开)收益的关系扫描。

读 output/exp_351_mins.csv + output/backtest_3200.json 的逐笔 ret_pct。
对每个特征: Pearson/Spearman、五个分位收益、A 半/B 半分半；输出表与 JSON。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "exp_351_scan.json"


def main() -> None:
    f = pd.read_csv(ROOT / "output" / "exp_351_mins.csv", dtype={"code": str, "signal_date": str})
    d = json.load(open(ROOT / "output" / "backtest_3200.json", encoding="utf-8"))
    t = pd.DataFrame(d["trades_all"])
    t = t[t["ret_pct"].notna()].copy()
    t["signal_date"] = t["signal_date"].astype(str)
    df = t.merge(f, on=["code", "signal_date"], how="inner")
    print(f"trades {len(t)}, mins {len(f)}, merged {len(df)}", flush=True)
    if len(df) < 100:
        raise SystemExit("样本过少")
    df["A"] = df["signal_date"] <= "20191231"
    feats = [c for c in f.columns if c not in ("code", "signal_date")]
    res = {}
    rows = []
    for c in feats:
        s = df[[c, "ret_pct", "A"]].dropna()
        if len(s) < 100:
            continue
        sp = spearmanr(s[c], s["ret_pct"]).statistic
        pe = pearsonr(s[c], s["ret_pct"])[0]
        # t stat of pearson
        n = len(s)
        tval = pe * np.sqrt((n - 2) / max(1e-9, 1 - pe * pe))
        sa = s[s["A"]]; sb = s[~s["A"]]
        spa = spearmanr(sa[c], sa["ret_pct"]).statistic if len(sa) > 30 else np.nan
        spb = spearmanr(sb[c], sb["ret_pct"]).statistic if len(sb) > 30 else np.nan
        try:
            q = pd.qcut(s[c], 5, labels=False, duplicates="drop")
            qm = s.groupby(q)["ret_pct"].mean().tolist()
        except Exception:
            qm = []
        res[c] = {"n": n, "spearman": round(float(sp), 4), "pearson": round(float(pe), 4),
                  "t": round(float(tval), 2), "sp_A": round(float(spa), 4),
                  "sp_B": round(float(spb), 4), "q_mean": [round(float(x), 3) for x in qm],
                  "mean_hit": round(float(s[s[c] > s[c].median()]["ret_pct"].mean()), 3),
                  "mean_low": round(float(s[s[c] <= s[c].median()]["ret_pct"].mean()), 3)}
        rows.append((c, len(s), sp, tval, spa, spb, qm))
    rows.sort(key=lambda x: -abs(x[2]))
    print(f"\n{'feature':18s} {'n':>5s} {'sp':>7s} {'t':>6s} {'A':>7s} {'B':>7s}  quintile means")
    for c, n, sp, tv, spa, spb, qm in rows:
        print(f"{c:18s} {n:5d} {sp:+7.4f} {tv:+6.2f} {spa:+7.4f} {spb:+7.4f}  "
              + " ".join(f"{x:+.3f}" for x in qm), flush=True)
    OUT.write_text(json.dumps({"n_merged": len(df), "features": res}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
