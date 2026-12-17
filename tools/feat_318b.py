"""第三百一十八轮: 扩展特征集 —— 在 feat_297 的 15 个特征之外, 再从面板补 15 个。

新特征(全部只用 T 日及之前数据, 无未来函数):
  gap_open / up_shadow / lo_shadow / body / vol10 / vol20 / mom10 / mom60 /
  ma5_dev / ma60_dev / dist60 / turn_r20 / amtr20 / upfrac20 / down5 / rsi14 / limdown5
输出: out/feat_318b.parquet (在 feat_297 每行上追加新列)
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PANEL = Path("data/panel")
COLS = ["ts_code", "open", "high", "low", "close", "pre_close", "pct", "vol",
        "amount", "factor", "high_limit", "low_limit", "turnover_rate", "is_paused"]


def main() -> None:
    base = pd.read_parquet("out/feat_297.parquet")
    need = set(base["code"])
    files = sorted(glob.glob(str(PANEL / "*.csv.gz")))
    print(f"base {base.shape}, codes {len(need)}, files {len(files)}", flush=True)
    keep = []
    for f in files:
        d = os.path.basename(f)[:8]
        t = pd.read_csv(f, usecols=COLS)
        t = t[t["ts_code"].isin(need)]
        if len(t) == 0:
            continue
        t["trade_date"] = d
        keep.append(t)
    long = pd.concat(keep, ignore_index=True)
    print(f"long {long.shape}", flush=True)
    long["close_adj"] = long["close"] * long["factor"]
    long["high_adj"] = long["high"] * long["factor"]
    long = long.set_index(["ts_code", "trade_date"]).sort_index()
    g = long.groupby(level=0)
    feat = pd.DataFrame({
        "gap_open": (long["open"] / long["pre_close"].replace(0, np.nan) - 1) * 100,
        "up_shadow": (long["high"] - long[["open", "close"]].max(axis=1)) / long["pre_close"].replace(0, np.nan) * 100,
        "lo_shadow": (long[["open", "close"]].min(axis=1) - long["low"]) / long["pre_close"].replace(0, np.nan) * 100,
        "body": (long["close"] - long["open"]) / long["pre_close"].replace(0, np.nan) * 100,
        "vol10": g["pct"].transform(lambda s: s.rolling(10).std()),
        "vol20": g["pct"].transform(lambda s: s.rolling(20).std()),
        "mom10": g["close_adj"].pct_change(10) * 100,
        "mom60": g["close_adj"].pct_change(60) * 100,
        "ma5_dev": long["close_adj"] / g["close_adj"].transform(lambda s: s.rolling(5).mean()) * 100 - 100,
        "ma60_dev": long["close_adj"] / g["close_adj"].transform(lambda s: s.rolling(60).mean()) * 100 - 100,
        "dist60": long["close_adj"] / g["high_adj"].transform(lambda s: s.rolling(60).max()) * 100 - 100,
        "turn_r20": long["turnover_rate"] / g["turnover_rate"].transform(lambda s: s.rolling(20).mean()),
        "amtr20": long["amount"] / g["amount"].transform(lambda s: s.rolling(20).mean()),
        "upfrac20": g["pct"].transform(lambda s: (s > 0).astype(float).rolling(20).mean()),
        "down5": g["pct"].transform(lambda s: (s < 0).astype(float).rolling(5).sum()),
        "limdown5": g["close"].transform(lambda s: 0) + \
                    (long["close"] <= long["low_limit"] - 1e-6).astype(float).groupby(level=0).transform(lambda s: s.rolling(5).sum()),
    })
    # RSI14 单独算(避免 lambda 过多) —— 注意用 .to_numpy() 对齐 MultiIndex
    up = g["pct"].transform(lambda s: s.clip(lower=0).rolling(14).mean())
    dn = g["pct"].transform(lambda s: (-s.clip(upper=0)).rolling(14).mean())
    feat["rsi14"] = (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()
    feat = feat.reset_index()
    feat = feat.rename(columns={"trade_date": "date", "ts_code": "code"})
    newcols = ["gap_open", "up_shadow", "lo_shadow", "body", "vol10", "vol20", "mom10", "mom60",
               "ma5_dev", "ma60_dev", "dist60", "turn_r20", "amtr20", "upfrac20", "down5",
               "limdown5", "rsi14"]
    out = base.merge(feat[["date", "code"] + newcols], on=["date", "code"], how="left")
    out.to_parquet("out/feat_318b.parquet")
    print(f"merged {out.shape}, 新列覆盖率:", {c: round(out[c].notna().mean()*100, 1) for c in newcols}, flush=True)


if __name__ == "__main__":
    main()
