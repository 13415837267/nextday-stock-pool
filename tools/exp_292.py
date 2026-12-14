"""第二百九十二轮: 把"网页口径"当成策略口径 —— 全史特征表 (v2, 宽表向量化)。

口径(与页面"每日计划涨跌计算"一致):
    信号日 T 收盘后出 1 只票 -> T+1 开盘买(满仓) -> T+2 开盘卖
    单笔 = open_adj(T+2)/open_adj(T+1) - 1   (复权, 毛, 未扣费)

产出 out/feat_292.parquet:
  计划行 x [个股 T 日特征, 市场 T 日特征, T+1 开盘缺口, 市场同口径基准]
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
        "amount", "factor", "high_limit", "turnover_rate", "is_paused"]


def main() -> None:
    pm = pd.read_parquet("out/postmortem_291.parquet")
    files = sorted(glob.glob(str(PANEL / "*.csv.gz")))
    dates = [os.path.basename(f)[:8] for f in files]
    nxt = {d: dates[i + 1] for i, d in enumerate(dates[:-1])}

    need = set(pm.code)
    # ---- 逐日读, 只留需要的票, 攒 long 表 ----
    keep = []
    mkt_rows = []
    prev = None
    for f, d in zip(files, dates):
        t = pd.read_csv(f, usecols=COLS)
        t = t[t.is_paused == 0]
        if t.empty:
            continue
        t["trade_date"] = d
        pct = t["pct"].to_numpy()
        eq = float(np.nanmean(pct))
        o2o = np.nan
        if prev is not None:
            m = t[["ts_code"]].merge(prev, on="ts_code", how="left")
            o = t["open"].to_numpy() * t["factor"].to_numpy()
            po = m["po"].to_numpy()
            ok = np.isfinite(po) & (po > 0)
            if ok.any():
                o2o = float(np.nanmean((o[ok] / po[ok] - 1.0) * 100))
        mkt_rows.append({"date": d, "breadth": float((pct > 0).mean()),
                         "eq_ret": eq, "o2o": o2o})
        prev = pd.DataFrame({"ts_code": t.ts_code.to_numpy(),
                             "po": t["open"].to_numpy() * t["factor"].to_numpy()})
        sub = t[t.ts_code.isin(need)]
        if len(sub):
            keep.append(sub)
    long = pd.concat(keep, ignore_index=True)
    del keep
    print(f"long {long.shape}")

    long["open_adj"] = long["open"] * long["factor"]
    long["close_adj"] = long["close"] * long["factor"]
    long["high_adj"] = long["high"] * long["factor"]
    long["low_adj"] = long["low"] * long["factor"]
    long = long.set_index(["ts_code", "trade_date"]).sort_index()

    g = long.groupby(level=0)
    feat = pd.DataFrame({
        "pct_t": long["pct"],
        "clv": (long["close"] - long["low"]) / (long["high"] - long["low"]).replace(0, np.nan),
        "amp": (long["high"] - long["low"]) / long["pre_close"].replace(0, np.nan) * 100,
        "turn": long["turnover_rate"],
        "amt": long["amount"],
        "limit_up": (long["close"] >= long["high_limit"] - 1e-6).astype(int),
        "mom5": g["close_adj"].pct_change(5) * 100,
        "mom20": g["close_adj"].pct_change(20) * 100,
        "vr5": long["vol"] / g["vol"].transform(lambda s: s.rolling(5).mean()),
        "vr20": long["vol"] / g["vol"].transform(lambda s: s.rolling(20).mean()),
        "dist20": long["close_adj"] / g["high_adj"].transform(lambda s: s.rolling(20).max()) * 100 - 100,
        "ma20_dev": long["close_adj"] / g["close_adj"].transform(lambda s: s.rolling(20).mean()) * 100 - 100,
    }).reset_index()
    feat["mcap"] = long["amount"].to_numpy() / (long["turnover_rate"].to_numpy() / 100.0)
    feat["mcap"] = feat["mcap"].replace([np.inf, -np.inf], np.nan)
    feat["mcap_ln"] = np.log(feat["mcap"].clip(lower=1e6))

    mk = pd.DataFrame(mkt_rows)
    lv = (1 + mk.eq_ret.fillna(0) / 100).cumprod()
    mk["mkt_dev20"] = (lv / lv.rolling(20, min_periods=5).mean() - 1) * 100
    mk["mkt_ret"] = mk.eq_ret
    # 市场同口径基准: 在 buy_date 那天 开->次日开
    mk["buy_date"] = mk.date.shift(-1)
    base = mk[["buy_date", "o2o"]].rename(columns={"o2o": "mkt_same"})

    o = long[["close_adj"]].reset_index()
    o.columns = ["code", "sig_date", "c_sig"]
    o["buy_date"] = o.sig_date.map(nxt)
    # T+1 开盘价
    o1 = long[["open_adj"]].reset_index()
    o1.columns = ["code", "buy_date", "o_buy"]
    o2 = long[["open_adj"]].reset_index()
    o2.columns = ["code", "trade_date", "o_sell"]
    _prev = {dates[i + 1]: dates[i] for i in range(len(dates) - 1)}
    o2["buy_date"] = o2["trade_date"].map(_prev)
    o2 = o2[["code", "buy_date", "o_sell"]]

    pm = pm.copy()
    pm["buy_date"] = [nxt.get(str(s)) for s in pm.signal_date]

    out = (pm.merge(feat.rename(columns={"trade_date": "signal_date", "ts_code": "code"}),
                    on=["signal_date", "code"], how="left")
             .merge(mk[["date", "breadth", "mkt_dev20", "mkt_ret"]]
                    .rename(columns={"date": "signal_date"}), on="signal_date", how="left")
             .merge(base, on="buy_date", how="left")
             .merge(o[["code", "sig_date", "c_sig"]],
                    left_on=["signal_date", "code"], right_on=["sig_date", "code"], how="left")
             .merge(o1, on=["code", "buy_date"], how="left")
             .merge(o2, on=["code", "buy_date"], how="left"))
    # 用复权价重算口径收益与缺口
    out["ret_open"] = (out.o_sell / out.o_buy - 1) * 100
    out["gap_pct"] = (out.o_buy / out.c_sig - 1) * 100
    out["excess"] = out.ret_open - out.mkt_same
    out["fee_adj"] = out.ret_open - 0.1     # 佣金双边 2.5bp + 印花 5bp, 粗口径

    out.to_parquet("out/feat_292.parquet")
    print(f"合并 {len(out)} 行 x {len(out.columns)} 列")
    ok = out.dropna(subset=["ret_open"])
    print(f"可算 {len(ok)}, 平均 {ok.ret_open.mean():+.3f}%, 胜率 {(ok.ret_open > 0).mean()*100:.1f}%")
    print(f"市场同口径基准 {ok.mkt_same.mean():+.3f}%, 超额 {ok.excess.mean():+.3f}%")
    print(out.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
