# -*- coding: utf-8 -*-
"""第二百八十一轮: 把 3200 日成交序列还原成净值/回撤曲线, 标注最大回撤区间。

用途: 回答"回撤能不能单独压低" —— 先看清回撤是怎么形成的(集中在几天还是长期阴跌),
再谈参数能不能改。
"""
from __future__ import annotations

import sys
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_CJK_TTF = "/tmp/NotoSansCJK.ttf"
if not os.path.exists(_CJK_TTF):
    try:
        from fontTools.ttLib import TTCollection
        TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").fonts[0].save(_CJK_TTF)
    except Exception:
        pass
if os.path.exists(_CJK_TTF):
    fm.fontManager.addfont(_CJK_TTF)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build(tr: pd.DataFrame) -> pd.DataFrame:
    r = tr[tr["ret_pct"].notna()].copy()
    r["sell_dt"] = pd.to_datetime(r["sell_date"].astype(str))
    r["pf"] = r["pos_frac"].astype(float)
    r["ret"] = r["ret_pct"].astype(float)
    r = r.sort_values("sell_dt").reset_index(drop=True)
    r["grow"] = 1.0 + r["pf"] * r["ret"] / 100.0
    r["nav"] = r["grow"].cumprod()
    return r


def main():
    tr = pd.read_parquet("out/tr280.parquet")
    r = build(tr)
    # 扩到自然日并前向填充(无成交日净值不变)
    idx = pd.date_range(r["sell_dt"].min(), r["sell_dt"].max(), freq="D")
    s = r.set_index("sell_dt")["nav"].reindex(idx).ffill()
    peak = s.cummax()
    dd = s / peak - 1.0

    i_bot = int(np.argmin(dd.values))
    bot_d = dd.index[i_bot]
    peak_before = s.iloc[: i_bot + 1]
    top_d = peak_before.idxmax()
    trough = float(dd.iloc[i_bot])
    # 恢复日: 净值重新站上前高
    after = s.iloc[i_bot:]
    rec = after[after >= s.loc[top_d]]
    rec_d = rec.index[0] if len(rec) else None

    print(f"总收益 {s.iloc[-1]/s.iloc[0]-1:+.2%}  期末 {s.iloc[-1]:.1f}x")
    print(f"最大回撤 {trough:.2%}  峰 {top_d:%Y-%m-%d}  谷 {bot_d:%Y-%m-%d}", end="")
    if rec_d is not None:
        print(f"  收复 {rec_d:%Y-%m-%d}(水下 {(rec_d-top_d).days} 天)")
    else:
        print("  未收复")
    print(f"水下天数占比 {(dd < -0.01).mean():.1%}")

    # 前 5 次回撤(按独立峰谷切分)
    print("\n最深 5 段回撤:")
    tmp = dd.copy()
    segs = []
    in_dd = False
    for d, v in tmp.items():
        if v < -0.02 and not in_dd:
            in_dd, st = True, d
        elif v >= -0.005 and in_dd:
            in_dd = False
            seg = tmp[st:d]
            segs.append((float(seg.min()), st, seg.idxmin(), d - pd.Timedelta(days=1)))
    segs.sort()
    for m, a, b, c in segs[:5]:
        print(f"  {m:7.2%}  {a:%Y-%m-%d} → {b:%Y-%m-%d}  收复 {c:%Y-%m-%d} ({(c-a).days} 天)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(s.index, s.values, lw=1.2, color="#c0392b")
    ax1.set_yscale("log")
    ax1.set_ylabel("净值(对数)")
    ax1.grid(alpha=.25, which="both")
    ax1.set_title(f"3200 日全史: {len(r)} 笔成交, 期末 {s.iloc[-1]:.0f}×, 最大回撤 {trough:.2%}")
    ax1.axvspan(top_d, rec_d or bot_d, color="#e67e22", alpha=.12)
    ax1.annotate(f"峰 {top_d:%Y-%m}", xy=(top_d, s.loc[top_d]), fontsize=8,
                 xytext=(-6, 10), textcoords="offset points")
    ax1.annotate(f"谷 {bot_d:%Y-%m}", xy=(bot_d, s.loc[bot_d]), fontsize=8,
                 xytext=(4, -14), textcoords="offset points")

    ax2.fill_between(dd.index, dd.values * 100, 0, color="#2980b9", alpha=.45)
    ax2.plot(dd.index, dd.values * 100, lw=.8, color="#1f4e79")
    ax2.set_ylabel("回撤 %")
    ax2.grid(alpha=.25)
    ax2.annotate(f"{trough:.2%}", xy=(bot_d, trough * 100), fontsize=9, color="#c0392b",
                 xytext=(6, 4), textcoords="offset points")

    fig.tight_layout()
    out = "/workspace/第281轮_全史净值与回撤.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
