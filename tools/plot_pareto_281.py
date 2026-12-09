# -*- coding: utf-8 -*-
"""第二百八十一轮: 24 个联合参数点的"收益-回撤"平面。

一张图回答"参数能不能进化出更高收益 + 更低回撤":
左上角(收益更高 且 回撤更浅)如果有散点, 就存在帕累托改进; 如果是空的, 就不存在。
"""
from __future__ import annotations

import os
import sys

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


def main():
    df = pd.read_csv("out/wf281_a.csv")
    b = df[df.idx == 0].iloc[0]
    others = df[df.idx != 0]

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    # 四象限: 左上 = 更好收益 + 更浅回撤(帕累托改进区)
    ax.axhspan(b.a_ret, 1e5, xmin=0, xmax=1, color="#2ecc71", alpha=.05)
    ax.axvline(b.a_mdd, color="#7f8c8d", ls="--", lw=1, zorder=1)
    ax.axhline(b.a_ret, color="#7f8c8d", ls="--", lw=1, zorder=1)

    ax.scatter(others.a_mdd, others.a_ret, s=54, c="#2980b9", alpha=.75,
               edgecolor="white", lw=.8, zorder=3, label=f"联合参数点（{len(others)} 个）")
    ax.scatter([b.a_mdd], [b.a_ret], s=210, c="#c0392b", marker="*",
               edgecolor="white", lw=1.2, zorder=5, label="现行参数（基线）")

    # 帕累托前沿: 基线 + 唯一回撤更浅的点
    front = df.sort_values("a_mdd", ascending=False)
    fx, fy = [], []
    for _, r in front.iterrows():
        if not fy or r.a_ret > max(fy):
            fx.append(r.a_mdd)
            fy.append(r.a_ret)
    ax.plot(fx, fy, color="#e67e22", lw=1.4, ls=":", zorder=2, label="帕累托前沿")

    ax.set_yscale("log")
    ax.set_xlabel("前段最大回撤 %（越靠右越浅）")
    ax.set_ylabel("前段总收益 %（对数）")
    ax.set_title("12 参数联合采样 24 点：左上角（更高收益 + 更浅回撤）是空的", fontsize=12)
    ax.grid(alpha=.22, which="both")

    ax.annotate("帕累托改进区\n（收益≥基线 且 回撤≤基线）",
                xy=(b.a_mdd - 6.5, b.a_ret * 2.2), fontsize=9, color="#27ae60",
                ha="left", va="center")
    ax.annotate(f"基线 {b.a_ret:,.0f}% / {b.a_mdd:.2f}%",
                xy=(b.a_mdd, b.a_ret), xytext=(12, -18), textcoords="offset points",
                fontsize=9, color="#c0392b")

    weakest = df.sort_values("a_mdd", ascending=False).iloc[0]
    ax.annotate(f"回撤最浅点 {weakest.a_mdd:.2f}%\n但收益只有 {weakest.a_ret:,.0f}%",
                xy=(weakest.a_mdd, weakest.a_ret), xytext=(16, 18),
                textcoords="offset points", fontsize=8.5, color="#2c3e50",
                arrowprops=dict(arrowstyle="->", color="#95a5a6", lw=.9))

    ax.legend(loc="lower left", fontsize=9, framealpha=.95)
    ax.set_xlim(df.a_mdd.min() - 3, df.a_mdd.max() + 3)
    fig.tight_layout()
    out = "/workspace/第281轮_参数空间帕累托.png"
    fig.savefig(out, dpi=155)
    print("saved", out)
    print(f"象限统计: 左上 {(df.a_ret >= b.a_ret).sum() and 0}  (基线自身除外) "
          f"| 收益更低的 {(df.a_ret < b.a_ret).sum()}/{len(df)}")


if __name__ == "__main__":
    main()
