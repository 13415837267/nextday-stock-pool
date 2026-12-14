"""评分门槛扫描图(第288轮): 把三个门槛点画在"回撤-收益"平面上。

同一窗口的三个点连成一条线, 谁在左上(回撤更浅、收益更高)谁就更好。
0.90 在 1500 日落在左上、在 3200 日只是几乎原地; 0.80 在两个窗口都往右下掉。
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

fm.fontManager.addfont("/tmp/NotoSansCJK.ttf")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rows = json.load(open("out/gate288.json", encoding="utf-8"))
fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=150)
colors = {1500: "#c0392b", 3200: "#2c3e50"}
for days in (1500, 3200):
    pts = sorted([r for r in rows if r["days"] == days], key=lambda r: r["gate"])
    xs = [r["最大回撤%"] for r in pts]
    ys = [r["年化收益率%"] for r in pts]
    ax.plot(xs, ys, "o-", color=colors[days], lw=1.6, ms=7, label=f"{days} 日窗口")
    offs = {(1500, 1.0): (-54, -22), (1500, 0.9): (12, 4), (1500, 0.8): (-58, -18),
            (3200, 1.0): (10, 8), (3200, 0.9): (10, -22), (3200, 0.8): (8, 14)}
    for r in pts:
        off = offs[(days, r["gate"])]
        ax.annotate(f'门槛 {r["gate"]:.2f}\n{r["年化收益率%"]:.1f}% / {r["最大回撤%"]:.1f}%',
                    (r["最大回撤%"], r["年化收益率%"]),
                    textcoords="offset points", xytext=off,
                    fontsize=8, color=colors[days])
ax.set_xlabel("最大回撤 %（越靠右越深）")
ax.set_ylabel("年化收益 %")
ax.set_title("评分门槛扫描（真实口径）：越靠左上越好", fontsize=12)
ax.grid(alpha=.3)
ax.margins(x=0.12, y=0.14)
ax.legend(loc="lower right", fontsize=9)
ax.annotate("0.90 在 1500 日换来 +1.7pp 回撤改善，代价 2.9pp 收益；\n3200 日几乎原地（−0.15pp 收益 / +0.7pp 回撤）。0.80 两窗口都更差。",
            xy=(0.02, 0.97), xycoords="axes fraction", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#cccccc"))
fig.tight_layout()
fig.savefig("/workspace/第288轮_评分门槛扫描.png", bbox_inches="tight")
print("saved")
