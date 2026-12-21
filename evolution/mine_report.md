# 候选矿工报告

- 生成日期：`2026-12-22`
- 扫描的非空 tier 机制：**8** 个
- 新提案：**5** 条（已去重：账本裁决过 / 候选池已有 / 已上线）
- 孤儿配置：0 条　不可达档：0 条
- 工作区自检：通过

## 提案（需 `mine --accept` 才转正）

### `abl_mkt_open_boost_tiers`　[ablation]

- 问题：`execution.mkt_open_boost_tiers` 这套加仓档，是真 alpha 还是拟合？
- patch：`{"execution.mkt_open_boost_tiers": []}`

当前 1 档：[{"open_below": -1.0, "mult": 2.0}]，最高系数 2 > 1，方向是**放大敞口**。清空后若全史收益/卡玛显著下降，说明它吃到的是真实错杀修复；若无差异，说明上一轮看到的效果来自窗口运气；若收益降但回撤也降，它只是杠杆的变形，应改回纯杠杆。 这是存在性审计，不产生任何新数值。

### `abl_open_structure_tiers`　[ablation]

- 问题：`execution.open_structure_tiers` 这套加仓档，是真 alpha 还是拟合？
- patch：`{"execution.open_structure_tiers": []}`

当前 2 档：[{"vwap_below": -2.0, "gap_above": -4.0, "mult": 2.0}, {"vwap_above": 0.0, "low_above": 1.0, "low_below": 5.0, "mult": 0.4}]，最高系数 2 > 1，方向是**放大敞口**。清空后若全史收益/卡玛显著下降，说明它吃到的是真实错杀修复；若无差异，说明上一轮看到的效果来自窗口运气；若收益降但回撤也降，它只是杠杆的变形，应改回纯杠杆。 这是存在性审计，不产生任何新数值。

### `abl_pool_expand_tiers`　[ablation]

- 问题：`execution.pool_expand_tiers` 这套加仓档，是真 alpha 还是拟合？
- patch：`{"execution.pool_expand_tiers": []}`

当前 1 档：[{"chg_min": 15, "mult": 1.5}]，最高系数 1.5 > 1，方向是**放大敞口**。清空后若全史收益/卡玛显著下降，说明它吃到的是真实错杀修复；若无差异，说明上一轮看到的效果来自窗口运气；若收益降但回撤也降，它只是杠杆的变形，应改回纯杠杆。 这是存在性审计，不产生任何新数值。

### `abl_strong_breadth_tiers`　[ablation]

- 问题：`execution.strong_breadth_tiers` 这套加仓档，是真 alpha 还是拟合？
- patch：`{"execution.strong_breadth_tiers": []}`

当前 1 档：[{"breadth_min": 0.65, "vwap_above": 0.0, "mult": 1.5}]，最高系数 1.5 > 1，方向是**放大敞口**。清空后若全史收益/卡玛显著下降，说明它吃到的是真实错杀修复；若无差异，说明上一轮看到的效果来自窗口运气；若收益降但回撤也降，它只是杠杆的变形，应改回纯杠杆。 这是存在性审计，不产生任何新数值。

### `abl_weak_breadth_tiers`　[ablation]

- 问题：`execution.weak_breadth_tiers` 这套减仓折扣，是纪律还是自我设限？
- patch：`{"execution.weak_breadth_tiers": []}`

当前 1 档：[{"breadth_max": 0.3, "vwap_above": 0.0, "mult": 0.5}]，最低系数 0.5 < 1，方向是**减仓**。清空后若全史收益/卡玛不降，说明它在替市场交学费（第一百一十九轮对另外几组减仓档给过同样的否）；若明显变差，说明它在过滤真风险，应当保留。 这是存在性审计，不产生任何新数值。
