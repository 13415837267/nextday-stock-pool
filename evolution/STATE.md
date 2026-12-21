# 自进化状态

- 策略版本：`v121.0`
- 治理策略：v1（改它需人工 PR）
- 封存区起点：`2025-07-01`
- 封存区预算：{}（上限 4/年）
- 账本条目：18 条（含历史回填 9 条）

## 最近 20 条裁决

| 时间 | 候选 | 类型 | 裁决 | 理由 |
|---|---|---|---|---|
| 2026-12-22 | `abl_weak_breadth_tiers` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-12-15 | `abl_pool_switch_tiers` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-08 | `abl_score_tiers` | structure | REJECT_NOISE | 与基线无可测差异：该条件在现行选股/执行路径上不起作用（可能只影响备用池，或被上游过滤吸收），无可利用信息 |
| 2026-11-08 | `abl_mkt_floor_tiers` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-08 | `abl_gap_above_tiers` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-08 | `abl_mkt_boost_tiers` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-08 | `abl_pool_n_tiers` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-02 | `knife_allow` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-02 | `gapfloor_off` | structure | REJECT_FAST | 快筛未过：封存区前 1500 日已明确变坏，不值得进入全史口径 |
| 2026-11-02 | `r121_bias115` | parameter | REJECT_NOISE | 1500 日 +128.13pp / +1.5%、卡玛 6.32→6.35、笔数不变，落在 ab_test 噪声带（±3 |
| 2026-11-02 | `r104_sfg5` | parameter | REJECT_PERF | 5% 档覆盖 8.5% 的交易，把大量右尾在开盘截断；第一百一十九轮 2%~6% 全档重测仍全部劣于基线（2505~62 |
| 2026-11-02 | `r119_wb065` | parameter | REJECT_PERF | 1500 日卡玛 6.16 但全史 -90063pp。权重维度同属参数层，15 段分年排序不稳定。 |
| 2026-11-02 | `r118_volmax24` | parameter | REJECT_PERF | 全史 -13926pp。 |
| 2026-11-02 | `r118_blocked050` | parameter | REJECT_RISK | 最大回撤恶化到 -31.59%（基线 -28.85%）。 |
| 2026-11-02 | `r118_minscore106` | parameter | REJECT_PERF | 1500 日 +1454pp，但全史 -46513pp。典型的窗口内改善、窗口外崩塌。 |
| 2026-11-02 | `r120_ma18` | parameter | REJECT_PERF | 完整窗口 +4706.74% / -19.89%（基线 8478.08% / -17.61%）。Walk-Forward |
| 2026-11-02 | `r119_turnover3` | parameter | REJECT_RISK | 1500 日 +10120%（+2772pp）但全史 +146793%、最大回撤 -49.54%、卡玛 1.46。换手曲 |
| 2026-11-02 | `r119_disp2` | parameter | REJECT_PERF | 分散 2 票各 50%：1500 日 +1213.60%（基线 8086.78%），回撤仅从 -18.59% 改善到 - |
