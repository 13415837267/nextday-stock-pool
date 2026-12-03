# -*- coding: utf-8 -*-
"""价格行为判读层(第二百七十七轮)。

来源: 《价格行为的思想与知识》十四条。本模块把它落成两件东西:

  1. `RULES` —— 每条判读由哪个变量承担、当前判决、什么证据会推翻它。
     这张表是文档(`docs/价格行为纲领.md`)、页面、复盘共用的唯一出处;
     没有"反证条件"的判读不许进这张表, 也不许进 config(手册最后一句)。

  2. `card()` —— 给每只候选生成一张判读卡: 结构位 / 努力—结果 / 接受—拒绝 /
     区间保留 / 反证价。它**不参与评分**(255 轮证明评分是筛子不是尺子,
     与收益相关 -0.018), 只回答"这笔判断在什么价位上算错"。

口径: 所有字段来自 T 日收盘及之前, 无未来函数; 文本只做展示, 不改变交易。
"""
from __future__ import annotations

import math

# ----------------------------------------------------------------------
# 十四条判读: 命题 -> 本系统变量 -> 判决 -> 反证条件
# verdict: adopted=已是硬条件/正式逻辑; observe=只观察不下注; rejected=已证伪
# 反证条件必须是**可观测、可执行**的, "感觉不对"不算。
RULES: list[dict] = [
    {
        "key": "structure",
        "idea": "趋势与市场结构",
        "question": "这根阴线在整段走势里的位置: 趋势内回踩, 还是破位后的反抽?",
        "vars": ["mom20", "bias20", "dist_low20", "swing_low"],
        "verdict": "adopted",
        "evidence": "dip 三条硬条件(20日动量 5~25%、乖离≤11.4%、距20日低点≥6%)就是"
                    "结构判读的数值化; 第277轮实测 34103 个候选里 swing_low 破位 0 个 —— "
                    "dist_low20≥6% 已经隐含排除了结构破位。",
        "refute": "T 日收盘跌破前波段低点(swing_low), 或 20 日动量跌破 5% —— "
                  "此时同一根 -4% 阴线的含义从'洗盘'变成'破位', 判断作废。",
    },
    {
        "key": "effort",
        "idea": "威科夫量价: 努力—结果",
        "question": "这段回调是缩量洗盘, 还是放量派发?",
        "vars": ["vol_ratio", "ud_vol20", "turnover_cool"],
        "verdict": "adopted",
        "evidence": "量比≤4.0 是硬条件(118轮); 第277轮新增的 20 日涨跌量比(ud_vol20)在"
                    "346 笔实成交上 <1.0 组 +1.23% vs ≥1.0 组 +2.06%(Δ-0.84pp), 两个分半同向, "
                    "但逐年不稳(2023/2025 反向); 做成门槛后引擎 1500 日 114.12% vs 基线 153.99%, "
                    "否决 —— 只作观察列。",
        "refute": "回调后下一次上攻仍需放量、且回撤轻易跌回原区间 —— 说明'吸收'不成立, "
                  "供给只是暂时收起; 对应 ud_vol20<1 持续恶化。",
    },
    {
        "key": "auction",
        "idea": "拍卖市场: 价格接受与拒绝",
        "question": "前高是被市场接受了, 还是每次冲上去都被打回来?",
        "vars": ["dist_high20", "reject10", "accept10"],
        "verdict": "observe",
        "evidence": "第277轮候选层(34103 个): reject10 0 次 +0.306% / 1 次 +0.330% / "
                    "≥2 次 +0.159%; accept10 0 次 +0.241% → 2 次 +0.412% —— 拒绝与接受是一枚硬币的两面, "
                    "方向清楚但幅度小, 且做门槛会砍掉约一成交易。只进判读卡, 不进门槛。",
        "refute": "价格第三次冲前高仍收在其下(reject10 继续累加), 或站上前高后 3 日内跌回 —— "
                  "'接受'不成立, 前高是供给区。",
    },
    {
        "key": "level",
        "idea": "走势级别与回试(缠论)",
        "question": "这次回撤是原级别的小回撤, 还是已经改变了结构?",
        "vars": ["rng_pos20", "swing_low"],
        "verdict": "rejected",
        "evidence": "本系统持仓 2 个交易日, 级别/中枢的划分周期远长于持仓期, 无法转化为"
                    "可执行的买卖点; 第277轮用'20日区间位置'做近似, 与收益相关仅 -0.01。"
                    "不作为门槛, 只保留 rng_pos20 作观察。",
        "refute": "若回试重新进入原中枢且离开段被吞没(价格回到 20 日区间下半区), "
                  "'趋势延续'的判断降级为'区间震荡'。",
    },
    {
        "key": "micro",
        "idea": "交易心理与市场微观结构",
        "question": "收盘位置、下影线、均价偏离说明了什么?",
        "vars": ["close_pos", "low_tail", "vwap_dev"],
        "verdict": "adopted",
        "evidence": "close_pos≤0.32 是硬条件(尾盘仍在出货的票次日反抽弱); low_tail 进评分 0.03; "
                    "vwap_dev 第172轮实测时段依赖, 默认关闭。",
        "refute": "K 线只能说明'有人在那个价位成交', 不能说明是谁、为什么 —— "
                  "任何'主力吸筹/出货'的推断都不可证伪, 一律不许写进规则。",
    },
    {
        "key": "rs",
        "idea": "相对强弱、横截面比较与市场广度",
        "question": "个股比同类强多少? 是独强、扩散, 还是普涨?",
        "vars": ["resid_pct", "rs20", "regime.breadth"],
        "verdict": "adopted",
        "evidence": "resid_pct 是评分可选因子(115轮); 市场广度≥25% 是风控硬条件。"
                    "第277轮 rs20(20日收益-全市场中位)在全候选上 Q1 +0.56% → Q5 +0.11%, "
                    "**方向与直觉相反**: 做 2 日反弹时, 弱于市场的票弹性更大; 故不设'只买强票'门槛。",
        "refute": "若弱于市场的票在下跌日继续放量破位(独跌), 相对强弱就从'超跌'变成'利空', "
                  "对应 knife_tiers 的刀口剔除(大盘稳而个股独跌 ≥4pp 不参与)。",
    },
    {
        "key": "regime",
        "idea": "市场状态与状态转换",
        "question": "同一种做法, 在当前环境下为什么表现不同?",
        "vars": ["regime.trade_ok", "panic", "breadth", "mkt_pct"],
        "verdict": "adopted",
        "evidence": "风控=广度≥25% 且 等权指数≥MA20; 恐慌熔断(高波动+20日动量为负)空仓; "
                    "恐慌日超配(mkt_pct -2.5~-1.0% 仓×1.5, 173轮)与池深加仓(175轮)是同一命题的两面。",
        "refute": "普跌后的第一次反弹若在 3 日内跌回起点且宽度继续走低, 说明是'修复后再度转弱', "
                  "不是'状态转换', 应回到空仓而不是加仓。",
    },
    {
        "key": "event",
        "idea": "事件驱动",
        "question": "上榜/异常交易让市场知道了什么, 注意力还能持续多久?",
        "vars": ["lhb_list", "lhb_net_buy"],
        "verdict": "rejected",
        "evidence": "第188轮已把 2016 年以来 12.85 万条龙虎榜做成 62 个右侧变体, 全负; "
                    "第277轮从 dip 侧再验: 34103 个候选中仅 80 个(0.2%)当日上榜, 全是跌幅/振幅类, "
                    "次日 -1.20% vs 其余 +0.30%, 但能通过 dip 价格条件的只有 3 笔。"
                    "事件维度已被'跌幅 -3~-6%'天然挡在门外, 加门槛无增量; 龙虎榜只留作复盘。",
        "refute": "若某票因'涨幅偏离'上榜且次日仍能通过 dip 条件, 说明注意力事件与回调同时发生, "
                  "需要单独重估(当前样本为 0)。",
    },
    {
        "key": "mom",
        "idea": "动量与均值回归",
        "question": "近期的强弱会延续, 还是向参考水平靠拢?",
        "vars": ["mom3", "mom20", "mom60", "bias20"],
        "verdict": "adopted",
        "evidence": "同一段走势在不同时限上方向相反: 20 日动量 5~25%(中期趋势向上)与"
                    "T 日 -3~-6%(短期反转)同时成立, 这是 dip 的物理定义; "
                    "第234轮全样本: 距20日高点越远次日反弹越强(17/17 年同向)。",
        "refute": "参考水平(MA20)本身在下移, 或 60 日动量为负 —— 此时'回归'没有锚, "
                  "反弹只是下跌中继。",
    },
    {
        "key": "rank",
        "idea": "学习排序",
        "question": "同一天多个机会, 谁该排在前面?",
        "vars": ["score", "margin"],
        "verdict": "rejected",
        "evidence": "第255轮: 评分与收益相关 -0.018, 五档最高分档反而最差; 第231/235轮同结论。"
                    "评分只用于'够不够门槛'(筛子), 不用于'谁更好'(尺子); 单吊口径下排序仅决定"
                    "'今天做不做', 不决定'做哪只'。",
        "refute": "若某因子在样本外连续 3 年 RankIC>0.05 且分档单调, 才允许回到排序; "
                  "单年、单窗口的单调不算。",
    },
    {
        "key": "abstain",
        "idea": "条件决策与放弃交易",
        "question": "什么条件才值得做, 什么证据足以否决?",
        "vars": ["min_top1_score", "knife_tiers", "pool_n_tiers", "dip_*"],
        "verdict": "adopted",
        "evidence": "评分<1.0 不做; 刀口组(大盘稳/涨而个股独跌≥4pp)剔除; 池深<11 只不做; "
                    "高开>0.5% 且评分<1.6 降到 60% 仓 —— 都是'证据不足/证据反向'时的放弃规则。",
        "refute": "放弃规则本身也要被检验: 若被剔除组的后续收益显著高于保留组, 规则作废"
                  "(第255轮就是这样退掉了 254 轮的放宽)。",
    },
    {
        "key": "tail",
        "idea": "尾部风险与风险收益不对称",
        "question": "胜率高为什么还会亏钱? 一次大亏吞掉多少笔盈利?",
        "vars": ["max_dd", "盈亏比", "dnside20", "leverage"],
        "verdict": "adopted",
        "evidence": "单吊+复利把尾部放大: 最大回撤 -17.2%(1500日); 第170轮杠杆 1.25x 的边界、"
                    "第264轮仓位风险预算都是围绕尾部, 不是围绕胜率。",
        "refute": "若左尾继续变厚(dnside20 恶化)而波动率未升, 说明是个股特异性风险而非市场风险, "
                  "此时降杠杆无效, 只能降单票集中度(而单吊口径下等于不做)。",
    },
    {
        "key": "capital",
        "idea": "资金机会成本与组合管理",
        "question": "有限资金该给哪一笔? 继续持有可能错过什么?",
        "vars": ["alloc_frac_pct", "fallback_slot", "cash_yield"],
        "verdict": "adopted",
        "evidence": "第248轮资金调度、第250-252轮补位池、第241轮'补位是beta不是alpha'——"
                    "资金在'主策略/补位/现金'之间的每一次让渡都按整条账户路径比较, 不按单笔。",
        "refute": "若补位腿的边际收益低于它占用的资金成本(含错过的主策略机会), 补位应关闭; "
                  "241 轮已量化: 补位是 beta, 只能做保险, 不能做第二条腿。",
    },
    {
        "key": "validation",
        "idea": "统计验证与反事实比较",
        "question": "换一批可比样本还成立吗? 改做另一件事会怎样?",
        "vars": ["1500日", "全史", "分半", "bootstrap", "平台检验"],
        "verdict": "adopted",
        "evidence": "本库的通用纪律: 双窗口同向才算数(1500日+全史)、邻档平台而非单点、"
                    "样本外挖掘(239轮)、反事实对照(不做/换票/换时点)。第121轮参数冻结、"
                    "第234轮21个改法全负, 都是这套纪律的输出。",
        "refute": "只有一个窗口好、或只有单点好、或换个口径就翻转 —— 一律视为噪声, 不采纳。",
    },
]


def _f(x, nd: int = 2, dash: str = "-") -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return dash
    if math.isnan(v) or math.isinf(v):
        return dash
    return f"{v:.{nd}f}"


def card(row) -> dict:
    """生成一只候选的价格行为判读卡(纯展示, 不参与打分/仓位)。

    row: 至少含 close / low / swing_low / ud_vol20 / reject10 / accept10 / rng_pos20;
        有 close_adj 时按它还原复权价(缺省退回 close, 实盘当日两者近似相等)。
    返回的 falsify.price 是**即期反证价**(T 日最低): T+1 收盘跌破它且放量,
    "承接"这一判断就被证伪; structure_price 是更深一层的结构位(前波段低点)。
    """
    def g(key):
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return float("nan")

    close, low = g("close"), g("low")
    sw, ud = g("swing_low"), g("ud_vol20")
    rej, acc, pos = g("reject10"), g("accept10"), g("rng_pos20")
    rs = g("rs20")
    # 复权还原: swing_low 是复权价, 页面上要显示"明天能挂单的价位", 必须换算回未复权价。
    # k = 未复权/复权(该票 signal_date 当天的因子比), 缺 close_adj 时按 1 处理(实盘当日 k≈1)。
    ca = g("close_adj")
    if ca != ca:            # 无复权列(旧面板/单测)时退回未复权, k=1
        ca = close
    k = (close / ca) if ca > 0 else 1.0
    sw_raw = sw * k

    sw_ok = (sw == sw and sw > 0)
    dist_sw = (ca / sw - 1) * 100 if (sw_ok and ca == ca) else float("nan")
    if sw_ok:
        structure = (f"前波段低点 {_f(sw_raw)}（现价{'高' if dist_sw >= 0 else '低'} "
                     f"{_f(abs(dist_sw), 1)}%）")
    else:
        structure = "前波段低点不可得（上市不足 20 日或数据缺口）"

    if ud == ud:
        if ud >= 1.2:
            effort = f"涨日量/跌日量 {_f(ud)}（需求占优）"
        elif ud >= 1.0:
            effort = f"涨日量/跌日量 {_f(ud)}（弱平衡）"
        else:
            effort = f"涨日量/跌日量 {_f(ud)}（跌日更放量，供给占优）"
    else:
        effort = "涨跌量比不可得"

    if rej == rej and acc == acc:
        auction = f"近10日冲高回落 {int(rej)} 次 / 收上前高 {int(acc)} 次"
        if rej >= 2 and rej > acc:
            auction += "（上方拒绝为主）"
        elif acc >= 2 and acc > rej:
            auction += "（突破被接受）"
    else:
        auction = "接受/拒绝计数不可得"

    retain = f"收盘在 20 日区间 {_f(pos * 100, 0)}% 处" if pos == pos else "区间位置不可得"

    if rs == rs:
        relative = (f"20日相对强弱 {_f(rs, 1)}pp（"
                    + ("强于" if rs >= 0 else "弱于") + "市场中位）")
    else:
        relative = "相对强弱不可得"

    fp = low if low == low else float("nan")
    if fp == fp and sw_ok:
        falsify = (f"T+1 收盘跌破 {_f(fp)}（T 日最低）且放量 → 承接失败, 回调判断作废; "
                   f"结构位 {_f(sw_raw)}")
    elif fp == fp:
        falsify = f"T+1 收盘跌破 {_f(fp)}（T 日最低）且放量 → 承接失败, 回调判断作废"
    else:
        falsify = "反证价不可得（T 日最低缺失）"

    return {
        "structure": structure,
        "effort": effort,
        "auction": auction,
        "retain": retain,
        "relative": relative,
        "falsify": falsify,
        "falsify_price": round(fp, 2) if fp == fp else None,
        "structure_price": round(sw_raw, 2) if sw_ok else None,
        "ud_vol20": round(ud, 2) if ud == ud else None,
        "reject10": int(rej) if rej == rej else None,
        "accept10": int(acc) if acc == acc else None,
        "rng_pos20": round(pos, 3) if pos == pos else None,
        "rs20": round(rs, 2) if rs == rs else None,
    }
