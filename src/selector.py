# -*- coding: utf-8 -*-
"""选股条件与评分模块(多信号模式)。

执行口径: T日收盘后出观察池 -> T+1开盘竞价按开盘价直接买入(第九十二轮起不设缺口门槛)
          -> T+2开盘竞价卖出(开盘深跌未跌停则改当日收盘卖出)。
通过 config.yaml 的 selection.mode 切换信号模式:

  dip       趋势内缩量回调 + 次日深低开竞价承接(主力模式):
            T日选"中期趋势向上个股的缩量阴线回调"为观察池,
            T+1集合竞价直接按开盘价买入(不按缺口挑单; 停牌/一字涨停买不到除外)。
  momentum  隔夜动量(备用): 温和放量上涨+均线多头, 博次日惯性。

通用硬过滤: 非ST、非停牌、主板+创业板、价格区间、成交额下限、换手区间、上市满N日。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import board_of, load_config
from .price_action import card as pa_card

# 策略中文名(多策略合并池的展示标签: daily_run/site/回测成交记录共用同一套命名)
STRATEGY_CN = {
    "dip": "主力·趋势缩量回调",
    "momentum": "隔夜动量",
    "reversal": "超跌反转",
    "squeeze": "低波缩量横盘",
    "pullback": "趋势回踩5日线",
    "limitup": "涨停深低开承接",
    "spike": "放量突破承接",
    "oversold": "深跌阳线反转",
    "trend": "上升趋势突破",
    "vcp": "波动收缩贴新高",
}


# ----------------------------------------------------------------------
def build_indicators(panel: pd.DataFrame) -> pd.DataFrame:
    """在长表上向量化计算前复权价格与全部技术指标(仅用截至当日数据, 无未来函数)。

    前置: panel为日期主序(fetch_panel/逐日csv拼接均满足)。groupby保组内相对序,
    每票组内即时间序, 故无需全表sort_values——2026-10-24第四十二轮去掉该排序:
    2500日面板全表排序复制~2GB, 是长窗口OOM主因之一; 逐日内源数据已按代码序,
    去排序后逐日帧行序与原先完全一致, 指标零漂移。
    """
    # 数据卫生(2026-10-24): 上市首日行 pre_close=0, 数据源的pct为脏值(实测+7199%)。
    # 置NaN使其在选股区间过滤与风控等权均值(mean跳过NaN)中被显式排除,
    # 不再依赖 bars>=21 过滤的隐性防护; 次日起pct由close_adj正常衔接。
    if "pre_close" in panel.columns:
        panel.loc[panel["pre_close"] <= 0, "pct"] = np.nan
    # float32面板(长窗口回测)下新增指标列同步float32: pandas3的rolling/shift/
    # pct_change对float32输入仍返回float64, 25个新列在2500日(1477万行)上若保持
    # float64累计~2.1GB, 是长窗口OOM主因之三。float64面板(实盘daily_run)路径
    # 逐字节不变。与prepare_context尾部_downcast_float等价, 只是提前到逐列赋值时。
    f32 = panel["close"].dtype == np.float32

    def put(name: str, s: pd.Series, dt: str | None = None) -> None:
        panel[name] = s.astype(dt or "float32", copy=False) if f32 else s

    g = panel.groupby("ts_code", sort=False)

    # IVOL20(第六十七轮文献因子): 个股日收益对市场等权日收益的20日残差标准差(市场调整模型)。
    # 机制: 陆蓉/王麒《经济学(季刊)》2025——机构主导隔夜(压高低分歧票->低开), 散户主导日内
    # (推高->高走), 高特质波动票的深低开承接修复更强。停牌日残差置NaN(rolling跳过)。
    _mkt = panel.loc[panel["is_paused"] == 0].groupby("trade_date")["pct"].mean()
    put("mkt_pct", panel["trade_date"].map(_mkt))
    put("resid_pct", np.where(panel["is_paused"] == 1, np.nan,
                              panel["pct"] - panel["mkt_pct"]))
    put("ivol20", g["resid_pct"].transform(lambda s: s.rolling(20, min_periods=15).std()))

    # 复权因子跳变修正(第一百五十二轮): 少数标的的 factor 会出现与当日涨跌幅严重不符的
    # 跳变 —— 例: 600610 在 2026-10-23 因子 5.146 -> 51.46(x10), 当日仅涨 0.73%。
    # 真实送转是"因子 x2 / 价格腰斩", 两者方向相反、幅度相抵; 这种"因子暴涨而股价不动"
    # 是数据源录入错误, 会让 close_adj 出现 10 倍断点, 进而污染 ma5/10/20、mom20、dist_ma5、
    # ivol 全部跨期指标(实测 600610 的 mom20 被算成 +806%, 直接排到候选池第 1 名)。
    # 处理: 用"前一日因子 x 当日真实涨跌幅"回推该日应有的因子, 并把修正系数累积到其后所有行。
    # 只对检测出跳变的标的做循环, 全市场 5000 只里通常只有几十只, 不拖慢指标构建。
    _gp = panel.groupby("ts_code", sort=False, observed=True)
    _f_prev = _gp["factor"].shift(1)
    _f_chg = panel["factor"] / _f_prev - 1
    _p_chg = panel["close"] / panel["pre_close"] - 1
    _bad = (_f_prev.notna() & (_f_chg.abs() > 0.35) & ((_f_chg - _p_chg).abs() > 0.5))
    if bool(_bad.any()):
        for _code in panel.loc[_bad, "ts_code"].unique():
            _idx = panel.index[panel["ts_code"] == _code]
            _f0 = panel.loc[_idx, "factor"].to_numpy(dtype=float).copy()
            _c = panel.loc[_idx, "close"].to_numpy(dtype=float).copy()
            _pc = panel.loc[_idx, "pre_close"].to_numpy(dtype=float).copy()
            _out = _f0.copy()
            _adj, _hit = 1.0, False
            for _i in range(1, len(_f0)):
                _fr = _f0[_i] / _f0[_i - 1] - 1 if _f0[_i - 1] else 0.0
                _cr = _c[_i] / _pc[_i] - 1 if _pc[_i] else 0.0
                if abs(_fr) > 0.35 and abs(_fr - _cr) > 0.5:
                    # 检测必须用**原始**因子: 修正后的序列已经连续, 再用它当基准会把系数
                    # 反复乘上去, factor 指数级衰减到 0(第一次实现踩过这个坑)。
                    _adj *= (_f0[_i - 1] * (1 + _cr)) / _f0[_i]
                    _hit = True
                _out[_i] = _f0[_i] * _adj
            if _hit:
                panel.loc[_idx, "factor"] = _out.astype(panel["factor"].dtype)
        g = panel.groupby("ts_code", sort=False)   # 修正后重建, 否则 flast 仍取旧值

    flast = g["factor"].transform("last")
    k = panel["factor"] / flast.replace(0, np.nan)
    panel["close_adj"] = panel["close"] * k
    panel["open_adj"] = panel["open"] * k

    ca = g["close_adj"]
    put("ma5", ca.transform(lambda s: s.rolling(5).mean()))
    put("ma10", ca.transform(lambda s: s.rolling(10).mean()))
    put("ma20", ca.transform(lambda s: s.rolling(20).mean()))
    put("ma5_prev", g["ma5"].transform(lambda s: s.shift(1)))
    put("ma20_prev", g["ma20"].transform(lambda s: s.shift(1)))
    put("vol_ma5_prev", g["vol"].transform(lambda s: s.shift(1).rolling(5).mean()))
    panel["vol_ratio"] = panel["vol"] / panel["vol_ma5_prev"]
    put("mom3", ca.transform(lambda s: s.pct_change(3)) * 100)
    put("mom5", ca.transform(lambda s: s.pct_change(5)) * 100)   # 第二百九十九轮: 5日动量(优先条件用)
    put("vol20", g["pct"].transform(lambda s: s.rolling(20).std()))   # 第三百一十九轮: 20日收益波动率(优先条件用)
    put("mom20", ca.transform(lambda s: s.pct_change(20)) * 100)
    put("mom60", ca.transform(lambda s: s.pct_change(60)) * 100)   # 中期动量(第一百五十四轮)
    panel["bias20"] = (panel["close_adj"] / panel["ma20"] - 1) * 100
    put("bars", g.cumcount() + 1, "int32" if f32 else None)
    panel["above_ma20"] = panel["close_adj"] > panel["ma20"]
    # T日微观结构因子(均仅用截至T日数据):
    put("prev_close_adj", g["close_adj"].transform(lambda s: s.shift(1)))
    # 第一百一十七轮修正: 分母由 prev_close_adj(复权) 改为 pre_close(未复权当日口径)。
    # 原写法分子(high/low/open/close)是未复权、分母是相对 flast 的前复权价 —— 口径混用。
    # prev_close_adj = close_adj.shift(1) 会被"未来除权"整体缩放, 导致同一历史日期在
    # 不同复权基准下面板下算出不同的 amp_pct/low_tail(回测用窗口末日 factor, 实盘用当日 factor,
    # 两边不等价)。pre_close 是交易所除权调整后的昨收, 除权日亦正确, 且与分子同口径 —— 免疫 flast。
    _pc = panel["pre_close"].replace(0, np.nan)
    panel["amp_pct"] = (panel["high"] - panel["low"]) / _pc * 100                        # 当日振幅%
    # 第二百五十四轮: 20 日均振幅 —— "这笔的弹性刻度"。
    #   495 笔按此四分档: Q1 0.69% / Q2 1.00% / Q3 1.82% / Q4 2.09%(去掉 2020-2021 仍单调),
    #   高波组风险调整后同样更好(avg/sd 0.22 -> 0.44)。与现有评分相关仅 0.37, 有增量。
    #   机制: dip 买的是"被砸之后", 弹性由这只票平时的波动幅度决定, 而不是由评分(z 分)决定。
    #   默认权重 0 = 不参与, 面板加一列 float32(11.7M 行约 47MB)。
    put("amp20", g["amp_pct"].transform(lambda s: s.rolling(20, min_periods=15).mean()))
    hl_rng = (panel["high"] - panel["low"]).replace(0, np.nan)
    panel["close_pos"] = ((panel["close"] - panel["low"]) / hl_rng).fillna(0.5)          # 收盘在当日区间位置(0=最低1=最高)
    del hl_rng
    body_low = panel[["open", "close"]].min(axis=1)
    panel["low_tail"] = (body_low - panel["low"]) / _pc * 100                            # 下影线长度%
    del body_low
    # VWAP 偏离(第一百七十二轮): 当日成交均价 = 成交额/成交量。
    #   数据源 fields='all' 有 avg_price, 但面板缓存只存 16 列没有它; 实测 amount/vol
    #   与 avg_price 逐位一致(1812492376.93/150481965 = 12.0446), 故从已缓存字段反推,
    #   无需重拉历史。与 close_pos 的区别: close_pos 用最高最低(极值), vwap_dev 用成交量
    #   加权均价 —— 后者才是"全体成交者的成本线", 收盘在其下方=尾盘仍在出货。
    #   研究结论(第172轮): 26 个因子里极差最大(0.52pp), 但 2024-09 之前为负、之后转正,
    #   属时段依赖, 故只作可选门槛(selection.dip_vwap_dev_max), 默认不启用。
    _vwap = panel["amount"] / panel["vol"].replace(0, np.nan)
    _dev = panel["close"] / _vwap.replace(0, np.nan) - 1
    # 数据卫生: 个别标的的 amount 与 vol 单位不一致(如 vol 记"手"), 会让均价差 100 倍、
    # 偏离度算成 -99%。收盘价相对当日均价偏离超过 60% 在正常交易中不可能出现(涨跌停
    # 也就 ±20%), 一律置 NaN 而不是留成极端值 —— 门槛是"偏离越小越好", 负得离谱的
    # 脏值会被当成"最好的票"保留下来, 这是必须堵的方向。
    put("vwap_dev", _dev.where(_dev.abs() <= 0.6) * 100)
    del _vwap, _dev, _pc
    # 扩展微观结构特征(均仅用截至T日数据, 供可选条件/因子使用):
    put("prev_pct", g["pct"].transform(lambda s: s.shift(1)))                             # T-1日涨幅%
    panel["down2"] = ((panel["pct"] < 0) & (panel["prev_pct"] < 0)).astype("int8")        # 连续两日阴线
    panel["dist_ma5"] = (panel["close_adj"] / panel["ma5"] - 1) * 100                     # 收盘相对5日线距离%
    # 第一百一十七轮修正: 距20日最低改用复权 low 计算。原写法用未复权 low 的20日滚动最低,
    # 20日窗口内若发生除权, min 取到除权前的高价, 除权后的现价被算成"低于20日最低"(负值),
    # 会被 dip_dist_low20_min=6.0 错误剔除。改后同票同 k 约掉, 对 flast 完全免疫。
    _low_adj = panel["low"] * k
    if f32:
        _low_adj = _low_adj.astype("float32", copy=False)
    dl = _low_adj.groupby(panel["ts_code"], sort=False).transform(lambda s: s.rolling(20).min())
    panel["dist_low20"] = (_low_adj / dl - 1) * 100   # 距20日最低%
    del dl, _low_adj
    # 距20日最高%(第一百三十二轮, 供 trend 模式判断突破): 与 dist_low20 对称, 但取**前20日**
    # 最高价(先 shift(1) 再 rolling), 即"不含当日"的历史高点 —— 否则当日 high 必然等于区间最高,
    # dist_high20 永远 <= 0 且无法区分"创新高"与"在前高下方盘整"。复权口径, 对 flast 免疫。
    # 语义: >0 = 收盘创20日新高; -1 = 距前高 1%; 越负 = 离突破越远。
    _high_adj = panel["high"] * k
    if f32:
        _high_adj = _high_adj.astype("float32", copy=False)
    dh = _high_adj.groupby(panel["ts_code"], sort=False).transform(
        lambda s: s.shift(1).rolling(20).max())
    panel["dist_high20"] = (panel["close_adj"] / dh - 1) * 100
    del dh, _high_adj
    put("prev_low", g["low"].transform(lambda s: s.shift(1)))                             # T-1日最低价
    panel["below_prev_low"] = (panel["low"] < panel["prev_low"]).astype("int8")           # T日盘中破前日低
    panel["hold_prev_low"] = (panel["close"] > panel["prev_low"]).astype("int8")          # T日收盘守住前日低
    # 换手降温(第一百一十三轮扩展因子): 近3日均换手 / 近20日均换手, <1 = 筹码活跃度持续下降
    # 机制: vol_ratio 只对比"前5日均量"(单日缩量), 无法区分"回调全过程持续降温"与"单日假缩量 +
    #       前一日放量"。换手率是自由流通口径, 不受除权影响, 3/20 比能刻画抛压是否在衰减。
    put("to_ma3", g["turnover_rate"].transform(lambda s: s.rolling(3).mean()))
    put("to_ma20", g["turnover_rate"].transform(lambda s: s.rolling(20).mean()))
    panel["turnover_cool"] = panel["to_ma3"] / panel["to_ma20"].replace(0, np.nan)

    # ------------------------------------------------------------------
    # 第一百八十四轮: 全网文献复现用的横截面因子。
    # 本段**只加列, 不参与任何默认逻辑** —— 现有每条取数路径逐字节不变, 是否启用由
    # satellite.sort_by / 可选门槛决定(默认全关)。四个因子的文献口径:
    #   max20    Bali/Cakici/Whitelaw(2011) MAX 彩票效应; A股小盘显著为负(低 MAX 更优)
    #   imax20   中国市场 MAX 被 IVOL 吸收, 用超额收益的 MAX(IMAX)才有增量(2025 文献)
    #   on_abs10 华安金工《昼夜分离》: |隔夜跳空| 大者次月负 alpha, 10 日窗口最优
    #   ctc20    价量相关性(收盘价 vs 换手率); 低 CTC 次月收益更优, RankIC≈-0.07
    # 全部仍只用到 T 日及之前的数据(rolling 不含未来), 无前视。
    put("max20", g["pct"].transform(lambda s: s.rolling(20, min_periods=15).max()))
    put("imax20", g["resid_pct"].transform(lambda s: s.rolling(20, min_periods=15).max()))
    # 隔夜跳空 = 开盘/昨收-1; 用户口径的"跳空"含除权日, 故用 pre_close(交易所除权调整后价)。
    _gap = (panel["open"] / panel["pre_close"].replace(0, np.nan) - 1) * 100
    put("on_abs10", _gap.groupby(panel["ts_code"], sort=False).transform(
        lambda s: s.abs().rolling(10, min_periods=8).mean()))
    del _gap
    # CTC: 用矩公式手算 rolling 相关, 比 groupby.rolling.corr 快一个量级(后者 python 级双列窗口)。
    # 中间量用 float32: 5 个 float64 中间 Series 在 1500 日面板(836 万行)上峰值多占 335MB,
    # GitHub runner 只有 7G, 而相关系数保留 2 位小数, float32 足够。
    _code = panel["ts_code"]
    _x = panel["close_adj"].astype("float32")
    _y = panel["turnover_rate"].astype("float32")
    _n = 20

    def _rmean(s):
        return s.groupby(_code, sort=False).transform(
            lambda t: t.rolling(_n, min_periods=15).mean())

    _mx, _my = _rmean(_x), _rmean(_y)
    _mxy, _mxx, _myy = _rmean(_x * _y), _rmean(_x * _x), _rmean(_y * _y)
    _vx = (_mxx - _mx * _mx).clip(lower=0)
    _vy = (_myy - _my * _my).clip(lower=0)
    _cov = _mxy - _mx * _my
    _den = np.sqrt(_vx * _vy)
    put("ctc20", (_cov / _den.replace(0, np.nan)).clip(-1, 1))
    del _x, _y, _mx, _my, _mxy, _mxx, _myy, _vx, _vy, _cov, _den

    # ------------------------------------------------------------------
    # 第二百七十七轮: 价格行为判读层 —— 《价格行为的思想与知识》十四条的变量化。
    # 与 184 轮四因子同一纪律: **只加列**; 是否成为门槛由 selection.dip_* 决定(默认 None=不启用),
    # 是否出现在页面上由 picks[*].pa 决定, 都不参与评分(255 轮: 评分是筛子, 不是尺子)。
    #   swing_low  前波段低点 = T-20..T-3 的最低复权价(不含 T-2/T-1/T 三日), 即"结构位"。
    #              单根 K 线的含义取决于它在整段走势里的位置(道氏/Brooks): T 日盘中跌破它,
    #              "趋势内回调"就变成"结构破位", 同一个 -4% 阴线是两件事。
    #   ud_vol20   20 日上涨日成交量 / 下跌日成交量(威科夫"努力—结果")。<1 = 跌日放量、涨日缩量,
    #              供给占优(派发); >1 = 涨日放量、跌日缩量, 需求占优(收集)。
    #   reject10   近 10 日"冲高回落"次数: 盘中创 20 日新高但收盘回到前高之下(拍卖理论"拒绝")。
    #   accept10   近 10 日"收盘站上前 20 日高"次数(拍卖理论"接受")。
    #   rng_pos20  收盘在 20 日区间的位置(0=区间最低, 1=最高) —— "推进保留了多少"。
    #   rs20       20 日收益 - 当日全市场中位(横截面相对强弱)。
    # 六列均只用到 T 日及之前数据; 复权口径, 对 flast 免疫。
    # 内存: float32 x6, 2500 日面板(约 1400 万行)约 +340MB, 与 184 轮同量级。
    _la = panel["low"] * k
    _ha = panel["high"] * k
    if f32:
        _la = _la.astype("float32", copy=False)
        _ha = _ha.astype("float32", copy=False)
    _gpa = _la.groupby(_code, sort=False)
    put("swing_low", _gpa.transform(lambda s: s.shift(3).rolling(18, min_periods=12).min()))
    _lo20 = _gpa.transform(lambda s: s.rolling(20, min_periods=15).min())
    _hi20 = _ha.groupby(_code, sort=False).transform(
        lambda s: s.rolling(20, min_periods=15).max())
    put("rng_pos20", ((panel["close_adj"] - _lo20)
                      / (_hi20 - _lo20).replace(0, np.nan)).clip(0, 1))
    _up_v = panel["vol"].where(panel["pct"] > 0, 0.0)
    _dn_v = panel["vol"].where(panel["pct"] < 0, 0.0)
    _up20 = _up_v.groupby(_code, sort=False).transform(
        lambda s: s.rolling(20, min_periods=15).sum())
    _dn20 = _dn_v.groupby(_code, sort=False).transform(
        lambda s: s.rolling(20, min_periods=15).sum())
    put("ud_vol20", (_up20 / _dn20.replace(0, np.nan)).clip(0, 10))
    # 前 20 日高(先 shift 再 rolling): 与 dist_high20 同口径, 避免"当日 high 必然等于区间最高"。
    # 注意分子必须用**复权** high/close: _ph 是复权口径, 拿未复权价比, 除权票会被误判成
    # "创新高/回落"(实测 34103 个候选: 口径混用时 reject10≥2 有 5004 个, 修正后 3389 个)。
    _ph = _ha.groupby(_code, sort=False).transform(
        lambda s: s.shift(1).rolling(20, min_periods=15).max())
    _rej = ((_ha > _ph) & (panel["close_adj"] < _ph)).astype("float32")
    _acc = (panel["close_adj"] > _ph).astype("float32")
    put("reject10", _rej.groupby(_code, sort=False).transform(
        lambda s: s.rolling(10, min_periods=6).sum()))
    put("accept10", _acc.groupby(_code, sort=False).transform(
        lambda s: s.rolling(10, min_periods=6).sum()))
    # 相对强弱(横截面): 20 日收益 - 当日全市场中位。第277轮实测 Q1 最弱档 +0.562% →
    # Q5 最强档 +0.111% —— 做 2 日反弹时"弱的更弹", 故只作判读卡观察, 不设"只买强票"门槛。
    put("rs20", panel["mom20"] - panel["mom20"].groupby(
        panel["trade_date"], sort=False).transform("median"))
    del _la, _ha, _gpa, _lo20, _hi20, _up_v, _dn_v, _up20, _dn20, _ph, _rej, _acc
    return panel


def split_by_date(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """按trade_date切分为逐日帧。

    日期主序面板(所有调用方均为fetch_panel式逐日拼接)下日期块必然连续,
    用位置切片出CoW视图(近零拷贝, 第四十二轮: 原groupby全量复制2500日~2GB,
    OOM主因之二); 块不连续时回退groupby复制保正确性。
    """
    d = panel["trade_date"].to_numpy()
    if len(d):
        bounds = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        if len(bounds) == panel["trade_date"].nunique():   # 日期块连续
            edges = np.r_[bounds, len(d)]
            return {str(d[i]): panel.iloc[i:j] for i, j in zip(edges[:-1], edges[1:])}
    return {str(v): sub for v, sub in panel.groupby("trade_date", sort=True)}


# ----------------------------------------------------------------------
def regime_base(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """大盘风控基础序列(与风控参数无关, 可复用): 市场宽度 + 全市场等权指数。"""
    # 先裁列再过滤(第四十二轮内存优化): 全列过滤副本2500日~2GB, 裁到7列后~0.6GB
    cols = ["trade_date", "ts_code", "is_paused", "is_st", "bars", "above_ma20", "pct"]
    uni = panel.loc[(panel["is_paused"] == 0) & (panel["is_st"] == 0)
                    & (panel["bars"] >= 21), cols]
    uni = uni[uni["ts_code"].map(lambda c: board_of(c) in cfg["universe"]["boards"])]
    reg = uni.groupby("trade_date").agg(
        breadth=("above_ma20", "mean"), mkt_pct=("pct", "mean")
    )
    reg = reg.sort_index()
    reg["mkt_idx"] = (1 + reg["mkt_pct"] / 100).cumprod()
    return reg


def apply_regime(reg_base: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """按风控参数在基础序列上生成 trade_ok / soft_ok(均仅用截至当日数据, 无未来函数)。"""
    reg = reg_base.copy()
    reg["mkt_ma"] = reg["mkt_idx"].rolling(cfg["regime"].get("market_ma", 20)).mean()
    ok = True
    breadth_ok = pd.Series(True, index=reg.index)
    trend_ok = pd.Series(True, index=reg.index)
    panic = pd.Series(False, index=reg.index)
    if cfg["regime"].get("enabled", True):
        breadth_ok = reg["breadth"] >= cfg["regime"].get("breadth_min", 0.35)
        trend_ok = reg["mkt_idx"] >= reg["mkt_ma"]
        # mode: and=双条件均通过才交易(默认, 保守); or=任一通过即交易(宽松, 增加交易天数)
        if cfg["regime"].get("mode", "and") == "or":
            ok = breadth_ok | trend_ok
        else:
            ok = breadth_ok & trend_ok
        # 恐慌型波动熔断(2026-10-23定稿, 十年3372日信号扫描+走前验证):
        # 仅当 高波动(等权日收益20日std>vol_max) 且 市场20日动量为负 时空仓 ——
        # "暴跌中带高波动"=恐慌深水区, dip承接是接飞刀; "暴涨型高波动"(如2024-10
        # 924行情初期)是趋势启动, 保留参与。被剔除29笔全部位于2015股灾/2016熔断/
        # 2018/2020-03/2022/2026-03恐慌期, 均值-1.72%/胜率41%;
        # h1(前半)-0.488%→+0.104%, h2(后半)+0.702%→+1.092%/胜率56.5%, 双段一致
        vol_max = cfg["regime"].get("vol_max")
        if vol_max:
            m20 = reg["mkt_idx"] / reg["mkt_idx"].shift(20) - 1
            panic = (reg["mkt_pct"].rolling(20).std() > vol_max) \
                    & (m20 < cfg["regime"].get("vol_mkt_ret_min", 0.0))
            ok = ok & ~panic
        # 第二百二十六轮: 低波动空仓 —— 与 vol_max 严格对称的另一端(默认不启用=旧口径不变)。
        # 全史 3.4 万笔低开样本按市场20日波动五分档: Q1低波 单笔 -0.005%/胜率45.0%,
        # Q2 +0.118%, Q3 +0.327%, Q4 +0.064%, Q5高波 +1.370%/胜率61.4% —— 相差 1.37pp。
        # 逐年印证: 2023(波动0.833)单笔-0.002%、2024(1.533)-0.310%、2026(1.175)-0.286%,
        # 而 2015(2.111)+1.505%。即"低波动期做这套低开修复等于白做", 这也是近三年收益
        # 从 190% 回落到 74% 的主因, 不是策略失效而是波动环境不在。
        vol_min = cfg["regime"].get("vol_min")
        if vol_min:
            ok = ok & ~(reg["mkt_pct"].rolling(20).std() < float(vol_min))
    reg["trade_ok"] = ok
    # panic 标记: 供回测引擎区分"恐慌日"(不计入连续风控天数, 防止被超限参与机制绕过)
    reg["panic"] = panic
    # 分档参与(第一百一十三轮新增, 默认关闭): 指数跌破MA20 但"市场宽度尚可 且 非恐慌"的日子,
    # 说明是权重拖累/温和调整而非全面普跌, 全额空仓过于粗暴 —— 允许降档参与(soft_trend_frac)。
    # 宽度也破位的日子(真普跌)仍严格空仓, 恐慌熔断日同样不参与。
    soft_frac = float(cfg["regime"].get("soft_trend_frac", 0.0) or 0.0)
    if soft_frac > 0:
        reg["soft_ok"] = (~trend_ok) & breadth_ok & (~panic) & reg["mkt_ma"].notna()
    else:
        reg["soft_ok"] = False
    return reg


def regime_series(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """大盘风控指标: 市场宽度(站上MA20占比) + 全市场等权指数(相对其MA)。"""
    return apply_regime(regime_base(panel, cfg), cfg)


# ----------------------------------------------------------------------
def _zs(s: pd.Series) -> pd.Series:
    std = s.std()
    if not std or np.isnan(std):
        return s * 0
    return ((s - s.mean()) / std).clip(-3, 3)


def _select_one(
    date: str,
    day_df: pd.DataFrame,
    cfg: dict,
    names: dict[str, str] | None = None,
    top_n: int | None = None,
    name_filter: bool = True,
) -> tuple[list[dict], dict]:
    """单一信号模式的过滤+评分(多策略补位的原子实现)。

    name_filter=False 时只把 names 当展示用名称, 不参与过滤 —— 回测专用:
    stock_names() 是"今天"的名单, 用它过滤历史行等于提前知道谁会 ST/退市。
    """
    uni_cfg, sel_cfg = cfg["universe"], cfg["selection"]
    top_n = top_n or sel_cfg["top_n"]
    mode = sel_cfg.get("mode", "momentum")

    # 可选: 仅在指定星期几出池(0=周一...4=周五; 缺省=全部)
    _wd = sel_cfg.get("buy_weekdays")
    if _wd is not None:
        if pd.Timestamp(date).dayofweek not in set(int(x) for x in _wd):
            return [], {"universe": 0, "mode": mode, "weekday_skip": 1}

    df = day_df.copy()
    df["board"] = df["ts_code"].map(board_of)
    stats = {"universe": int(len(df)), "mode": mode}

    # ---- 通用基础过滤(横截面字段) ----
    df = df[(df["is_paused"] == 0) & (df["is_st"] == 0)]
    df = df[df["board"].isin(uni_cfg["boards"])]
    stats["non_st_board"] = int(len(df))

    # 风险股名称双保险(2026-10-24): 名称含"ST"(涵盖*ST/S*ST)或含"退"(退市整理期标识)一律排除。
    # 实测20261023: is_st字段已覆盖全部198只ST与1只退市整理期票, 无漏网; 此兜底防数据源
    # is_st字段将来口径变化(如退市整理期摘牌ST标记)。字段过滤为主, 名称为兜底
    if names and name_filter:
        _nm = df["ts_code"].map(lambda c: str(names.get(c, "")))
        df = df[~(_nm.str.contains("ST", case=False, na=False) | _nm.str.contains("退", na=False))]

    df = df[df["close"].between(uni_cfg["price_min"], uni_cfg["price_max"])]
    df = df[df["amount"] >= uni_cfg["amount_min_yi"] * 1e8]
    if uni_cfg.get("amount_max_yi"):                 # 可选: 成交额上限(剔除过热巨量票)
        df = df[df["amount"] <= uni_cfg["amount_max_yi"] * 1e8]
    df = df[df["turnover_rate"] >= uni_cfg["turnover_min"]]
    # 流通市值门槛(第一百二十九轮新增条件维度, 默认不启用):
    #   turnover_rate = 成交额/流通市值*100 是交易所恒等式, 故流通市值(亿) = amount/turnover_rate/1e6,
    #   可从已缓存两列精确反推, 无需外部数据。**仅在启用时按当日切片临时计算**,
    #   不写回面板列 —— 4201 日全史多一列 float64 会多吃 120MB, 逼近 8G 上限。
    _mv_lo, _mv_hi = uni_cfg.get("circ_mv_min"), uni_cfg.get("circ_mv_max")
    if _mv_lo or _mv_hi:
        _tr = df["turnover_rate"].astype("float64").replace(0, np.nan)
        _mv = df["amount"].astype("float64") / _tr / 1e6
        if _mv_lo:
            df = df[_mv >= float(_mv_lo)]
        if _mv_hi:
            df = df[_mv <= float(_mv_hi)]
    # 振幅下限(第二百三十四轮): 全样本 817 万低开样本上 amp 与次日收益单调 +0.919,
    #   最小档 -0.001% vs 最大档 +0.197%, 13/17 年同向。默认不启用。
    _amp_lo = uni_cfg.get("amp_min")
    if _amp_lo and "amp_pct" in df.columns:
        df = df[df["amp_pct"] >= float(_amp_lo)]
    stats["liquidity"] = int(len(df))

    df = df[df["bars"] >= uni_cfg["listed_min_bars"]]

    # ---- 各模式量价条件与评分 ----
    if mode == "dip":
        # 趋势内缩量回调: T日选出观察池; T+1集合竞价按开盘价直接买入(无缺口门槛)
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg["dip_pct_min"], sel_cfg["dip_pct_max"])]
        df = df[df["close"] < df["open"]]                   # 阴线回调
        df = df[df["close"] > df["low_limit"]]              # 收盘未跌停
        df = df[df["low"] < df["high"]]                     # 非一字
        df = df[df["vol_ratio"] <= sel_cfg["dip_vol_ratio_max"]]  # 缩量回调(非放量出货)
        if sel_cfg.get("dip_vol_ratio_min") is not None:  # 可选: 量比下限(过度缩量=无承接动能)
            df = df[df["vol_ratio"] >= sel_cfg["dip_vol_ratio_min"]]
        stats["price_action"] = int(len(df))

        trend = (
            (df["mom20"] >= sel_cfg["dip_mom20_min"])
            & (df["mom20"] <= sel_cfg["dip_mom20_max"])     # 有前期趋势但非高位加速
            & (df["bias20"] <= sel_cfg["bias20_max"])       # 乖离不过热
        )
        # 可选微观结构过滤(均通过 config.selection 配置, 未配置即不启用):
        if sel_cfg.get("dip_bias20_min") is not None:       # 乖离下限: 负乖离过深=趋势已崩坏
            trend &= df["bias20"] >= sel_cfg["dip_bias20_min"]
        if sel_cfg.get("dip_mom3_min") is not None:         # 3日动量下限: 短期跌太狠=崩坏中继
            trend &= df["mom3"] >= sel_cfg["dip_mom3_min"]
        if sel_cfg.get("dip_amp_max") is not None:          # T日振幅上限: 振幅过大=分歧过巨
            trend &= df["amp_pct"] <= sel_cfg["dip_amp_max"]
        if sel_cfg.get("dip_close_pos_max") is not None:    # 收盘位置上限: 阴线收太高=尾盘仍在出货
            trend &= df["close_pos"] <= sel_cfg["dip_close_pos_max"]
        if sel_cfg.get("dip_vwap_dev_max") is not None:     # 收盘相对成交均价上限(第一百七十二轮, 默认不启用)
            trend &= df["vwap_dev"] <= sel_cfg["dip_vwap_dev_max"]
        if sel_cfg.get("dip_low_tail_min") is not None:     # 下影线下限: 盘中已有恐慌承接
            trend &= df["low_tail"] >= sel_cfg["dip_low_tail_min"]
        if sel_cfg.get("dip_prev_pct_min") is not None:     # T-1日涨幅下限(排除前日已大跌)
            trend &= df["prev_pct"] >= sel_cfg["dip_prev_pct_min"]
        if sel_cfg.get("dip_prev_pct_max") is not None:     # T-1日涨幅上限(排除前日大涨后回调)
            trend &= df["prev_pct"] <= sel_cfg["dip_prev_pct_max"]
        if sel_cfg.get("dip_down2_max") is not None:        # 连阴天数上限(1=禁连阴票)
            trend &= df["down2"] <= sel_cfg["dip_down2_max"]
        if sel_cfg.get("dip_down2_min") is not None:        # 连阴天数下限(1=只要连阴票)
            trend &= df["down2"] >= sel_cfg["dip_down2_min"]
        if sel_cfg.get("dip_dist_low20_min") is not None:   # 距20日最低涨幅下限(排除已深跌票)
            trend &= df["dist_low20"] >= sel_cfg["dip_dist_low20_min"]
        if sel_cfg.get("dip_dist_low20_max") is not None:   # 距20日最低涨幅上限(第一百一十三轮新增):
                                                            # 排除"已从底部大幅拉起"的高位票——回调只是高位派发,
                                                            # 与低位启动后的首次回踩(弹性最大)本质不同
            trend &= df["dist_low20"] <= sel_cfg["dip_dist_low20_max"]
        if sel_cfg.get("dip_below_prev_low_max") is not None:  # 破前日低天数上限(1=允许盘中破前低)
            trend &= df["below_prev_low"] <= sel_cfg["dip_below_prev_low_max"]
        if sel_cfg.get("dip_hold_prev_low_min") is not None:   # 守住前日低下限(1=必须收盘守在前日低上)
            trend &= df["hold_prev_low"] >= sel_cfg["dip_hold_prev_low_min"]
        if sel_cfg.get("dip_dist_ma5_max") is not None:     # 收盘距5日线上限(%): 回调未击穿5日线过深
            trend &= df["dist_ma5"] <= sel_cfg["dip_dist_ma5_max"]
        # 第一百八十四轮: 文献因子可选门槛(默认不配置=不启用, 与旧口径逐位一致)
        if sel_cfg.get("dip_max20_max") is not None:        # 20日最大单日涨幅上限(MAX彩票效应)
            trend &= df["max20"] <= sel_cfg["dip_max20_max"]
        if sel_cfg.get("dip_imax20_max") is not None:       # 20日最大超额收益上限(IMAX)
            trend &= df["imax20"] <= sel_cfg["dip_imax20_max"]
        if sel_cfg.get("dip_on_abs10_max") is not None:     # 10日隔夜跳空绝对值上限
            trend &= df["on_abs10"] <= sel_cfg["dip_on_abs10_max"]
        if sel_cfg.get("dip_ctc20_max") is not None:        # 20日价量相关性上限(低CTC更优)
            trend &= df["ctc20"] <= sel_cfg["dip_ctc20_max"]
        # 第二百七十七轮: 价格行为可选门槛(默认不配置=不启用, 与旧口径逐位一致)
        if sel_cfg.get("dip_ud_vol_min") is not None:       # 威科夫努力-结果: 涨日量/跌日量下限
            trend &= df["ud_vol20"] >= sel_cfg["dip_ud_vol_min"]
        if sel_cfg.get("dip_reject10_max") is not None:     # 拍卖拒绝: 近10日冲高回落次数上限
            trend &= df["reject10"] <= sel_cfg["dip_reject10_max"]
        if sel_cfg.get("dip_rng_pos20_max") is not None:    # 区间保留: 20日区间位置上限
            trend &= df["rng_pos20"] <= sel_cfg["dip_rng_pos20_max"]
        df = df[trend]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats

        w = sel_cfg["dip_weights"]
        score = (
            w["mom20"] * _zs(df["mom20"])                    # 前期趋势越强越好
            + w["neg_bias20"] * _zs(-df["bias20"])           # 乖离越低越安全
            + w["neg_amount"] * _zs(-np.log1p(df["amount"])) # 体量适中偏小弹性大
        )
        # 可选扩展评分因子(权重缺省0=不启用, 兼容旧config):
        if w.get("neg_close_pos"):
            score = score + w["neg_close_pos"] * _zs(-df["close_pos"])   # 收盘位置越低(恐慌释放越充分)越好
        if w.get("neg_vol_ratio"):
            score = score + w["neg_vol_ratio"] * _zs(-df["vol_ratio"])   # 缩量越极致越好
        if w.get("low_tail"):
            score = score + w["low_tail"] * _zs(df["low_tail"])          # 下影线越长(盘中承接越强)越好
        # 第二百九十六轮: 可选 T 日涨幅项。全史 dip 按 pct 分档: -6% 附近 -0.31% /
        #   -3% 附近 +0.25% —— 跌得越浅(越接近 -3)反而越好, 原评分没有这一项。
        if w.get("pct"):
            score = score + w["pct"] * _zs(df["pct"])
        if w.get("amp20"):
            score = score + w["amp20"] * _zs(df["amp20"])                # 20日均振幅越高(弹性越大)越好
        if w.get("neg_turnover_cool"):
            score = score + w["neg_turnover_cool"] * _zs(
                -df["turnover_cool"].fillna(1.0))                        # 换手降温越快(3日/20日<1)越好
        if w.get("ivol"):
            score = score + w["ivol"] * _zs(df["ivol20"])                # 特质波动率越高(分歧越大, 深低开修复越强)越好
        if w.get("neg_dist_ma5"):
            score = score + w["neg_dist_ma5"] * _zs(-df["dist_ma5"])     # 贴5日线越近(跌幅未失控)越好
        if w.get("neg_dist_low20"):
            score = score + w["neg_dist_low20"] * _zs(-df["dist_low20"]) # 距20日低点越近(弹性越大)越好
        # 第一百一十五轮新增(可选): 个股超额涨跌因子 —— 把"刀口保护"从二值阈值连续化。
        # 机制: 同样跌 4%, 全市场跌 5% 时它是"跟跌"(系统性错杀, 次日修复有共振), 全市场涨 1% 时
        #   它是"独跌"(利空/资金出逃)。第一百零三轮的 knife_tiers 已用 -4pp 阈值证实这层区分有效,
        #   但二值剔除很粗糙(阈值附近一刀切)。连续因子让"抗跌越强排名越前", 与阈值规则互补。
        if w.get("res_pct"):
            score = score + w["res_pct"] * _zs(df["resid_pct"].fillna(0.0))

    elif mode == "momentum":
        # 隔夜动量(备用): 温和放量上涨, 均线多头
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg["pct_min"], sel_cfg["pct_max"])]
        df = df[df["close"] < df["high_limit"] - 1e-9]      # 未封死涨停
        df = df[df["low"] < df["high"]]                     # 非一字板
        df = df[df["vol_ratio"].between(sel_cfg["vol_ratio_min"], sel_cfg["vol_ratio_max"])]
        stats["price_action"] = int(len(df))

        ma_ok = (df["close_adj"] > df["ma5"]) & (df["ma5"] > df["ma10"]) & (df["ma10"] > df["ma20"])
        if sel_cfg.get("ma5_slope_up", True):
            ma_ok &= df["ma5"] > df["ma5_prev"]
        df = df[ma_ok]
        df = df[df["bias20"] <= sel_cfg["bias20_max"]]
        df = df[(df["mom20"] > 0) & (df["mom20"] <= sel_cfg.get("mom20_max", 25.0))]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats

        w = sel_cfg["weights"]
        score = (
            w["vol_ratio"] * _zs(df["vol_ratio"])
            + w["mom3"] * _zs(df["mom3"])
            + w["mom20"] * _zs(df["mom20"])
            + w["amount"] * _zs(np.log1p(df["amount"]))
            + w["neg_bias20"] * _zs(-df["bias20"])
        )

    elif mode == "reversal":
        # 超跌反转(第七十九轮): T日深跌后盘中出现明显承接(长下影+收盘拉回上沿),
        # 博次日开盘的低开修复。与dip互补: dip要求趋势内浅回调, 本模式要的是趋势外深跌。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("rev_pct_min", -9.5),
                                  sel_cfg.get("rev_pct_max", -4.0))]
        df = df[df["close"] > df["low_limit"]]              # 收盘未跌停
        df = df[df["low"] < df["high"]]                     # 非一字
        df = df[df["vol_ratio"] >= sel_cfg.get("rev_vol_ratio_min", 1.2)]  # 放量换手(恐慌盘出清)
        df = df[df["close_pos"] >= sel_cfg.get("rev_close_pos_min", 0.60)]  # 收盘拉回区间上沿
        df = df[df["low_tail"] >= sel_cfg.get("rev_low_tail_min", 0.8)]     # 长下影承接
        df = df[df["mom20"] <= sel_cfg.get("rev_mom20_max", 5.0)]           # 前期已跌(超跌)
        df = df[df["dist_low20"] <= sel_cfg.get("rev_dist_low20_max", 15.0)]  # 贴近20日低点
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.40 * _zs(df["close_pos"])
            + 0.20 * _zs(df["low_tail"])
            + 0.20 * _zs(-df["mom20"])
            + 0.20 * _zs(-df["dist_low20"])
        )

    elif mode == "squeeze":
        # 低波缩量横盘(第七十九轮): 波动率与振幅双低的窄幅整理票, 温和放量小幅上攻,
        # 博"低波→启动"的次日惯性。与dip互补: dip是回调阴线, 本模式是低波阳线。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("sq_pct_min", 0.5),
                                  sel_cfg.get("sq_pct_max", 5.0))]
        df = df[df["close"] < df["high_limit"] - 1e-9]
        df = df[df["low"] < df["high"]]
        df = df[df["vol_ratio"].between(sel_cfg.get("sq_vol_ratio_min", 1.0),
                                        sel_cfg.get("sq_vol_ratio_max", 2.5))]
        df = df[df["amp_pct"] <= sel_cfg.get("sq_amp_max", 4.0)]           # 当日低振幅
        ma_ok = (df["close_adj"] > df["ma5"]) & (df["ma5"] > df["ma10"]) & (df["ma10"] > df["ma20"])
        df = df[ma_ok]
        df = df[df["bias20"].abs() <= sel_cfg.get("sq_bias_max", 5.0)]     # 贴合均线(未加速)
        df = df[df["mom20"].between(sel_cfg.get("sq_mom20_min", 0.0),
                                    sel_cfg.get("sq_mom20_max", 15.0))]
        if len(df):
            q = sel_cfg.get("sq_ivol_q", 0.35)
            df = df[df["ivol20"] <= df["ivol20"].quantile(q)]              # 截面低波分位
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.30 * _zs(-df["ivol20"])
            + 0.20 * _zs(-df["amp_pct"])
            + 0.20 * _zs(df["mom3"])
            + 0.20 * _zs(-df["bias20"])
            + 0.10 * _zs(np.log1p(df["amount"]))
        )

    elif mode == "pullback":
        # 趋势回踩5日线(第七十九轮): 中期强趋势票缩量回踩5日线不破, 博趋势延续。
        # 与dip互补: dip要求阴线深浅回调且20日动量<25%, 本模式允许强趋势(动量到45%)。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("pb_pct_min", -3.0),
                                  sel_cfg.get("pb_pct_max", 1.0))]
        df = df[df["close"] > df["low_limit"]]
        df = df[df["low"] < df["high"]]
        df = df[df["close_adj"] > df["ma20"]]
        df = df[df["ma20"] > df["ma20_prev"]]                              # 20日线向上
        df = df[df["mom20"].between(sel_cfg.get("pb_mom20_min", 12.0),
                                    sel_cfg.get("pb_mom20_max", 45.0))]
        df = df[df["dist_ma5"].between(sel_cfg.get("pb_dist_ma5_min", -3.0),
                                       sel_cfg.get("pb_dist_ma5_max", 2.0))]
        df = df[df["vol_ratio"] <= sel_cfg.get("pb_vol_ratio_max", 1.3)]    # 缩量回踩
        df = df[df["bias20"] <= sel_cfg.get("bias20_max", 8.0)]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.35 * _zs(df["mom20"])
            + 0.25 * _zs(-df["dist_ma5"])
            + 0.20 * _zs(-df["vol_ratio"])
            + 0.20 * _zs(-df["bias20"])
        )

    elif mode == "vcp":
        # 波动收缩 + 缩量贴近新高(第一百八十七轮): O'Neil VCP(波动收缩形态)的日线近似。
        # 上涨中继里的"惜售": 价格贴在 20 日高点下方(未突破也未回落), 但振幅与量能同时收缩,
        # 说明浮筹已被消化。与 dip 物理互斥: dip 要求"跌 3~6% 的阴线", 本模式要求"几乎不跌的窄幅"。
        # 与 trend(追突破)也不同: trend 要求"涨 1~7% 且放量创新高", 本模式要求"缩量且未创新高"。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("vcp_pct_min", -2.0),
                                  sel_cfg.get("vcp_pct_max", 3.0))]
        df = df[df["close"] < df["high_limit"] - 1e-9]
        df = df[df["close"] > df["low_limit"]]
        df = df[df["low"] < df["high"]]
        df = df[df["close_adj"] > df["ma20"]]
        df = df[df["ma20"] > df["ma20_prev"]]                               # 20 日线向上
        df = df[df["dist_high20"] >= sel_cfg.get("vcp_dist_high_min", -3.0)]  # 贴在 20 日高点下方
        df = df[df["amp_pct"] <= sel_cfg.get("vcp_amp_max", 4.0)]           # 振幅收缩
        df = df[df["vol_ratio"] <= sel_cfg.get("vcp_vol_ratio_max", 0.9)]   # 缩量(惜售)
        df = df[df["mom20"].between(sel_cfg.get("vcp_mom20_min", 5.0),
                                    sel_cfg.get("vcp_mom20_max", 40.0))]
        df = df[df["bias20"] <= sel_cfg.get("bias20_max", 8.0)]             # 乖离不过热
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.35 * _zs(-df["amp_pct"])
            + 0.30 * _zs(-df["vol_ratio"])
            + 0.20 * _zs(df["dist_high20"])
            + 0.15 * _zs(df["mom20"])
        )

    elif mode == "limitup":
        # 涨停封板次日深低开承接(第七十九轮): T日封死涨停、位置不高, T+1恐慌低开时接,
        # 博获利盘出尽后的修复。与dip互补: dip是缩量阴线, 本模式是放量涨停。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["close"] >= df["high_limit"] - 1e-9]        # 收盘封板
        df = df[df["low"] < df["high"]]                        # 非一字板(盘中可成交)
        df = df[df["pct"] >= sel_cfg.get("lu_pct_min", 4.5)]
        df = df[df["mom20"] <= sel_cfg.get("lu_mom20_max", 40.0)]  # 非高位连板
        df = df[df["bias20"] <= sel_cfg.get("lu_bias20_max", 12.0)]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.40 * _zs(-df["bias20"])
            + 0.30 * _zs(-np.log1p(df["amount"]))
            + 0.20 * _zs(df["mom20"])
            + 0.10 * _zs(-df["vol_ratio"])
        )

    elif mode == "spike":
        # 放量突破次日深低开承接(第七十九轮): T日放量中阳、收盘靠近当日高位,
        # T+1回抽深低开时接。与dip互补: dip要缩量, 本模式要放量。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("sp_pct_min", 3.0),
                                  sel_cfg.get("sp_pct_max", 7.0))]
        df = df[df["close"] < df["high_limit"] - 1e-9]
        df = df[df["low"] < df["high"]]
        df = df[df["vol_ratio"].between(sel_cfg.get("sp_vol_ratio_min", 1.5),
                                        sel_cfg.get("sp_vol_ratio_max", 3.5))]
        df = df[df["close_pos"] >= sel_cfg.get("sp_close_pos_min", 0.65)]
        df = df[df["mom20"].between(sel_cfg.get("sp_mom20_min", 0.0),
                                    sel_cfg.get("sp_mom20_max", 30.0))]
        df = df[df["bias20"] <= sel_cfg.get("bias20_max", 8.0)]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.35 * _zs(df["close_pos"])
            + 0.25 * _zs(df["vol_ratio"])
            + 0.20 * _zs(df["mom20"])
            + 0.20 * _zs(-df["bias20"])
        )

    elif mode == "oversold":
        # 深跌趋势中的阳线反转(第七十九轮): 已深跌(mom20很负)的票T日收阳、盘中承接,
        # T+1再深低开时接。与dip互补: dip只在上升趋势内做回调, 本模式专门做下跌趋势末端。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("os_pct_min", 1.0),
                                  sel_cfg.get("os_pct_max", 6.0))]
        df = df[df["close"] > df["low_limit"]]
        df = df[df["low"] < df["high"]]
        df = df[df["mom20"] <= sel_cfg.get("os_mom20_max", -10.0)]      # 20日深跌
        df = df[df["dist_low20"] <= sel_cfg.get("os_dist_low20_max", 10.0)]  # 贴近20日低点
        # 第二百一十轮新增(可选, 默认 None = 旧口径逐位不变): 距 20 日高点的上限。
        # 缺的是什么: dist_low20<=10 只能证明"离最近低点不远", 证明不了"离前高很远" ——
        # 一只刚从 20 日低点反弹 8% 的票也算合格, 但它可能只跌了 10%(浅坑), 不是深跌。
        # 第 210 轮面板扫描里, 真正有正期望的是"离前高 >=15%"那一格(mom20<-5 且
        # dist_ph20<-15 且 vr 1.8~3, h=1 单笔 +1.18%, 17 年 15 年正), 而"贴低点"口径
        # 在引擎里单笔只有 +0.13% —— 差别就在这一条。设 -15 即要求"离前高至少跌 15%"。
        if sel_cfg.get("os_dist_high20_max") is not None:
            df = df[df["dist_high20"] <= sel_cfg["os_dist_high20_max"]]
        df = df[df["close_pos"] >= sel_cfg.get("os_close_pos_min", 0.60)]
        df = df[df["vol_ratio"] >= sel_cfg.get("os_vol_ratio_min", 1.2)]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.35 * _zs(-df["mom20"])
            + 0.25 * _zs(df["close_pos"])
            + 0.20 * _zs(-df["dist_low20"])
            + 0.20 * _zs(df["vol_ratio"])
        )

    elif mode == "trend":
        # 上升趋势突破(第一百三十二轮): 均线多头 + 当日阳线逼近/创20日新高 + 温和放量,
        # 博趋势延续。**与 dip 在机制上正交** —— dip 要"趋势内的阴线缩量回调, 次日深低开承接",
        # 吃的是恐慌错杀后的修复; 本模式要"阳线突破 + 次日不低开", 吃的是趋势的延续性。
        # 为什么不能复用 pullback: pullback 要求"缩量回踩 5 日线(pct -3~1%)", 仍是"回调买";
        # 本模式要求 pct>=1.5 的阳线与新高, 是"突破买", 两者选出的票几乎不重叠。
        # 执行侧(见 execution.fallbacks 的 gap_own): 趋势票**不继承** dip 的风控承接线,
        # 改用 gap_above 下限 —— 深低开对趋势票是"破坏"而非"折价"。
        df = df[df["turnover_rate"] <= uni_cfg["turnover_max"]]
        df = df[df["pct"].between(sel_cfg.get("tr_pct_min", 1.5),
                                  sel_cfg.get("tr_pct_max", 7.0))]
        df = df[df["close"] < df["high_limit"] - 1e-9]        # 收盘未封板(次日才有票可买)
        df = df[df["low"] < df["high"]]                       # 非一字板
        df = df[df["close"] > df["open"]]                     # 阳线
        df = df[df["close_pos"] >= sel_cfg.get("tr_close_pos_min", 0.55)]  # 收在当日区间上沿
        ma_ok = ((df["close_adj"] > df["ma5"]) & (df["ma5"] > df["ma10"])
                 & (df["ma10"] > df["ma20"]) & (df["ma20"] > df["ma20_prev"]))
        df = df[ma_ok]                                        # 多头排列且20日线向上
        df = df[df["mom20"].between(sel_cfg.get("tr_mom20_min", 3.0),
                                    sel_cfg.get("tr_mom20_max", 35.0))]
        df = df[df["dist_high20"] >= sel_cfg.get("tr_dist_high20_min", -1.0)]  # 逼近20日新高
        df = df[df["vol_ratio"].between(sel_cfg.get("tr_vol_ratio_min", 1.0),
                                        sel_cfg.get("tr_vol_ratio_max", 3.0))]  # 温和放量
        df = df[df["bias20"] <= sel_cfg.get("tr_bias20_max", 15.0)]
        stats["trend_ok"] = int(len(df))
        if df.empty:
            return [], stats
        score = (
            0.30 * _zs(df["dist_high20"])      # 突破幅度: 越接近/超越前高, 趋势越确定
            + 0.25 * _zs(df["mom20"])          # 中期动量
            + 0.20 * _zs(df["close_pos"])      # 收盘强度(尾盘没被砸)
            + 0.15 * _zs(-df["bias20"])        # 乖离低(不在加速末端)
            + 0.10 * _zs(-np.log1p(df["amount"]))   # 体量适中
        )

    else:
        raise ValueError(f"未知选股模式: {mode}")

    df = df.assign(score=score)
    # 第二百九十九轮: 可选"优先条件" —— 满足的候选排到前面, 同组内仍按 score 降序。
    #   全史阈值扫描(96 组)里唯一分半一致的两条: mom5<=-3 或 clv<=0.5 优先,
    #   单笔 +0.328% -> +0.370%; "每天必有票"的口径下若无人满足则自然退回 score 第 1。
    if sel_cfg.get("prefer_mom5_clv") and "mom5" in df.columns:
        _pf = ((df["mom5"] <= -3.0) | (df["close_pos"] <= 0.5)).astype("int8")
        df = df.assign(_pf=_pf).sort_values(["_pf", "score"], ascending=[False, False])
    else:
        df = df.sort_values("score", ascending=False)
    stats["scored"] = int(len(df))
    # 第二百三十轮: 第2名评分。top1 与 top2 的差(margin)是"这次选择有多确信"的度量:
    # 差很小意味着第1名与第2名几乎同分, 等于随机挑一只 —— 229轮证明"名额一旦换人
    # 收益就掉", 根因就是这种低置信度选择。margin 随 pick 下发, 供可选门槛使用。
    _top2 = round(float(df["score"].iloc[1]), 3) if len(df) > 1 else None

    picks = []
    for _, r in df.head(top_n).iterrows():
        code = r["ts_code"]
        if mode == "momentum":
            reasons = [
                f"涨幅{r['pct']:.1f}%",
                f"量比{r['vol_ratio']:.1f}",
                "均线多头",
                f"换手{r['turnover_rate']:.1f}%",
                f"20日动量{r['mom20']:.0f}%",
            ]
        elif mode == "reversal":
            reasons = [
                f"深跌{r['pct']:.1f}%",
                f"收盘位置{r['close_pos']:.2f}(拉回)",
                f"下影{r['low_tail']:.1f}%",
                f"量比{r['vol_ratio']:.1f}(放量)",
                f"距20日低{r['dist_low20']:.1f}%",
            ]
        elif mode == "squeeze":
            reasons = [
                f"涨幅{r['pct']:.1f}%",
                f"振幅{r['amp_pct']:.1f}%(低波)",
                f"IVOL{r['ivol20']:.3f}",
                f"乖离{r['bias20']:.1f}%",
                "均线多头",
            ]
        elif mode == "pullback":
            reasons = [
                f"回踩{r['pct']:.1f}%",
                f"距5日线{r['dist_ma5']:.1f}%",
                f"量比{r['vol_ratio']:.2f}(缩量)",
                f"20日动量{r['mom20']:.0f}%",
                "20日线向上",
            ]
        elif mode == "trend":
            reasons = [
                f"涨{r['pct']:.1f}%",
                f"距20日前高{r['dist_high20']:.1f}%",
                f"量比{r['vol_ratio']:.2f}(温和)",
                f"20日动量{r['mom20']:.0f}%",
                "均线多头",
            ]
        else:  # dip
            reasons = [
                f"回调{r['pct']:.1f}%",
                f"量比{r['vol_ratio']:.2f}(缩量)",
                f"20日动量{r['mom20']:.0f}%",
                f"乖离{r['bias20']:.1f}%",
                f"换手{r['turnover_rate']:.1f}%",
                "次日竞价深低开承接",
            ]
        picks.append({
            "code": code,
            "name": (names or {}).get(code, code),
            "close": round(float(r["close"]), 2),
            "pct": round(float(r["pct"]), 2),
            "amount_yi": round(float(r["amount"]) / 1e8, 2),
            "turnover_rate": round(float(r["turnover_rate"]), 2),
            "vol_ratio": round(float(r["vol_ratio"]), 2),
            "mom20": round(float(r["mom20"]), 1),
            "mom5": (round(float(r["mom5"]), 2) if ("mom5" in r.index and pd.notna(r["mom5"])) else None),
            "vol20": (round(float(r["vol20"]), 2) if ("vol20" in r.index and pd.notna(r["vol20"])) else None),
            "score": round(float(r["score"]), 3),
            "_top2": _top2,
            "reasons": "、".join(reasons),
            "strategy": mode,
            "strategy_cn": STRATEGY_CN.get(mode, mode),
            # 第二百七十七轮: 价格行为判读卡(结构位/努力-结果/接受-拒绝/反证价)。
            # 只下发到页面与 latest.json, 不参与评分/仓位; 缺列时 card() 自动降级为"-"。
            "pa": pa_card(r),
        })
    return picks, stats


def select_stocks(
    date: str,
    day_df: pd.DataFrame,
    cfg: dict,
    names: dict[str, str] | None = None,
    top_n: int | None = None,
    name_filter: bool = True,
) -> tuple[list[dict], dict]:
    """多策略出池: 主力池 + 依序排列的备用池(第七十八轮)。

    每个 pick 带 "pool" 字段: main=主力, fb1/fb2...=第N备用池。
    引擎按 pool 顺序顺延买入 —— 主力池当日全部缺达标票时, 自动落到备用池,
    实现"没有票就切换另一个策略"。备用池按 selection.fallbacks 配置, 缺省为空(单策略)。
    """
    picks, stats = _select_one(date, day_df, cfg, names, top_n, name_filter)
    # ---- 第三百二十轮: dip 深池日(pn>=41)的 5 日动量条件 ----
    #   dip 池 top5 按 mom5 五分档: 最低档(-11.7% 以下) +1.01% vs 最高档 +0.25%(A/B 同向);
    #   规则: top5 内优先取第一只 mom5 <= -12% 的, 若都没有保留第 1 名。只换票不动流程。
    if (bool(cfg["selection"].get("prefer_mom5_dip")) and int(stats.get("scored") or 0) >= 41
            and len(picks) > 1):
        _dth = float(cfg["selection"].get("prefer_mom5_dip_th", -12.0))
        for _i, _p in enumerate(picks[:5]):
            _mv = _p.get("mom5")
            if _mv is not None and float(_mv) <= _dth:
                if _i:
                    picks = [picks[_i]] + picks[:_i] + picks[_i + 1:]
                break
    for p in picks:
        p["pool"] = "main"
    if stats.get("weekday_skip"):        # 非出池日: 备用池同样不出票
        return picks, stats
    sel_cfg = cfg["selection"]

    # ---- 第二百九十四轮: 按池深切换策略池(选股规则, 不改变"每日一只"的流程) ----
    # 用户硬性要求: 每天必须给一只计划票, T+1 开盘买 T+2 开盘卖。因此"空仓"不是选项,
    # 只能决定"今天从哪个池里挑那只票"。全史(1500 日)四池 top1 按 dip 池深分组:
    #   池深 >=41 : dip +1.162% | momentum +0.180% | oversold -0.390%
    #    31-41    : dip +0.271% | momentum +0.612%
    #    21-31    : dip +0.002% | momentum +0.180%
    #     <21     : dip -0.148% | oversold +0.044%
    # 于是: >=41 用主池(dip), 21~41 用 momentum, <21 用 oversold。
    # 切换只换"选哪只", 不取消任何一天 —— 当天若该池无票, 回退到主池/其它池, 保证有票。
    sw_tiers = sel_cfg.get("pool_switch_tiers") or []
    # ---- 第三百一十七轮: 浅池日的 5 日动量条件(特征分析 → 复合因子的第一步) ----
    #   全史 10.6 万条候选的日度横截面 IC: clv -0.067 / limit_up -0.064 / mom5 -0.060 ...
    #   在"选中池 top5"里逐条验证: 浅池日( dip 池深<21 )的第 1 名若 mom5 > -3%(近 5 日没有
    #   继续下跌), 换成 top5 里第一只 mom5 <= -3% 的; 若都没有则保留原第 1 名。
    #   候选层模拟: 年均 38.0→41.7%(dd -31.9→-26.3), 1500 日 51.2→56.6% —— 待实跑确认。
    _pref = bool(sel_cfg.get("prefer_mom5_shallow"))
    _pref_th = float(sel_cfg.get("prefer_mom5_th", -3.0))

    def _pref_reorder(pl: list[dict]) -> list[dict]:
        for i, p in enumerate(pl):
            mv = p.get("mom5")
            if mv is not None and float(mv) <= _pref_th:
                return ([p] + pl[:i] + pl[i + 1:]) if i else pl
        return pl

    # ---- 第三百一十九轮: 21-41 池的波动率条件(新造的 17 个特征里 IC 最稳的一族) ----
    #   日度横截面 IC: ma5_dev -0.056 / up_shadow +0.055 / body -0.044 / vol10 -0.029;
    #   在 21-41 池 top5 内按 vol20 分档: 高波动档更优(A/B 同向), 规则:
    #   top5 内优先取第一只 20日波动率 >= 2.5% 的。
    _vp = bool(sel_cfg.get("prefer_vol20_mom21"))
    _vp_th = float(sel_cfg.get("prefer_vol20_th", 2.5))

    def _vol_reorder(pl: list[dict]) -> list[dict]:
        for i, p in enumerate(pl):
            vv = p.get("vol20")
            if vv is not None and float(vv) >= _vp_th:
                return ([p] + pl[:i] + pl[i + 1:]) if i else pl
        return pl

    if sw_tiers and sel_cfg.get("mode") == "dip":
        _pn = int(stats.get("scored") or 0)
        _target = None
        for _t in sw_tiers:
            if _pn >= int(_t["min"]):
                _target = str(_t.get("mode") or "dip")
                break
        if _target and _target != "dip":
            _shallow = bool(_pref and _pn < 21)
            _mom21 = bool(_vp and 21 <= _pn < 41 and _target == "momentum")
            _top5 = bool(_shallow or _mom21)
            for _m in (_target, "dip", "momentum", "oversold", "pullback"):
                if _m == "dip":
                    _sub = cfg
                else:
                    _sub = {**cfg, "selection": {**sel_cfg, "mode": _m, "fallbacks": [],
                                                 "pool_switch_tiers": []}}
                _p2, _s2 = _select_one(date, day_df, _sub, names, (5 if _top5 else 1), name_filter)
                if _p2:
                    if _shallow:
                        _p2 = _pref_reorder(_p2)[:1]
                    elif _mom21 and _m == "momentum":
                        _p2 = _vol_reorder(_p2)[:1]
                    elif _top5:
                        _p2 = _p2[:1]
                    for p in _p2:
                        p["pool"] = "main"
                    picks = _p2
                    stats["switch_mode"] = _m
                    stats["switch_from"] = "dip"
                    break
    fbs = sel_cfg.get("fallbacks") or []
    if not fbs or sel_cfg.get("mode") != "dip":
        return picks, stats
    # 单槽漏斗(第九十一轮): 主力池当日有候选时不再并入备用池 —— 网页仍然只给1只,
    # 备用策略只在"主力策略当日完全没有信号"的交易日补位。与"层层顺延"相比,
    # 这条模式避开的是主力已出票但竞价缺口不达标的日子(逆向选择最严重的一天)。
    if sel_cfg.get("fallback_slot") and picks:
        # 第二百五十九轮(可选): 主力有候选但**质量不达标**时, 让备用族接。
        # 第九十一轮的单槽漏斗把"主力出票"一律视作"今天已经有票", 于是一年里有约 24% 的交易日
        # (评分 < min_top1_score 的那些) 既不买主力(评分门拦下)也没有备用族(选择阶段就没算)——
        # 账面空仓, 但空仓的原因不是"今天没有机会", 而是"唯一的机会质量差"。
        # 这里只在"主力首选评分确定低于门槛"时并入备用池: 评分在 T 日收盘后即知,
        # 不含未来函数; 缺口不达标的日子(另一种空仓来源)不在此列, 仍维持单槽漏斗。
        _g = float((cfg.get("execution") or {}).get("min_top1_score") or 0.0)
        _sc = picks[0].get("score")
        if not (sel_cfg.get("fb_on_score_gate") and _sc is not None and float(_sc) < _g):
            return picks, stats
    have = {p["code"] for p in picks}
    seen = {"main": 1}
    for i, fb in enumerate(fbs, 1):
        if not fb.get("enabled", True) or not fb.get("mode"):
            continue
        sub = {**cfg, "selection": {**sel_cfg, "mode": fb["mode"], "fallbacks": []}}
        # 第一百六十六轮: 备用池可指定独立板块集(boards) —— 让"同一套 dip 形态"在
        # 主板无票/票不合格时, 到创业板(20% 涨跌停)里找结构相同的票。缺省沿用全局 universe。
        if fb.get("boards"):
            sub["universe"] = {**cfg["universe"], "boards": list(fb["boards"])}
        fb_picks, _ = _select_one(date, day_df, sub, names, top_n=int(fb.get("top_n") or 0),
                                  name_filter=name_filter)
        for p in fb_picks:
            if p["code"] in have:          # 已在主力池/前序备用池中的票不重复计入
                continue
            have.add(p["code"])
            p["pool"] = f"fb{i}"
            p["reasons"] = f"{p.get('reasons', '')}｜备用{i}·{p.get('strategy_cn', '')}".lstrip("｜")
            picks.append(p)
            seen[p["pool"]] = seen.get(p["pool"], 0) + 1
    stats["fallback_counts"] = {k: v for k, v in seen.items() if k != "main"}
    return picks, stats

