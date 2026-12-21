# -*- coding: utf-8 -*-
"""实盘口径复利回测引擎。

执行规则(与实盘完全一致):
  - T日收盘后按 selector 选出候选池(次日计划)
  - T+1 开盘竞价买入: 先按竞价缺口等条件筛出实际可买名单(保持评分排序),
    每笔买入占组合总资产 alloc_frac_pct%(与达标数量解耦, 防恐慌晨逆向选择),
    按评分排序每日最多买入 max_buy_per_day 只(0=不限)
    * 买入口径(第九十二轮): 计划票 T+1 开盘价直接成交, buy_gap_below=0 即无缺口门槛;
      若配负值则退化为"仅买开盘缺口 <= 阈值% 的深低开票"(历史挑单口径)。
    * T+1 停牌/无成交/开盘一字涨停/开盘涨幅 >= skip_open_gain% -> 放弃该票
    * 可选: 开盘跌幅 <= -skip_open_loss%(低开过深, 反转失败概率高) -> 放弃该票
  - T+2 卖出(腿比例由 execution.sell_open_frac 决定: 1=开盘竞价全额卖, 0=当日收盘
    15:00 收盘价全额卖, 0<f<1=开盘卖 f、收盘卖 1-f; 现行 config 为 0, 即全额收盘卖)
    * T+2 停牌 -> 顺延至后续交易日开盘卖出(最多5日, 否则按最后收盘价)
    * T+2 开盘跌停且开启保守模式 -> 按当日收盘价卖出(仅对开盘腿生效)
  - 成本: 佣金万2.5(双边) + 印花税万5(卖出) + 滑点千1(双边)
  - 资金全部复利滚动, 卖出资金当日开盘即可再投入
  - 大盘风控触发时次一交易日空仓(不买入)
  - 严格遵守A股T+1制度: 当日买入的股票当日不可卖出, 无任何"当日买入
    当日卖出"规则(无尾盘止损/尾盘止盈/风控尾盘离场), 亦无未来函数——
    每一步决策仅使用决策时点之前已可得的信息(信号用T日收盘数据,
    买卖用对应时点的开盘/收盘价)。

接口:
  - prepare_context(cfg, days): 构建行情面板/指标/风控上下文(耗时主体, 可复用)
  - run_backtest(cfg, days, ctx): 执行逐日模拟与绩效汇总; 传入 ctx 可跳过重复构建
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

TZ_CN = timezone(timedelta(hours=8))  # 北京时间: Actions 运行于 UTC, 展示型时间戳统一 +8
from pathlib import Path

import numpy as np
import pandas as pd

from . import fillin
from .config import ROOT, load_config
from .data_api import ZZClient
from .rule_text import rules_line
from .selector import apply_regime, build_indicators, regime_base, select_stocks, split_by_date


PANEL_TREND_WINDOW = 20  # 主策略趋势窗口(MA20/bias20): 最近20个交易日缺日会污染信号, 故硬闸


# ----------------------------------------------------------------------
def _downcast_float(df: pd.DataFrame) -> pd.DataFrame:
    """数值列 float64->float32(就地): 价格数据7位有效数字足够, 内存减半。"""
    fc = df.select_dtypes(include="float64").columns
    if len(fc):
        df[fc] = df[fc].astype("float32")
    return df


class _LazyPerCode:
    """逐票历史懒加载索引(2026-10-24第四十二轮, 长窗口内存优化)。

    原实现: prepare_context 对全市场面板 groupby("ts_code")+set_index——
    整张面板被完整复制一份(2500日约1400万行, 内存直接翻倍, 沙盒OOM主因)。
    实际回测仅访问"被交易/被持仓"的票(十年约数千只), 改为按需构建
    轻量单票视图(_PerCodeView): 仅缓存该票存在的日期列表(~20KB/票),
    行数据实时从 by_date(CoW惰性视图, 近零内存)按行号取, 零DataFrame拼装
    (拼装版实测: 500日窗口独特票数千只, 每票concat全窗口行~0.5s, 模拟
    阶段超20分钟; 视图版单行查询~0.15ms)。

    反向索引: 逐日ts_code数组+searchsorted(方案A, ~95MB), 乱序日回退
    groupby.indices字典(方案B)。

    接口兼容 dict: .get(code) 与 [code], 值为 _PerCodeView(模拟
    DataFrame(index=trade_date) 的 .loc/.index/.iloc/len 子集)或 None。
    """

    def __init__(self, by_date: dict[str, pd.DataFrame]):
        self.by_date = by_date
        self._dates = sorted(by_date)   # 键=YYYYMMDD字符串, 字典序即时间序
        self.date_i = {d: i for i, d in enumerate(self._dates)}
        self._cache: dict[str, pd.DataFrame | None] = {}
        # 反向索引方案A(默认): 逐日ts_code的numpy数组+searchsorted定位。
        # 前提: 逐日帧按代码序(源数据如此, 启动时逐日校验, 乱序则回退方案B)。
        # 2660日×4400码 ≈ 95MB。
        # 方案B(回退): groupby.indices字典——每日~4400个小ndarray的对象头
        # 开销~0.5MB, 2660日累计~1.3GB(第四十二轮实测OOM元凶), 仅乱序时用。
        self._codes: list | None = []
        for d in self._dates:
            arr = by_date[d]["ts_code"].to_numpy()
            self._codes.append(arr)
            if arr.size > 1 and not pd.Index(arr).is_monotonic_increasing:
                self._codes = None
                break
        if self._codes is None:
            self.pos = [by_date[d]["ts_code"].groupby(by_date[d]["ts_code"]).indices
                        for d in self._dates]

    def _pos(self, i: int, code: str) -> int:
        """code在第i个日期帧中的行号(每日唯一), 不存在返回-1。"""
        if self._codes is not None:
            arr = self._codes[i]
            lo = int(np.searchsorted(arr, code))
            return lo if lo < arr.size and arr[lo] == code else -1
        pm = self.pos[i].get(code)
        return int(pm[0]) if pm is not None else -1

    def get(self, code: str) -> "_PerCodeView | None":
        if code in self._cache:
            return self._cache[code]
        dates = [d for i, d in enumerate(self._dates) if self._pos(i, code) >= 0]
        out = _PerCodeView(self, code, dates) if dates else None
        self._cache[code] = out
        return out

    def __getitem__(self, code: str) -> "_PerCodeView | None":
        return self.get(code)


class _PerCodeView:
    """单票历史轻量视图: 仅实现回测引擎用到的 DataFrame 子集接口。

    兼容用法(见 run_backtest): d in view.index / view.index.get_loc(d) /
    view.index[i] / view.loc[d](单行Series) / view.iloc[j](含-1) / len(view)。
    """

    def __init__(self, store: _LazyPerCode, code: str, dates: list[str]):
        self._s, self._c, self._dates = store, code, dates
        self._idx = _DateIndex(dates)

    def _row_series(self, d: str) -> pd.Series:
        i = self._s.date_i[d]
        p = self._s._pos(i, self._c)   # 每日代码唯一, p即行号
        return self._s.by_date[d].iloc[p]

    @property
    def loc(self) -> "_Loc":
        return _Loc(self)

    @property
    def iloc(self) -> "_ILoc":
        return _ILoc(self)

    @property
    def index(self) -> "_DateIndex":
        return self._idx

    def __len__(self) -> int:
        return len(self._dates)


class _Loc:
    def __init__(self, view: _PerCodeView):
        self._v = view

    def __getitem__(self, d: str) -> pd.Series:
        return self._v._row_series(d)


class _ILoc:
    def __init__(self, view: _PerCodeView):
        self._v = view

    def __getitem__(self, j: int) -> pd.Series:
        return self._v._row_series(self._v._dates[j])


class _DateIndex:
    """类Index: 支持 in / get_loc / [i] / len。"""

    def __init__(self, dates: list[str]):
        self._d = dates
        self._m = {d: i for i, d in enumerate(dates)}

    def __contains__(self, d) -> bool:
        return d in self._m

    def get_loc(self, d) -> int:
        return self._m[d]

    def __getitem__(self, i: int):
        return self._d[i]

    def __len__(self) -> int:
        return len(self._d)


def fetch_panel(client: ZZClient, dates: list[str], log_every: int = 50,
                float32: bool = False) -> pd.DataFrame:
    """按交易日抓取全市场日线并合并为长表(带缓存)。空数据日(未来日期)自动跳过。

    float32=True(回测专用): 数值列降float32 + 流式列拼装——逐日仅保留各列的
    numpy数组(零DataFrame包装), 最终逐列拼接并即时释放中间列表。峰值内存从
    "全量frames列表+全量concat结果"两份共存(2500日约3GB, 受限环境OOM)降至
    单份+ε(约1GB)。默认False走原路径, 实盘链路(daily_run)保持float64不变。
    """
    if not float32:
        frames = []
        t0 = time.time()
        for i, d in enumerate(dates, 1):
            df = client.market_day(d)
            if len(df):
                frames.append(df)
            if i % log_every == 0:
                print(f"  已抓取 {i}/{len(dates)} 个交易日, 累计 {time.time()-t0:.0f}s", flush=True)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    num: dict[str, list] = {}
    codes: list[pd.Series] = []
    day_list: list[str] = []
    counts: list[int] = []
    order: list[str] = []
    _intern: dict[str, str] = {}   # ts_code字符串驻留: 各日csv各持独立字符串对象,
    t0 = time.time()               # 2500日1400万行不驻留则~850MB, 驻留后仅~120MB指针
    for i, d in enumerate(dates, 1):
        df = _downcast_float(client.market_day(d))
        if len(df):
            if not order:
                order = [c for c in df.columns if c not in ("ts_code", "trade_date")]
            for c in order:
                num.setdefault(c, []).append(df[c].to_numpy())
            codes.append(df["ts_code"].map(lambda s: _intern.setdefault(s, s)))
            day_list.append(d)
            counts.append(len(df))
        if i % log_every == 0:
            print(f"  已抓取 {i}/{len(dates)} 个交易日, 累计 {time.time()-t0:.0f}s", flush=True)
    data: dict = {}
    for c, parts in num.items():
        data[c] = np.concatenate(parts)
        num[c] = None   # 即时释放, 峰值=单份数据
    num = None
    data["ts_code"] = (pd.concat(codes, ignore_index=True) if codes
                       else pd.Series([], dtype="str"))
    codes = None
    if day_list:
        data["trade_date"] = pd.Series(day_list, dtype="object").repeat(
            np.asarray(counts)).reset_index(drop=True)
    return pd.DataFrame(data) if data else pd.DataFrame()


def prepare_context(cfg: dict, days: int | None = None) -> dict:
    """构建回测所需上下文(行情面板/指标/风控/逐票索引), 供多次模拟复用。"""
    bt_cfg = cfg["backtest"]
    n_days = days or bt_cfg["trading_days"]
    warmup = bt_cfg["warmup_days"]

    client = ZZClient(cfg)
    print(f"[1/4] 获取交易日历与行情面板(主窗口{n_days}日+预热{warmup}日)...")
    try:
        all_days = client.trade_days(days=n_days + warmup + 5)
    except Exception as _e:  # noqa: BLE001 日历接口故障时退回本地缓存的文件名
        all_days = []
        print(f"  ⚠ 交易日历获取失败({type(_e).__name__}), 退回 data/panel 缓存日期")
    if not all_days:
        _files = sorted(glob.glob(os.path.join(cfg["data"].get("panel_dir", "data/panel"), "*.csv.gz")))
        all_days = [os.path.basename(f)[:8] for f in _files][-(n_days + warmup + 5):]
        if all_days:
            print(f"  缓存可用日期 {all_days[0]} ~ {all_days[-1]}（共 {len(all_days)} 天）")
    if not all_days or len(all_days) < n_days + warmup:
        raise RuntimeError(f"交易日不足: 需要{n_days + warmup}日, 仅获取{len(all_days)}日")
    panel_dates = all_days[-(n_days + warmup):]
    panel = fetch_panel(client, panel_dates, float32=True)
    got = set(panel["trade_date"].astype(str))
    recent = panel_dates[-PANEL_TREND_WINDOW:]
    recent_miss = [d for d in recent if str(d) not in got]
    if recent_miss:
        refill = [_downcast_float(df) for df in (client.market_day(d) for d in recent_miss) if len(df)]
        if refill:
            panel = pd.concat([panel] + refill, ignore_index=True)
            got = set(panel["trade_date"].astype(str))
            recent_miss = [d for d in recent if str(d) not in got]
    if recent_miss:
        max_got = max((str(d) for d in recent if str(d) in got), default=None)
        recent_miss = [d for d in recent_miss if max_got is None or str(d) <= max_got]
    if recent_miss:
        raise RuntimeError(
            f"面板信号趋势窗口(最近{PANEL_TREND_WINDOW}个交易日)缺日 {len(recent_miss)} 天: "
            + ", ".join(recent_miss[:5]) + (" ..." if len(recent_miss) > 5 else "")
            + " —— 缺日会污染 MA20/bias20, 终止(请用 backfill 回填或核查数据源)")
    _fp0 = fillin.params(cfg)
    # ★ 必须在 build_indicators 之前算: 它会把 pre_close<=0 的 pct 置 NaN(数据卫生),
    #   而补位的 -3.51% 阈值是在"未清洗"口径下扫出来的(feat234/backfill_daily 都没清洗)。
    #   晚一步算, 同一天的指数会从 -0.79% 变成 -4.48%, 破位日直接判错一大片。
    fill_idx = fillin.market_dist(panel) if _fp0["enabled"] else None
    # 258: 深低开腿的中期环境闸门用"距 60 日线"(口径同 market_dist, 只把 ma 换成 60)
    fill_idx60 = fillin.market_dist(panel, 60) if _fp0["enabled"] else None
    print(f"[2/4] 计算指标(共{len(panel):,}行)...")
    panel = build_indicators(panel)
    _fp = _fp0
    if _fp["enabled"]:
        # 第二百四十八轮: 补位腿要 9 个窗口的"距前 W 日最高", 主策略只用 20 日。
        # 只在这一条打开时才算, 关闭时面板列与旧口径逐字节一致(内存也一分不多吃)。
        print(f"  补位指标: {len(fillin.WINS)} 个窗口...")
        panel = fillin.add_indicators(panel, progress=lambda i, n: print(f"    {i}/{n}", end="\r"))
        print()
    panel = _downcast_float(panel)   # 指标新增列同步降float32(长窗口内存)
    by_date = split_by_date(panel)
    reg_base = regime_base(panel, cfg)
    reg_base = reg_base.astype("float64")   # 风控序列保持float64(均线/累计比较精度)
    reg = apply_regime(reg_base, cfg)
    del panel   # 数据已被 by_date 惰性视图引用, 释放长表对象本身
    # 主窗口仅保留实际有行情的日期(剔除日历中的未来日/无数据日)
    main_dates = [d for d in panel_dates[warmup:] if d in by_date]

    # 逐票历史懒加载(第四十二轮): 替代原groupby全量复制面板(长窗口OOM主因),
    # 见 _LazyPerCode 文档。接口兼容 dict.get / dict[code]。
    per_code = _LazyPerCode(by_date)

    names = {}
    try:
        sb = client.stock_names()
        names = dict(zip(sb["ts_code"], sb["name"]))
    except Exception:
        pass
    return {"main_dates": main_dates, "by_date": by_date, "reg": reg, "reg_base": reg_base,
            "per_code": per_code, "names": names, "fill_idx": fill_idx,
            "fill_idx60": fill_idx60}


def run_backtest(cfg: dict, days: int | None = None, ctx: dict | None = None) -> dict:
    if ctx is None:
        ctx = prepare_context(cfg, days)
    main_dates, by_date = ctx["main_dates"], ctx["by_date"]
    # 风控参数按当前cfg实时重建(market_ma/breadth_min可扫描; 基础序列复用, 无需重算指标)
    reg = apply_regime(ctx["reg_base"], cfg) if "reg_base" in ctx else ctx["reg"]
    # 最大连续空仓上限(可选): 连续风控天数超过 max_block_days 后, 按 block_reenter_frac
    # 降仓恢复参与(短期风控仍全额避险, 仅在超长空仓期小仓参与); 0=禁用(默认)
    _rm = cfg.get("regime") or {}
    max_block, reenter_frac = int(_rm.get("max_block_days", 0) or 0), float(_rm.get("block_reenter_frac", 0.0) or 0.0)
    rf_ramp = bool(_rm.get("rf_ramp", False))   # 渐近恢复: 超限后每多1日风控, 系数+0.05直至1.0
    day_frac: dict[str, float] = {}
    if max_block > 0 and reenter_frac > 0 and len(reg):
        has_panic = "panic" in reg.columns
        consec = 0
        for d_i in reg.index:
            if bool(reg.loc[d_i, "trade_ok"]):
                consec = 0
                day_frac[d_i] = 1.0
            elif has_panic and bool(reg.loc[d_i, "panic"]):
                day_frac[d_i] = 0.0   # 恐慌型波动日: 全额空仓且不计入连续风控天数
                                      # (防恐慌期被超限参与机制绕过熔断; 2026-10-23定稿)
            else:
                consec += 1
                if consec <= max_block:
                    day_frac[d_i] = 0.0
                elif rf_ramp:
                    day_frac[d_i] = min(1.0, reenter_frac + 0.05 * (consec - max_block))
                else:
                    day_frac[d_i] = reenter_frac
    # 风控解除后渐进建仓(第一百一十五轮新增, 可选; reentry_ramp_days=0 即关闭, 与旧口径逐位等价):
    # 指数刚重新站上 MA20 的头 N 个交易日, 方向尚未被确认 —— 第一百零八轮把 market_ma 30→20
    # 换来"更快抓住反弹初期"的收益, 代价正是 2015 年 -15.6pp 的"接假反弹"。折中: 反弹头几天
    # 照常参与(不必等到 MA30 才敢动手), 但按线性 ramp 从 start 系数逐步加回满仓, 第 N 日恢复。
    # 与 rf_ramp 的区别: rf_ramp 作用于"风控持续期内"的系数, 本项作用于"风控刚结束"的建仓节奏,
    # 两者互不重叠; 只用截至当日已实现的风控状态, 无未来函数。
    _rrd = int(_rm.get("reentry_ramp_days", 0) or 0)
    _rrs = float(_rm.get("reentry_ramp_start", 0.5) or 0.5)
    reentry_map: dict[str, float] = {}
    if _rrd > 0 and len(reg):
        _streak = 0
        for _d in reg.index:
            if bool(reg.loc[_d, "trade_ok"]):
                _streak += 1
                if _streak <= _rrd:
                    _f = _rrs + (1.0 - _rrs) * (_streak - 1) / max(1, _rrd - 1)
                    reentry_map[_d] = min(1.0, _f)
            else:
                _streak = 0
    per_code, names = ctx["per_code"], ctx["names"]
    bt_cfg = cfg["backtest"]

    ex = cfg["execution"]
    comm, stamp, slip = ex["commission_rate"], ex["stamp_tax"], ex["slippage"]
    # 第二百二十七轮: 买卖分端滑点(可选, 缺省沿用 slippage, 与旧口径逐位一致)。
    # 机制依据: 本策略只在 T+1 低开时买入, 9:15~9:24 挂"前收盘价"限价买单,
    # 集合竞价撮合价必然 <= 前收价, 即成交价就是开盘价本身 —— 买入端滑点为 0。
    # 卖出是 T+2 收盘市价单, 仍应保留滑点。此前统一按千 1 双边扣, 低估了真实收益。
    slip_buy = ex.get("slippage_buy", slip)
    slip_sell = ex.get("slippage_sell", slip)
    # 第一百六十二轮: 印花税时变。2023-08-28 起卖出印花税由千 1 降至万 5;
    # config 的 stamp_tax=0.0005 是**降税后**口径, 全程套用等于给 2012-2023 的每一笔
    # 少算 0.05%。开关默认关闭以保持历史数值可复现, 打开后按卖出日切换。
    _stamp_var = bool(ex.get("stamp_tax_time_varying"))

    def _stamp_at(r) -> float:
        if not _stamp_var:
            return stamp
        return 0.001 if str(r.get("trade_date", "")) < "20230828" else stamp
    gap_tiers = ex.get("gap_size_tiers") or []   # 缺口分级下注: [{below: -4.0, mult: 1.0}, ...]
    gap_above_tiers = ex.get("gap_above_tiers") or []   # 高开降仓: [{above: 0, mult: 0.5}, ...]
    gap_floor_tiers = ex.get("gap_floor_tiers") or []   # 深低开加仓下限: [{below: -1, min_pool: 11, floor: 0.8}]
    pool_tiers = ex.get("pool_n_tiers") or []           # 池深分档下注: [{min: 41, mult: 1.0}, ...]
    # 第二百五十四轮: 池深改相对口径 —— [{min: 达标率‱, mult}]。非空时**取代** pool_n_tiers。
    #   绝对只数没有跨年可比性: universe 从 2016 年的 2,948 只涨到 2026 年的 5,512 只(近翻倍),
    #   同一个"11 只"在 2016 年等于 37.3‱、2026 年只有 20.0‱ —— 门槛在十年里悄悄严了 87%。
    #   pool_n=0(备用池票)不参与本档(无"池深"概念), 与 pool_n_tiers 的处理保持一致。
    pool_rate_tiers = ex.get("pool_rate_tiers") or []
    knife_tiers = ex.get("knife_tiers") or []           # 阴跌刀口保护(第一百零三轮): [{mkt_above, res_below, mult}]
    mkt_floor_tiers = ex.get("mkt_floor_tiers") or []   # 全市场恐慌日回满仓: [{mkt_below, floor}]
    mkt_boost_tiers = ex.get("mkt_boost_tiers") or []   # 第一百七十三轮: 恐慌日超配 [{mkt_below, mult}]
    # 第三百二十四轮: 买入日(T+1)开盘全市场缺口加仓（9:25 集合竞价可见的执行期信息; 独立叠乘）。
    mkt_open_boost_tiers = ex.get("mkt_open_boost_tiers") or []
    # 第三百二十八轮: 执行期结构位加仓 —— 买入日开盘价相对信号日最低价(浅破位/站上低点等)。
    open_structure_tiers = ex.get("open_structure_tiers") or []
    # 第一百七十五轮: 波动率状态加仓 [{vol_above, vol_below, mult}]。
    # 与 mkt_boost_tiers 的区别是**维度**: 后者看单日跌幅(事件), 前者看 20 日波动率(状态)。
    # 状态与事件不重合 —— 一段持续阴跌里每天都跌 0.3%, 单日跌幅够不上 -1%, 但波动率已抬到高位。
    vol_boost_tiers = ex.get("vol_boost_tiers") or []
    # 第一百七十五轮: 缺口深度加仓 [{gap_below, gap_above, mult}]。
    # 依据来自跳过信号的反事实诊断: 开盘缺口 > -1.0%(未达承接线) 被剔除的 702 笔,
    # 若买了单笔 -0.606% (t=-4.12, 高度显著为负); 而 gap 在 [-2.5,-1.0] 成交的票 +1.44%。
    # 分离度 2.05pp —— 缺口是这批因子中最强的单变量。既然门槛两侧差这么大,
    # 门槛内部是否继续单调就是自然的下一步: 越深低开越值得重仓。
    gap_boost_tiers = ex.get("gap_boost_tiers") or []
    # 第一百七十五轮: 池深加仓 [{min, max, mult}] —— 与市场维度正交的"策略自身维度"。
    # 200 笔样本按当日合格池深分档: 10~20 只 +0.63% / 20~40 只 +0.84% / 40 只以上 +2.21%。
    # 现有 pool_n_tiers 只做"池浅降仓"(第 99 轮), 从没做过"池深加仓" —— 而池深恰恰是
    # "今天有多少票同时被打成缩量阴线"的直接度量, 是策略自己看到的恐慌强度,
    # 与全市场涨跌幅(mkt_boost)测的是不同东西: 普跌时池深大但幅度可能只有 -0.8%。
    pool_n_boost_tiers = ex.get("pool_n_boost_tiers") or []
    # 第三百三十轮: 候选池扩张加仓 [{chg_min: 15, mult: 1.5}] —— 池深水平之外再看
    # "池深较昨日扩张多少": 突然扩池 = 一批同风格票同日被打进候选池(共振形成中),
    # 与"池子已经深了几天"(存量)不是同一状态。chg 在信号日收盘即知, 无未来函数。
    pool_expand_tiers = ex.get("pool_expand_tiers") or []
    # 第三百三十二轮候选(真引擎验证中, 缺省 [] = 逐位等价): 流通市值大票折扣
    # [{mv_min_yi: 300, mult: 0.5}]。流通市值(亿)=信号日 amount/turnover_rate/1e6
    # (交易所恒等式反推, T 日收盘即知)。语义: 对**封顶后最终仓位**打折 ——
    # 与逐笔筛选口径(pos_frac x mult)一致, 不被扩池/VWAP 等加仓倍数在封顶前抵消。
    circ_mv_tiers = ex.get("circ_mv_tiers") or []
    # 第三百三十三轮候选: 强势市场日复合加仓 [{breadth_min: 0.7, vwap_above: 0.0, mult: 1.5}]
    # 信号日全市场上涨家数占比>=breadth_min 且 T+1开盘>=T日VWAP -> 独立叠乘。
    # 单条件(宽度强/vsVWAP>=0)各自证伪, 复合才有效; 缺省 [] = 逐位等价。
    strong_breadth_tiers = ex.get("strong_breadth_tiers") or []
    # 第三百三十四轮候选: 弱势市场日复合折扣 [{breadth_max: 0.3, vwap_above: 0.0, mult: 0.5}]
    # 333 的镜像: 宽度弱且开盘>=VWAP 的相对强势在弱市里均值回归向下。
    weak_breadth_tiers = ex.get("weak_breadth_tiers") or []
    # 第三百三十五轮候选: 强市特异大跌折扣 [{breadth_min: 0.65, idio_below: -3.0, mult: 0.5}]
    # 强市里个股相对市场中位数特异跌幅深 = 利空而非错杀。
    strong_idio_tiers = ex.get("strong_idio_tiers") or []
    breadth_map: dict[str, float] = {}
    if strong_breadth_tiers or weak_breadth_tiers or strong_idio_tiers:
        for _d in main_dates:
            _dd = by_date.get(_d)
            if _dd is None:
                continue
            _v = _dd["pct"].to_numpy(dtype="float64")
            _v = _v[~np.isnan(_v)]
            if len(_v):
                breadth_map[_d] = float((_v > 0).mean())
    # 信号日"市场典型个股涨跌"(全市场 pct 中位数): 只用 T 日收盘后的横截面, 无未来函数。
    # 用于把"大盘一起跌"(系统性错杀, 次日修复有共振)与"大盘平稳而个股独跌"(个股有事)分开。
    mkt_ret_map: dict[str, float] = {}
    if knife_tiers or mkt_floor_tiers or mkt_boost_tiers or vol_boost_tiers or strong_idio_tiers:
        for _d in main_dates:
            _dd = by_date.get(_d)
            if _dd is None:
                continue
            _v = _dd["pct"].to_numpy(dtype="float64")
            _v = _v[~np.isnan(_v)]
            if len(_v):
                mkt_ret_map[_d] = float(np.median(_v))
    # 第一百七十四轮: 市场跌幅的滚动分位。
    # 固定百分点阈值有个结构性缺陷: 高波动年份跌 1% 是日常, 低波动年份跌 1% 是事件,
    # 同一条 -1.0% 在两个年份里筛出的样本密度完全不同。分位把"跌"标准化成
    # "在最近 N 日里跌得比多少比例的日子更狠", 于是阈值自动随波动率迁移。
    # 默认 0 = 不启用, 全部走原绝对阈值路径, 逐位等价。
    mkt_rank_map: dict[str, float] = {}
    _rank_win = int(ex.get("mkt_rank_win", 0) or 0)
    if _rank_win > 0 and mkt_ret_map:
        _seq = pd.Series([mkt_ret_map.get(_d, np.nan) for _d in main_dates],
                         index=list(main_dates), dtype="float64")

        def _rk_last(w: np.ndarray) -> float:
            v = w[-1]
            if not np.isfinite(v):
                return np.nan
            a = w[:-1]
            a = a[np.isfinite(a)]
            if len(a) < 20:      # 样本太薄的分位没有意义, 宁可不出信号
                return np.nan
            return float((a < v).mean())

        _rks = _seq.rolling(_rank_win, min_periods=max(40, _rank_win // 5)).apply(_rk_last, raw=True)
        mkt_rank_map = {str(k): float(v) for k, v in _rks.items() if np.isfinite(v)}
    # 第一百七十五轮: 市场 20 日波动率(百分点)。只用截至信号日收盘的序列, 无未来函数。
    mkt_vol_map: dict[str, float] = {}
    _vol_win = int(ex.get("vol_boost_win", 20) or 20)
    if vol_boost_tiers and mkt_ret_map:
        _vseq = pd.Series([mkt_ret_map.get(_d, np.nan) for _d in main_dates],
                          index=list(main_dates), dtype="float64")
        _vol = _vseq.rolling(_vol_win, min_periods=max(10, _vol_win // 2)).std()
        mkt_vol_map = {str(k): float(v) for k, v in _vol.items() if np.isfinite(v)}
    # 第三百二十四轮: 买入日(T+1)集合竞价开盘时可见的"全市场开盘缺口中位数" ——
    # 把 T+1 每天每只票 open/pre_close-1 取中位数(%); 9:25 集合竞价结束即知,
    # 属于执行时点信息(与信号日收盘的 mkt_ret_map 是两个时点)。仅在配置了
    # open_below/open_above 档时才计算, 缺省空 -> 与旧口径逐位等价。
    mkt_open_gap_map: dict[str, float] = {}
    _need_og = bool(mkt_open_boost_tiers) or any(
        ("open_below" in _t or "open_above" in _t) for _t in mkt_boost_tiers)
    if _need_og:
        for _d in main_dates:
            _dd = by_date.get(_d)
            if _dd is None or not len(_dd):
                continue
            if "open" not in _dd.columns or "pre_close" not in _dd.columns:
                continue
            _o = _dd["open"].to_numpy(dtype="float64")
            _pc = _dd["pre_close"].to_numpy(dtype="float64")
            _m0 = np.isfinite(_o) & np.isfinite(_pc) & (_o > 0) & (_pc > 0)
            if "is_paused" in _dd.columns:
                _m0 &= (_dd["is_paused"].to_numpy() == 0)
            _gg = (_o[_m0] / _pc[_m0] - 1.0) * 100.0
            _gg = _gg[np.abs(_gg) < 30.0]
            if len(_gg):
                mkt_open_gap_map[_d] = float(np.median(_gg))
    _env_ms = os.environ.get("BT_MIN_SCORE")   # 第一百七十八轮: 评分绝对门槛实验开关
    min_top1_score = float(_env_ms) if _env_ms else ex.get("min_top1_score")     # 可选: 当日top1评分低于该值则放弃买入(质量门槛)
    gate_scale = bool(ex.get("score_gate_pool_scale", False))   # 第一百轮: 门槛按池内z分理论上限缩放
    gate_ref = float(ex.get("score_gate_ref_pool", 40) or 40)    # 缩放基准池深(该池深下门槛=min_top1_score)
    # 第九十六轮: 评分分档下注 [{min: 1.5, mult: 1.0}, {min: 1.1, mult: 0.6}, ...] 降序匹配
    # —— 门槛降低后不再"一刀切空仓", 低分票只给小仓, 高分票才满仓; 兼顾笔数与期望。
    score_tiers = ex.get("score_tiers") or []
    margin_tiers = ex.get("margin_tiers") or []   # 第二百三十轮: 按 top1 领先幅度分档下注
    skip_gap_deep = ex.get("skip_gap_deep")       # 可选: 缺口深于该值(更恐慌)也放弃(崩塌保护)
    # 第一百七十轮: 融资杠杆。lev=1.0 时与旧口径逐位等价(cash 不可为负)。
    #   lev>1 时允许透支 (lev-1)*equity 买入, 透支额按 margin_rate 年化逐日计息。
    #   实盘含义: 自有资金 1 份 + 融资 (lev-1) 份; 单票集中度/标的资格由券商约束, 回测不建模。
    lev = float(ex.get("leverage", 1.0) or 1.0)
    # 第一百九十轮: 杠杆的回撤节流(可选, 缺省空=逐位等价)。
    #   两融的硬约束不是"我想加多少倍", 而是**最坏时刻的维持担保比例**(<130% 强平)。
    #   189 轮测出的天花板: 1.5x 最坏 223%(安全)、2.0x 134%(贴着线)、2.5x 101%(已被强平)。
    #   也就是说 2.0x 的收益(11,108%x)拿不到, 不是因为它不赚钱, 而是因为它在历史最坏那一刻
    #   会先被券商平掉。若能在"净值从高点回撤超过 dd_below"时把杠杆降到 lev, 最坏担保比例
    #   就被截断在节流线附近, 从而可能用 2.0x 的收益拿到 1.5x 的安全性。
    #   口径: 只看**截至前一交易日**的已实现净值曲线, 无未来函数; 回撤恢复后自动加回基础杠杆。
    #   tiers: [{dd_below: -8.0, lev: 1.0}, ...] —— 按 dd_below 从深到浅匹配第一个命中的档。
    dd_cut = sorted((t for t in (ex.get("dd_cut_tiers") or [])),
                    key=lambda t: float(t.get("dd_below", 0.0)))
    lev_now = [lev]          # 当日有效杠杆(闭包内可读, 由主循环按日更新)
    _peak_nav = [0.0]        # 历史最高净值(截至前一交易日收盘)
    lev_rate = float(ex.get("margin_rate", 0.055) or 0.0)
    # 第一百七十三轮: 闲置现金收益。策略年均只有约 24% 的交易日有持仓, 其余时间现金
    # 完全空转(收益 0)。实盘上这部分钱可以买国债逆回购/货币 ETF, 年化约 1.5~2%。
    # 这里按"正现金余额 × 年化 / 252"逐日计提, 不改变任何买卖判定(纯增益)。
    # 缺省 0.0 = 旧口径逐位等价。
    cash_yield = float(ex.get("cash_yield", 0.0) or 0.0)
    cash = float(bt_cfg["initial_capital"])
    interest_total = 0.0
    yield_total = 0.0
    curve: dict[str, float] = {}
    trades: list[dict] = []
    pending_buy: tuple[str, list[dict]] | None = None   # (buy_date, picks)
    holding: list[dict] = []                            # 未平仓持仓
    # 第一百二十五轮: 把原来的单一 empty_days 拆成两个指标 ——
    #   risk_empty_days: 风控/连亏熔断导致"当日不出计划、不买入"的天数;
    #   flat_days:       收盘时账户无任何持仓的交易日数(读者直觉里的"空仓天数")。
    # 原 empty_days 在 blocked_frac=0.40 下恒为 0(风控日仍可四成仓接深跌, 不判 blocked),
    # 且 loss_streak_pause 未配置 -> paused 恒 False; 指标名为"空仓天数"却永远显示 0,
    # 是"指标恒为常量"的典型陷阱。两个新指标各有真实信息量。
    risk_empty_days = 0
    flat_days = 0
    fee_total = 0.0
    pending_cash = 0.0   # T+2收盘卖模式: 当日收盘卖出回笼、次日开盘方可投入的资金
    # 第一百六十六轮诊断(仅 BT_DEBUG_CASH=1 时启用, 不改变任何成交):
    # 记录"有意愿买、但资金未回笼(现金不足目标仓位 min_fill_frac)"而被静默跳过的信号。
    # 这批是"现金锁"成本 —— 卖出在 T+2 收盘、回款次日开盘才可用, 于是隔日连发的
    # 信号会被吞掉; 想知道吞掉的是不是好票, 必须先能看见它。
    cash_blocked: list[dict] = [] if os.environ.get("BT_DEBUG_CASH") else []
    # 连亏熔断(可选): 连续亏损达 streak 笔后暂停买入 pause_days 个交易日(0=禁用)
    _ps = (cfg.get("risk") or {}).get("loss_streak_pause") or {}
    ps_streak, ps_days = int(_ps.get("streak", 0)), int(_ps.get("pause_days", 5))
    loss_streak = 0
    pause_until = -1
    # 月度盈利熔断(可选): 当月已实现收益超过 cap_pct% 后, 后续买入仓位乘以 cut_frac
    # (抑制单月利润滚雪球, 降低盈利月度集中度; 仅用已实现信息, 无未来函数)
    _mc = (cfg.get("risk") or {}).get("month_profit_cap") or {}
    mc_cap, mc_cut = float(_mc.get("cap_pct", 0) or 0), float(_mc.get("cut_frac", 1.0) or 1.0)
    _ml = (cfg.get("risk") or {}).get("month_loss_cap") or {}
    ml_cap, ml_cut = float(_ml.get("loss_pct", 0) or 0), float(_ml.get("cut_frac", 1.0) or 1.0)
    month_key, month_start_nav = None, None
    prev_pool_n: int | None = None   # 第三百三十轮: 上一信号日候选池深度(算扩池幅度)

    # ------------------------------------------------------------------
    # 第二百四十八轮: 破位/深低开补位腿（fillin.enabled=false 时全段不生效）
    #   与主策略共用同一个 cash / holding / curve —— 不是"两条净值曲线相加",
    #   而是一个账户在两个策略之间轮换: 主策略有信号就做主策略, 没有就做补位,
    #   两边同一天都有信号时让补位（248: 48 天里主策略 +0.52% vs 补位 +2.84%）。
    # ------------------------------------------------------------------
    fp = fillin.params(cfg)
    fill_on = bool(fp["enabled"])
    fill_ntimes: dict[str, int] = {}
    fill_last: dict[str, int] = {}          # 251: 每条腿上次成交的交易日序号
    pending_fill: dict | None = None        # 前一交易日收盘算出的补位名单
    fill_stat = {"trigger": 0, "fill": 0, "skip": 0, "let_way": 0, "busy": 0,
                 "break": 0, "deep": 0, "cost": 0.0}

    def do_buy_fill(pl: dict | None, d: str, idx: int = 0):
        """T+1 开盘: 按名单从上往下挑, 固定仓位买入。不参与主策略任何分档逻辑。"""
        nonlocal cash, fee_total
        if not fill_on or not pl:
            return False
        # 主策略还持着仓 -> T+1 收盘才卖, 钱不在这（等价于 248 的 busy 判定）
        if any(not h.get("_fillin") for h in holding):
            fill_stat["busy"] += 1
            return False
        day = by_date.get(d)
        if day is None:
            return False
        got = fillin.choose(pl, day, fp)
        if got is None:
            fill_stat["skip"] += 1
            return False
        code, info = got
        if fill_ntimes.get(code, 0) >= int(fp["max_times"]):
            fill_stat["skip"] += 1
            return False
        sub = per_code.get(code)
        if sub is None or d not in sub.index:
            fill_stat["skip"] += 1
            return False
        row = sub.loc[d]
        lot = int(ex.get("lot_size", 0) or 0)
        eq = cash + pending_cash + sum(
            h["units"] * float(per_code[h["code"]].loc[d]["open_adj"])
            for h in holding if d in per_code[h["code"]].index)
        want = float(fillin.pos_of(info["path"], fp)) * eq
        px = float(row["open_adj"]) * (1 + slip_buy)
        if px <= 0 or want <= 0:
            return False
        units = want / (px * (1 + comm))
        if lot > 0:
            units = float(int(units // lot) * lot)
            if units <= 0:
                fill_stat["skip"] += 1
                return False
        alloc = units * px * (1 + comm)
        if alloc > cash:            # 现金不足(主策略当日用了钱)则按可用现金缩量, 不够一手就放弃
            if cash <= 0 or lot > 0:
                fill_stat["skip"] += 1
                return False
            units = cash / (px * (1 + comm))
            alloc = units * px * (1 + comm)
        fee = alloc * comm
        fee_total += fee
        fill_stat["cost"] += fee
        cash -= alloc
        fill_ntimes[code] = fill_ntimes.get(code, 0) + 1
        fill_last[info["path"]] = idx          # 251: 冷却从成交日记
        fill_stat["fill"] += 1
        fill_stat["break" if info["path"] == "破位" else "deep"] += 1
        _f = (float(row["close_adj"]) / float(row["close"]) if float(row["close"]) else 0.0)
        holding.append({
            "code": code, "name": names.get(code, ""), "pool": "fill", "_fillin": True,
            "signal_date": pl.get("_signal_date", ""), "buy_date": d,
            "units": units, "buy_eff": px, "buy_adj": float(row["open_adj"]),
            "buy_px_raw": round(float(row["open"]) if _f else float(row["open"]), 4),
            "fill": "open", "buy_idx": idx, "due_idx": idx + 1,
            "pos_frac": round(float(fillin.pos_of(info["path"], fp)), 4),
            "score": np.nan, "_top2": np.nan, "_gap": info["gap"] / 100.0,
            "_path": info["path"], "_rk": info["rk"],
        })
        return True

    def do_buy(picks: list[dict], d: str, idx: int = 0):
        nonlocal cash, fee_total, interest_total
        frac_buy_open = min(1.0, max(0.0, float(ex.get("buy_open_frac", 1.0) or 0.0)))
        if not picks:
            return
        _sel = cfg.get("selection") or {}
        _env_k = os.environ.get("BT_TOPK")
        _topk = int(_env_k) if _env_k is not None else int(_sel.get("exec_top_n") or 0)
        # 第八十五轮: 绩效门控的池深(可选, 默认关闭) —— 仅用"已结算历史成交"判断深度,
        # 无未来函数: 近 window 笔平均收益 > min_avg 时扩到 hot_top_n, 否则收缩到 cold_top_n。
        # 目的: era 前(单笔为负)自动保持浅池, era 后(单笔为正)自动扩池吃满顺延空间。
        _dg = ex.get("depth_gate") or {}
        if _dg and _env_k is None:
            _w = int(_dg.get("window", 20))
            _real = [t["ret_pct"] for t in trades if t.get("ret_pct") is not None]
            if len(_real) >= _w:
                _hot = sum(_real[-_w:]) / _w > float(_dg.get("min_avg", 0.0))
                _topk = int(_dg.get("hot_top_n", _topk)) if _hot else int(_dg.get("cold_top_n", _topk))
        # 当日风控状态与承接线: 超限小仓参与日可用专属承接线 block_gap_below
        # (弱市环境参与时要求更深承接, 提高胜率; 缺省沿用常规承接线)
        #
        # ★ 第二百八十一轮审计: 这里取的是**买入日 d 当天**的 trade_ok, 而 d 的 trade_ok
        #   由 d 日收盘的 breadth(above_ma20 均值)与 mkt_idx(全市场等权指数)算出 ——
        #   买入发生在 d 日开盘, 这两项当天还不可知。也就是说它构成一个**未来函数**:
        #   "当天收盘走弱 → 当天开盘就少买", 等于提前知道了当天要跌。
        #   对照: tools/paper_tape.py 用的是**信号日 T** 的 floor_pct(收盘后判定, 无未来),
        #   两边因此会在"T 风控、T+1 风控解除"的日子里给出不同结论
        #   (实例: 2026-12-02 移远通信, 实盘 void、结算端 exec −6.24%)。
        #   默认保持旧行为(use_prev_day=false)以免静默改写全部历史口径; 置 true 后改用
        #   d-1 日的 trade_ok(即"昨天收盘知道的状态决定今天开不开工"), 与实盘一致。
        _use_prev = bool((cfg.get("regime") or {}).get("buy_use_prev_day", False))
        _rd = (main_dates[idx - 1] if (_use_prev and idx > 0) else d)
        reg_row = reg.loc[_rd] if _rd in reg.index else None
        day_ok = reg_row is None or bool(reg_row["trade_ok"])
        floor = ex.get("buy_gap_below", 0)
        if not day_ok:
            # 第一百一十三轮"分档参与": 软参与日(指数<MA20 但宽度尚可且非恐慌)沿用常规承接线
            # —— 这类日子是权重拖累/温和调整, 不必要求"恐慌深跌"才接, 否则与 blocked_frac 同义。
            if reg_row is not None and bool(reg_row.get("soft_ok", False)):
                pass
            # 第一百零二轮: 风控日的"专属承接线"不再依赖超限复参与机制(max_block_days=0 时
            # day_frac 为空、原逻辑形同虚设)。只要配置了 block_gap_below 就在风控日生效 ——
            # 风控期只接"恐慌深跌"这一种票, 其余日照常空仓。
            elif day_frac and day_frac.get(d, 0) > 0:
                floor = ex.get("block_gap_below", floor)
            elif ex.get("block_gap_below"):
                floor = float(ex.get("block_gap_below"))
        # ---- 多策略顺延(第七十八轮): 主力池 -> 备用池依序切换 ----
        # 主力池截到 exec_top_n; 备用池(fb1/fb2...)按各自 top_n 截断, 并按 segment 分段启用:
        #   all=全时段可用 / trend=仅指数>=MA30 / weak=仅指数<MA30
        # 主力池当日无票达标时, 循环自然落到备用池 —— 即"一个策略没票就切另一个"。
        _fbs = _sel.get("fallbacks") or []
        _main = [p for p in picks if p.get("pool", "main") == "main"]
        _fbp = [p for p in picks if p.get("pool", "main") != "main"]
        # 第一百八十七轮: 名次偏移(pick_offset) —— 让"同一形态的第 k 名"可以单独跑成一条策略。
        # 用途: 主策略吃评分第 1 名; 第二策略吃第 2 名(同一天、不同票, 选股不重叠),
        # 两条腿各自复利, 是真正并行的两个策略, 而不是同一个策略里加仓。
        # 缺省 0 = 逐位不变(现役口径), 只有显式配置才生效。
        _poff = int(_sel.get("pick_offset") or 0)
        if _topk > 0:
            _main = _main[_poff:_poff + _topk]
        elif _poff:
            _main = _main[_poff:]
        if _fbs and _fbp:
            _up = (reg_row is not None and not pd.isna(reg_row.get("mkt_ma", np.nan))
                   and float(reg_row["mkt_idx"]) >= float(reg_row["mkt_ma"]))
            _kept = []
            for p in _fbp:
                i = int(str(p.get("pool"))[2:]) - 1
                fb = _fbs[i] if 0 <= i < len(_fbs) else {}
                seg = fb.get("segment", "all")
                if (seg == "trend" and not _up) or (seg == "weak" and _up):
                    continue
                if sum(1 for q in _kept if q.get("pool") == p.get("pool")) >= int(fb.get("top_n") or 0):
                    continue
                p = {**p, "_gap_below": fb.get("gap_below"),
                     "_gap_above": fb.get("gap_above"),
                     # gap_own=true: 本池**不继承**当日风控承接线(block_gap_below), 用自己的
                     # gap_above/gap_below 判定(第一百三十二轮)。用于 trend 这类"低开即破坏"的
                     # 策略: 风控日的 -2.5% 是 dip 的专属承接线, 套到趋势票上会把它全部挡掉。
                     # 注意风控日的**仓位**仍按 blocked_frac 执行 —— 风控管仓位, 不管缺口口径。
                     "_gap_own": bool(fb.get("gap_own", False))}
                _kept.append(p)
            _fbp = _kept
        picks = _main + _fbp
        # 第一遍: 先按竞价条件筛出实际可买名单(保持评分排序, 与实盘一致)
        # _rank=该池内评分名次(1起, 第五十八轮诊断字段): 主力/备用各自编号, 便于审计顺延深度
        _cnt: dict[str, int] = {}
        for p in picks:
            k = p.get("pool", "main")
            _cnt[k] = _cnt.get(k, 0) + 1
            p["_rank"] = _cnt[k]
        qualified = []
        for p in picks:
            sub = per_code.get(p["code"])
            row = sub.loc[d] if sub is not None and d in sub.index else None
            if row is None or row["is_paused"] == 1 or row["vol"] <= 0:
                trades.append(_trade(p, "skip", d, note="停牌/无成交"))
                continue
            if row["open"] >= row["high_limit"] - 1e-9:
                trades.append(_trade(p, "skip", d, note="开盘一字涨停"))
                continue
            sig_row = by_date[p["signal_date"]]
            prev_close = sig_row.loc[sig_row["ts_code"] == p["code"], "close_adj"]
            gap = row["open_adj"] / float(prev_close.iloc[0]) - 1 if len(prev_close) else 0
            # 信号日个股涨跌(用于"刀口保护": 与市场典型个股涨跌相减得超额跌幅)
            _pct_sig = None
            if knife_tiers or mkt_floor_tiers or mkt_boost_tiers:
                _pr = sig_row.loc[sig_row["ts_code"] == p["code"], "pct"]
                if len(_pr):
                    _pct_sig = float(_pr.iloc[0])
            if gap * 100 >= ex["skip_open_gain"]:
                trades.append(_trade(p, "skip", d, note=f"开盘高开{gap*100:.1f}%"))
                continue
            if ex.get("skip_open_loss", 0) and gap * 100 <= -abs(ex["skip_open_loss"]):
                trades.append(_trade(p, "skip", d, note=f"开盘低开{gap*100:.1f}%"))
                continue
            # dip 承接过滤: 仅买缺口 <= floor% 的深低开票(0=不过滤); 备用池可配专属承接线
            # ★第一百三十二轮修复(口径一致性): 备用池 gap_below 与当日 floor 必须取**更严**者,
            #   不能互相覆盖。原写法 `_fl = floor if _fl is None else _fl` 让备用池的
            #   gap_below=0 直接盖掉风控日的 block_gap_below=-2.5; 而 0 在下一行 `if _fl:`
            #   里是假值 -> 整条缺口判定被跳过。后果: 同一只票、同一个缺口, 回测按开盘价成交,
            #   实盘(daily_run 用 floor_now=block_gap_below, 对任何池都生效)却空仓。
            #   实测 1500 日 27 笔全部是备用池、全部缺口 >= -2.5%(即实盘都会空仓),
            #   虚增 +1263.82pp(8612.67% vs 7348.85%)、年化 +5.50pp —— 是回测虚高, 不是策略收益。
            _fl = p.get("_gap_below")
            _fa = p.get("_gap_above")      # 缺口下限(第一百三十二轮): 深低开=趋势破坏
            if p.get("_gap_own"):
                # 显式声明"用自己的缺口口径": 不受当日 floor 约束(见 _gap_own 注释)
                pass
            elif _fl is None:
                _fl = floor
            elif floor is not None:
                _fl = min(float(_fl), float(floor))
            # 第八十轮: 名次梯度承接线(可选) —— 池内名次越靠后要求缺口越深,
            # 用"更激进的折价"换深名次的质量, 让扩池新增的成交只发生在最极端的恐慌日。
            # 配置形如 [{rank_above: 5, gap_below: -3.0}, ...], 取第一个满足条件的档。
            for _t in (ex.get("gap_rank_tiers") or []):
                if int(p.get("_rank") or 0) >= int(_t.get("rank_above", 1)):
                    _tg = float(_t.get("gap_below", _fl))
                    _fl = min(_tg, float(floor)) if floor else _tg
            # 缺口下限(第一百三十二轮, 供 trend 等"低开即破坏"的策略): 低于该值直接放弃。
            # 不走限价承接 —— 趋势票要的是"当天就强", 等它跌到某个价再成交, 形态已经不是原来那只。
            if _fa is not None and gap * 100 < float(_fa):
                trades.append(_trade(p, "skip", d,
                                     note=f"缺口{gap*100:.1f}%低于下限{float(_fa)}%(趋势破坏)"))
                continue
            _lim_px = None   # 第八十轮: 盘中止损限价承接价(adj口径), None=按开盘价成交
            if _fl and gap * 100 > _fl:
                _lmt = float(ex.get("buy_limit_fill") or 0)
                # 限价承接(默认关闭): 开盘缺口不够深时, 在承接线价位挂全天限价买单,
                # 当日最低价触及则按该价成交(比开盘更深, 入场价确定)。仅当开盘未过热
                # (<= buy_limit_open_max%)时启用, 避免追"高开后再跳水"的票。
                if _lmt > 0 and gap * 100 <= float(ex.get("buy_limit_open_max", 0.0)):
                    _pc = float(prev_close.iloc[0])
                    _px = _pc * (1 + _fl / 100.0)
                    _f = (float(row["close_adj"]) / float(row["close"])
                          if float(row["close"]) else 0.0)
                    if _f > 0 and float(row["low"]) * _f <= _px + 1e-9:
                        _lim_px = _px
                        gap = _fl / 100.0
                if _lim_px is None:
                    trades.append(_trade(p, "skip", d, note=f"缺口{gap*100:.1f}%未达承接线{_fl}%"))
                    continue
            if skip_gap_deep is not None and gap * 100 < skip_gap_deep:
                trades.append(_trade(p, "skip", d, note=f"缺口{gap*100:.1f}%深于崩塌线{skip_gap_deep}%"))
                continue
            # 第一百轮(实验): 评分门按池深缩放 —— 评分是"池内 z 分", 而 _zs 的
            # 理论最大值为 (n-1)/sqrt(n)(n<≈10 时受此约束, 之后被 clip(±3) 截断),
            # 因此同一个"1.0 门槛"在 5 只的池里要 56% 的理论最大、在 40 只的池里只要 33%,
            # 池浅日被系统性卡死(池深与评分相关 0.53)。缩放后门槛与池深解耦,
            # 浅池日由"池深分档"降仓而不是一票否决。
            _gate = min_top1_score
            if _gate is not None and gate_scale:
                _n = int(p.get("_pool_n") or 0)
                if _n >= 2:
                    _zmax = min(3.0, (_n - 1) / math.sqrt(_n))
                    _ref = min(3.0, (gate_ref - 1) / math.sqrt(gate_ref))
                    if _ref > 0:
                        _gate = _gate * min(1.0, _zmax / _ref)
            # 第一百一十四轮(可选, 默认关闭): 深低开日放宽评分门 ——
            # 缺口是"错杀"的直接证据(第一百零一轮 92 笔 gap<=-1% 均值+1.85%/胜率75%),
            # 而评分只是池内相对强弱。当直接证据足够强时, 不必再用相对评分一票否决,
            # 允许这类票以更低评分门槛参与(仓位仍由 gap_floor_tiers / 池深分档决定)。
            _relax_gap = ex.get("gate_relax_gap_below")
            _relax_to = ex.get("gate_relax_score")
            if (_gate is not None and _relax_gap is not None and _relax_to is not None
                    and gap * 100 <= float(_relax_gap)):
                _gate = min(_gate, float(_relax_to))
            if _gate is not None and p.get("score", 0) < _gate:
                trades.append(_trade(p, "skip", d, note=f"top1评分{p.get('score',0):.2f}低于门槛{_gate:.2f}"))
                continue
            # 第二百三十轮: top1 领先幅度门槛(可选, 缺省不启用)。
            # 与 min_top1_score(绝对评分)不同, 这里卡的是"第1名相对第2名的领先"——
            # 领先很小说明当天没有明显更好的票, 买它等于在几只几乎同分的票里随机挑。
            _mm = ex.get("min_top1_margin")
            if (_mm is not None and p.get("_top2") is not None
                    and float(p["score"]) - float(p["_top2"]) < float(_mm)):
                trades.append(_trade(p, "skip", d,
                                     note=f"top1领先{p['score']-p['_top2']:.2f}低于{float(_mm):.2f}"))
                continue
            # 第二百三十轮: 领先幅度**上限**(可选)。实测 margin 与收益负相关(-0.14):
            # 领先越大 = 第1名越"鹤立鸡群" = 越像个股独跌(极端), 而策略赚的是普遍性错杀的钱。
            _mh = ex.get("max_top1_margin")
            if (_mh is not None and p.get("_top2") is not None
                    and float(p["score"]) - float(p["_top2"]) > float(_mh)):
                trades.append(_trade(p, "skip", d,
                                     note=f"top1领先{p['score']-p['_top2']:.2f}高于上限{float(_mh):.2f}"))
                continue
            # 第二百七十八轮: 结构位入场闸门(可选; 缺省空=与旧口径逐位等价)。
            # 判读卡的反证价(T 日最低)同时也是"承接是否还在"的分界: T+1 开盘就已经
            # 跳到反证价下方, 说明隔夜发生了新的破坏, 这笔判断的前提在买入前就失效了。
            # 与固定阈值缺口闸门(gap_below)的区别: 那个按"跌了多少"衡量, 这里按
            # "相对结构位在哪"衡量 —— 同一 -2% 缺口, 结构位深的票仍在位上, 结构位浅的票已破位。
            _pen = ex.get("pa_entry") or {}
            if _pen.get("require_above_falsify"):
                _fp0 = (p.get("pa") or {}).get("falsify_price")
                if _fp0 and float(row["open"]) < float(_fp0) * (
                        1 - float(_pen.get("tol_pct", 0.0)) / 100):
                    trades.append(_trade(p, "skip", d, note="开盘已在结构位下方(破位不接)"))
                    continue
            # 第三百二十八轮: 买入日开盘相对信号日最低价的位置 —— 用 T 日 low/close 与
            # 复权 gap 构造(scale-invariant, 免除权日失真): (1+gap)/(low_T/close_T) - 1
            _rel_low = None
            _vs_vwap = None   # 第三百二十九轮: 开盘价相对信号日VWAP(成交均价=amount/vol)的位置
            _sr_low = sig_row.loc[sig_row["ts_code"] == p["code"], "low"]
            _sr_cls = sig_row.loc[sig_row["ts_code"] == p["code"], "close"]
            if len(_sr_low) and len(_sr_cls) and float(_sr_cls.iloc[0]) > 0:
                _lc = float(_sr_low.iloc[0]) / float(_sr_cls.iloc[0])
                if _lc > 0:
                    _rel_low = (1.0 + float(gap)) / _lc - 1.0
                _sr_amt = sig_row.loc[sig_row["ts_code"] == p["code"], "amount"]
                _sr_vol = sig_row.loc[sig_row["ts_code"] == p["code"], "vol"]
                if len(_sr_amt) and len(_sr_vol) and float(_sr_vol.iloc[0]) > 0:
                    _vwap_t = float(_sr_amt.iloc[0]) / float(_sr_vol.iloc[0])
                    if _vwap_t > 0:
                        _vs_vwap = (1.0 + float(gap)) * float(_sr_cls.iloc[0]) / _vwap_t - 1.0
            # 第三百三十二轮候选: 信号日流通市值(亿), amount/turnover_rate/1e6 反推
            _circ_mv_yi = None
            _sr_tr = sig_row.loc[sig_row["ts_code"] == p["code"], "turnover_rate"]
            _sr_amt2 = sig_row.loc[sig_row["ts_code"] == p["code"], "amount"]
            if len(_sr_tr) and len(_sr_amt2) and float(_sr_tr.iloc[0]) > 0:
                _circ_mv_yi = float(_sr_amt2.iloc[0]) / float(_sr_tr.iloc[0]) / 1e6
            qualified.append({**p, "_row": row, "_gap": gap, "_lim_px": _lim_px,
                              "_pct_sig": _pct_sig,
                              "_circ_mv_yi": _circ_mv_yi,
                              "_rel_low": _rel_low,
                              "_vs_vwap": _vs_vwap,
                              "_mg": mkt_open_gap_map.get(d),   # 第三百二十四轮: 买入日全市场开盘缺口中位(%)
                              # 第二百七十八轮: T 日最高, 供"接受"判定(T+1 收盘站上它)
                              "_sig_high": (float(sig_row.loc[
                                  sig_row["ts_code"] == p["code"], "high"].iloc[0])
                                  if (sig_row["ts_code"] == p["code"]).any() else None)})
        if not qualified:
            return
        # 每笔固定占组合总资产 frac%(与达标数量解耦, 防恐慌晨逆向选择),
        # 按评分排序最多买 max_buy_per_day 只; 风控触发日按 blocked_frac 降仓参与(0=空仓)
        max_n = int(ex.get("max_buy_per_day", 0))
        if max_n > 0:
            # 第一百七十八轮: 择股口径可选 —— score(默认, 按盘后评分) / gap(按 T+1 开盘缺口深浅)。
            # 依据: 横截面 IC 体检(exp_factor_ic)显示现行评分在可买样本里 IC≈0(t=+0.15),
            # 而缺口单调有效(<=-4% +0.99% / -4~-3 +0.82% / -3~-2 +0.55% / -2~-1 +0.32%)。
            # 缺口是 T+1 集合竞价结束即可见的信息, 与"盘后出候选、次日人工观察入场"的
            # 工作流一致, 不含未来函数(买入本就发生在看到开盘价之后)。
            _po = os.environ.get("BT_PICK_ORDER") or str(ex.get("pick_order") or "score")
            if _po == "gap":
                qualified.sort(key=lambda p: float(p.get("_gap") or 0.0))   # 越负(越深)越前
            elif _po == "gap_band":
                # 缺口区间择优(第一百七十八轮): 优先挑缺口落在 [lo, hi] 的候选, 区间内按评分降序。
                # 依据: 收益集中在 -3%~-1% 这一段(+0.55%/+0.32%), 而 <=-4% 是"暴雷/崩塌"
                # (单笔虽高但方差巨大, 且这类日子稀少 -> 笔数腰斩、回撤翻倍, 实测 TOPK=5 gap
                # 排序 109.52%/-34.78%)。区间筛选保留"低开承接"证据, 剔除极端破位。
                _band = ex.get("pick_gap_band") or [-3.0, -1.0]
                _envb = os.environ.get("BT_GAP_BAND")
                if _envb:
                    _band = [float(x) for x in _envb.split(",")]
                _lo, _hi = float(_band[0]), float(_band[1])

                def _key(p):
                    g = float(p.get("_gap") or 0.0) * 100.0
                    _in = (_lo <= g <= _hi)
                    return (0 if _in else 1, -float(p.get("score") or 0.0))
                qualified.sort(key=_key)
            qualified = qualified[:max_n]
        # 第二百六十一轮: 多票的池深闸门(可选) —— 池浅时第二只更可能是"凑数"而非共振。
        # 只限"额外那几只", 第 1 名任何时候都买(不能因为池浅就空仓, 那是 253~259 轮已证伪的放宽/收紧)。
        if qualified and ex.get("multi_min_pool"):
            _pn0 = int(qualified[0].get("_pool_n") or 0)
            if _pn0 < int(ex["multi_min_pool"]):
                qualified = qualified[:1]
        frac = ex.get("alloc_frac_pct", 5.0) / 100.0
        # 第二百六十一轮: 同日多票等分仓位(可选, 缺省关)。
        # alloc_frac_pct 的语义是"当日总敞口": 买入 n 只时每只 1/n, 只数少时自动回满,
        # 不会因为"这天只有一只达标"而变成半仓(那是把敞口和机会数混为一谈)。
        # 动机: 第255轮实测 score 与收益相关 -0.018(五档非单调), 也就是"只买第 1 名"
        # 在统计上没有依据 —— 第 1/2/3 名的期望是同一个数。既然如此, 同一天只用 1 份
        # 预算就是白白放弃了 2/3 的正期望下注机会(单吊 = 每天只能复利一次)。
        if ex.get("alloc_split_by_count") and qualified:
            _na = max(1, len(qualified))
            frac /= float(_na)
        if not day_ok:
            if day_frac:
                frac *= day_frac.get(d, 0.0)  # 连续空仓超限后的降仓参与系数
            elif reg_row is not None and bool(reg_row.get("soft_ok", False)):
                # 分档参与(第一百一十三轮): 指数<MA20 但宽度尚可的非恐慌日 → 按 soft_trend_frac 降档
                frac *= float(_rm.get("soft_trend_frac", 0.0) or 0.0)
            else:
                frac *= ex.get("blocked_frac", 0.0)  # 大盘风控期参与系数: 0=空仓(默认), 0.5=半仓
        else:
            # 风控解除后的渐进建仓(第一百一十五轮, 可选): 只削"刚恢复"那几天的仓位上限
            frac *= reentry_map.get(d, 1.0)
        if frac <= 0:
            return   # 第五十二轮修复: 信号日可买但买入日突发风控/恐慌(frac==0)时,
                     # 原实现alloc=0且"0<0"不拦截, 产生units=0的幽灵成交(ret_pct=0.0,
                     # 污染交易次数/胜率/连亏计数; 资金路径本就无影响, 此处不产生任何记录)
        # 第一百一十六轮修复: equity 必须含 pending_cash。
        # 原实现漏掉它 —— 今日开盘按收盘价结算卖出的持仓已从 holding 移除, 其回笼款
        # 只进了 pending_cash, 于是 equity 被系统性低估成"仅剩的可动用现金"。sf=0 时
        # equity=0 被 cash<=0 提前拦住, 无影响; 但只要 sf 微小正值(如 0.005), equity
        # 就缩成那 0.5%, 买入额按 0.5% 计 —— 造出一批"名义满仓、实际 0.5% 仓位"的
        # 注水成交(1500 日 379→455 笔全部来自此处), 使 sf 细扫的笔数曲线失真。
        # 总资产 = 可用现金 + 今日收盘腿未到账款 + 持仓市值, 与收盘估值口径一致。
        equity = cash + pending_cash + sum(
            h["units"] * float(per_code[h["code"]].loc[d]["open_adj"])
            for h in holding if d in per_code[h["code"]].index
        )
        # 月度盈利/亏损熔断: 当月已实现收益超阈值后降仓(仅用已实现信息, 无未来函数)
        if month_start_nav:
            mret = (equity / month_start_nav - 1) * 100
            if mc_cap > 0 and mc_cut < 1.0 and mret > mc_cap:
                frac *= mc_cut
            if ml_cap > 0 and ml_cut < 1.0 and mret < -ml_cap:
                frac *= ml_cut
        # 绩效门控仓位(第九十七轮, 可选): 近 window 笔"已结算"成交的均值低于 cut_below 时,
        # 说明当前市场结构对本策略不利(如 2025 全年胜率 45%/单笔 +0.15%), 主动降仓等待;
        # 均值回到 cut_below 之上自动恢复。纯已实现信息, 无未来函数(与 depth_gate 同源)。
        _pg = ex.get("perf_gate") or {}
        if _pg:
            _w = int(_pg.get("window", 20))
            _real = [t["ret_pct"] for t in trades if t.get("ret_pct") is not None]
            if len(_real) >= _w:
                _m = sum(_real[-_w:]) / _w
                if _m < float(_pg.get("cut_below", 0.0)):
                    frac *= float(_pg.get("cut_mult", 0.5))
        for p in qualified:
            row = p.pop("_row")
            pick_frac = frac
            # 评分分档下注(可选): 评分越高仓位越重(降序匹配, 未命中则用最低档)
            if score_tiers:
                _sc = float(p.get("score") or 0.0)
                for _t in score_tiers:
                    if _sc >= float(_t["min"]):
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 领先幅度分档下注(第二百三十轮, 可选): margin=top1−top2 评分差。
            # 实测 margin 与收益负相关(−0.141)、五档单笔 1.68/1.92/1.28/0.88/0.51 单调递减,
            # 但直接做"买入门槛"会砍掉 36% 的笔数、年化 −26pp(笔数是命)。这里只降仓不拒单,
            # 保留笔数的同时把最差一档的仓位压下来。档位按 max 升序匹配第一条满足的。
            if margin_tiers and p.get("_top2") is not None:
                _mg = float(p["score"]) - float(p["_top2"])
                for _t in margin_tiers:
                    if _mg <= float(_t["max"]):
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 缺口分级下注(可选): 竞价缺口越深=错杀越极端/edge越强, 仓位越高; 缺省关闭
            if gap_tiers:
                g100 = p["_gap"] * 100
                for t in gap_tiers:
                    if g100 <= t["below"]:
                        pick_frac *= t["mult"]
                        break
            # 高开降仓(第九十七轮, 可选): 缺口 >= above 时按 mult 缩仓(不拒单)。
            # 逻辑: 本策略的 edge 来自"深低开后的恐慌修复"; 缺口>=0 意味着开盘就已修复,
            # 承接逻辑不成立 —— 实测 260 笔(48%)均值 +0.03%/胜率 44%, 等于零期望占半仓。
            # 与 buy_gap_below 的"挑单"不同: 这里每天照常按开盘价成交, 只是高开不下重注,
            # 因此不减少交易次数(用户约束)。降序匹配第一条满足的档。
            if gap_above_tiers:
                g100 = p["_gap"] * 100
                _sc = float(p.get("score") or 0.0)
                for t in gap_above_tiers:
                    # 可选 score_below: 该档只对"评分不足"的票生效 —— 高开+高分(强势股抢筹)
                    # 与高开+低分(单纯追高)是两种东西, 前者不必减仓。缺省=不限评分。
                    if "score_below" in t and _sc >= float(t["score_below"]):
                        continue
                    if g100 >= float(t["above"]):
                        pick_frac *= float(t.get("mult", 1.0))
                        break
            # 池深分档下注(第九十九轮, 可选): 当日候选池深度 = 同风格票的"共振强度",
            # T 日盘后即已知(无未来函数)。池子越宽说明越多强势股同步回调、次日修复有板块共振,
            # 池子窄则是孤立回调 —— 实测几何期望从池41+的+1.28%单调掉到池11-20的+0.04%。
            if pool_rate_tiers:
                _pn = int(p.get("_pool_n") or 0)
                _uv = int(p.get("_univ") or 0)
                if _pn > 0 and _uv > 0:
                    _rt = _pn / _uv * 1e4
                    for _t in pool_rate_tiers:
                        if _rt >= float(_t["min"]):
                            pick_frac *= float(_t.get("mult", 1.0))
                            break
            elif pool_tiers:
                _pn = int(p.get("_pool_n") or 0)
                for _t in pool_tiers:
                    if _pn >= int(_t["min"]):
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 阴跌刀口保护(第一百零三轮, 可选): 市场 T 日"典型个股"在涨/走平(中位数 > mkt_above),
            # 而本票超额下跌超过 res_below 个百分点 —— 这是"个股自己的事"(利空/资金出逃),
            # 不是大盘一起砸出来的系统性错杀, 次日深低开的修复含义不同, 故缩仓(不弃单)。
            # 放在 gap_floor 之前: 深低开是直接证据, 仍可把仓位补回满仓。
            if knife_tiers and p.get("_pct_sig") is not None:
                _mr = mkt_ret_map.get(p["signal_date"])
                if _mr is not None:
                    _res = float(p["_pct_sig"]) - _mr
                    for t in knife_tiers:
                        if _mr > float(t.get("mkt_above", -0.5)) and _res <= float(t.get("res_below", -4.0)):
                            pick_frac *= float(t.get("mult", 1.0))
                            break
            # 全市场恐慌日回满仓(第一百零三轮, 可选): 信号日市场"典型个股"跌幅达到 mkt_below 时,
            # 这一天的回调是大盘一起砸出来的系统性错杀, 次日深低开的修复有全市场共振,
            # 撤销评分/池深折价回到 floor(仍以当日参与系数 frac 为上限基准, 不越过风控降仓)。
            if mkt_floor_tiers and p.get("_pct_sig") is not None:
                _mr = mkt_ret_map.get(p["signal_date"])
                if _mr is not None:
                    for t in mkt_floor_tiers:
                        if _mr <= float(t.get("mkt_below", -1.0)):
                            pick_frac = max(pick_frac, frac * float(t.get("floor", 1.0)))
                            break
            # 深低开加仓(第一百零一轮, 可选): 竞价缺口 <= below 且当日池深 >= min_pool 时,
            # 仓位不低于 frac*floor(以当日参与系数 frac 为基准, 不覆盖风控降仓)。
            # 依据: 缺口是唯一在 6/7 年同向的调节变量 —— 缺口<=-1% 的 92 笔均值 +1.85%/胜率 75%,
            # 而缺口>=0.5% 的 120 笔均值 -0.15%; 现行规则只惩罚高开, 深低开拿不到额外预算。
            if gap_floor_tiers:
                _g100 = p["_gap"] * 100
                _pn = int(p.get("_pool_n") or 0)
                for _t in gap_floor_tiers:
                    if _g100 <= float(_t["below"]) and _pn >= int(_t.get("min_pool", 0)):
                        pick_frac = max(pick_frac, frac * float(_t.get("floor", 1.0)))
                        break
            # 恐慌日超配(第一百七十三轮, 可选; 缺省空=逐位等价)。
            # mkt_floor_tiers 只能把仓位"补回"当日 frac 基准(风控日 frac=0.4 -> 最多 0.4),
            # 语义是"撤销折价"; 本项语义是"在最终仓位之上再乘一个 >1 的倍数", 允许突破满仓。
            # 依据: 信号日市场典型个股跌幅越深, 次日错杀修复的期望越高(200 笔样本:
            # mkt<=-0.5% 的 78 笔 +2.06% vs 其余 +1.21%); 这是加仓不是降仓, 与第 119 轮
            # "自我降仓必崩"不冲突。
            # 可选 mkt_above: 给出区间下限 —— 只在 [mkt_above, mkt_below] 之间加仓。
            # 必要性: 200 笔样本里 mkt<=-2.5% 的 6 笔均值 -1.61%(接飞刀), 而 -0.5~-1.5
            # 的 60 笔均值 +1.9%。不加下限等于连崩塌日一起放大, 是把"错杀修复"和"趋势崩塌"
            # 混为一谈。缺省 None = 不设下限(仅 mkt_below 生效)。
            # 第一百七十四轮: 同一分支支持分位档(rank_below / rank_above, 0~1)。
            # 分位模式不要求个股 pct 存在(它只用市场横截面), 但绝对阈值模式仍保留
            # 原 `_pct_sig is not None` 的语义, 以保证不配 mkt_rank_win 时逐位等价。
            # 池深加仓: 策略自身维度(今天有多少票同时符合形态), 独立叠乘。
            if pool_n_boost_tiers:
                _pn = int(p.get("_pool_n") or 0)
                for _t in pool_n_boost_tiers:
                    if _pn < int(_t.get("min", 0)):
                        continue
                    _pm = _t.get("max")
                    if _pm is not None and _pn > int(_pm):
                        continue
                    pick_frac *= float(_t.get("mult", 1.0))
                    break

            # 第三百三十轮: 候选池扩张加仓(独立叠乘, 受 pos_frac_cap 封顶)。
            # _pool_chg = 今日池深 - 昨日池深, 信号日收盘即知; 缺省 [] 逐位等价。
            if pool_expand_tiers and p.get("_pool_chg") is not None:
                for _t in pool_expand_tiers:
                    if int(p["_pool_chg"]) < int(_t.get("chg_min", 0)):
                        continue
                    _pb = _t.get("pool_below")
                    if _pb is not None and int(p.get("_pool_n") or 0) >= int(_pb):
                        continue
                    pick_frac *= float(_t.get("mult", 1.0))
                    break

            # 缺口深度加仓: 与 market 维度正交(个股 vs 全市场), 独立叠乘。
            if gap_boost_tiers and p.get("_gap") is not None:
                _g = float(p["_gap"]) * 100.0
                for _t in gap_boost_tiers:
                    if _g > float(_t.get("gap_below", -1.5)):
                        continue
                    _ga = _t.get("gap_above")
                    if _ga is not None and _g < float(_ga):
                        continue
                    pick_frac *= float(_t.get("mult", 1.0))
                    break

            if mkt_boost_tiers:
                _mr = mkt_ret_map.get(p["signal_date"])
                for _t in mkt_boost_tiers:
                    # 第三百二十三轮: pool_below —— 该档只在"浅池日"(pool_n < pool_below)生效,
                    # 深池日(>=41, 已满仓)不参与; 缺省 None = 对所有池生效(旧口径逐位等价)。
                    _pb = _t.get("pool_below")
                    if _pb is not None and int(p.get("_pool_n") or 0) >= int(_pb):
                        continue
                    # 第三百二十六轮: skip_if_open_below —— 买入日(T+1 9:25)全市场中位缺口
                    # <= 该值时本档不生效(平稳档不再给已被缺口档确认的恐慌晨打折); 缺省 None 等价旧口径。
                    _sib = _t.get("skip_if_open_below")
                    if _sib is not None:
                        _ogv = p.get("_mg")
                        if _ogv is not None and _ogv <= float(_sib):
                            continue
                    # 第三百二十四轮: 买入日开盘缺口档（T+1 9:25 集合竞价后可见）。
                    # open_below/open_above 与 mkt_below/mkt_above 互斥; 同一列表按顺序首条命中即止。
                    if "open_below" in _t or "open_above" in _t:
                        _og = p.get("_mg")
                        if _og is None:
                            continue
                        _ob = _t.get("open_below")
                        if _ob is not None and _og > float(_ob):
                            continue
                        _oa = _t.get("open_above")
                        if _oa is not None and _og < float(_oa):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
                    if "rank_below" in _t or "rank_above" in _t:
                        _rk = mkt_rank_map.get(p["signal_date"])
                        if _rk is None:
                            continue
                        _rb = _t.get("rank_below")
                        if _rb is not None and _rk > float(_rb):
                            continue
                        _ra = _t.get("rank_above")
                        if _ra is not None and _rk < float(_ra):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
                    if p.get("_pct_sig") is None or _mr is None:
                        continue
                    if _mr > float(_t.get("mkt_below", -1.5)):
                        continue
                    _ma = _t.get("mkt_above")
                    if _ma is not None and _mr < float(_ma):
                        continue
                    pick_frac *= float(_t.get("mult", 1.0))
                    break

            # 第三百二十四轮: 买入日(T+1)开盘全市场缺口加仓 —— 执行期信息(9:25 集合竞价后可见),
            # 与信号日收盘口径的 mkt_boost_tiers 独立叠乘(同一日可叠乘);
            # 可选 mkt_below/mkt_above 追加"信号日全市场中位涨跌"前置条件(复合条件)。
            if mkt_open_boost_tiers:
                _og = p.get("_mg")
                if _og is not None:
                    _mr2 = mkt_ret_map.get(p["signal_date"])
                    for _t in mkt_open_boost_tiers:
                        _ob = _t.get("open_below")
                        if _ob is not None and _og > float(_ob):
                            continue
                        _oa = _t.get("open_above")
                        if _oa is not None and _og < float(_oa):
                            continue
                        _hi = _t.get("mkt_below")
                        if _hi is not None and (_mr2 is None or _mr2 > float(_hi)):
                            continue
                        _lo = _t.get("mkt_above")
                        if _lo is not None and (_mr2 is None or _mr2 < float(_lo)):
                            continue
                        _pb = _t.get("pool_below")
                        if _pb is not None and int(p.get("_pool_n") or 0) >= int(_pb):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 第三百二十八轮: 执行期结构位加仓(独立叠乘, 受 pos_frac_cap 封顶)。
            #   open_below_low: 买入日开盘 < 信号日最低价(破位); gap_above/gap_below 约束自身缺口%区间;
            #   pool_below 限制适用池深。缺省 [] = 与旧口径逐位等价。
            if open_structure_tiers:
                _rl = p.get("_rel_low")
                _vs = p.get("_vs_vwap")
                if _rl is not None or _vs is not None:
                    _g100s = float(p["_gap"]) * 100.0 if p.get("_gap") is not None else None
                    _rl100 = _rl * 100.0 if _rl is not None else None
                    _vs100 = _vs * 100.0 if _vs is not None else None
                    for _t in open_structure_tiers:
                        if _t.get("open_below_low") and not (_rl is not None and _rl < 0.0):
                            continue
                        # 第三百二十九轮: T日VWAP基准(vwap_below: 开盘≤VWAP×(1+x%); vwap_above: ≥)
                        #   与相对T日最低价区间(low_above/low_below, 单位%), 均为 9:25 执行期可见。
                        _vb = _t.get("vwap_below")
                        if _vb is not None and (_vs100 is None or _vs100 > float(_vb)):
                            continue
                        _va = _t.get("vwap_above")
                        if _va is not None and (_vs100 is None or _vs100 < float(_va)):
                            continue
                        _la = _t.get("low_above")
                        if _la is not None and (_rl100 is None or _rl100 <= float(_la)):
                            continue
                        _lb = _t.get("low_below")
                        if _lb is not None and (_rl100 is None or _rl100 > float(_lb)):
                            continue
                        _ga = _t.get("gap_above")
                        if _ga is not None and (_g100s is None or _g100s <= float(_ga)):
                            continue
                        _gb = _t.get("gap_below")
                        if _gb is not None and (_g100s is None or _g100s > float(_gb)):
                            continue
                        _pb = _t.get("pool_below")
                        if _pb is not None and int(p.get("_pool_n") or 0) >= int(_pb):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 第三百三十三轮候选: 强势市场日复合加仓(独立叠乘, 受 pos_frac_cap 封顶)
            if strong_breadth_tiers:
                _bd = breadth_map.get(p["signal_date"])
                _vs2 = p.get("_vs_vwap")
                if _bd is not None and _vs2 is not None:
                    for _t in strong_breadth_tiers:
                        if _bd < float(_t.get("breadth_min", 0)):
                            continue
                        if _vs2 * 100.0 < float(_t.get("vwap_above", 0.0)):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 第三百三十四轮候选: 弱势市场日复合折扣(独立叠乘)
            if weak_breadth_tiers:
                _bd = breadth_map.get(p["signal_date"])
                _vs2 = p.get("_vs_vwap")
                if _bd is not None and _vs2 is not None:
                    for _t in weak_breadth_tiers:
                        if _bd > float(_t.get("breadth_max", 1.0)):
                            continue
                        if _vs2 * 100.0 < float(_t.get("vwap_above", 0.0)):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 第三百三十五轮候选: 强市特异大跌折扣(独立叠乘)
            if strong_idio_tiers and p.get("_pct_sig") is not None:
                _bd = breadth_map.get(p["signal_date"])
                _mr = mkt_ret_map.get(p["signal_date"])
                if _bd is not None and _mr is not None:
                    _idio = float(p["_pct_sig"]) - _mr
                    for _t in strong_idio_tiers:
                        if _bd < float(_t.get("breadth_min", 0)):
                            continue
                        if _idio > float(_t.get("idio_below", -3.0)):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 第一百七十五轮: 波动率状态加仓(与上面的事件加仓独立叠乘)。
            if vol_boost_tiers:
                _mv = mkt_vol_map.get(p["signal_date"])
                if _mv is not None:
                    for _t in vol_boost_tiers:
                        if _mv < float(_t.get("vol_above", 0.0)):
                            continue
                        _vb = _t.get("vol_below")
                        if _vb is not None and _mv > float(_vb):
                            continue
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 第二百七十七轮: 价格行为弃单(可选; 缺省空=与旧口径逐位等价)。
            # 与 selection 级门槛的关键区别: 这里**只在评分第 1 名上判**, 不剔除候选池,
            # 因此不改变横截面 z 分的分母, 也不改变 pool_n(池深分档)——
            # 同一条件放在 selection 里实测 1500 日 154.0%→114.1%, 跌的不是判读本身,
            # 是"剔除候选→池深变浅→仓位档位下移"这条副作用链。
            # 判据来自判读卡(price_action.card): ud_vol20=20日涨/跌量比, reject10=近10日冲高回落次数。
            _pg = ex.get("pa_gate") or {}
            if _pg:
                _pa = p.get("pa") or {}
                _ud, _rj = _pa.get("ud_vol20"), _pa.get("reject10")
                _ub, _rm = _pg.get("ud_vol_below"), _pg.get("reject10_min")
                if ((_ub is not None and _ud is not None and float(_ud) < float(_ub))
                        or (_rm is not None and _rj is not None and int(_rj) >= int(_rm))):
                    pick_frac = 0.0
            # 第一百九十六轮: **名义无杠杆**的漏洞。事件加仓(mkt_boost_tiers ×1.5)会让
            #   pick_frac>1, 下面两行随即按 max(1.0, pick_frac) 放宽融资额度 —— 于是
            #   execution.leverage=1.0 的账户在实际成交里仍有 71/365 笔透支 50%。
            #   第 195 轮只调了 leverage 这一个数, 没有堵住这条旁路。
            #   pos_frac_cap>0 时把单笔目标仓位钉死在自有资金以内(1.0=真的不用融资)。
            #   缺省 0 = 不启用, 与旧口径逐位一致。
            _pcap = float(ex.get("pos_frac_cap", 0) or 0)
            if _pcap > 0:
                pick_frac = min(pick_frac, _pcap)
            # 第三百三十二轮候选: 流通市值大票对最终仓位打折(封顶后, 见 circ_mv_tiers 注释)
            if circ_mv_tiers and p.get("_circ_mv_yi") is not None:
                for _t in circ_mv_tiers:
                    if float(p["_circ_mv_yi"]) >= float(_t.get("mv_min_yi", 0)):
                        pick_frac *= float(_t.get("mult", 1.0))
                        break
            # 融资可用额度按"本笔目标仓位"重算: pick_frac>1 时杠杆额度须同步放大,
            # 否则 min(pick_frac*equity*lev, cash+margin_avail) 会被 (lev-1)*equity 卡死,
            # 超配永远不生效。pick_frac<=1 时 _lev_eff==lev, 与旧口径逐位一致。
            _lev_eff = lev_now[0] * max(1.0, pick_frac)
            margin_avail = max(0.0, (_lev_eff - 1.0) * equity - max(0.0, -cash)) if _lev_eff > 1.0 else 0.0
            if cash + margin_avail <= 0:
                break
            alloc = min(pick_frac * equity * lev_now[0], cash + margin_avail)
            # 第一百零三轮修复: 分档乘数为 0(或叠乘后为 0)时会生成 units=0 的"零仓成交" ——
            # 既记进交易次数/胜率(0 收益被算作亏损), 又与实际资金路径矛盾。
            # 与 day 级 frac<=0 的守卫同源, 只是那一层拦不住单笔被乘成 0。
            if pick_frac <= 0:
                continue
            # 剩余现金不足"本笔目标仓位"的 30% 才放弃(第九十七轮修正: 原以满仓 frac 为基准,
            # 在评分档×缺口档叠加把目标仓位压到 30% 以下时会把本可成交的单直接丢弃 ——
            # 高开降仓的实验里因此凭空少掉 159 笔交易; 判据应与本笔实际目标仓位同尺度)。
            # 第一百一十四轮(可选): 阈值改为可配置 min_fill_frac(缺省 0.3, 与旧口径逐位等价)。
            # 该阈值直接决定"资金未回笼日要不要用小仓参与", 是成交笔数的开关之一。
            _min_fill = float(ex.get("min_fill_frac", 0.3) if ex.get("min_fill_frac") is not None else 0.3)
            if alloc < pick_frac * equity * _min_fill:
                if os.environ.get("BT_DEBUG_CASH"):
                    cash_blocked.append({
                        "d": d, "code": p["code"], "name": p.get("name"),
                        "rank": p.get("_rank"), "pool": p.get("pool", "main"),
                        "score": p.get("score"), "gap": round(gap * 100, 2),
                        "target": round(pick_frac, 3),
                        "cash_frac": round(cash / equity, 4) if equity else 0.0,
                        "hit": round(alloc / (pick_frac * equity), 3) if pick_frac * equity else 0.0,
                    })
                break
            _lp = p.get("_lim_px")
            # 分批建仓(第九十九轮, 可选; 缺省 1.0=全开盘买, 与旧口径逐位等价):
            # T+1 开盘买 frac_b, 当日收盘买 1-frac_b。与卖出端 sell_open_frac 对称 ——
            # 都在回答"日内这一段该不该全押某一个时点"。成本价按成交金额加权。
            if _lp:
                buy_adj = float(_lp)
            elif frac_buy_open >= 1.0:
                buy_adj = float(row["open_adj"])
            else:
                buy_adj = (frac_buy_open * float(row["open_adj"])
                           + (1 - frac_buy_open) * float(row["close_adj"]))
            buy_eff = buy_adj * (1 + slip_buy)
            units = alloc / (buy_eff * (1 + comm))
            # 第二百二十四轮(可选): 最小交易单位。回测历来按连续股数下单, 而 A 股必须
            # 100 股整数倍 —— 本金越小、仓位越轻、股价越高, "买不满"的损耗越大。
            # execution.lot_size>0 时按整手成交并把 alloc 同步改写为真实投入;
            # 一手都买不起则本笔放弃(资金不动, 记 skip)。缺省 0 = 旧口径逐位一致。
            _lot = int(ex.get("lot_size", 0) or 0)
            if _lot > 0:
                _lots = int(units // _lot)
                if _lots <= 0:
                    trades.append(_trade(p, "skip", d, note="资金不足一手"))
                    continue
                units = float(_lots * _lot)
                alloc = units * buy_eff * (1 + comm)
            fee = alloc * comm
            fee_total += fee
            cash -= alloc
            _f = (float(row["close_adj"]) / float(row["close"]) if float(row["close"]) else 0.0)
            holding.append({
                **p, "buy_date": d, "units": units, "buy_eff": buy_eff, "buy_adj": buy_adj,
                "buy_px_raw": round(float(_lp) / _f, 4) if (_lp and _f) else float(row["open"]),
                "fill": "limit" if _lp else "open", "buy_idx": idx,
                "pos_frac": round(pick_frac, 4),   # 第一百零四轮: 记下这笔的下注比例, 供"仓位与右尾是否匹配"审计
            })
        # 未成交部分留在现金中, 复利滚动
        # 注: A股T+1制度, 当日买入的股票当日不可卖出, 因此不存在任何
        #     "买入当日止损/止盈"逻辑; 所有持仓最早于次一交易日开盘卖出。

    def do_sell(d: str, idx: int = 0, has_buy: bool = False):
        hold_extra = int(ex.get("hold_extra_days", 0) or 0)  # T+2开盘后再多持有N个交易日(0=原口径)
        frac_open = min(1.0, max(0.0, float(ex.get("sell_open_frac", 1.0) or 0.0)))  # 开盘卖出占比
        # 第一百零二轮(可选): 今日有买入计划时, 开盘一次性清仓(而非50/50) —— 把资金全部
        # 腾给新仓位。理由: 分批出场让一半资金锁到收盘, 下一笔买入只能拿到 ~50% 的目标仓位,
        # 仓位大小由"昨天卖没卖"决定而非由信号强度决定, 是现金流的路径噪声。
        # 只在"确实有下一笔要买"的日子清仓, 没有信号的日子仍按 50/50 吃日内那一段。
        if has_buy and ex.get("sell_full_on_rebuy"):
            frac_open = 1.0
        nonlocal cash, fee_total, pending_cash, loss_streak
        remaining = []
        for h in holding:
            cur_idx = idx   # 停牌顺延分支会把 idx 覆盖成子表索引, 后续判断统一用 cur_idx
            due_i = int(h.get("due_idx", h.get("buy_idx", 0) + 1 + hold_extra))
            # 第二百七十八轮: 接受确认延后卖(可选; 缺省空=与旧口径逐位等价)。
            # "接受"= T+1 收盘站上 T 日最高 —— 手册里"价格在新高之上被接受"的定义。
            # 实测(346 笔): 这类票 38 笔(11%), 单笔 +8.14%/胜率 94.7%, 其余 308 笔 +1.12%;
            # 且 T+2 收盘后再持一天 +0.64% vs 其余 -0.06%。右尾已经确认, 多给它一天。
            # 只对**首次到期**的持仓生效一次, 尾腿(_deferred)不重复延。
            _pe2 = ex.get("pa_exit") or {}
            if _pe2.get("defer_on_accept") and not h.get("_acc_defer") and not h.get("_deferred"):
                _sh = h.get("_sig_high")
                _bd = h.get("buy_date")
                _sub0 = per_code.get(h["code"])
                if (_sh and _sub0 is not None and _bd in _sub0.index
                        and float(_sub0.loc[_bd]["close"]) > float(_sh)):
                    due_i += max(1, int(_pe2.get("defer_days", 1)))
                    h["due_idx"] = due_i
                    h["_acc_defer"] = True
            if cur_idx < due_i:
                remaining.append(h)   # 未到卖出时点(持有期延长/跨日分批的尾腿)
                continue
            sub = per_code.get(h["code"])
            row = sub.loc[d] if sub is not None and d in sub.index else None
            sell_px_adj, sell_d, note = None, d, ""
            if row is not None and row["is_paused"] == 1:
                row = None
            if row is not None and row["vol"] <= 0:
                row = None
            if row is None:
                # 停牌顺延: 最多向后找5个交易日
                # 第二百一十五轮修复: 原实现 `idx = sub.index` 会把 do_sell 的 idx 参数
                # (int) 覆盖成 DateIndex, 持有期延长后持仓叠加、停牌顺延一旦触发,
                # 后续持仓的 `cur_idx < due_i` 即抛 TypeError(_DateIndex < int)。
                # 改用局部变量 _sidx, 不再污染 idx。
                _sidx = sub.index
                if sub is not None and d in _sidx:
                    pos = _sidx.get_loc(d)
                    for j in range(1, 6):
                        if pos + j >= len(_sidx):
                            break
                        r2 = sub.iloc[pos + j]
                        if r2["is_paused"] == 0 and r2["vol"] > 0:
                            row = r2
                            sell_d, note = str(_sidx[pos + j]), "停牌顺延"
                            break
                if row is None:  # 退市等极端情况: 按最后已知收盘估算
                    if sub is not None and len(sub):
                        row = sub.iloc[-1]
                        sell_d, note = str(sub.index[-1]), "退市按末收盘"
                    else:
                        remaining.append(h)
                        continue
            open_adj, close_adj = float(row["open_adj"]), float(row["close_adj"])
            # 卖出时点(事前既定规则, 两种均合规): true=T+2开盘竞价卖(默认);
            # false=T+2收盘卖(持有整个T+2交易日, 按收盘价成交)
            sell_px_adj = open_adj if ex.get("sell_at_open", True) else close_adj
            sold_at_close = sell_px_adj is close_adj
            if ex.get("sell_at_open", True) and ex.get("sell_limit_down_fallback", True) \
                    and float(row["open"]) <= float(row["low_limit"]) + 1e-9:
                sell_px_adj = close_adj
                sold_at_close = True
                note = (note + " 开盘跌停按收盘").strip()
            # 可选: T+2开盘深跌(未跌停)延迟至收盘卖(避免恐慌开盘割肉; 用当日已实现的open/prev_close)
            scd = ex.get("sell_close_if_open_drop")
            if (not sold_at_close) and scd and sell_d == d and float(row["pre_close"]) > 0 \
                    and (float(row["open"]) / float(row["pre_close"]) - 1) * 100 <= -scd:
                sell_px_adj = close_adj
                sold_at_close = True
                note = (note + f" 开盘深跌{sced_lbl(scd)}按收盘").strip()
            # 可选(第九十八轮): T+2 开盘"相对我的买入成本"浮亏 -> 延卖至当日收盘。
            # 与 sell_close_if_open_drop 的本质区别 —— 那个看"相对昨收的跳空"(d2),
            # 这个看"相对我的成本"(r2)。同一个 -2% 跳空, 在 T+1 大涨后是浮盈 +1%,
            # 在 T+1 崩盘后是浮亏 -7%, 两者的日内修复概率完全不同; 用 r2 才是
            # "我现在是赚是亏"的正确刻度。实测(545 笔, 仅盘中信息, 无未来函数):
            #   开盘卖 单笔 +0.712%/胜率 56.5%; 跳空延卖(现行) +0.741%/57.1%;
            #   浮亏延卖 +0.920%/67.0%; 且 r_open 落在 -3~-2% 的 49 笔日内平均修复 +1.11%。
            spb = ex.get("sell_close_if_profit_below")
            if (not sold_at_close) and spb is not None \
                    and open_adj / h["buy_adj"] - 1 < float(spb) / 100:
                sell_px_adj = close_adj
                sold_at_close = True
                note = (note + " 开盘浮亏按收盘").strip()
            # 条件延迟卖出(可选): T+2开盘相对买入成交价涨幅超阈值(强势高开)时,
            # 延迟至当日收盘卖出让利润奔跑; 卖出所得收盘后回笼, 次日开盘方可投入
            if (not sold_at_close) and ex.get("hold_if_open_gain", 0) > 0 \
                    and open_adj / h["buy_eff"] - 1 > ex.get("hold_if_open_gain") / 100:
                sell_px_adj = close_adj
                sold_at_close = True
                note = (note + " 高开强延卖").strip()
            # 分批出场(第九十八轮, 可选; 缺省 frac_open=1.0 时与旧口径逐位等价):
            # 一部分按开盘价卖(资金当日回笼可再投)、其余按收盘价卖(资金次日回笼)。
            # 动机: "日内是正还是负"随市场结构翻转(2021~24 日内正向、2025~26 负向),
            # 押单一时点等于押结构不变; 两条腿各走一半, 两种结构下都只吃一半亏。
            # 第一百零四轮(可选): 高浮盈开盘一次性清仓 —— 与 scd(深跌延卖) 严格对称的另一半。
            # 逐笔证据(575笔): T+2 开盘相对买入价浮盈 >=5% 的 49 笔(8.5%), 当日日内 -0.83%/胜率35%,
            #   再拿一天(开盘对开盘) -1.00%/胜率35%; 而浮盈 <5% 的 526 笔日内 +0.37%/53%。
            #   这 49 笔贡献了全部复利(等权 +3154%, 其余 526 笔合计 -53%) —— 右尾已经把利润
            #   全部前置到开盘这一刻, 再等收盘只是把它交回去。
            hfrac = frac_open
            # 第二百七十八轮: 价格行为反证出场(可选; 缺省空=与旧口径逐位等价)。
            # 判读卡给每笔写下反证价(T 日最低, falsify_price): T+1 收盘跌破即"承接失败",
            # 那么 T+2 就不该再等到收盘 —— 按开盘价先走, 把"判断已错"这件事立刻执行。
            # 与 sell_close_if_profit_below(浮亏延卖)方向相反, 两者测的是不同的东西:
            # 后者看"我现在赚没赚"(幅度), 这里看"结构破没破"(位置)。结构破位后继续持有
            # 等收盘, 是在用"已经证明错了的判断"赌日内反弹。
            _pe = ex.get("pa_exit") or {}
            if _pe and (not sold_at_close):
                _fp = (h.get("pa") or {}).get("falsify_price")
                _bd = h.get("buy_date")
                if _fp and _bd in sub.index:
                    _b1 = sub.loc[_bd]
                    _vr = _b1.get("vol_ratio")
                    _vmin = _pe.get("vol_ratio_min")
                    _ok_v = (_vmin is None or _vr is None or float(_vr) >= float(_vmin))
                    if _ok_v and float(_b1["close"]) < float(_fp) * (1 - float(_pe.get("tol_pct", 0.0)) / 100):
                        hfrac = 1.0
                        note = (note + " T+1破反证价开盘卖").strip()
            sfg = ex.get("sell_full_if_open_gain")
            if (not sold_at_close) and sfg and open_adj / h["buy_eff"] - 1 >= float(sfg) / 100:
                hfrac = 1.0
                note = (note + f" 开盘浮盈{sced_lbl(float(sfg))}全卖").strip()
            u_o = 0.0 if sold_at_close else h["units"] * hfrac
            u_c = h["units"] - u_o
            # 跨日分批出场(第一百一十五轮新增, 可选; defer_frac=0 即关闭, 与旧口径逐位等价):
            # 正常卖出日只卖 (1-defer_frac) 的仓位, 余下部分延后 defer_days 个交易日再按同样规则卖。
            # 动机: 收盘腿从 40% 加到 90%(第一百一十一轮)证明"T+2 日内仍向上"; 但那是**日内的斜率**,
            #   不等于"隔夜仍有溢价"。尾仓多拿一天是独立的赌注 —— T+3 隔夜涨则赚、跌则吐回,
            #   必须实测, 不能从 sf 的单调性外推。
            # 资金含义: 延迟部分 T+3 收盘后才回笼(实盘=T+4 开盘可用), 会挤占下一笔的仓位, 是真实成本。
            _df = float(ex.get("defer_frac", 0.0) or 0.0)
            _defer_units = 0.0
            if _df > 0 and not h.get("_deferred") and cur_idx == due_i:
                _defer_units = h["units"] * min(1.0, max(0.0, _df))
                u_o *= (1 - _df)
                u_c *= (1 - _df)
            gross_o = u_o * open_adj * (1 - slip_sell)
            gross_c = u_c * close_adj * (1 - slip_sell)
            _st = _stamp_at(row)
            net_o = gross_o * (1 - _st) * (1 - comm)
            net_c = gross_c * (1 - _st) * (1 - comm)
            proceeds = net_o + net_c
            fee = gross_o * (_st + comm) + gross_c * (_st + comm)
            fee_total += fee
            # 开盘卖出: 资金当日开盘即回笼可再投入; 收盘卖出(整日/跌停回退/延卖/分批尾腿):
            # 资金收盘后回笼, 次一交易日开盘才可用于买入(防止虚假资金复用)
            if u_o:
                cash += net_o
            if u_c:
                pending_cash += net_c
            if 0 < hfrac < 1 and not sold_at_close:
                note = (note + f" 分批{hfrac:.0%}开盘/{1 - hfrac:.0%}收盘").strip()
            if _defer_units > 0:
                note = (note + f" 跨日分批卖{1 - _df:.0%}余{_df:.0%}延后").strip()
            # 收益率分母只计"本次真正卖出的份额"(跨日分批时尾腿未卖, 不能算进本笔)
            denom = (h["units"] - _defer_units) * h["buy_eff"] * (1 + comm)
            r = proceeds / denom - 1 if denom and denom > 0 else 0.0
            # 第一百二十三轮修正: sell_px 曾经是"开盘腿的价格"(sold_at_close 为假时取 row["open"]),
            # 而 ret_pct 是"开盘腿+收盘腿"加权后的收益 —— 分批出场时两列不同源, 页面会出现
            # "卖价低于买价却是正收益"(开盘腿亏、收盘腿赚)。这里改成**成交加权均价**,
            # 并把两条腿的价格一并落盘, 让收益可由两列价格复现。
            _px_o, _px_c = float(row["open"]), float(row["close"])
            _u_tot = u_o + u_c
            _px_avg = ((u_o * _px_o + u_c * _px_c) / _u_tot) if _u_tot > 0 else _px_c
            trades.append({
                "signal_date": h["signal_date"], "code": h["code"], "name": h.get("name", ""),
                "rank": h.get("_rank"), "pool": h.get("pool", "main"),
                "strategy": h.get("strategy", "dip"),
                "buy_date": h["buy_date"], "buy_px": h["buy_px_raw"],
                "fill": h.get("fill", "open"),
                "sell_date": sell_d, "sell_px": round(_px_avg, 4),
                "sell_px_open": _px_o, "sell_px_close": _px_c,
                "sell_frac_open": (round(u_o / _u_tot, 4) if _u_tot > 0 else 0.0),
                "ret_pct": round(r * 100, 2), "note": note,
                # 第九十七轮: 成交明细记录"下注依据"(评分/竞价缺口/当日候选池深度),
                # 便于事后审计"为什么这笔下多重" —— 此前 trades 只有结果没有依据。
                "score": h.get("score"),
                "gap_pct": (round(float(h["_gap"]) * 100, 2) if h.get("_gap") is not None else None),
                "pool_n": h.get("_pool_n"),
                "pool_chg": h.get("_pool_chg"),
                "circ_mv_yi": (round(float(h["_circ_mv_yi"]), 1)
                               if h.get("_circ_mv_yi") is not None else None),
                "univ": h.get("_univ"),
                # 第二百三十轮: top1 领先第2名的幅度(评分差), 与本笔收益一起落盘,
                # 供"选择置信度是否与收益相关"的诊断使用。
                "margin": (round(float(h["score"]) - float(h["_top2"]), 3)
                           if h.get("_top2") is not None and h.get("score") is not None else None),
                "pos_frac": h.get("pos_frac"),
                "_fillin": bool(h.get("_fillin")),      # 248: 这条腿不是主策略
                # 第252轮: 补位明细带路径与名次, 才能回答"池收窄后挑中的是第几名、值不值"
                **({"fill_path": h.get("_path"), "fill_rk": h.get("_rk")}
                   if h.get("_fillin") else {}),
            })
            if _defer_units > 0:
                # 尾腿: 保留原成本价与前收, 仅把应卖日推到 defer_days 之后(仍按同样规则卖出)
                remaining.append({**h, "units": _defer_units,
                                  "due_idx": cur_idx + max(1, int(ex.get("defer_days", 1) or 1)),
                                  "_deferred": True, "buy_idx": cur_idx})
            if not h.get("_fillin"):        # 连亏熔断是主策略的参数, 不被补位污染
                if r <= 0:
                    loss_streak += 1
                else:
                    loss_streak = 0
        holding[:] = remaining

    print("[3/4] 逐日模拟交易...")
    t0 = time.time()
    for idx, d in enumerate(main_dates):
        ym = d[:6]
        if ym != month_key:
            month_key = ym
            # 月初基准 = 上一交易日收盘估值(首日用开盘前现金+持仓估值近似, 此处用前一curve值)
            prev = curve.get(main_dates[idx - 1]) if idx > 0 else None
            month_start_nav = prev if prev else float(bt_cfg["initial_capital"])
        # 次日开盘: 前一交易日收盘卖出回笼的资金此时方可投入(T+2收盘卖模式)
        cash += pending_cash
        pending_cash = 0.0
        # 闲置现金计息(第一百七十三轮, 可选; cash_yield=0 时逐位等价):
        # 只对正余额计提 —— 透支部分已由下面的融资利息单独扣, 两者不可叠加。
        if cash_yield > 0 and cash > 0:
            _y = cash * cash_yield / 252.0
            cash += _y
            yield_total += _y
        # 融资利息: 对透支额按年化逐日计提(自然日近似为交易日 252)
        if cash < 0 and lev_rate > 0:
            _int = -cash * lev_rate / 252.0
            cash -= _int
            interest_total += _int
            fee_total += _int
        # 开盘: 先卖出昨日到期持仓(T-2信号的池), 再买入(T-1信号的池)
        # 第一百九十轮: 按"截至前一交易日"的净值回撤更新当日有效杠杆(无未来函数)。
        if dd_cut and _peak_nav[0] > 0:
            _dd_now = (curve[main_dates[idx - 1]] / _peak_nav[0] - 1.0) * 100.0 if idx > 0 else 0.0
            _lv = lev
            for _t in dd_cut:
                if _dd_now <= float(_t.get("dd_below", 0.0)):
                    _lv = float(_t.get("lev", lev))
                    break
            lev_now[0] = _lv
        do_sell(d, idx, has_buy=bool(pending_buy is not None and pending_buy[1]))
        # 248: 9:25 两个名单都在眼前 —— 补位先试，成交了主策略就不买（这才是可执行的让位：
        # 收盘时无法预知 T+1 会不会低开，任何"收盘就决定让位"的做法都是未来信息）。
        _let = False
        if fill_on and bool(fp["let_way"]):
            _let = do_buy_fill(pending_fill, d, idx)
            if _let and pending_buy is not None and pending_buy[1]:
                fill_stat["let_way"] += 1        # 今天主策略本来有票, 被补位顶掉
        if not _let and pending_buy is not None:
            _, _pk = pending_buy
            do_buy(_pk, d, idx)
        if fill_on and not bool(fp["let_way"]):
            do_buy_fill(pending_fill, d, idx)
        pending_buy = None
        pending_fill = None
        # 收盘估值
        total = cash + pending_cash + sum(h["units"] * float(per_code[h["code"]].loc[d]["close_adj"])
                                          for h in holding if d in per_code[h["code"]].index)
        curve[d] = total
        if total > _peak_nav[0]:
            _peak_nav[0] = total      # 第一百九十轮: 回撤节流的峰值锚点(仅日终更新)
        if not holding:
            flat_days += 1   # 收盘账户无持仓(当日买入失败/全部到期卖出且无新票)
        # 收盘后: 决定明日计划
        reg_row = reg.loc[d] if d in reg.index else None
        # 分档参与(第一百一十三轮): 软参与日也照常出计划(买入端按 soft_trend_frac 打折)
        soft_today = (reg_row is not None and bool(reg_row.get("soft_ok", False))
                      and float(_rm.get("soft_trend_frac", 0.0) or 0.0) > 0)
        if day_frac:
            eff_today = day_frac.get(d, 1.0)
        else:
            eff_today = 0.0 if (reg_row is not None and not bool(reg_row["trade_ok"])) \
                and not ex.get("blocked_frac", 0.0) and not soft_today else 1.0
        blocked = reg_row is not None and not bool(reg_row["trade_ok"]) and eff_today <= 0
        # 连亏熔断: 连续亏损达阈值后, 从当日起再暂停 pause_days 个交易日(买入端)
        paused = False
        if ps_streak > 0 and loss_streak >= ps_streak:
            if idx > pause_until:
                pause_until = idx + ps_days
            paused = idx <= pause_until
        if blocked or paused:
            risk_empty_days += 1
            pending_buy = (d, [])
            prev_pool_n = None   # 当日未选股, 池深未知, 次日扩池幅度不计算
            # 注: 大盘风控触发仅限制次一交易日不买入; 持仓(含当日买入票)
            #     均按既定 T+2(或之后)开盘卖出, 遵守T+1制度, 无任何当日卖出。
        else:
            # 第一百一十七轮 PIT 修正: 回测不传"当前名称"。
            # stock_names() 返回的是**今天**的名称, 用它过滤历史行等于提前知道"这票后来会被 ST/退市"
            # (实测: 当前 198 只 ST 中平均 148 只在 1500 日窗口的历史某日还是非 ST, 约占当时全市场 3.3%)。
            # 当日的 ST 状态由 is_st 字段给足(逐日快照真实值), 回测只用它; 实盘 daily_run 仍传 names,
            # 因为实盘当天用当天名称不构成前视。
            picks, _sel_stats = select_stocks(d, by_date[d], cfg, names, name_filter=False)
            # 第九十七轮: 当日候选池深度(通过 dip 筛选并完成评分的只数)随计划下发,
            # 用于诊断"机会丰度"; 纯观测字段, 不改变任何买入判定。
            _pn = int((_sel_stats or {}).get("scored") or 0)
            # 第254轮: _univ = 当日面板行数(可交易只数), 与 select_stocks 的入参同一个表,
            # 盘后即知, 无未来函数。只给相对口径的池深分档用。
            _univ = len(by_date[d])
            _pool_chg = (_pn - prev_pool_n) if prev_pool_n is not None else None
            prev_pool_n = _pn
            pending_buy = (d, [{**p, "signal_date": d, "_pool_n": _pn, "_univ": _univ,
                                "_pool_chg": _pool_chg}
                               for p in picks])
        # ---- 248 补位: 两条分支都要走 ----
        #   破位日几乎必然落在主策略的风控/空仓分支里（指数在 MA20 下方且跌 -3.5%以上），
        #   若只在 else 分支算补位，等于把"最该补位的日子"全漏掉。
        if fill_on:
            _idxd = fillin.idx_dist_at(ctx.get("fill_idx"), d)
            _pl = fillin.plan(by_date[d], _idxd, fp,
                              fillin.idx_dist_at(ctx.get("fill_idx60"), d))
            if _pl is not None:
                fill_stat["trigger"] += 1
                # 251: 冷却 —— 刚补过就不再连做。
                #   破位 332 笔里 278 笔是"同一波的第 2 笔及以后", 单笔 1.40% vs 第 1 笔 1.76%,
                #   且一次暴跌连做 20 天已经不是单吊, 是网格摊平。
                #   ★ 按腿分开算, 不搞全局冷却: 全局冷却会再砍 10 笔(61 笔), 但实测卡玛
                #     5.37 -> 4.63、回撤 -17.3 -> -20.4 —— 被砍的那 10 笔正好铺在几段回撤里。
                _cd = int(fp.get("cooldown_days") or 0)
                _l = fill_last.get(_pl["path"])
                if _cd > 0 and _l is not None and (idx - _l) <= _cd:
                    fill_stat["cool"] = fill_stat.get("cool", 0) + 1
                    _pl = None
                else:
                    _pl["_signal_date"] = d
            pending_fill = _pl
        # 若持仓未在开盘卖出(停牌顺延中), 继续每日估值
    print(f"  模拟完成, 耗时 {time.time()-t0:.0f}s")

    print("[4/4] 汇总绩效...")
    nav = pd.Series(curve).sort_index()
    if nav.empty:
        raise RuntimeError("回测主窗口为空, 无净值数据(请检查交易日/预热配置)")
    ret = nav.pct_change().dropna()
    n = len(nav)
    total_ret = nav.iloc[-1] / nav.iloc[0] - 1
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (252 / max(n, 1)) - 1
    dd = nav / nav.cummax() - 1
    mdd = float(dd.min())
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() else 0.0
    real = [t for t in trades if t["ret_pct"] is not None]
    wins = [t for t in real if t["ret_pct"] > 0]
    losses = [t for t in real if t["ret_pct"] <= 0]
    gross_win = sum(t["ret_pct"] for t in wins)
    gross_loss = -sum(t["ret_pct"] for t in losses)
    bench = reg.loc[reg.index.isin(main_dates), "mkt_idx"]
    bench_norm = (bench / bench.iloc[0] * float(bt_cfg["initial_capital"])) if len(bench) else bench
    # 期末未平仓持仓披露: 买入记录延迟至卖出日(do_sell)才写入trades, 期末未平仓的
    # 持仓在trades明细中天然缺席——显式列出, 防止"明细全skip"被误读为"未买入"
    open_positions = []
    for h in holding:
        sub = per_code.get(h["code"])
        last = sub.iloc[-1] if sub is not None and len(sub) else None
        unreal = (float(last["close_adj"]) / h["buy_eff"] - 1) * 100 if last is not None else None
        open_positions.append({
            "signal_date": h.get("signal_date", ""), "code": h["code"], "name": h.get("name", ""),
            "buy_date": h.get("buy_date", ""), "buy_px": h.get("buy_px_raw"),
            "cost_pct": round(h["units"] * h["buy_eff"] / float(nav.iloc[-1]) * 100, 1),
            "last_px": float(last["close"]) if last is not None else None,
            "unrealized_pct": round(unreal, 2) if unreal is not None else None,
        })

    result = {
        "meta": {
            "run_time": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S"),
            "start": main_dates[0], "end": main_dates[-1], "days": n,
            "initial_capital": bt_cfg["initial_capital"],
            # 第一百二十五轮: 口径与成本均按 config 生成, 不再写死"T+2开盘卖出"。
            "rules": rules_line(
                ex, (f"复利/佣金万{comm * 10000:g}+印花税万{stamp * 10000:g}+"
                     f"滑点买{slip_buy * 1000:g}卖{slip_sell * 1000:g}")),
        },
        "metrics": {
            "总收益率%": round(total_ret * 100, 2),
            "年化收益率%": round(cagr * 100, 2),
            "最大回撤%": round(mdd * 100, 2),
            "卡玛比率": round(cagr / abs(mdd), 2) if mdd else None,
            "夏普比率": round(sharpe, 2),
            "交易次数": len(real),
            "胜率%": round(len(wins) / len(real) * 100, 2) if real else 0,
            "平均单笔收益%": round(np.mean([t["ret_pct"] for t in real]), 3) if real else 0,
            "盈亏比": round(gross_win / gross_loss, 2) if gross_loss else None,
            "空仓天数": flat_days,
            "风控空仓天数": risk_empty_days,
            "跳过买入次数": sum(1 for t in trades if t["ret_pct"] is None),
            "总费用(元)": round(fee_total, 0),
            "同期市场等权基准%": round(float(bench_norm.iloc[-1] / bt_cfg["initial_capital"] - 1) * 100, 2) if len(bench_norm) else None,
            **({"主策略笔数": sum(1 for t in real if not t.get("_fillin")),
                "补位笔数": sum(1 for t in real if t.get("_fillin")),
                "补位·破位": fill_stat["break"], "补位·深低开": fill_stat["deep"],
                "补位触发": fill_stat["trigger"], "让位天数": fill_stat["let_way"],
                "补位冷却跳过": fill_stat.get("cool", 0),
                "补位放弃": fill_stat["skip"] + fill_stat["busy"]} if fill_on else {}),
        },
        "equity": [{"d": _fmt_date(d), "nav": round(float(v), 0)} for d, v in nav.items()],
        "benchmark": [{"d": _fmt_date(d), "nav": round(float(v), 0)} for d, v in bench_norm.items()] if len(bench_norm) else [],
        "trades_recent": trades[-60:],
        # 已执行成交单列(2026-10-24第三十九轮): skip密度高(全窗3777条), 混排尾部窗口
        # 装不下成交记录, 失效监测回溯(tools/monitor_retro)需要独立的成交序列
        "trades_executed_recent": [t for t in trades if t.get("ret_pct") is not None][-200:],
        **({"trades_all": trades} if __import__("os").environ.get("BT_FULL_TRADES") else {}),
        **({"cash_blocked": cash_blocked} if os.environ.get("BT_DEBUG_CASH") else {}),
        **({"open_positions": open_positions} if open_positions else {}),
        "monthly": _monthly(nav),
    }
    return result


def sced_lbl(x):
    return f"{x:g}%"


def _trade(p: dict, kind: str, d: str, note: str = "") -> dict:
    _t2 = p.get("_top2")
    return {"signal_date": p.get("signal_date", ""), "code": p["code"], "name": p.get("name", ""),
            "rank": p.get("_rank"), "pool": p.get("pool", "main"),
            "buy_date": d, "buy_px": None, "sell_date": None, "sell_px": None,
            "margin": (round(float(p["score"]) - float(_t2), 3)
                       if _t2 is not None and p.get("score") is not None else None),
            "ret_pct": None, "note": note,
            # 第二百八十六轮: 未成交的记录也带上池深与评分 —— 否则"为什么没买"只能
            # 按代码里的判定顺序归因(缺口最先判), 会把"池子太小、缺口到了也不买"的日子
            # 统统算成"在等缺口"。有了这两个字段才能按"最根本的那道闸"归类。
            "pool_n": p.get("_pool_n"), "score": p.get("score")}


def _fmt_date(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def _monthly(nav: pd.Series) -> list[dict]:
    m = nav.copy()
    m.index = [str(i)[:6] for i in m.index]
    g = m.groupby(level=0).agg(["first", "last"])
    out = []
    prev_last = None
    for idx, row in g.iterrows():
        base = prev_last if prev_last else row["first"]
        out.append({"month": idx, "ret_pct": round((row["last"] / base - 1) * 100, 2)})
        prev_last = row["last"]
    return out


def save_result(result: dict, out: str | None = None):
    out_path = Path(out) if out else ROOT / "output" / "backtest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # default=float: float32面板(长窗口)下指标为np.float32, 兜底转float
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float),
                        encoding="utf-8")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="A股次日候选池策略回测")
    ap.add_argument("--days", type=int, default=None, help="回测交易日数")
    ap.add_argument("--config", type=str, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    result = run_backtest(cfg, args.days)
    path = save_result(result)
    m = result["metrics"]
    print("\n========== 回测结果 ==========")
    print(f"区间: {result['meta']['start']} ~ {result['meta']['end']} ({result['meta']['days']}个交易日)")
    for k, v in m.items():
        print(f"  {k}: {v}")
    print(f"报告已写入: {path}")


if __name__ == "__main__":
    main()
