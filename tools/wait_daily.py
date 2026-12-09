# -*- coding: utf-8 -*-
"""第二百八十一轮: 等待"当日行情出全"再跑选股。

背景
----
每日工作流原来靠 6 个 cron 槽位轮番重试(16:07/16:37/17:17/18:47/20:07/次日06:07)。
2026-12 实测: GitHub 的 schedule 队列对本仓库整体延迟约 8.9 小时, 且槽位间隔原样保留 ——
16:07 槽次日 01:00 执行、20:07 槽次日 04:20 执行。于是"数据什么时候更新"不再取决于
数据源发布时刻, 而取决于哪个延迟槽先落地, 页面更新时间被拖到次日凌晨。

本脚本把"重试"从调度层搬到 job 内: 主槽提前到北京 07:07 触发(靠已知延迟落到 16:00 前后),
落地后在这里按 5 分钟间隔探测当日行情, 出全即返回, 让同一次运行直接产出当日数据。
调度延迟从此只影响"job 何时开始", 不影响"开始后多久能拿到数据"。

判据与 src/daily_run.py 的"最新完整交易日"完全一致:
  - 当日行数 >= 3000
  - 且 >= 前一交易日行数的 95%(识别"只发布了部分股票"的半成品)

退出码恒为 0: 超时也交给 daily_run 走原有兜底(它会顺延到上一交易日并幂等跳过),
不因为探测本身失败而中断整条流水线。

用法:
  python tools/wait_daily.py --max-min 120 --interval 300
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.data_api import ZZClient

TZ_CN = timezone(timedelta(hours=8))
OPEN_READY = (15, 5)   # 北京时间 15:05 之前不可能有当日收盘数据, 不做无谓等待


def probe(client: ZZClient) -> tuple[bool, str]:
    """返回 (是否就绪, 说明)。"""
    cal = client.trade_days(days=12)
    today = datetime.now(TZ_CN).strftime("%Y%m%d")
    if today not in cal:
        return True, f"{today} 非交易日, 无需等待(交给 daily_run 补缺)"
    idx = cal.index(today)
    prev = cal[idx - 1] if idx > 0 else None
    n_today = len(client.market_day(today))
    n_prev = len(client.market_day(prev)) if prev else 0
    if n_today < 3000:
        return False, f"{today} 仅 {n_today} 行(<3000), 未出全"
    if n_prev >= 3000 and n_today < n_prev * 0.95:
        return False, f"{today} {n_today} 行, 前一交易日 {n_prev} 行({n_today / n_prev:.1%}), 疑似半成品"
    return True, f"{today} {n_today} 行(前日 {n_prev} 行), 已出全"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-min", type=int, default=120)
    ap.add_argument("--interval", type=int, default=300)
    args = ap.parse_args()

    now = datetime.now(TZ_CN)
    if (now.hour, now.minute) < OPEN_READY:
        print(f"[wait] 北京时间 {now:%H:%M} 早于 15:05, 当日收盘数据尚未产生, 不等待")
        return 0

    cfg = load_config()
    client = ZZClient(cfg)
    deadline = time.time() + args.max_min * 60
    attempt = 0
    while True:
        attempt += 1
        try:
            ok, msg = probe(client)
        except Exception as e:  # noqa: BLE001 探测失败按未就绪处理, 继续等
            ok, msg = False, f"探测异常 {type(e).__name__}: {str(e)[:100]}"
        print(f"[wait] 第{attempt}次 {datetime.now(TZ_CN):%H:%M:%S} {msg}", flush=True)
        if ok:
            return 0
        if time.time() + args.interval > deadline:
            left = int(deadline - time.time())
            print(f"[wait] 未在 {args.max_min} 分钟内等到完整行情(剩 {left}s), 交给 daily_run 兜底")
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
