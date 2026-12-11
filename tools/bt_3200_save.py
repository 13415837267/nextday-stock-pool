"""重新生成 output/backtest_3200.json —— 真实口径的全史基准存档(含净值曲线)。

页面上的"你可能经历什么"直接读这个文件的 equity 数组算滚动窗口分布,
所以它必须与 config.yaml 当前口径一致。改过参数 / 修过引擎之后重跑一次:

    python3 tools/bt_3200_save.py

约 7 分钟(6.6GB 内存, 8G 容器下必须独占跑, 不能与其他回测并行)。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest import run_backtest, save_result  # noqa: E402
from src.config import load_config  # noqa: E402

KEYS = ["总收益率%", "年化收益率%", "最大回撤%", "卡玛比率", "交易次数", "胜率%", "平均单笔收益%"]


def main() -> None:
    cfg = load_config()
    res = run_backtest(cfg, 3200)
    path = save_result(res, "output/backtest_3200.json")
    met = res["metrics"]
    print(f"SAVED {path}")
    print({k: met[k] for k in KEYS})


if __name__ == "__main__":
    main()
