"""Go2 基线的命令行参数。"""

import argparse
from pathlib import Path


def configure_go2(parser: argparse.ArgumentParser) -> None:
    """注册 Go2 操作、设备覆盖与输出文件参数。

    Args:
        parser: CLI 中 Go2 子命令的参数解析器。
    """
    parser.add_argument("--device", help="覆盖配置中的仿真设备")
    parser.add_argument("--output", type=Path, help="写入 JSON 验收记录的路径")
    parser.add_argument(
        "--checkpoint", type=Path, help="用本项目的策略检查点执行控制步"
    )
    parser.add_argument(
        "--audit", action="store_true", help="在报告中记录速度指令、动作差和奖励分项"
    )
