"""Go2 训练命令的参数。"""

import argparse
from pathlib import Path

from configs import go2_training_config
from whu_embodied_intelligence.domain.go2 import GYROSCOPE_MODES


def configure_train(parser: argparse.ArgumentParser) -> None:
    """注册每段训练的资源、方法、输入检查点和输出目录。"""
    defaults = go2_training_config
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--iterations", type=int, default=defaults.iterations)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--mode", choices=GYROSCOPE_MODES, default=defaults.mode)
    parser.add_argument(
        "--action-rate-factor",
        type=float,
        default=defaults.action_rate_factor,
        help="基线动作变化惩罚的倍率，用于奖励敏感性实验",
    )
    parser.add_argument("--output", type=Path, required=True, help="本分段的新目录")
    parser.add_argument("--model-output", type=Path, help="本分段的独立检查点目录")
    parser.add_argument("--resume", type=Path, help="上个分段的本项目检查点")
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "offline", "disabled"),
        help="覆盖 configs/swanlab.yaml 中的训练日志模式",
    )
