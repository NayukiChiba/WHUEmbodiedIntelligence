"""注册程序子命令并将参数交给应用接口。"""

import argparse

from go2locomotion.api import (
    run_go2_baseline,
    run_go2_evaluation,
    run_go2_study,
    run_go2_training,
)
from go2locomotion.launchers.args.go2 import configure_go2
from go2locomotion.launchers.args.study import configure_evaluation, configure_study
from go2locomotion.launchers.args.train import configure_train


def run_cli() -> None:
    """解析命令行并运行对应的应用操作。"""
    parser = argparse.ArgumentParser(description="具身智能课程项目")
    commands = parser.add_subparsers(dest="command")
    go2 = commands.add_parser("go2", help="验证 Go2 基线")
    configure_go2(go2)
    go2.set_defaults(handler=run_go2_baseline)
    train = commands.add_parser("train", help="训练或恢复 Go2 PPO")
    configure_train(train)
    train.set_defaults(handler=run_go2_training)
    study = commands.add_parser("study", help="运行或复核 Go2 对照实验")
    configure_study(study)
    study.set_defaults(handler=run_go2_study)
    evaluation = commands.add_parser(
        "eval", aliases=["evaluate"], help="评估指定权重或最近完成的训练"
    )
    configure_evaluation(evaluation)
    evaluation.set_defaults(handler=run_go2_evaluation)
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    try:
        options = vars(args)
        handler = options.pop("handler")
        options.pop("command")
        handler(**options)
    except ImportError as exc:
        parser.exit(
            1,
            f"Go2 仿真环境缺少依赖：{exc}。请查看 docs/deployment/colab/robot-training.md\n",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Go2 运行失败：{exc}\n")
