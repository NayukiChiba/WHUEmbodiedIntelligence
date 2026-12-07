"""在已安装的环境中验证 Go2 训练前置条件。"""

import argparse
import sys
from functools import partial
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from platform import python_version


def _check_project() -> None:
    project = distribution("whu-embodied-intelligence").metadata
    expected = Path(".python-version").read_text(encoding="utf-8").strip()
    python = python_version()
    if python != expected and not python.startswith(f"{expected}."):
        raise RuntimeError(f"当前 Python 为 {python}，项目指定 {expected}")

    import_module("whu_embodied_intelligence.launchers.cli")
    print(f"Python {python}，项目版本 {project['Version']}")


def _check_go2(device: str | None, checkpoint: Path | None) -> None:
    from configs import go2_training_config
    from whu_embodied_intelligence.api import run_go2_baseline

    import_module("whu_embodied_intelligence.infrastructure.go2_training")
    import_module("torch.utils.tensorboard")
    run_go2_baseline(
        device=device or go2_training_config.device,
        output=None,
        checkpoint=checkpoint,
    )


def _check_output_directories() -> None:
    from configs import paths
    from whu_embodied_intelligence.infrastructure.go2_preflight import (
        probe_output_directories,
    )

    probe_output_directories(paths.runs_dir, paths.model_dir)
    print(paths.runs_dir)
    print(paths.model_dir)


def _check_swanlab(mode: str | None) -> None:
    from configs import paths, read_secret, swanlab_config
    from whu_embodied_intelligence.infrastructure.go2_preflight import check_swanlab

    mode = mode or swanlab_config.training_mode
    check_swanlab(
        workspace=swanlab_config.workspace,
        project=swanlab_config.project,
        mode=mode,
        api_key=read_secret("SWANLAB_API_KEY", env_file=paths.env_file)
        if mode == "online"
        else "",
    )
    print("SwanLab 在线认证通过" if mode == "online" else "离线模式配置已加载")


def _run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从仓库根目录运行，验证 Go2 训练环境")
    parser.add_argument("--device", help="使用与训练相同的设备，默认读取训练配置")
    parser.add_argument("--resume", type=Path, help="用已有检查点验证策略推理")
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "offline"),
        help="使用与训练相同的记录模式，默认读取 SwanLab 配置",
    )
    args = parser.parse_args(argv)

    checks = (
        ("Python、项目和配置", _check_project),
        ("日志和模型目录", _check_output_directories),
        ("SwanLab", partial(_check_swanlab, args.swanlab_mode)),
        ("Go2 仿真和 PPO 依赖", partial(_check_go2, args.device, args.resume)),
    )
    failures = 0
    for label, check in checks:
        print(f"检查 {label}", flush=True)
        try:
            check()
        except Exception as error:
            failures += 1
            print(f"[失败] {label} — {error}", file=sys.stderr, flush=True)
        else:
            print(f"[通过] {label}", flush=True)

    if failures:
        print(f"{failures} 项检查未通过。", file=sys.stderr)
        return 1
    print("训练前环境检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run())
