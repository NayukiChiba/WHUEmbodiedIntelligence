"""组装 Go2 训练参数并从公开入口运行实验。"""

import json
from functools import partial
from pathlib import Path

from configs import (
    go2_baseline_config,
    go2_training_config,
    paths,
    read_secret,
    swanlab_config,
)
from whu_embodied_intelligence.application.ports.go2 import TrainingRun
from whu_embodied_intelligence.application.use_cases.go2 import train_go2
from whu_embodied_intelligence.domain.go2 import GyroscopeNoise, TrainingPlan


def run_go2_training(
    *,
    device: str,
    num_envs: int,
    iterations: int,
    seed: int,
    mode: str,
    action_rate_factor: float,
    output: Path,
    resume: Path | None,
    swanlab_mode: str | None = None,
    model_output: Path | None = None,
) -> None:
    """通过公开接口执行一次 PPO 训练或断点恢复。

    Args:
        device: 训练设备。
        num_envs: 并行仿真环境数。
        iterations: 本分段新增的 PPO 更新数。
        seed: 训练随机种子。
        mode: 策略观测的陀螺仪噪声模式。
        action_rate_factor: 默认动作变化惩罚的倍率。
        output: 新建的分段输出目录。
        resume: 上一分段的检查点，新训练时为空。
        swanlab_mode: 日志模式，未指定时读取 SwanLab 模块配置。
        model_output: 可选的独立检查点目录。标准日志目录可自动匹配模型目录。
    """
    from whu_embodied_intelligence.infrastructure.go2_training import (
        train_mjlab_go2,
    )
    from whu_embodied_intelligence.infrastructure.swanlab_tracking import (
        SwanLabTracking,
    )

    config = go2_training_config
    output = output.expanduser().resolve()
    if model_output is None and output.is_relative_to(paths.runs_dir):
        model_output = paths.model_dir / output.relative_to(paths.runs_dir)
    tracking_mode = (
        swanlab_mode if swanlab_mode is not None else swanlab_config.training_mode
    )
    tracking = None
    if tracking_mode != "disabled":
        tracking = SwanLabTracking(
            workspace=swanlab_config.workspace,
            project=swanlab_config.project,
            mode=tracking_mode,
            api_key=read_secret("SWANLAB_API_KEY", env_file=paths.env_file)
            if tracking_mode == "online"
            else "",
        )
    result = train_go2(
        TrainingRun(
            plan=TrainingPlan(
                task=go2_baseline_config.task,
                num_envs=num_envs,
                iterations=iterations,
                seed=seed,
                save_interval=config.save_interval,
                expand_at_iteration=config.curriculum.expand_at_iteration,
                action_rate_factor=action_rate_factor,
                gyroscope=GyroscopeNoise(
                    mode=mode,
                    std_rad_s=config.gyroscope.std_rad_s,
                    tau_seconds=config.gyroscope.tau_seconds,
                ),
            ),
            device=device,
            output=output,
            resume=resume,
            model_output=model_output,
        ),
        train=partial(train_mjlab_go2, tracking=tracking),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
