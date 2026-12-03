"""组装 Go2 训练参数并从公开入口运行实验。"""

import json
from pathlib import Path

from configs import go2_baseline_config, go2_training_config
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
) -> None:
    """通过公开接口执行一次 PPO 训练或断点恢复。"""
    from whu_embodied_intelligence.infrastructure.go2_training import (
        train_mjlab_go2,
    )

    config = go2_training_config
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
        ),
        train=train_mjlab_go2,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
