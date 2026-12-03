"""读取 Go2 基线配置，运行一次仿真并写出结果。"""

import json
from pathlib import Path

from configs import go2_baseline_config
from whu_embodied_intelligence.application.use_cases.go2 import check_go2
from whu_embodied_intelligence.domain.go2 import SimulationPlan


def run_go2_baseline(
    *,
    device: str | None,
    output: Path | None,
    checkpoint: Path | None = None,
    audit: bool = False,
) -> None:
    """按配置验证 Go2 基线，输出设备、张量形状和奖励记录。

    Args:
        device: 覆盖配置中的仿真设备。
        output: 可选的 JSON 验收记录文件。
        checkpoint: 可选的本项目检查点，传入时以策略动作进行仿真。
        audit: 是否在验收记录中附上单步奖励及其输入。
    """
    from whu_embodied_intelligence.infrastructure.go2_simulation import check_simulation

    config = go2_baseline_config
    report = check_go2(
        SimulationPlan(
            task=config.task,
            num_envs=config.num_envs,
            steps=config.steps,
            seed=config.seed,
        ),
        device or config.device,
        simulate=check_simulation,
        checkpoint=checkpoint.expanduser().resolve()
        if checkpoint is not None
        else None,
        audit=audit,
    )
    contents = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is not None:
        output.write_text(contents, encoding="utf-8")
    print(contents, end="")
