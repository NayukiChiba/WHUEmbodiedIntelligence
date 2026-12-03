"""将 RSL-RL 的指标同时记录在 TensorBoard 和 SwanLab 中。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING

from rsl_rl.utils.log_writer import LogWriter

if TYPE_CHECKING:
    from swanlab.sdk.internal.run import Run


def _serialize_config_value(value: object) -> object:
    """将框架配置中的 Python 对象表示为稳定的实验参数值。"""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (FunctionType, type)):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, slice):
        return [value.start, value.stop, value.step]
    return str(value)


@dataclass(frozen=True)
class SwanLabTracking:
    """创建每个训练分段对应的 SwanLab 实验。

    Attributes:
        workspace: SwanLab 工作空间。
        project: 工作空间中的私有项目。
        mode: 在线记录或离线记录。
        api_key: 仅供在线登录使用的凭据。
    """

    workspace: str
    project: str
    mode: str
    api_key: str = field(repr=False)

    def __post_init__(self) -> None:
        if self.mode not in {"online", "offline"}:
            raise ValueError(f"未知 SwanLab 训练记录模式：{self.mode}")
        if not (self.workspace and self.project):
            raise ValueError(
                "请设置 WHU_SWANLAB_WORKSPACE，并在 configs/swanlab.yaml 中配置项目名"
            )

    @contextmanager
    def start(
        self, output: Path, *, name: str, config: dict[str, object]
    ) -> Iterator[Run]:
        """在训练输出目录打开并结束一个 SwanLab 实验。

        Args:
            output: 当前训练分段的产物目录。
            name: 由训练任务和本分段信息生成的实验显示名称。
            config: 可公开给该私有实验的非敏感训练参数。

        Yields:
            可用于记录指标的 SwanLab 实验。
        """
        import swanlab

        mode = self.mode
        if mode == "online":
            if self.api_key:
                swanlab.login(api_key=self.api_key, save=False)
            else:
                print("SwanLab 未读取到 SWANLAB_API_KEY，本次指标将离线保存。")
                mode = "offline"
        with swanlab.init(
            workspace=self.workspace,
            project=self.project,
            public=False,
            name=name,
            mode=mode,
            log_dir=str(output / "swanlab"),
            config=json.loads(json.dumps(config, default=_serialize_config_value)),
            settings=swanlab.Settings(interactive=False),
            on_online_error="offline",
        ) as run:
            if run.mode not in {"online", "offline"}:
                raise RuntimeError(f"SwanLab 未进入训练记录模式：{run.mode}")
            yield run


class SwanLabLogWriter(LogWriter):
    """使用 RSL-RL 的日志扩展点保留原始事件并镜像训练标量。"""

    def __init__(self, log_dir: str, experiment: Run) -> None:
        """打开 TensorBoard 原始事件写入器。

        Args:
            log_dir: 当前训练的输出目录。
            experiment: 已初始化的 SwanLab 实验。
        """
        from torch.utils.tensorboard import SummaryWriter

        self._events = SummaryWriter(log_dir=log_dir, flush_secs=10)
        self._experiment = experiment

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        """写入同一标量，SwanLab 曲线使用累计的 PPO 更新索引。

        Args:
            tag: RSL-RL 指标名称。
            scalar_value: 当前标量。
            global_step: 指标在 TensorBoard 中原本的步数。
        """
        self._events.add_scalar(tag, scalar_value, global_step)
        # RSL-RL 用壁钟秒数写 /time 系列，SwanLab 统一使用迭代坐标。
        if not tag.endswith("/time"):
            self._experiment.log({tag: float(scalar_value)}, step=global_step)

    def stop(self) -> None:
        """刷新并关闭 TensorBoard 原始日志。"""
        self._events.close()
