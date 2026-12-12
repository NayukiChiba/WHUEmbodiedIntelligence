"""定义 Go2 仿真、训练与传感器噪声的领域值对象。"""

from dataclasses import dataclass
from math import exp, isfinite, sqrt

GYROSCOPE_MODES = ("baseline", "fixed", "drift")


@dataclass(frozen=True)
class SimulationPlan:
    """指定最小仿真验收的任务和控制步数。

    Attributes:
        task: 仿真任务名称。
        num_envs: 并行仿真环境数。
        steps: 重置后执行的控制步数。
        seed: 仿真随机种子。
    """

    task: str
    num_envs: int
    steps: int
    seed: int

    def __post_init__(self) -> None:
        if min(self.num_envs, self.steps) < 1:
            raise ValueError("并行环境数和控制步数都必须至少为 1")


@dataclass(frozen=True)
class GyroscopeNoise:
    """描述策略观测中的陀螺仪零偏。

    Attributes:
        mode: 基线、回合内固定零偏或随时间漂移。
        std_rad_s: 平稳零偏标准差，单位为弧度每秒。
        tau_seconds: 漂移相关时间，单位为秒。
    """

    mode: str
    std_rad_s: float
    tau_seconds: float

    def __post_init__(self) -> None:
        if self.mode not in GYROSCOPE_MODES:
            raise ValueError(f"未知陀螺仪噪声模式：{self.mode}")
        if self.mode != "baseline" and (
            not isfinite(self.std_rad_s)
            or self.std_rad_s < 0
            or not isfinite(self.tau_seconds)
            or self.tau_seconds <= 0
        ):
            raise ValueError("零偏标准差必须有限且非负，相关时间必须有限且大于零")

    def drift_coefficients(self, step_seconds: float) -> tuple[float, float]:
        """计算一阶 Gauss–Markov 漂移的单步系数。

        Args:
            step_seconds: 两次策略观测之间的仿真控制周期，以秒计。

        Returns:
            上一步零偏的保留系数与本步创新噪声标准差。
        """
        retention = exp(-step_seconds / self.tau_seconds)
        return retention, self.std_rad_s * sqrt(1 - retention**2)


@dataclass(frozen=True)
class TrainingPlan:
    """描述一段 Go2 策略训练。

    Attributes:
        task: 仿真任务名称。
        num_envs: 并行仿真环境数。
        iterations: 本分段新增的 PPO 更新次数。
        seed: 训练随机种子。
        save_interval: 两次周期性检查点之间的 PPO 更新数。
        expand_at_iteration: 指令速度课程扩展阶段的起始更新数。
        action_rate_factor: 基线动作变化惩罚的倍率。
        progress_weight: 相对静止状态的速度跟踪增益权重。
        angular_tracking_factor: 角速度跟踪奖励倍率。
        gyroscope: 策略观测使用的陀螺仪零偏模型。
    """

    task: str
    num_envs: int
    iterations: int
    seed: int
    save_interval: int
    expand_at_iteration: int
    action_rate_factor: float
    gyroscope: GyroscopeNoise
    progress_weight: float = 0.0
    angular_tracking_factor: float = 1.0

    def __post_init__(self) -> None:
        if min(self.num_envs, self.iterations, self.save_interval) < 1:
            raise ValueError("并行环境数、更新轮次和保存间隔必须大于零")
        if not isfinite(self.progress_weight) or self.progress_weight < 0:
            raise ValueError("速度跟踪增益权重必须有限且非负")
        if (
            not isfinite(self.angular_tracking_factor)
            or self.angular_tracking_factor <= 0
        ):
            raise ValueError("角速度跟踪奖励倍率必须有限且为正")
        if self.expand_at_iteration < 1:
            raise ValueError("课程推进轮次必须大于零")
        if not isfinite(self.action_rate_factor) or self.action_rate_factor <= 0:
            raise ValueError("动作变化惩罚倍率必须有限且大于零")
