"""模拟单个 episode 内的陀螺仪固定零偏或一阶 Gauss–Markov 漂移。"""

import math

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import builtin_sensor
from mjlab.managers import ObservationTermCfg


class GyroscopeBias:
    """仅给 Actor 的陀螺仪输入附加零偏，每个环境独立维护状态。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
        self._env = env
        self._step = env.common_step_counter
        self._mode = cfg.params["mode"]
        self._std = cfg.params["std_rad_s"]
        self._rho = math.exp(-env.step_dt / cfg.params["tau_seconds"])
        self._innovation_std = self._std * math.sqrt(1 - self._rho**2)
        self._rng = torch.Generator(device=env.device)
        self._rng.manual_seed(cfg.params["noise_seed"])
        sensor = builtin_sensor(env, cfg.params["sensor_name"])
        self._bias = self._randn(sensor.shape) * self._std

    def _randn(self, shape: torch.Size) -> torch.Tensor:
        return torch.randn(shape, generator=self._rng, device=self._env.device)

    def _advance(self) -> None:
        step = self._env.common_step_counter
        if self._mode == "drift" and step != self._step:
            self._bias = self._rho * self._bias + self._innovation_std * self._randn(
                self._bias.shape
            )
        self._step = step

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """先推进当前控制步，再重采样被复位的机器人。"""
        self._advance()
        indices = slice(None) if env_ids is None else env_ids
        self._bias[indices] = self._randn(self._bias[indices].shape) * self._std

    def __call__(
        self, env: ManagerBasedRlEnv, *, sensor_name: str, **_: object
    ) -> torch.Tensor:
        self._advance()
        return builtin_sensor(env, sensor_name) + self._bias


def configure_gyroscope(
    cfg: ManagerBasedRlEnvCfg,
    *,
    mode: str,
    std_rad_s: float,
    tau_seconds: float,
    noise_seed: int,
) -> None:
    """修改 Actor 观测项，并沿用原有白噪声和特征排列。"""
    if mode == "baseline":
        return
    if mode not in {"fixed", "drift"}:
        raise ValueError(f"未知陀螺仪噪声模式：{mode}")
    if std_rad_s < 0 or tau_seconds <= 0:
        raise ValueError("零偏标准差必须非负，相关时间必须大于零")

    term = cfg.observations["actor"].terms["base_ang_vel"]
    term.func = GyroscopeBias
    term.params = {
        **term.params,
        "mode": mode,
        "std_rad_s": std_rad_s,
        "tau_seconds": tau_seconds,
        "noise_seed": noise_seed,
    }
