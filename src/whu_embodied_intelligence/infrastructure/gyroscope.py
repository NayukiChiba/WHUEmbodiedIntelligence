"""模拟单个 episode 内的陀螺仪固定零偏或一阶 Gauss–Markov 漂移。"""

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import builtin_sensor
from mjlab.managers import ObservationTermCfg

from whu_embodied_intelligence.domain.go2 import GyroscopeNoise


class GyroscopeBias:
    """仅给 Actor 的陀螺仪输入附加零偏，每个环境独立维护状态。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
        self._env = env
        self._step = env.common_step_counter
        noise = GyroscopeNoise(
            cfg.params["mode"], cfg.params["std_rad_s"], cfg.params["tau_seconds"]
        )
        self._mode = noise.mode
        self._std = noise.std_rad_s
        self._rho, self._innovation_std = noise.drift_coefficients(env.step_dt)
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
    cfg: ManagerBasedRlEnvCfg, noise: GyroscopeNoise, *, noise_seed: int
) -> None:
    """修改 Actor 观测项，并沿用原有白噪声和特征排列。

    Args:
        cfg: 待修改的 mjlab 环境配置。
        noise: 已校验的陀螺仪零偏模型。
        noise_seed: 独立于框架随机流的噪声种子。
    """
    if noise.mode == "baseline":
        return

    term = cfg.observations["actor"].terms["base_ang_vel"]
    term.func = GyroscopeBias
    term.params = {
        **term.params,
        "mode": noise.mode,
        "std_rad_s": noise.std_rad_s,
        "tau_seconds": noise.tau_seconds,
        "noise_seed": noise_seed,
    }
