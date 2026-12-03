"""运行 Go2 无界面仿真，记录观测和奖励检查结果。"""

import importlib
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from whu_embodied_intelligence.domain.go2 import SimulationPlan


def _check_values(values: torch.Tensor, label: str, device: torch.device) -> None:
    if values.device != device:
        raise RuntimeError(f"{label} 在 {values.device} 上，预期设备为 {device}")
    if not values.isfinite().all().item():
        raise RuntimeError(f"{label} 含有 NaN 或 Inf")


@torch.no_grad()
def check_simulation(
    plan: SimulationPlan, device: str, checkpoint: Path | None
) -> dict[str, object]:
    """检查指定任务在真实仿真环境中的重置和控制步。

    Args:
        plan: 任务名称、并行环境数、控制步数和随机种子。
        device: 执行仿真的 PyTorch 设备。
        checkpoint: 可选的本项目策略检查点，缺省时执行零动作。

    Returns:
        包含版本、设备、张量形状和每步奖励的可序列化记录。

    Raises:
        FileNotFoundError: 指定的策略检查点不存在。
        RuntimeError: 请求的 CUDA 不可用、设备不匹配或观测和奖励非有限。
    """
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"检查点不存在：{checkpoint}")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "当前 Python 无法使用 CUDA，请检查 Colab GPU 和 PyTorch wheel"
        )

    # Unitree 导入任务包时，会向 mjlab 注册各个机器人任务。
    importlib.import_module("src.tasks")

    cfg = load_env_cfg(plan.task)
    cfg.scene.num_envs = plan.num_envs
    cfg.seed = plan.seed
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    try:
        rl_cfg = load_rl_cfg(plan.task)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
        policy = None
        if checkpoint is not None:
            runner = MjlabOnPolicyRunner(wrapped, asdict(rl_cfg), device=device)
            runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
            policy = runner.get_inference_policy(device)

        actions = torch.zeros(env.action_space.shape, device=device)
        actual_device = actions.device
        observations, _ = wrapped.reset()
        for name, value in observations.items():
            _check_values(value, f"reset 的 {name} 观测", actual_device)
        shapes = {name: list(value.shape) for name, value in observations.items()}

        rewards_by_step = []
        for step in range(1, plan.steps + 1):
            if policy is not None:
                actions = policy(observations)
                if actions.shape != env.action_space.shape:
                    raise RuntimeError(f"策略动作形状不匹配：{list(actions.shape)}")
                _check_values(actions, f"第 {step} 步的策略动作", actual_device)
            observations, rewards, _, _ = wrapped.step(actions)
            for name, value in observations.items():
                _check_values(value, f"第 {step} 步的 {name} 观测", actual_device)
            _check_values(rewards, f"第 {step} 步的奖励", actual_device)
            rewards_by_step.append(rewards.tolist())
    finally:
        env.close()

    return {
        "task": plan.task,
        "device": str(actual_device),
        "gpu": torch.cuda.get_device_name(actual_device) if actions.is_cuda else None,
        "python": sys.version.split()[0],
        "cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "mjlab",
                "mujoco",
                "mujoco-warp",
                "warp-lang",
                "rsl-rl-lib",
            )
        },
        "seed": plan.seed,
        "num_envs": plan.num_envs,
        "control_steps": plan.steps,
        "control_step_seconds": cfg.decimation * cfg.sim.mujoco.timestep,
        "observation_shapes": shapes,
        "action_shape": list(actions.shape),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "rewards_by_step": rewards_by_step,
    }
