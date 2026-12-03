"""运行 Go2 无界面仿真，记录观测和奖励检查结果。"""

import importlib
import sys
from importlib.metadata import version

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def _check_values(values: torch.Tensor, label: str, device: torch.device) -> None:
    if values.device != device:
        raise RuntimeError(f"{label} 在 {values.device} 上，预期设备为 {device}")
    if not values.isfinite().all().item():
        raise RuntimeError(f"{label} 含有 NaN 或 Inf")


def check_simulation(
    *, task: str, device: str, num_envs: int, steps: int, seed: int
) -> dict[str, object]:
    """检查指定任务在真实仿真环境中的重置和控制步。

    Args:
        task: Unitree 在 mjlab 中注册的任务名称。
        device: 执行仿真的 PyTorch 设备。
        num_envs: 并行仿真环境数。
        steps: 重置后执行的控制步数。
        seed: 仿真随机种子。

    Returns:
        包含版本、设备、张量形状和每步奖励的可序列化记录。

    Raises:
        ValueError: 并行环境数或步数小于 1。
        RuntimeError: 请求的 CUDA 不可用、设备不匹配或观测和奖励非有限。
    """
    if num_envs < 1 or steps < 1:
        raise ValueError("并行环境数和控制步数都必须至少为 1")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "当前 Python 无法使用 CUDA，请检查 Colab GPU 和 PyTorch wheel"
        )

    # Unitree 导入任务包时，会向 mjlab 注册各个机器人任务。
    importlib.import_module("src.tasks")

    cfg = load_env_cfg(task)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    try:
        actions = torch.zeros(env.action_space.shape, device=device)
        actual_device = actions.device
        observations, _ = env.reset()
        for name, value in observations.items():
            _check_values(value, f"reset 的 {name} 观测", actual_device)
        shapes = {name: list(value.shape) for name, value in observations.items()}

        rewards_by_step = []
        for step in range(1, steps + 1):
            observations, rewards, _, _, _ = env.step(actions)
            for name, value in observations.items():
                _check_values(value, f"第 {step} 步的 {name} 观测", actual_device)
            _check_values(rewards, f"第 {step} 步的奖励", actual_device)
            rewards_by_step.append(rewards.tolist())
    finally:
        env.close()

    return {
        "task": task,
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
        "seed": seed,
        "num_envs": num_envs,
        "control_steps": steps,
        "control_step_seconds": cfg.decimation * cfg.sim.mujoco.timestep,
        "observation_shapes": shapes,
        "action_shape": list(actions.shape),
        "rewards_by_step": rewards_by_step,
    }
