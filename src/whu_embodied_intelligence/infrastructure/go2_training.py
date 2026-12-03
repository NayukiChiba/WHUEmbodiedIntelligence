"""用 Unitree Go2 配置和 mjlab PPO 运行单段训练，保留可续训检查点。"""

import importlib
import json
import time
from dataclasses import asdict, dataclass
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from .gyroscope import configure_gyroscope


@dataclass(frozen=True)
class TrainingRun:
    """一次训练分段的任务、资源、种子和噪声配置。"""

    task: str
    device: str
    num_envs: int
    iterations: int
    seed: int
    mode: str
    save_interval: int
    expand_at_iteration: int
    std_rad_s: float
    tau_seconds: float
    action_rate_factor: float
    output: Path
    resume: Path | None


class CheckpointRunner(MjlabOnPolicyRunner):
    """在同一文件系统上完成检查点写入后再替换正式文件。"""

    def save(self, path: str, infos: dict | None = None) -> None:
        """以原子替换保存上游模型、优化器和课程进度。"""
        temporary = f"{path}.partial"
        super().save(temporary, infos)
        Path(temporary).replace(path)


def _write_manifest(output: Path, manifest: dict) -> None:
    temporary = output / "run.json.partial"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output / "run.json")


def train_go2(run: TrainingRun) -> dict:
    """执行训练分段，返回配置、硬件和实际完成步数。"""
    if min(run.num_envs, run.iterations, run.save_interval) < 1:
        raise ValueError("并行环境数、更新轮次和保存间隔必须大于零")
    if run.expand_at_iteration < 1 or run.action_rate_factor <= 0:
        raise ValueError("课程推进轮次和动作变化惩罚倍率必须大于零")

    device = torch.device(run.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 Python 无法使用 CUDA")

    configure_torch_backends()
    importlib.import_module("src.tasks")
    env_cfg = load_env_cfg(run.task)
    agent_cfg = load_rl_cfg(run.task)
    env_cfg.scene.num_envs = run.num_envs
    env_cfg.seed = run.seed
    agent_cfg.seed = run.seed
    agent_cfg.max_iterations = run.iterations
    agent_cfg.save_interval = run.save_interval
    agent_cfg.logger = "tensorboard"
    agent_cfg.upload_model = False

    course = env_cfg.curriculum["command_vel"].params["velocity_stages"]
    course[-1]["step"] = run.expand_at_iteration * agent_cfg.num_steps_per_env
    env_cfg.rewards["action_rate_l2"].weight *= run.action_rate_factor
    configure_gyroscope(
        env_cfg,
        mode=run.mode,
        std_rad_s=run.std_rad_s,
        tau_seconds=run.tau_seconds,
        noise_seed=run.seed,
    )

    run.output.mkdir(parents=True, exist_ok=False)
    dump_yaml(run.output / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(run.output / "params" / "agent.yaml", asdict(agent_cfg))
    direct_url = distribution("unitree-rl-mjlab").read_text("direct_url.json")
    manifest = {
        **asdict(run),
        "output": str(run.output),
        "resume": str(run.resume) if run.resume else None,
        "completed": False,
        "steps_per_env": agent_cfg.num_steps_per_env,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in ("unitree-rl-mjlab", "mjlab", "torch", "rsl-rl-lib", "mujoco")
        },
        "unitree_source": json.loads(direct_url) if direct_url else {},
    }
    _write_manifest(run.output, manifest)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=run.device, render_mode=None)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = CheckpointRunner(
            wrapped, asdict(agent_cfg), str(run.output), run.device
        )
        if run.resume is not None:
            runner.load(str(run.resume), map_location=run.device)
            # RSL-RL saves a zero-based index for the last completed update.
            runner.current_learning_iteration += 1
        start_iteration = runner.current_learning_iteration
        start_steps = env.common_step_counter * run.num_envs
        started = time.perf_counter()
        runner.learn(run.iterations, init_at_random_ep_len=True)
        end_steps = env.common_step_counter * run.num_envs
        checkpoint = run.output / f"model_{runner.current_learning_iteration}.pt"
        manifest.update(
            completed=True,
            start_iteration=start_iteration,
            completed_iterations=runner.current_learning_iteration + 1,
            start_env_steps=start_steps,
            cumulative_env_steps=end_steps,
            training_seconds=time.perf_counter() - started,
            checkpoint=str(checkpoint),
        )
        _write_manifest(run.output, manifest)
    finally:
        env.close()
    return manifest
