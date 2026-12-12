"""在同一批 Go2 物理环境上对照多份策略，保存逐回合指标和逐步真值。"""

import csv
import hashlib
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import src.tasks  # noqa: F401  注册 Unitree 任务
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from tensordict import TensorDict

from go2locomotion.domain.study import (
    COMMANDS,
    DT,
    EPISODES,
    PUSH_SPEED,
    PUSH_STEP,
    SENSORS,
    STEPS,
)
from go2locomotion.domain.study_metrics import score_episode

from .storage import training_manifest

TASK = "Unitree-GO2-Flat"
DEVICE = "cuda:0"


def _sensor_sequences(seed):
    """每个评估种子生成独立序列，在不同模型、地形与扰动间复用。"""
    generators = [np.random.default_rng(seed + i) for i in range(EPISODES)]
    amplitude = np.repeat([0.2, 0.05, 0.0, 0.01, 1.5, 0.0], [3, 3, 5, 12, 12, 12])
    white = np.stack(
        [rng.uniform(-1, 1, (STEPS, 47)) * amplitude for rng in generators], axis=1
    )
    drift = np.stack([rng.normal(0, 0.1, (STEPS, 3)) for rng in generators], axis=1)
    rho = math.exp(-DT / 3.0)
    for t in range(1, STEPS):
        drift[t] = rho * drift[t - 1] + math.sqrt(1 - rho**2) * drift[t]
    noisy = white.copy()
    noisy[:, :, :3] += drift
    return torch.as_tensor(
        np.concatenate((white, noisy), axis=1), device=DEVICE, dtype=torch.float32
    )


def _incline(spec):
    """旋转无限平面，使世界坐标正 x 方向为上坡。"""
    (plane,) = [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
    half = math.radians(-4) / 2
    plane.quat = (math.cos(half), 0, math.sin(half), 0)


def scenario_config(slope: bool, size: int, seed: int, history: list):
    """创建与训练随机化隔离的可复现实验场景。"""
    cfg = load_env_cfg(TASK)
    cfg.seed = seed
    cfg.scene.num_envs = size
    cfg.scene.env_spacing = 0.0
    if slope:
        cfg.scene.spec_fn = _incline
    cfg.curriculum.clear()
    cfg.observations["actor"].enable_corruption = False
    for event in ("push_robot", "foot_friction", "base_com", "encoder_bias"):
        del cfg.events[event]
    cfg.events["reset_base"].params["pose_range"] = {}
    cmd = cfg.commands["twist"]
    cmd.heading_command = False
    cmd.ranges.heading = None
    cmd.rel_heading_envs = 0.0
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (30.0, 30.0)
    cmd.ranges.lin_vel_x = (0.4, 0.4)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)

    def record(env):
        robot = env.scene["robot"].data
        v = robot.root_link_lin_vel_b
        yaw = robot.root_link_ang_vel_b[:, 2]
        target = env.command_manager.get_command("twist")
        xy_error = (v[:, :2] - target[:, :2]).square().sum(1)
        tilt = torch.rad2deg(
            torch.acos((-robot.projected_gravity_b[:, 2]).clamp(-1, 1))
        )
        delta = (env.action_manager.action - env.action_manager.prev_action).norm(dim=1)
        contacts = env.scene["feet_ground_contact"].data.current_contact_time > 0
        history.append(
            torch.stack(
                (
                    xy_error,
                    (yaw - target[:, 2]).square(),
                    tilt,
                    delta,
                    v[:, 0],
                    v[:, 1],
                    yaw,
                    env.reset_terminated.float(),
                    env.termination_manager.get_term("illegal_contact").float(),
                    *contacts.float().unbind(1),
                ),
                dim=1,
            )
        )
        return xy_error

    cfg.metrics["paired_tracking"] = MetricsTermCfg(func=record)
    return cfg


@torch.no_grad()
def evaluate(
    checkpoints: tuple[Path, ...],
    output: Path,
    seed: int,
    *,
    runs_dir: Path,
    model_dir: Path,
) -> None:
    """确定性推理采用冻结的 Actor 归一化，各模型共享相同评估序列。"""
    output.mkdir(parents=True, exist_ok=False)
    noise = _sensor_sequences(seed)
    rows = []
    targets = torch.tensor(COMMANDS, device=DEVICE, dtype=torch.float32)
    for slope in [False, True]:
        scenes = ("slope",) if slope else ("flat", "push")
        width = len(scenes) * EPISODES * 2
        history = []
        cfg = scenario_config(slope, width * len(checkpoints), seed, history)
        env = ManagerBasedRlEnv(cfg=cfg, device=DEVICE, render_mode=None)
        try:
            if not (abs(env.step_dt - DT) < 1e-7 and env.max_episode_length == STEPS):
                raise ValueError("仿真控制频率或单回合长度不符合评估协议")
            wrapper = RslRlVecEnvWrapper(env)
            runner = MjlabOnPolicyRunner(
                wrapper, asdict(load_rl_cfg(TASK)), device=DEVICE
            )
            policies = []
            metadata = []
            for checkpoint in checkpoints:
                manifest = training_manifest(checkpoint, runs_dir, model_dir)
                runner.load(
                    str(checkpoint), load_cfg={"actor": True}, map_location=DEVICE
                )
                policies.append(deepcopy(runner.get_inference_policy(DEVICE)).eval())
                metadata.append(
                    dict(
                        run=checkpoint.parent.name,
                        seed=manifest["seed"],
                        checkpoint=checkpoint.name,
                        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    )
                )
            env.common_step_counter = 0
            obs, _ = env.reset()
            if obs["actor"].shape != (cfg.scene.num_envs, 47):
                raise ValueError("Go2 策略需要每个环境 47 维观测")
            command = env.command_manager.get_command("twist")
            robot = env.scene["robot"]
            push_ids = (
                torch.arange(env.num_envs, device=DEVICE)
                .reshape(-1, width)[:, 2 * EPISODES :]
                .flatten()
            )
            poses = []
            for t in range(STEPS):
                command[:] = targets[t // 200]
                actor = obs["actor"].clone()
                actor[:, 6:9] = command
                actor += noise[t].repeat(len(policies) * len(scenes), 1)
                actions = torch.cat(
                    [
                        policy(TensorDict({"actor": part}, batch_size=[width]))
                        for policy, part in zip(
                            policies, actor.split(width), strict=True
                        )
                    ]
                )
                if not slope and t == PUSH_STEP:
                    vel = torch.cat(
                        (
                            robot.data.root_link_lin_vel_b,
                            robot.data.root_link_ang_vel_b,
                        ),
                        1,
                    )[push_ids]
                    vel[:, 1] += PUSH_SPEED * (1 - 2 * (push_ids % 2))
                    robot.write_root_link_velocity_b_to_sim(vel, env_ids=push_ids)
                if t % 5 == 0:
                    poses.append(env.sim.data.qpos[::EPISODES].clone())
                obs, *_ = env.step(actions)
            traces = torch.stack(history).cpu().numpy()
            if traces.shape != (STEPS, env.num_envs, 13):
                raise RuntimeError(f"观测轨迹维度异常 {traces.shape}")
            np.savez_compressed(
                output / ("slope.npz" if slope else "level.npz"),
                trace=traces,
                qpos=torch.stack(poses).cpu().numpy(),
                commands=targets.cpu().numpy(),
            )
            for i, meta in enumerate(metadata):
                for j, scene in enumerate(scenes):
                    for k, sensor in enumerate(SENSORS):
                        for index in range(EPISODES):
                            col = i * width + (j * 2 + k) * EPISODES + index
                            rows.append(
                                dict(
                                    **meta,
                                    scene=scene,
                                    sensor=sensor,
                                    eval_seed=seed + index,
                                    **score_episode(traces[:, col].tolist(), scene),
                                )
                            )
            print(scenes, len(rows), flush=True)
        finally:
            env.close()
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
