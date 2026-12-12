"""用固定仿真传感器输入验证 Actor 偏置的时序、复位和隔离。"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import src.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg

from go2locomotion.domain.go2 import GyroscopeNoise
from go2locomotion.infrastructure.gyroscope import GyroscopeBias, configure_gyroscope


def audit_noise(out: Path, seed: int) -> None:
    """用固定输入验证零偏统计、复位和观测隔离，保存轨迹与审计结果。"""
    device = "cuda:0"
    out.mkdir(exist_ok=True, parents=True)
    env = SimpleNamespace(step_dt=0.02, device=device, common_step_counter=0)
    sensor = torch.full((512, 3), 0.25, device=device)
    results = {}
    traces = {}
    with patch(
        "go2locomotion.infrastructure.gyroscope.builtin_sensor", return_value=sensor
    ):
        for mode in ("baseline", "fixed", "drift"):
            cfg = load_env_cfg("Unitree-GO2-Flat")
            actor = cfg.observations["actor"].terms["base_ang_vel"]
            critic = cfg.observations["critic"].terms["base_ang_vel"]
            before = actor.func, critic.func, actor.noise, dict(critic.params)
            env.common_step_counter = 0
            noise = GyroscopeNoise(mode, 0.10, 3)
            configure_gyroscope(cfg, noise, noise_seed=seed)
            if not (
                critic.func is before[1]
                and actor.noise is before[2]
                and (critic.params == before[3])
            ):
                raise RuntimeError("噪声配置意外修改了 Critic 或原始观测噪声")
            if mode == "baseline":
                if actor.func is not before[0]:
                    raise RuntimeError("基线的 Actor 观测函数被修改")
                continue
            if actor.func is not GyroscopeBias:
                raise RuntimeError("未正确注入 Actor 陀螺仪零偏")
            sample = actor.func(actor, env)

            def read():
                return sample(env, **actor.params) - sensor

            seq = []
            for step in range(1500):
                env.common_step_counter = step
                seq.append(read())
            if not torch.equal(seq[-1], read()):
                raise RuntimeError("同一控制步内重复读取改变了零偏")
            sample.reset(torch.tensor([0, 5], device=device))
            changed = (read() != seq[-1]).any(1).nonzero().flatten().tolist()
            if changed != [0, 5]:
                raise RuntimeError("局部重置影响的环境与预期不符")
            bias = torch.stack(seq)
            traces[mode] = bias[:, 0, 0].cpu().tolist()
            corr = float(
                torch.nn.functional.cosine_similarity(
                    bias[:-150].flatten(), bias[150:].flatten(), dim=0
                )
            )
            std = bias.std().item()
            results[mode] = dict(std=std, correlation_at_3s=corr, changed=changed)
            if not (0.09 < std < 0.11):
                raise RuntimeError("零偏标准差超出预期范围")
            if mode == "fixed":
                if not (bias == bias[0]).all():
                    raise RuntimeError("固定零偏在回合中发生了变化")
            else:
                if not (abs(corr - 0.367879) < 0.05):
                    raise RuntimeError("时变零偏在三秒间隔的相关性超出容差")
    if not (abs(traces["fixed"][0] - traces["drift"][0]) < 1e-07):
        raise RuntimeError("固定组与时变组的初始零偏不一致")
    with (out / "noise.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["seconds", "fixed", "drift"])
        writer.writerows(
            (i * 0.02, *pair)
            for i, pair in enumerate(zip(traces["fixed"], traces["drift"], strict=True))
        )
    (out / "noise.json").write_text(json.dumps(results, indent=2))
    print(results)
