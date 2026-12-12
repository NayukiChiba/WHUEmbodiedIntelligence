"""只依赖仿真真值与协议的回合评分和跨种子统计。"""

import math
import statistics as st
from itertools import product

from .study import (
    DT,
    EPISODES,
    HOLDOUT,
    METHODS,
    PUSH_STEP,
    SCENES,
    SENSORS,
    SMOOTH,
    STEPS,
)

METRICS = (
    "xy_rmse",
    "yaw_rmse",
    "tilt_rmse_deg",
    "completed",
    "action_delta",
    "forward_m_s",
    "diagonal_support",
    "diagonal_switch_hz",
    "duration_s",
    "recovery",
    "recovery_s",
)
PAIRS = (
    ("drift", "baseline"),
    ("drift", "fixed"),
    ("progress", "drift"),
    ("progress", "baseline"),
    ("smooth0.5", "smooth1.0"),
)


def aggregate(
    records: list[dict], seeds: tuple[int, ...], holdout: bool = False
) -> tuple[list[dict], list[dict], list[dict]]:
    """先按训练种子求均值，再求种子间样本方差与配对差值。"""
    modes = HOLDOUT if holdout else (*METHODS, *SMOOTH)
    pairs = (
        (("balance", "progress"), ("balance", "baseline"), ("progress", "baseline"))
        if holdout
        else PAIRS
    )
    stats = {}
    by_seed, summary, deltas = [], [], []
    for scene, sensor in product(SCENES, SENSORS):
        for mode in modes:
            info = dict(scene=scene, sensor=sensor, method=mode)
            for seed in seeds:
                block = [
                    r
                    for r in records
                    if r["scene"] == scene
                    and r["sensor"] == sensor
                    and r["method"] == mode
                    and int(r["seed"]) == seed
                ]
                if len(block) != EPISODES:
                    raise ValueError(f"{info} 种子 {seed} 回合数不正确")
                mean = {}
                for k in METRICS:
                    vals = [float(r[k]) for r in block if r[k] != ""]
                    mean[k] = st.mean(vals) if vals else ""
                stats[mode, seed] = mean
                by_seed.append(dict(**info, seed=seed, **mean))
            row = dict(**info)
            for k in METRICS:
                vals = [stats[mode, s][k] for s in seeds if stats[mode, s][k] != ""]
                row[k] = st.mean(vals) if vals else ""
                row[k + "_var"] = st.variance(vals) if len(vals) > 1 else ""
                if k == "recovery_s":
                    row["seeds_recovered"] = len(vals)
            summary.append(row)
        for a, b in pairs:
            for k in METRICS:
                vals = {
                    f"d{s}": stats[a, s][k] - stats[b, s][k]
                    for s in seeds
                    if "" not in (stats[a, s][k], stats[b, s][k])
                }
                if vals:
                    deltas.append(
                        dict(
                            scene=scene,
                            sensor=sensor,
                            contrast=a + "-" + b,
                            metric=k,
                            mean=st.mean(vals.values()),
                            variance=st.variance(vals.values())
                            if len(vals) > 1
                            else "",
                            **{f"d{s}": vals.get(f"d{s}", "") for s in seeds},
                        )
                    )

    return by_seed, summary, deltas


def score_episode(trace: list[list[float]], scene: str) -> dict:
    """计算首个回合的指标，保留终止步并排除自动重置后的所有帧。"""
    if not trace:
        raise ValueError("回合轨迹不能为空")
    for end, row in enumerate(trace, start=1):
        if len(row) != 13 or not all(map(math.isfinite, row)):
            raise ValueError("轨迹维度不符或出现了非有限数值")
        if row[7]:
            break
    data = trace[:end]
    failed = bool(data[-1][7])
    diagonal = [row[9:13] for row in data if row[9:13] in ([1, 0, 0, 1], [0, 1, 1, 0])]
    switches = sum(a != b for a, b in zip(diagonal, diagonal[1:]))
    result = dict(
        duration_s=end * DT,
        completed=int(not failed and end == STEPS),
        termination=("illegal_contact" if data[-1][8] else "tilt")
        if failed
        else "time_limit",
        xy_rmse=math.sqrt(st.fmean(r[0] for r in data)),
        yaw_rmse=math.sqrt(st.fmean(r[1] for r in data)),
        tilt_rmse_deg=math.sqrt(st.fmean(r[2] ** 2 for r in data)),
        forward_m_s=st.fmean(r[4] for r in data),
        diagonal_support=len(diagonal) / end,
        diagonal_switch_hz=switches / (end * DT),
        action_delta=st.fmean(r[3] for r in data),
        recovery="",
        recovery_s="",
    )
    if scene == "push":
        result["recovery"] = 0
        streak = 0
        # 三秒窗口内连续半秒平衡，恢复时间包括确认窗口。
        for step, row in enumerate(data[PUSH_STEP : PUSH_STEP + 150], 1):
            streak = streak + 1 if abs(row[5]) < 0.15 and row[2] < 8 else 0
            if streak == 25 and not failed:
                result.update(recovery=1, recovery_s=step * DT)
                break
    return result
