"""检查奖励开关与三组原实验隔离。"""

from dataclasses import replace

import pytest

from configs import load_config, paths
from go2locomotion.domain.go2 import GyroscopeNoise, TrainingPlan


def test_experimental_rewards_are_opt_in():
    def read(name):
        return load_config(
            "go2_training.yaml",
            paths=paths,
            overlay=paths.experiments_dir / f"go2_{name}.yaml",
        )

    original = read("baseline_formal")
    progress = read("progress")
    balance = read("balance")
    assert original.angular_tracking_factor == progress.angular_tracking_factor == 1
    assert balance.angular_tracking_factor == 2.5
    assert balance.mode == progress.mode
    assert balance.progress_weight == progress.progress_weight
    assert original.progress_weight == 0
    assert progress.progress_weight == 4
    assert progress.mode == "drift"
    for field in (
        "num_envs",
        "iterations",
        "seeds",
        "save_interval",
        "action_rate_factor",
    ):
        assert (
            getattr(original, field)
            == getattr(progress, field)
            == getattr(balance, field)
        )
    assert (
        original.curriculum.expand_at_iteration
        == progress.curriculum.expand_at_iteration
    )


def test_weight_must_be_finite_and_nonnegative():
    base = TrainingPlan(
        "Unitree-GO2-Flat",
        512,
        500,
        42,
        50,
        300,
        1.0,
        GyroscopeNoise("baseline", 0.1, 3.0),
    )
    assert base.progress_weight == 0
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="速度跟踪增益"):
            replace(base, progress_weight=bad)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="角速度跟踪"):
            replace(base, angular_tracking_factor=bad)
