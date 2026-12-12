"""验证实验输入与历史审计快照的边界。"""

from types import SimpleNamespace

from configs import load_config, paths


def test_baseline_audit_overlay_inherits_training_defaults(tmp_path, monkeypatch):
    """复跑审计时只覆盖更新次数，不依赖本机的训练环境变量。"""
    for key in ("ITERATIONS", "NUM_ENVS", "SEED", "MODE"):
        monkeypatch.delenv(f"WHU_GO2_TRAINING_{key}", raising=False)
    config_paths = SimpleNamespace(
        config_dir=paths.config_dir, env_file=tmp_path / ".env"
    )
    defaults = load_config("go2_training.yaml", paths=config_paths)
    audit = load_config(
        "go2_training.yaml",
        paths=config_paths,
        overlay=paths.experiments_dir / "go2_baseline_audit.yaml",
    )
    assert audit.iterations == 1
    assert audit.num_envs == defaults.num_envs
    assert audit.seed == defaults.seed
    assert audit.mode == defaults.mode


def test_audit_snapshots_are_outside_experiment_inputs():
    """保留审计证据，避免把带框架自定义标签的快照当作实验输入。"""
    snapshots = paths.snapshots_dir / "go2_baseline_audit"
    for name in ("env.yaml", "agent.yaml"):
        assert (snapshots / name).is_file()
        assert not (paths.experiments_dir / snapshots.name / name).exists()
