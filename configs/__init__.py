"""各模块的配置入口。"""

from ._loader import load_config, load_paths, read_secret

paths = load_paths("paths.yaml")
go2_study_config = load_config("go2_study.yaml", paths=paths)
swanlab_config = load_config("swanlab.yaml", paths=paths)
go2_baseline_config = load_config("go2_baseline.yaml", paths=paths)
go2_training_config = load_config("go2_training.yaml", paths=paths)

__all__ = [
    "go2_baseline_config",
    "go2_study_config",
    "go2_training_config",
    "load_config",
    "paths",
    "read_secret",
    "swanlab_config",
]
