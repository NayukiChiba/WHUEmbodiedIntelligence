"""各模块的配置入口。"""

from ._loader import load_config, load_paths, read_secret

paths = load_paths("paths.yaml")
swanlab_config = load_config("swanlab.yaml", paths=paths)

__all__ = ["paths", "read_secret", "swanlab_config"]
