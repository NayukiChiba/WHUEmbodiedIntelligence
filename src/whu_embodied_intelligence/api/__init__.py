"""面向启动入口公开的应用操作。"""

from .go2_baseline import run_go2_baseline
from .go2_training import run_go2_training

__all__ = ["run_go2_baseline", "run_go2_training"]
