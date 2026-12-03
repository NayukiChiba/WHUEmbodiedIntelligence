"""课程项目的统一启动入口。"""

import sys
from pathlib import Path


def main() -> None:
    """加载本仓库源码并启动命令行。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

    from whu_embodied_intelligence.launchers.cli import run_cli

    run_cli()


if __name__ == "__main__":
    main()
