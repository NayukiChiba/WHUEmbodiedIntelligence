"""课程项目的统一启动入口。"""

from whu_embodied_intelligence.launchers.cli import run_cli


def main() -> None:
    """启动项目命令行。"""
    run_cli()


if __name__ == "__main__":
    main()
