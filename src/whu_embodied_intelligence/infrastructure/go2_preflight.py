"""验证 Go2 训练进程的设备、存储和实验记录。"""

from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from whu_embodied_intelligence.application.ports.go2 import TrainingRun


def probe_output_directories(*directories: Path) -> None:
    """在指定目录验证写入和原子替换，并清理探针文件。"""
    for directory in dict.fromkeys(directories):
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".train-check-", dir=directory) as temporary:
            probe = Path(temporary) / "probe"
            probe.write_bytes(b"ok")
            probe.replace(probe.with_suffix(".done"))


def check_training_outputs(*targets: Path) -> None:
    """检查输出路径尚未占用，并验证其所在目录可写。"""
    parents = []
    for path in dict.fromkeys(targets):
        target = path.expanduser().resolve()
        if target.exists():
            raise FileExistsError(f"训练输出路径已存在，请使用新目录：{target}")
        parents.append(next(parent for parent in target.parents if parent.exists()))

    probe_output_directories(*parents)


def check_swanlab(*, workspace: str, project: str, mode: str, api_key: str) -> None:
    """验证实验记录配置，并在在线模式登录 SwanLab。"""
    import swanlab

    if not (workspace and project):
        raise ValueError("请配置 WHU_SWANLAB_WORKSPACE，并在 SwanLab 配置中填写项目名")
    if mode == "offline":
        return
    if mode != "online":
        raise ValueError("SwanLab 训练模式需为 online 或 offline")
    if not api_key:
        raise RuntimeError("在线模式需要在环境变量或 .env 中配置 SWANLAB_API_KEY")

    with StringIO() as messages, redirect_stdout(messages), redirect_stderr(messages):
        try:
            authenticated = swanlab.login(api_key=api_key, save=False)
        except Exception as error:
            raise RuntimeError(
                f"SwanLab 认证失败（{type(error).__name__}），请检查密钥和网络"
            ) from None
    if not authenticated:
        raise RuntimeError("SwanLab 认证未通过，请检查密钥和网络")


def check_training_environment(
    run: TrainingRun,
    *,
    workspace: str,
    project: str,
    swanlab_mode: str,
    api_key: str,
) -> None:
    """验证本次训练的运行条件，使用训练进程本身的设备与登录状态。"""
    import torch

    device = torch.device(run.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 Python 无法使用 CUDA")
    torch.zeros(1, device=device).item()
    import_module("torch.utils.tensorboard")

    if run.resume is not None:
        checkpoint = run.resume.expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"检查点不存在或不是文件：{checkpoint}")
        with checkpoint.open("rb") as stream:
            if not stream.read(1):
                raise ValueError(f"检查点为空：{checkpoint}")

    check_training_outputs(run.output, run.model_output or run.output)
    check_swanlab(
        workspace=workspace,
        project=project,
        mode=swanlab_mode,
        api_key=api_key,
    )
