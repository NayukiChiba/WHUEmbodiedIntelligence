# 跑通保存和断点续训

先完成 [GPU 连接](./connect-gpu.md)、[Drive 挂载](./mount-drive.md)和 [SwanLab 登录](./swanlab.md)。挂载单元格定义 `runs_root` 和 `models_root`，登录单元格读取私有项目配置。

## 首次运行并保存检查点

把下面整个代码块放到一个 cell。初次运行时保持 `RESUME_FROM = None`，训练 5 步。检查点和 CSV 分别写入 Drive 的模型与日志目录，两个目录使用相同的 `colab-smoke-<run-id>`。这个实验只用一个线性模型验证保存、恢复和 SwanLab 上报链路。

```python
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import swanlab

RESUME_FROM = None  # 恢复时改成上次打印的完整 checkpoint 路径
END_STEP = 5  # 恢复验证时改为 10，表示累计训练到第 10 步

model = torch.nn.Linear(1, 1).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

run_options = {
    "workspace": swanlab_config.workspace,
    "project": swanlab_config.project,
    "mode": "online",
    "on_online_error": "raise",
}

if RESUME_FROM is None:
    torch.manual_seed(42)
    model.reset_parameters()
    run_options.update(experiment_name="colab-resume-check", public=False)
    rows = []
    last_step = 0
else:
    checkpoint_path = Path(RESUME_FROM)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["workspace"], checkpoint["project"]) != (
        swanlab_config.workspace,
        swanlab_config.project,
    ):
        raise ValueError("检查点与当前 SwanLab workspace / project 不一致")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    last_step = checkpoint["step"]
    model_dir = checkpoint_path.parent
    run_dir = runs_root / model_dir.name
    rows = checkpoint["metrics"]
    run_options.update(id=checkpoint["run_id"], resume="must")

if END_STEP <= last_step:
    raise ValueError(f"END_STEP 必须大于检查点步数 {last_step}")

if RESUME_FROM is not None:
    destination = model_dir / f"step-{END_STEP:06d}.pt"
    if destination.exists():
        raise FileExistsError(f"检查点已存在：{destination}，请从最新检查点继续")

with swanlab.init(**run_options) as run:
    if RESUME_FROM is None:
        run_name = f"colab-smoke-{run.id}"
        run_dir = runs_root / run_name
        model_dir = models_root / run_name
        run_dir.mkdir()
        model_dir.mkdir()
        destination = model_dir / f"step-{END_STEP:06d}.pt"
    inputs = torch.arange(4, device="cuda", dtype=torch.float32).reshape(-1, 1)
    for step in range(last_step + 1, END_STEP + 1):
        optimizer.zero_grad()
        loss = (model(inputs) - 2 * inputs).square().mean()
        loss.backward()
        optimizer.step()

        loss_value = loss.item()
        rows.append((step, loss_value))
        run.log({"train/loss": loss_value}, step=step)

    with TemporaryDirectory(dir="/content") as temp:
        local_checkpoint = Path(temp) / destination.name
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": END_STEP,
                "workspace": swanlab_config.workspace,
                "project": swanlab_config.project,
                "run_id": run.id,
                "metrics": rows,
            },
            local_checkpoint,
        )
        partial = destination.with_suffix(".pt.partial")
        shutil.copyfile(local_checkpoint, partial)
        partial.replace(destination)

    metrics_path = run_dir / f"metrics-through-{END_STEP:06d}.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["train_step", "loss"])
        writer.writerows(rows)

    print("SwanLab 实验 ID:", run.id)
    print("Checkpoint:", destination)
    print("原始日志:", metrics_path)
```

## 新建运行时并恢复训练

等 cell 完成后，记录 checkpoint 路径和 SwanLab 实验 ID，并在 Drive 中确认 `.pt` 与 `.csv` 已出现。开一个新的 Colab 运行时，重新运行 GPU 检查、挂载、安装和登录 cell。把训练 cell 的 `RESUME_FROM` 改成上一轮打印的 `step-000005.pt` 完整路径，`END_STEP` 改成 `10`，运行后检查以下结果。

- 同一个 SwanLab 实验中的 `train/loss` 曲线继续显示第 6–10 步。上报时传入从 checkpoint 恢复的训练步数。
- Drive 同时保有第 5 步和第 10 步检查点。第 10 步导出的 CSV 含第 1–10 步的训练数据。

## SwanLab 日志与训练状态

`resume="must"` 要求原实验已存在，登录账号需要对该工作空间和项目有写入权限。示例开启 `on_online_error="raise"`，网络异常时会明确报错，便于验证曲线确实续到了同一个实验。指标由 SwanLab 续接，模型、优化器和训练进度由 `torch.load()` 及后续的状态恢复代码续接。 [SwanLab 续跑 API](https://docs.swanlab.cn/api/py-init.html) · [PyTorch 检查点教程](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
