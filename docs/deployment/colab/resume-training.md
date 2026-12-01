# 跑通保存和断点续训

先完成 [GPU 连接](./connect-gpu.md)、[Drive 挂载](./mount-drive.md)和 [W&B 登录](./wandb.md)。在运行续训示例的 notebook 中先执行挂载单元格，示例会使用该单元格定义的 `runs_root` 作为保存位置。

## 首次运行并保存检查点

把下面整个代码块放到一个 cell。初次运行时填入 `ENTITY`，保持 `RESUME_FROM = None`，训练 5 步。代码会在 Drive 生成 `colab-smoke-<run-id>/`，保存检查点和 CSV，并把损失上报给 W&B。这个实验只用一个线性模型验证链路。

```python
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import wandb

ENTITY = "填入你的 W&B 用户名或团队名"
PROJECT = "whu-embodied-intelligence"
RESUME_FROM = None  # 恢复时改成上次打印的完整 checkpoint 路径
END_STEP = 5  # 恢复验证时改为 10，表示累计训练到第 10 步

model = torch.nn.Linear(1, 1).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

if RESUME_FROM is None:
    torch.manual_seed(42)
    model.reset_parameters()
    run_id = wandb.util.generate_id()
    run_dir = runs_root / f"colab-smoke-{run_id}"
    run_dir.mkdir()
    rows = []
    last_step = 0
    resume = "never"
else:
    checkpoint_path = Path(RESUME_FROM)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["entity"], checkpoint["project"]) != (ENTITY, PROJECT):
        raise ValueError("检查点与当前 W&B entity / project 不一致")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    last_step = checkpoint["step"]
    run_id = checkpoint["run_id"]
    run_dir = checkpoint_path.parent
    rows = checkpoint["metrics"]
    resume = "must"

if END_STEP <= last_step:
    raise ValueError(f"END_STEP 必须大于检查点步数 {last_step}")

destination = run_dir / f"step-{END_STEP:06d}.pt"
if destination.exists():
    raise FileExistsError(f"检查点已存在：{destination}，请从最新检查点继续")

with wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume=resume) as run:
    run.define_metric("train_step")
    run.define_metric("train/loss", step_metric="train_step")
    inputs = torch.arange(4, device="cuda", dtype=torch.float32).reshape(-1, 1)
    for step in range(last_step + 1, END_STEP + 1):
        optimizer.zero_grad()
        loss = (model(inputs) - 2 * inputs).square().mean()
        loss.backward()
        optimizer.step()

        loss_value = loss.item()
        rows.append((step, loss_value))
        run.log({"train_step": step, "train/loss": loss_value})

    with TemporaryDirectory(dir="/content") as temp:
        local_checkpoint = Path(temp) / destination.name
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": END_STEP,
                "entity": run.entity,
                "project": run.project,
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

    print("W&B:", run.url)
    print("Checkpoint:", destination)
    print("原始日志:", metrics_path)
```

## 新建运行时并恢复训练

等 cell 完成后，记录 checkpoint 路径和 W&B 链接，并在 Drive 中确认 `.pt` 与 `.csv` 已出现。开一个新的 Colab 运行时，重新运行 GPU 检查、挂载、安装和登录 cell。把训练 cell 的 `RESUME_FROM` 改成上一轮打印的 `step-000005.pt` 完整路径，`END_STEP` 改成 `10`，运行后检查以下结果。

- 同一个 W&B run 上出现第 6–10 步。训练横轴用 checkpoint 恢复的 `train_step`，W&B 自己的日志步数由 SDK 维护。
- Drive 同时保有第 5 步和第 10 步检查点。第 10 步导出的 CSV 含第 1–10 步的训练数据。

## W&B 日志与训练状态

`resume="must"` 会要求原 run 已存在。登录身份、entity、project 和 checkpoint 中的 run ID 必须匹配。W&B 会续接日志，模型、优化器和训练进度由 `torch.load()` 及后续的状态恢复代码续接。 [W&B SDK](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_init.py) · [PyTorch 检查点教程](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
