# 挂载 Google Drive

## 挂载并验证写入

在 VS Code 中打开 `tests/colab/test_drive_mount.ipynb`，为这个 notebook 选择 Colab kernel，再运行其中的单元格。

在 VS Code 命令面板执行 **Colab: Mount Google Drive to Server...**，运行扩展插入的 cell 并按提示授权。也可以在 Colab 已读取项目源码、当前目录位于仓库根目录后，手动运行下面的 cell。授权后建立实验目录，并做一次写入和读回测试。若扩展里无法完成授权，可在网页版 Colab 打开 notebook 并完成挂载，再回 VS Code 检查运行时及挂载状态。 [Drive 挂载说明](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#mounting-google-drive)

```python
from pathlib import Path

from google.colab import drive

from configs import paths

mountpoint = Path("/content/drive")
mountpoint.parent.mkdir(parents=True, exist_ok=True)
drive.mount(str(mountpoint))
drive_home = mountpoint / "MyDrive"
assert drive_home.is_dir(), "Drive 挂载未完成"
routed_root = drive_home / Path.cwd().name / paths.output_dir.name
runs_root = routed_root / paths.runs_dir.relative_to(paths.output_dir)
models_root = routed_root / paths.model_dir.relative_to(paths.output_dir)
runs_root.mkdir(parents=True, exist_ok=True)
models_root.mkdir(parents=True, exist_ok=True)
probe = runs_root / "write-test.txt"
probe.write_text("ok", encoding="utf-8")
assert probe.read_text(encoding="utf-8") == "ok"
probe.unlink()
print(runs_root)
```

## 使用自定义挂载点

把示例中的 `mountpoint` 改为 `Path("/projects/drive")`，就能通过 `/projects/drive/MyDrive` 访问云端硬盘。`/projects` 是 Colab 远端的目录，示例会先创建它。挂载点可以尚未创建，也可以是空目录，路径中不能有空格，且挂载点不能是符号链接。已经挂载时，先运行 `drive.flush_and_unmount()` 写完待同步的数据并卸载，再用新路径挂载。 [Colab 挂载源码](https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py)

`MyDrive` 是 Colab 挂载后提供的「我的云端硬盘」目录名。你可以修改它前面的挂载点，也可以在它下面自行命名项目文件夹。例如把 Git 仓库留在 `/projects/WHUEmbodiedIntelligence`，把日志和权重分别保存到 Drive 项目的 `outputs/runs` 与 `outputs/model`。

## 保存日志和权重

项目源码放在 `/content/code/WHUEmbodiedIntelligence/`，临时输出使用 `configs/paths.yaml` 指定的 Colab 输出根目录。持久产物归档到 Drive 项目下的 `outputs/`。正式实验按 run 建目录，分段同步图表、日志与检查点。每个 run 保存实际使用的配置和 Git 提交号。 [产物目录与本地同步](./robot-training.md#training-outputs) · [Colab Drive I/O 说明](https://research.google.com/colaboratory/faq.html)

`.env` 和 Python 虚拟环境保留在运行时本地。Drive 归档检查点、日志和依赖版本清单。实际生效的仿真与训练配置随 SwanLab 日志归档。更换运行时后重新创建环境，并从 Colab Secrets、隐藏输入或新运行时的本地 `.env` 提供凭据。
