# 挂载 Google Drive

## 挂载并验证写入

在 VS Code 中打开 `tests/colab/test_drive_mount.ipynb`，为这个 notebook 选择 Colab kernel，再运行其中的单元格。

在 VS Code 命令面板执行 **Colab: Mount Google Drive to Server...**，运行扩展插入的 cell 并按提示授权。也可以手动运行下面的 cell。授权后建立实验目录，并做一次写入和读回测试。若扩展里无法完成授权，先更新扩展并重连。如果仍失败，可以在网页版 Colab 打开同一个 notebook 文件，在网页所连接的运行时完成挂载和调试。随后回到 VS Code 时再次检查所连接的运行时及挂载状态。 [Drive 挂载说明](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#mounting-google-drive)

```python
from pathlib import Path

from google.colab import drive

mountpoint = Path("/content/drive")
mountpoint.parent.mkdir(parents=True, exist_ok=True)
drive.mount(str(mountpoint))
drive_home = mountpoint / "MyDrive"
assert drive_home.is_dir(), "Drive 挂载未完成"
runs_root = drive_home / "WHUEmbodiedIntelligence" / "runs"
runs_root.mkdir(parents=True, exist_ok=True)
probe = runs_root / "write-test.txt"
probe.write_text("ok", encoding="utf-8")
assert probe.read_text(encoding="utf-8") == "ok"
probe.unlink()
print(runs_root)
```

## 使用自定义挂载点

把示例中的 `mountpoint` 改为 `Path("/projects/drive")`，就能通过 `/projects/drive/MyDrive` 访问云端硬盘。`/projects` 是 Colab 远端的目录，示例会先创建它。挂载点可以尚未创建，也可以是空目录，路径中不能有空格，且挂载点不能是符号链接。已经挂载时，先运行 `drive.flush_and_unmount()` 写完待同步的数据并卸载，再用新路径挂载。 [Colab 挂载源码](https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py)

`MyDrive` 是 Colab 挂载后提供的「我的云端硬盘」目录名。你可以修改它前面的挂载点，也可以在它下面自行命名项目文件夹。例如把 Git 仓库留在 `/projects/WHUEmbodiedIntelligence`，把日志和权重保存到 `/projects/drive/MyDrive/WHUEmbodiedIntelligence/runs`。

## 保存日志和权重

项目源码放在 `/content/code/WHUEmbodiedIntelligence/`，临时文件和频繁读写的数据使用 `/content` 的运行目录。持久产物归档到 `/content/drive/MyDrive/WHUEmbodiedIntelligence/`。正式实验按 run 建目录，定期把检查点和 CSV 或 TensorBoard 日志批量同步到 Drive。不同随机种子和对照组各用自己的目录，目录里保存实际使用的配置和 Git 提交号。训练输出不要等到会话结束时才首次同步。 [Colab Drive I/O 说明](https://research.google.com/colaboratory/faq.html)

`.env` 和 Python 虚拟环境保留在运行时本地。Drive 只归档检查点、日志、仿真与训练配置快照及依赖版本清单。更换运行时后重新创建环境，并从 Colab Secrets、隐藏输入或新运行时的本地 `.env` 提供凭据。
