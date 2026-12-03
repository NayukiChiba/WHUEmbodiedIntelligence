# 在 VS Code 连接 Colab GPU

## 选择并验证 GPU

1. 安装或更新 Google 官方的 **Colab** 扩展（`Google.colab`），按提示安装 **Jupyter** 扩展。
2. 在 VS Code 中打开仓库里的 `tests/colab/test_gpu.ipynb`。在右上角选择 **Select Kernel → Colab → New Colab Server**，登录 Google 账号，选择可用的 GPU 运行时。
3. 运行下面的 cell。确认 `nvidia-smi` 列出了 GPU，而且 PyTorch 能访问 CUDA。如果没有分配到 GPU，重新检查 kernel 选择和账号可用额度。 [官方扩展安装页](https://marketplace.visualstudio.com/items?itemName=Google.colab) · [官方扩展使用指南](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)

```python
!nvidia-smi
import sys
import torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "当前 kernel 未能使用 CUDA"
print("GPU:", torch.cuda.get_device_name(0))
```

## 让 Colab 读取项目代码

Notebook cell 在远端 Colab 上执行，所访问的路径也是远端路径。项目脚本准备好后，可把代码推到 Git 仓库，再在 Colab 中克隆到 `/content/code/WHUEmbodiedIntelligence` 并检出指定提交。调试尚未提交的改动时，可以在 VS Code 文件资源管理器里右键选择 **Upload to Colab**，用 `!ls /content/code/WHUEmbodiedIntelligence` 确认远端文件。正式实验记录 Git 提交，恢复时使用检查点记录的提交和依赖版本。安装 notebook 所需的 Python 包时用 `%pip`，让包进入当前 kernel。
