# 登录 W&B

## 创建项目并安装 SDK

先在 W&B 建立项目，例如 `whu-embodied-intelligence`。记下项目的 **entity**（个人账号或团队名），并在账号设置页面获取 API key。

先运行安装 cell。

```python
%pip install wandb
```

## 登录当前运行时

再运行登录 cell。在 VS Code 的隐藏输入框中粘贴密钥。密钥只在运行时输入，避免放进 notebook 源码、Git、日志或 Drive。如果 VS Code 没显示输入框，可以按扩展文档的方式用 notebook widget 输入密钥（将输入控件设为 `widgets.Password`），或切到网页版 Colab 使用 Secrets。网页版可在左侧 Secrets 中添加 `WANDB_API_KEY`、授予 notebook 访问权限，再将下方的 `getpass(...)` 换成 `userdata.get("WANDB_API_KEY")`，并导入 `from google.colab import userdata`。 [W&B 密钥设置](https://wandb.ai/authorize) · [扩展的 Secrets 限制与解决方法](https://github.com/googlecolab/colab-vscode/wiki/Known-Issues-and-Workarounds#userdataget)

```python
from getpass import getpass

import wandb

wandb.login(key=getpass("W&B API key: "))
```
