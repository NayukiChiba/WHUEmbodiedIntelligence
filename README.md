# go2locomotion

《强化学习与机器人控制》课程四足机器人赛道项目。使用 Unitree Go2 在仿真中训练和评估速度跟踪策略。

## 开发环境

项目使用 Python 3.13。在仓库根目录运行 `uv run -m main --help`，uv 会安装项目并启动命令行。在配置好 Unitree/mjlab 和 PyTorch 的训练环境中，运行 `uv run -m main go2` 验证 Go2 基线。 [版本与依赖配置](pyproject.toml) · [环境安装与验收](docs/deployment/colab/robot-training.md)

每次执行 `uv run --no-sync -m main train …` 都会先验证设备、输出和 SwanLab 配置。部署时也可单独运行 `uv run --no-sync tests/server/check_train_environment.py`，额外执行几步 Go2 仿真。

## Go2 对照实验

[训练、评估和回放命令](docs/deployment/go2study.md) · [三种子实验记录](docs/plan/go2study.md) · [结果和图表](outputs/figures/go2study-20261212-121328/)

在已安装仿真依赖的 T4 环境下运行 `python main.py study run`，可复现基线、传感器零偏、速度奖励、角速度调权和动作惩罚消融。单独训练可选择 `go2_baseline_formal`、`go2_progress` 或 `go2_balance`。

[实验时间线和归档说明](docs/plan/go2study.md#archive) · [运行与模型索引](outputs/runs/go2study-20261212-121328/swanlab.csv)。在普通开发环境中运行 `uv run pytest -q tests/test_study.py tests/test_study_archive.py`，无需 GPU 或云端凭据。

## 云端算力安排

机器人仿真和强化学习训练的算力需求较高，因此本项目使用云端 GPU。

- **Google Colab** 用于日常调试，包括验证环境、排查代码问题和短时试跑。
- **Kaggle Notebooks** 用于提交耗时较长的后台训练任务。本地电脑关机后，训练仍由 Kaggle 运行，训练时间受平台会话时长和 GPU 配额限制。

## 项目文档

[阅读课程文档](docs/requirements/index.md)

文档源码位于 `docs/`，使用 VitePress。安装 Node.js 22 或更高版本后，从仓库根目录运行以下命令启动本地预览。

```bash
cd docs
npm ci
npm run docs:dev
```

在 `docs/` 下运行 `npm run docs:build` 构建文档，运行 `npm run docs:preview` 预览构建结果。
