# WHUEmbodiedIntelligence

《强化学习与机器人控制》课程项目仓库。

## 开发环境

项目的 Python 工具配置使用 Python 3.13，版本约束见 [pyproject.toml](pyproject.toml)。在训练环境中从仓库根目录运行 `python main.py go2`，验证 Go2 基线。环境安装与验收说明见 [Colab 基线部署](docs/deployment/colab/robot-training.md)。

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
