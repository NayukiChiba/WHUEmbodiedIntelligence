# WHUEmbodiedIntelligence

《强化学习与机器人控制》课程项目仓库。

## 开发环境

项目的 Python 工具配置使用 Python 3.12，版本约束见 [pyproject.toml](pyproject.toml)。训练、评估和模型导出入口将在实现后补充。

## 项目文档

[阅读课程文档](docs/requirements/index.md)

文档源码位于 `docs/`，使用 VitePress。安装 Node.js 22 或更高版本后，从仓库根目录运行以下命令启动本地预览。

```bash
cd docs
npm ci
npm run docs:dev
```

在 `docs/` 下运行 `npm run docs:build` 构建文档，运行 `npm run docs:preview` 预览构建结果。
