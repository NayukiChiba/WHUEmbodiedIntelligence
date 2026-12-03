# 接入正式机器人训练

先跑通[检查点与续训示例](./resume-training.md)，再把同样的流程接入选定的机器人仿真框架。

## 验证 Go2 基线（M1.2） {#go2-baseline}

在 VS Code 打开项目根目录的 `main.ipynb`，选择 Colab T4 kernel。「准备工作」默认从 `/content/code/WHUEmbodiedIntelligence` 读取已有项目。源码目录另有安排时，修改 `project_dir`，然后运行准备工作并授权 Drive。 [GPU 连接](./connect-gpu.md) · [Drive 挂载](./mount-drive.md)

准备工作用 uv 将 Unitree 基线安装到 `/content/py-env/WHUEmbodiedIntelligence`。环境目录名取自项目目录名，同一运行时内的多个项目可以各用自己的 Python 环境。运行单元格在 `/content/go2-runs/` 下调用 `main.py go2`，结束时把本次的 `report.json`、`simulation.log` 和 `requirements.txt` 复制到 Drive。源码、虚拟环境及运行目录各自独立，均位于 Colab 的临时磁盘 `/content`。环境已装好时，直接重跑运行单元格。 [Unitree 安装说明](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/doc/setup_en.md)

默认在 CUDA 上启动两个仿真环境，重置后执行五步零动作。查看报告中的 GPU 型号、控制步数和张量形状，并在对应 Issue 记录验收结果。 [M1.2 阶段任务](../../plan/m1-environment.md#m1-2)

## PPO 短训与续训（M1.3–M1.4） {#go2-ppo-smoke}

在 `main.ipynb` 中运行「M1 PPO 短训」，然后运行「从 Drive 验证策略并恢复训练」。短训的默认参数来自 `configs/go2_training.yaml`，在线日志目标与运行模式来自 `configs/swanlab.yaml`。使用独立 Go2 环境的终端也可从仓库根目录执行以下命令。 [配置 PPO 训练日志](./swanlab.md#go2-ppo-swanlab)

```bash
run_dir=$(mktemp -d /content/go2-runs/go2-ppo.XXXXXX)
python main.py train --output "$run_dir/first"
python main.py go2 --checkpoint "$run_dir/first/model_9.pt" \
  --output "$run_dir/inference.json"
python main.py train --iterations 3 --resume "$run_dir/first/model_9.pt" \
  --output "$run_dir/resume"
```

这三条命令依次执行 10 次更新、5 步无界面推理和 3 次续训更新。每段训练使用新目录，输出包括 `run.json`、`params/`、原始 TensorBoard 日志、`model_*.pt` 和 SwanLab 实验记录。恢复时使用自己的完整检查点、相同配置和并行环境数。Go2 会重新创建仿真环境，恢复策略、价值网络、优化器、更新计数和课程步数。默认规模下，累计环境步从 15,360 增至 19,968。 [M1.3 和 M1.4 验收](../../plan/m1-environment.md#m1-3)

## 接入完整训练

- **安装与环境验证**。确定机器人、仿真器和训练框架后，按所选版本支持的 Python、PyTorch、CUDA 环境安装。先在 Colab 用少量并行环境跑无界面仿真（headless），完成一次 reset、若干步 rollout，以及一次策略更新，再扩大训练规模。
- **保存完整训练状态**。优先使用训练框架原生 checkpoint。在完整更新结束后保存策略与价值网络、优化器、学习率调度器、迭代数与环境步数、观测归一化状态、课程进度和随机数状态。启用混合精度时保存 scaler，SAC 等用经验回放的算法还需保存 replay buffer。保存实际配置、依赖版本、代码提交及 SwanLab 实验 信息。如果框架无法保存仿真环境内部状态，恢复后应 reset 并重新采集 rollout。
- **定期落盘**。调试时可以先每 5 分钟保存一次，在正常停止前再保存一次。采用带步数的新文件名，先写到临时文件，复制完成后再改为正式名。保留上一个已验证可读的检查点，恢复时跳过 `.partial` 文件。突然断开时，最多能恢复到最近一份已完整写入 Drive 的检查点。
- **验证正式续训**。在新运行时安装相同依赖，加载最近可读的 checkpoint，确认计数器、学习率、归一化统计和 SwanLab 实验 都与断点一致。若 SwanLab 已记录的训练步数领先于可用 checkpoint，建议从该 checkpoint 创建一个新实验，把原实验 ID 和断点步数写进配置，避免在旧曲线上混入重复的训练步。每个实验同一时间只启动一个训练进程。
- **保存交付物**。Drive 留存原始日志和完整 checkpoint，用于复核与继续训练。最终另存供加载推理的策略权重及对应说明。 [课程提交要求](../../requirements/submission.md)
