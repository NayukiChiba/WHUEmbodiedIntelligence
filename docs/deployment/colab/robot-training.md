# 接入正式机器人训练

先跑通[检查点与续训示例](./resume-training.md)，再把同样的流程接入选定的机器人仿真框架。

## 验证 Go2 基线（M1.2） {#go2-baseline}

### 在 Colab 安装训练环境

确认 VS Code 已连上 Colab T4，运行时中可执行 `uv --version`。在新的运行时中，运行下列单元格。安装当前的 Unitree 上游代码即可，保留实际使用的提交记录供复现。 [GPU 连接](./connect-gpu.md) · [Unitree 安装指南](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/doc/setup_en.md)

~~~bash
%%bash
set -euo pipefail

git clone --depth=1 https://github.com/unitreerobotics/unitree_rl_mjlab.git /content/unitree_rl_mjlab
uv venv --python 3.13 /content/go2-env
uv --no-config pip install --python /content/go2-env/bin/python --torch-backend cu128 \
  /content/unitree_rl_mjlab python-dotenv
~~~

### 启动仿真并保存结果

在训练环境中，从项目根目录运行 `python main.py go2`。下面的单元格会把实际使用的上游提交、运行日志和 JSON 报告一起存到 Drive。若项目或 Drive 使用了自定义路径，修改 `cd` 与 `archive`。 [Drive 挂载](./mount-drive.md)

~~~bash
%%bash
set -euo pipefail

cd /content/WHUEmbodiedIntelligence
archive=/content/drive/MyDrive/WHUEmbodiedIntelligence/runs
run_dir=$(mktemp -d "$archive/go2-baseline.XXXXXX")
git -C /content/unitree_rl_mjlab rev-parse HEAD > "$run_dir/upstream-commit.txt"

/content/go2-env/bin/python main.py go2 --output "$run_dir/report.json" \
  2>&1 | tee "$run_dir/simulation.log"

printf '验收产物目录：%s\n' "$run_dir"
~~~

默认在 CUDA 上启动两个仿真环境，重置后执行五步零动作。查看 `report.json`，确认设备为 `cuda:0` 且 GPU 型号含 `T4`。报告包含实际依赖版本、观测和动作形状，以及各步奖励。 [M1.2 阶段任务](../../plan/m1-environment.md#m1-2)

## 接入完整训练

- **安装与环境验证**。确定机器人、仿真器和训练框架后，按所选版本支持的 Python、PyTorch、CUDA 环境安装。先在 Colab 用少量并行环境跑无界面仿真（headless），完成一次 reset、若干步 rollout，以及一次策略更新，再扩大训练规模。
- **保存完整训练状态**。优先使用训练框架原生 checkpoint。在完整更新结束后保存策略与价值网络、优化器、学习率调度器、迭代数与环境步数、观测归一化状态、课程进度和随机数状态。启用混合精度时保存 scaler，SAC 等用经验回放的算法还需保存 replay buffer。保存实际配置、依赖版本、代码提交及 SwanLab 实验 信息。如果框架无法保存仿真环境内部状态，恢复后应 reset 并重新采集 rollout。
- **定期落盘**。调试时可以先每 5 分钟保存一次，在正常停止前再保存一次。采用带步数的新文件名，先写到临时文件，复制完成后再改为正式名。保留上一个已验证可读的检查点，恢复时跳过 `.partial` 文件。突然断开时，最多能恢复到最近一份已完整写入 Drive 的检查点。
- **验证正式续训**。在新运行时安装相同依赖，加载最近可读的 checkpoint，确认计数器、学习率、归一化统计和 SwanLab 实验 都与断点一致。若 SwanLab 已记录的训练步数领先于可用 checkpoint，建议从该 checkpoint 创建一个新实验，把原实验 ID 和断点步数写进配置，避免在旧曲线上混入重复的训练步。每个实验同一时间只启动一个训练进程。
- **保存交付物**。Drive 留存原始日志和完整 checkpoint，用于复核与继续训练。最终另存供加载推理的策略权重及对应说明。 [课程提交要求](../../requirements/submission.md)
