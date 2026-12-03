# M2.1 Go2 基线核对

基线任务为 `Unitree-GO2-Flat`。本页从 M1 在 Colab T4 实际使用的配置出发，记录 Go2 平地速度跟踪任务和逐步仿真核对结果。 [Issue #6](https://github.com/NayukiChiba/WHUEmbodiedIntelligence/issues/6)

## 版本与配置快照

原始快照来自 M1 归档 `m1-go2-f9be858-swanlab.tar.gz` 的首次训练。项目提交为 `f9be858e0b59d703cf5dc7015cd7bbae19b95a17`，Unitree 基线提交为 `f954f6e28d214153a340e43e475853cbcc16df88`。导出环境为 Tesla T4、Python 3.13.16、PyTorch 2.9.1+cu128、CUDA 12.8、mjlab 1.6.0、MuJoCo 和 MuJoCo-Warp 3.11.0、Warp 1.19.0 以及 RSL-RL 5.4.2。 [Unitree 基线](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) · [M1 进展](./m1-progress.md)

启动训练时，框架会将应用覆盖后的参数写到本次产物目录下的 `params/`。这份记录使用种子 42、64 个并行环境、每轮每环境 24 步和 10 次 PPO 更新。原始 YAML 用于对照实际运行参数，运行时配置通过项目入口从已注册任务重新生成。 [环境快照](/m2-1/params/env.yaml) · [PPO 快照](/m2-1/params/agent.yaml)

```bash
python main.py train --device cuda:0 --num-envs 64 --seed 42 --mode baseline \
  --iterations 10 --swanlab-mode offline --output /content/go2-runs/m2-1-baseline
```
