# M2.1 Go2 基线核对

基线任务为 `Unitree-GO2-Flat`。本页从 M1 在 Colab T4 实际使用的配置出发，记录 Go2 平地速度跟踪任务和逐步仿真核对结果。 [Issue #6](https://github.com/NayukiChiba/WHUEmbodiedIntelligence/issues/6)

## 版本与配置快照

原始快照来自 M1 归档 `m1-go2-f9be858-swanlab.tar.gz` 的首次训练。项目提交为 `f9be858e0b59d703cf5dc7015cd7bbae19b95a17`，Unitree 基线提交为 `f954f6e28d214153a340e43e475853cbcc16df88`。导出环境为 Tesla T4、Python 3.13.16、PyTorch 2.9.1+cu128、CUDA 12.8、mjlab 1.6.0、MuJoCo 和 MuJoCo-Warp 3.11.0、Warp 1.19.0 以及 RSL-RL 5.4.2。 [Unitree 基线](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/f954f6e28d214153a340e43e475853cbcc16df88) · [M1 进展](./m1-progress.md)

M2.1 在新 T4 上用项目提交 `3b5509ffc2f3e4e6f53300ca6e2ac1ffab3c98cc` 再导出一次。种子 42、64 个环境、每轮每环境 24 步，共完成 1 次 PPO 更新和 1,536 个环境步。新 `env.yaml` 与 M1 逐字节一致，`agent.yaml` 仅将 `max_iterations` 从 10 改为 1。两份完整基线配置保存在 `configs/experiments/go2_baseline_audit/`，供核对环境和 PPO 参数。复跑时，`configs/experiments/go2_baseline_audit.yaml` 只将更新次数设为 1，其余训练参数继承 `configs/go2_training.yaml`。

```bash
python main.py train --experiment go2_baseline_audit \
  --swanlab-mode offline --output outputs/runs/m2-1-baseline
```

## 观测、动作与终止

下表的索引从 0 开始，区间两端均包含。2 个环境实例化后，Actor 与 Critic 的观测形状分别为 `[2, 47]` 和 `[2, 74]`。两组均拼接当前帧，各项未配置额外缩放或裁剪。PPO 的 Actor 与 Critic 分别启用运行观测归一化。Actor 仅在表中标出的项添加均匀噪声，Critic 关闭观测扰动。 [任务观测配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/velocity_env_cfg.py#L86-L181) · [观测函数](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/observations.py)

| 观测项 | Actor 索引 | Critic 索引 | 含义与处理 | Actor 加性噪声 |
| --- | --- | --- | --- | --- |
| `base_lin_vel` | — | 0–2 | IMU 局部坐标系线速度，m/s | — |
| `base_ang_vel` | 0–2 | 3–5 | IMU 局部坐标系角速度，rad/s | ±0.2 rad/s |
| `projected_gravity` | 3–5 | 6–8 | 投影到机身坐标系的单位重力方向 | ±0.05 |
| `command` | 6–8 | 9–11 | `twist` 的机身 x、y 目标速度和偏航角速度，m/s、m/s、rad/s | — |
| `phase` | 9–10 | 12–13 | 0.6 s 周期的正弦、余弦。指令幅值不超过 0.1 时置零 | — |
| `joint_pos` | 11–22 | 14–25 | 相对默认角度，rad。Actor 使用含编码器零偏的角度 | ±0.01 rad |
| `joint_vel` | 23–34 | 26–37 | 相对默认速度，rad/s | ±1.5 rad/s |
| `actions` | 35–46 | 38–49 | 上一步应用的 12 维策略输出，无量纲 | — |
| `foot_height` | — | 50–53 | `FR, FL, RR, RL` 足端相对仿真环境地面高度，m | — |
| `foot_air_time` | — | 54–57 | `FL, FR, RL, RR` 当前离地时长，s | — |
| `foot_contact` | — | 58–61 | 同一接触传感器顺序的二值接触标志 | — |
| `foot_contact_forces` | — | 62–73 | 按接触传感器顺序展平世界坐标系三轴力。以 N 计，输入使用 `sign(f) × log(1 + abs(f))` 压缩 | — |

位置动作实际解析为 `FL, FR, RL, RR`，每条腿依次控制 `hip_joint, thigh_joint, calf_joint`。有效位置目标为默认角度加 `0.25 × 策略动作` 再减编码器零偏。左腿默认髋角为 −0.1 rad，右腿为 0.1 rad，四腿默认大腿角、膝角分别为 0.9 rad 和 −1.8 rad。动作项的 `clip` 和 RSL 包装器的 `clip_actions` 均为空，关节仍受 MuJoCo 模型限位。 [位置动作实现](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/envs/mdp/actions/actions.py#L139-L205)

物理步长为 0.005 s，每 4 个物理步更新一次控制，控制周期为 0.020 s。单回合上限为 20 s，即 1,000 个控制步。机身倾斜超过 70° 或非足部非法接触超过 10 N 会提前终止。重置时机身 x、y 位置各在 ±0.5 m 内均匀采样，偏航在 ±3.14 rad 内均匀采样，关节从默认状态重置。 [基础任务配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/velocity_env_cfg.py) · [Go2 接触与终止配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/config/go2/env_cfgs.py)

## 奖励

逐步总奖励为各项原始值乘配置权重和 0.020 s 后的和。以下 `c` 为本步速度指令，`v`、`ω` 为机身坐标系实际线速度和角速度，`a` 为传给动作管理器的策略输出。依赖移动状态的项采用 `‖c_xy‖ + abs(c_yaw)` 判定。 [Unitree 奖励函数](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/rewards.py) · [mjlab 通用奖励函数](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/envs/mdp/rewards.py) · [奖励步长缩放](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/managers/reward_manager.py)

| 奖励项 | 权重 | 原始值及参数 |
| --- | ---: | --- |
| `track_linear_velocity` | 1.0 | `exp(−(‖c_xy − v_xy‖² + 2 v_z²) / 0.5²)`。线速度误差以 m/s 计。 |
| `track_angular_velocity` | 1.0 | `exp(−((c_yaw − ω_z)² + 0.05 ‖ω_xy‖²) / 0.70710678²)`。角速度误差以 rad/s 计。 |
| `body_orientation_l2` | −1.0 | `base_link` 局部重力方向的水平分量平方和。 |
| `pose` | 1.0 | `exp(−mean((q − q_default)² / σ²))`。以 0.1、1.5 切换指令幅值区间。髋、大腿、膝的静止标准差为 0.05、0.10、0.15 rad，行走与跑动均为 0.15、0.35、0.50 rad。 |
| `body_ang_vel` | −0.05 | `base_link` 世界坐标角速度 x、y 分量平方和。 |
| `angular_momentum` | −0.025 | `root_angmom` 传感器给出的整机角动量平方范数。 |
| `is_terminated` | −200.0 | 提前终止指示值，达到回合时限的截断单独记录。 |
| `joint_acc_l2` | −2.5e−7 | 关节角加速度平方和。 |
| `joint_pos_limits` | −10.0 | 各关节超出软限位的角度之和，rad。 |
| `action_rate_l2` | −0.05 | `‖a[t] − a[t−1]‖²`，使用动作仿射变换前的差值。 |
| `foot_gait` | 0.5 | 接触与预期支撑相匹配的足端比例。周期 0.6 s，支撑占比 0.56，按接触顺序使用相位偏移 `[0, 0.5, 0.5, 0]`，移动门槛 0.1。 |
| `foot_clearance` | −1.0 | 各足端 `abs(实际高度 − 0.1 m) × 水平速度范数` 之和，移动门槛 0.1。 |
| `foot_slip` | −0.25 | 接触掩码与足端水平速度平方逐项相乘后求和，移动门槛 0.1。 |
| `soft_landing` | −0.001 | 首次着地足端的接触力范数之和，移动门槛 0.1。 |
| `stand_still` | −1.0 | 指令幅值不超过 0.1 时惩罚各关节偏离默认角度的平方和。 |

运行时解析出的 `foot_slip` 足端速度和接触掩码均为 `FL, FR, RL, RR`，逐项相乘时足端对应。读取 Critic 观测时，需单独按表中的 `foot_height` 顺序解释高度。 [足端滑移实现](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/rewards.py#L195-L222)

## 域随机化与速度课程

| 事件 | 时机 | 实际采样 |
| --- | --- | --- |
| 足端摩擦 | 环境初始化 | 摩擦系数在 `[0.3, 1.6]` 均匀采样，同一环境内四个足端共享样本。 |
| 机身质心 | 环境初始化 | 给 `base_link` 的 x、y、z 质心位置各加 `[-0.05, 0.05]` m 的均匀偏移。 |
| 编码器零偏 | 环境初始化 | 关节零偏均匀采样于 `[-0.015, 0.015]` rad。 |
| 机身扰动 | 每个环境独立计时，间隔 5–6 s | 将均匀采样的速度扰动加到当前根速度。线速度 x、y、z 的幅度为 0.5、0.5、0.4 m/s，角速度 roll、pitch、yaw 的幅度为 0.52、0.52、0.78 rad/s。 |

上游平地任务关闭地形课程，保留速度指令课程。开始时 x、y、yaw 范围分别为 `[-0.5, 1.0]` m/s、`[-0.5, 0.5]` m/s、`[-1, 1]` rad/s。扩展阶段将 x、y 改为 `[-1, 2]` 和 `[-1, 1]` m/s，yaw 仍为 `[-1, 1]` rad/s。重置时按 `common_step_counter` 检查阶段，新的范围用于之后的指令采样。 [基线任务与事件配置](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/velocity_env_cfg.py) · [课程触发实现](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/mdp/curriculums.py#L62-L80)

上游的扩展门槛为 120,000 个单环境控制步，即 5,000 次更新乘每轮 24 步。项目默认将门槛设为 300 次更新，即 7,200 个单环境控制步。在 64 个并行环境下，等价的累计环境步为 460,800。上游 PPO 的更新上限和保存间隔为 10,001 和 100，M1 分别设为 10 和 5。M2.1 取证时将更新上限设为 1。基线模式保留 Actor 原有观测噪声，动作变化奖励的倍率 1.0 对应上游权重 −0.05。 [上游 PPO 默认参数](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/f954f6e28d214153a340e43e475853cbcc16df88/src/tasks/velocity/config/go2/rl_cfg.py)

## Colab T4 短仿真验收

使用项目提交 `a175a51`，在种子 42、2 个并行环境上分别执行 5 步零动作和 5 步 M1 策略推理。供复核的原始 `layout.json`、`zero-action.json` 和 `checkpoint-policy.json` 保存在本机的 `outputs/runs/m2-1-go2-audit/` 和 Colab 对应运行目录。复现时可从 M1 归档提取 `first/model_9.pt` 到下面的模型目录。 [M1 归档说明](./m1-progress.md#产物与待验收项)

```bash
mkdir -p outputs/runs/m2-1-recheck
python main.py go2 --device cuda:0 --audit \
  --output outputs/runs/m2-1-recheck/zero-action.json
python main.py go2 --device cuda:0 --audit \
  --checkpoint outputs/model/m1-go2-f9be858/first/model_9.pt \
  --output outputs/runs/m2-1-recheck/checkpoint-policy.json
```

记录的 `step` 来自仿真的 `common_step_counter`。零动作组从 1 到 5，M1 检查点加载后恢复到 240，因此策略组记录 241 到 245。速度指令、机身速度、相邻动作差及奖励来自同一次奖励计算，采集发生在重置和指令更新之前。表中线速度误差为水平分量差的 L2 范数，偏航误差为偏航角速度差的绝对值。 [mjlab 控制步实现](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/envs/manager_based_rl_env.py#L394-L458)

| 样本 | 水平速度误差 m/s | 偏航误差 rad/s | 动作差 L2 范数 | 线速度奖励 | 偏航奖励 | 动作变化惩罚 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 零动作，步 1，环境 0 | 0.28591 | 0.73945 | 0 | 0.0121540 | 0.00669916 | 0 |
| M1 策略，步 241，环境 0 | 0.29097 | 0.76313 | 0.95867 | 0.0120476 | 0.00622565 | −0.00091904 |

两组共 20 个环境步样本，Actor、Critic 与动作形状分别为 `[2, 47]`、`[2, 74]`、`[2, 12]`。所有样本为有限值。以上表三项按实测输入复算，并核对 15 个奖励分项之和与仿真返回的总奖励，容差为绝对 `1e-6` 和相对 `1e-5`。总奖励的最大绝对差为 `3.41e-9`。普通 `go2` 报告维持原结构，零动作奖励与审计模式一致。
