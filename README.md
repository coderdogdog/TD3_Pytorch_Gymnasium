# TD3 深度强化学习算法（PyTorch + Gymnasium）

基于 **PyTorch** 与 **Gymnasium** 实现的深度强化学习算法 **TD3（Twin Delayed DDPG）**，用于求解**连续动作空间**的控制任务，默认环境为 `BipedalWalker-v3`。

---

## 目录

- [项目简介](#项目简介)
- [TD3 算法原理](#td3-算法原理)
- [目录结构](#目录结构)
- [环境依赖](#环境依赖)
- [安装步骤](#安装步骤)
- [快速开始](#快速开始)
- [命令行参数说明](#命令行参数说明)
- [断点续训与 TensorBoard](#断点续训与-tensorboard)
- [代码实现要点](#代码实现要点)

---

## 项目简介

TD3 是对 DDPG（Deep Deterministic Policy Gradient）的改进版本，主要解决 DDPG 在连续控制任务中 **Q 值高估** 与 **训练不稳定** 的问题。本项目完整实现了 TD3 算法，支持：

- 多个 Gymnasium 连续动作空间环境（如 `BipedalWalker-v3`、`Pendulum-v1`、`InvertedPendulum-v5`、`Hopper-v5` 等）；
- 训练与测试两种模式；
- 经验回放池（Replay Buffer）；
- 双 Q 网络、目标策略平滑、延迟策略更新；
- 目标网络软更新、梯度裁剪、探索噪声衰减；
- TensorBoard 训练过程可视化；
- 模型定时保存、最佳模型保存与断点续训。

---

## TD3 算法原理

TD3 在 DDPG 的基础上引入三项关键改进，以缓解 Q 值高估、提升训练稳定性：

1. **双 Q 网络（Clipped Double-Q Learning）**
   同时维护两个独立的 Critic 网络（`DoubleQnet`），计算目标 Q 值时取两者的**最小值**：
   ```text
   Q_next = min(Q1(s', a'), Q2(s', a'))
   ```
   从而抑制单 Critic 估计导致的 Q 值系统性高估。

2. **目标策略平滑（Target Policy Smoothing）**
   在计算目标动作时，对目标 Actor 输出的动作添加**截断高斯噪声**：
   ```text
   a' = clip(μ'(s') + clip(ε, -c, c), a_low, a_high)
   ```
   使 Q 函数在动作附近更加平滑，提升策略的鲁棒性。

3. **延迟策略更新（Delayed Policy Update）**
   Actor 与目标网络**不是每一步都更新**，而是 Critic 每更新 `actor_delay` 次后，Actor 才更新 1 次，减少策略更新引入的误差扩散。

> 此外，目标网络采用 **软更新（Soft Update）** 方式，缓慢追踪主网络参数：
> ```text
> θ_target ← τ·θ + (1-τ)·θ_target
> ```

---

## 目录结构

```
TD3_Pytorch_Gymnasium/
├── main.py          # 入口文件：解析命令行参数，分发训练/测试流程
├── agent.py         # 核心：ReplayBuffer 经验回放池 + TD3Agent 智能体
├── net.py           # 网络结构：Actor、Critic、DoubleQnet
├── train.py         # 训练主循环（预热、交互、评估、保存、断点续训）
├── test.py          # 测试流程（加载权重、评估模型）
├── utils.py         # 工具函数：evaluate_agent / set_seed / args_to_txt
├── model/           # 模型权重保存目录（按环境名分子目录）
├── runs/            # TensorBoard 日志目录
├── BipedalWalker-v3.gif   # 训练效果示例（动图）
└── .gitignore
```

---

## 环境依赖

| 依赖 | 版本 / 说明 |
|------|-------------|
| Python | 3.11.15 |
| PyTorch | 2.13.0.dev（Nightly，cu132） |
| Gymnasium | 1.3.0 |
| NumPy | 最新版即可 |
| TensorBoard | 由 `torch.utils.tensorboard` 使用 |

> **提示**：较新的显卡（如 RTX 5060）建议安装 PyTorch **Nightly** 版本以获得 CUDA 支持。

---

## 安装步骤

1. 创建并激活 Python 虚拟环境（推荐）：
   ```bash
   conda create -n td3 python=3.11 -y
   conda activate td3
   ```

2. 安装 PyTorch（Nightly，cu132）：
   ```bash
   pip3 install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu132
   ```

3. 安装其余依赖：
   ```bash
   pip install gymnasium numpy tensorboard
   ```

---

## 快速开始

### 训练

```bash
python main.py --test_mode False --env "BipedalWalker-v3"
```

默认情况下 `--test_mode` 为 `False`，直接运行 `python main.py --env "BipedalWalker-v3"` 也可进入训练模式。

### 测试

```bash
python main.py --test_mode True --env "BipedalWalker-v3" \
    --load_critic_name critic_train_10000.pth \
    --load_actor_name actor_train_10000.pth
```

测试时会从 `./model/<env_name>/` 目录加载对应的模型权重，并输出回合平均奖励与平均步数。

---

## 命令行参数说明

### 设备与种子

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--device` | `cuda:0` | 训练设备，如 `--device cuda:0` |
| `--train_seed` | `22` | 训练环境随机种子 |
| `--test_seed` | `66` | 测试环境随机种子 |

### 环境

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--env` | `BipedalWalker-v3` | 环境名称，可选 `Pendulum-v1`、`InvertedPendulum-v5`、`InvertedDoublePendulum-v5`、`BipedalWalker-v3`、`Hopper-v5` 等 |
| `--a_bound` | `1.0` | 动作边界，例如 `[-1, 1]` 则设为 `1.0` |

### 测试

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--test_mode` | `False` | 是否进入测试模式 |
| `--test_num` | `5` | 测试局数 |
| `--test_render` | `human` | 测试渲染模式 |
| `--load_critic_name` | `critic_train_10000.pth` | 要加载的 Critic 模型文件名 |
| `--load_actor_name` | `actor_train_10000.pth` | 要加载的 Actor 模型文件名 |

### 训练

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--warmup_steps` | `5000` | 预热步数（随机动作积累经验） |
| `--max_env_steps` | `1000000` | 环境最大运行总步数 |
| `--eval_interval` | `1000` | 评估间隔（智能体更新次数） |
| `--save_interval` | `5000` | 保存模型间隔（智能体更新次数） |

### 超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--hidden_dim` | `256` | 网络隐藏层大小 |
| `--buffer_max_len` | `1000000` | 经验回放池长度 |
| `--batch_size` | `256` | 训练时的批量大小 |
| `--lr_actor` | `1e-4` | 策略（Actor）网络学习率 |
| `--lr_critic` | `1e-3` | 价值（Critic）网络学习率 |
| `--gamma` | `0.99` | 折扣因子 |
| `--actor_delay` | `2` | Actor 延迟更新次数 |
| `--noise_std` | `0.3` | 探索高斯噪声标准差 |
| `--noise_decay` | `0.99995` | 噪声衰减系数（设为 `1` 则不衰减） |
| `--tau` | `0.005` | 目标网络软更新系数 |
| `--clip_actor_norm` | `0.5` | Actor 梯度裁剪阈值 |
| `--clip_critic_norm` | `1.0` | Critic 梯度裁剪阈值 |

---

## 断点续训与 TensorBoard

### 断点续训

训练过程中会周期性保存一份覆盖式检查点 `./model/<env_name>/checkpoint.pth`。若程序异常退出或手动中断（`Ctrl+C`），再次启动训练时会自动检测该文件并**从上次停止的位置继续训练**：

```bash
python main.py --env "BipedalWalker-v3"
```

检测到检查点时会打印 `[续训] 从智能体第 N 次更新继续训练`，否则打印 `[新训练] 从头开始训练`。

### TensorBoard 可视化

训练开始后会创建日志目录 `runs/<env_name>/TD3_<时间戳>/`，在**新的终端窗口**中运行：

```bash
tensorboard --logdir=runs/<env_name>
```

即可查看奖励曲线、Q 值、Critic/Actor 损失、梯度范数与噪声衰减等指标。

---

## 代码实现要点

### 网络结构（`net.py`）

- **Actor**：`Linear → LayerNorm → GELU` 多层堆叠，最后一层接 `Tanh`，再乘以 `action_bound` 将输出缩放到合法动作区间。
- **Critic**：采用「状态塔 + 动作塔 + 融合层」结构，状态与动作分别经过特征提取后拼接，最终输出 Q 值；输出层使用极小权重初始化（`gain=0.01`），使初始 Q 值接近 0，稳定训练起步。
- **DoubleQnet**：包含两个独立的 Critic，用于双 Q 学习。

所有线性层均使用**正交初始化**（`nn.init.orthogonal_`），并在激活函数前加入 `LayerNorm` 以缓解内部协变量偏移。

### 经验回放池（`agent.py`）

`ReplayBuffer` 使用预分配的 NumPy 数组，通过**环形缓冲区**方式循环存储 `(state, action, reward, next_state, done)` 五元组，采样时随机抽取一个 batch 进行训练。

### 训练流程（`train.py`）

1. **预热阶段**：前 `warmup_steps` 步随机采样动作，仅积累经验、不更新网络；
2. **交互阶段**：智能体与环境交互，将经验存入回放池；
3. **更新阶段**：每隔固定步数评估模型、保存定时模型与最佳模型；
4. **特殊处理**：`Pendulum-v1` 环境会对奖励进行缩放（除以 10）。

### 训练稳定性技巧

- 梯度裁剪（Actor 与 Critic 分别设置阈值）防止梯度爆炸；
- 探索噪声随训练逐步衰减（下限 `0.02`），平衡探索与利用；
- 全随机种子固定（`set_seed`），保证实验可复现。
