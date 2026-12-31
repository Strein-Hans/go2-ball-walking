# G124 训练与搜索脚本（原始研究脚本）

这里的脚本和权重是从服务器原始工作目录原样拷贝的，用来说明 G124 的策略是怎样训练、搜索和导出的。它们**不是一键复现脚本**：路径、目录布局和硬件假设沿用原服务器，本次交付没有在本机重新运行它们，也没有重新训练。要复核结果，请用 [../Go2-G124](../Go2-G124/README.md) 的 MuJoCo 复跑包（CPU 即可，无需显卡、Isaac 或机器人）。

## 文件

| 文件 | 作用 |
|---|---|
| `actor20.py` | 步态参考加反馈修正模块 `Gait`：冻结的 PPO 平衡网络输出加 16 个反馈参数控制的周期步态修正；同时包含进化搜索用的 `first_gen` / `evolve` 算子 |
| `phase9_model.py`、`phase10_net.py` | 基础 PPO 策略的网络结构与前向加载，`core(folder)` 会校验 `policy.pt` 的 SHA-256（`532b055c…`） |
| `jointG.py` | 双端联合进化搜索：一批候选在 Isaac Lab 里评估，同时用子进程调用 `geosearch.py` 在 MuJoCo 里评估，按两端的得分和稳定性排序后生成下一代（`--onset 5` 对应每局第 5 秒的 12 N 短推评估） |
| `geosearch.py` | MuJoCo 侧的候选评估，由 `jointG.py` 以子进程方式调用（解释器路径写在 `jointG.py` 第 149 行） |
| `model_search.py` | 导出带参数输入的搜索网络 `search20.onnx`（`obs` 57 + `memory` 7 + `params` 16 → `actions` 12 + `next_memory` 7） |
| `freeze.py` | 从搜索结果里取出选中的一组反馈参数，保存 `params.npy`、`state.npz` 并导出 `walk.onnx` 与 `model.json` |
| `buildG.py` | 构建脚本：读 `jointF.py` 打补丁生成 `jointG.py` 的早期形式（`jointF.py` 本身没有随本目录提供） |
| `train_go2_v5.py` | v5 环境（球上向前行走任务，合同 `go2-ball-57-v2`）的 Isaac Lab 2.1 + RSL-RL 2.3 训练入口。注意：它与根目录的 `train_go2_v2.py` 不是同一次训练；冻结的基础策略 `policy.pt` 来自 500 轮 PPO（`iter-0500`），训练脚本是后者 |
| `isaac/ball_env_v5.py`、`isaac/ball_contract_v2.py` | 训练环境与 57 维观测合同，与发布包 `Go2-G124/phase20/` 下的同名文件逐字节一致（`ball_env_v5.py` 的 SHA-256 为 `7714d07f…`） |
| `policy.pt` | 冻结的 PPO 基础策略，SHA-256 `532b055cfd337e1fdb5f89d46ac177dad125c0e43994d90d29caa5123b6b8a0b`，与发布包 `base` 相同 |
| `train.npz` | 步态参考的源数据：10 条示范（种子 57000–57009，各 750 步 × 57 维观测和 12 维动作），运行时取平均作为参考步态；SHA-256 `36f4eb58…` |

## 原目录布局与缺失文件

- 原始目录是若干并列的工作目录（例如 `work/`、`base/`），脚本里的相对路径按这个布局写死：
  - `actor20.py` 的 `data()` 读取 `../train.npz`；
  - `freeze.py`、`model_search.py`、`phase10_net.core()` 默认从 `../base` 读取 `policy.pt`（即本目录的 `policy.pt` 放到上一级的 `base/` 下）；
  - `freeze.py` 生成的 `model.json` 里记录的 `bank` 路径同样是相对布局。
- `jointG.py` 还导入了 `phase6_score.py`、`run.py`、`gait_audit_cloud.py`，这三个文件没有随本目录提供。`phase6_score.py` 与发布包 `Go2-G124/phase20/phase6_score.py` 同名，训练时放在同一目录；另两个不在发布包里。
- `jointG.py` 第 149 行写死了服务器上 MuJoCo 环境的解释器路径 `/root/autodl-tmp/go2_replica_L2P3AN46/env312/bin/python`（Python 3.12，mujoco 3.3.7、numpy 2.2.6、onnxruntime 1.23.2），换机器需要改这一行。

## 依赖

- Isaac 侧：Isaac Lab 2.1、Isaac Sim 4.5、支持 CUDA 的 PyTorch 环境、Unitree Go2 USD 资产、`rsl_rl` 2.3、`onnx`。
- MuJoCo 侧：`mujoco`、`numpy`、`onnxruntime`（版本见上）。
- 原始训练的完整流程（PPO 训练 → 双端联合搜索 → 导出冻结 → 评测）没有在交付中重跑；复现结果只需要冻结后的 `walk.onnx` 与发布包里的评测脚本。
