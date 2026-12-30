# H145 RC1 · Go2 球上低速直行

面向 2026 年 12 月 31 日的交付候选。基础策略由 Isaac Lab PPO 训练，行走修正使用 MuJoCo 辅助步态示范，结合近邻查询、神经网络和偏航纠偏。两种仿真环境均参与研发。测试时使用冻结的控制器，物理步长 2 ms，每 20 ms 更新动作。球可自由滚动，半径 0.50 m，质量 1.50 kg。测试从已在球上的姿态开始，使用仿真球状态，不代表自主上球或真机效果。

## 从零运行

下载 [GitHub 预发布页](https://github.com/Strein-Hans/go2-ball-walking/releases/tag/h145-rc1) 的 `repro.zip`，解压后进入 `repro`。若从整个仓库开始，请进入 `h145/repro`。使用 64 位 Python 3.12 及新环境，无需 GPU。首次安装需要联网。Windows PowerShell 命令如下。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --verify
.\.venv\Scripts\python.exe run.py --seed 185501 --duration 60 --out runs/demo
```

Linux 或 macOS 可以使用 `python3.12 -m venv .venv`，将解释器替换为 `.venv/bin/python`。实测环境是 Windows x64、Python 3.12、MuJoCo 3.3.7、NumPy 2.2.6 和 ONNX Runtime 1.23.2。跨平台接触求解可能存在差异。

运行完查看 `runs/demo/meta.json`。演示种子 185501 预期存活 60 秒，walk_pass 为 true，球心全程前移约 2.60 m，完整对角换脚 61 次。命令正常退出只表示计算完成。每次请用新的输出目录。

## 全套核验

在上述目录用虚拟环境的 Python 运行以下命令。两组共 68 场复测，含相同起点的不同测试。命令中最后一步只用于 Git 仓库内复核，单独 ZIP 用户可直接比对下表。

```sh
python run.py --suite all --workers 4 --out runs/short
python run.py --suite minute --workers 4 --out runs/minute
python ../compare.py runs/short runs/minute
```

| 测试 | Isaac Lab 记录 | MuJoCo 记录 | 同起点两端均通过 |
|---|---:|---:|---:|
| 60 秒直行 | 19/20 | 20/20 | 19/20 |
| 60 秒内每个 15 秒窗口都达标 | 13/20 | 20/20 | 13/20 |
| 前 15 秒直行和换脚 | 15/20 | 20/20 | 15/20 |
| 15 秒速度扰动后行走和换脚 | 13/24 | 14/24 | 7/24 |
| 15 秒零指令保持平衡 | 4/4 | 4/4 | 4/4 |

一分钟评分考察持续前进、机身跟进、球速和交替落脚。短测还要求对角换脚、倾角和支撑稳定性。分段检查使用原始长轨迹分窗，边界处的换脚可能被拆分。短测的 24 场扰动是在第 2 秒改变机身或球的速度。[独立短推记录](force.json)中，第 5 秒对机身施加 12 N、持续 0.12 s，MuJoCo 有 6/20 同时通过行走和换脚标准。该短推实验未包含在两个默认套件中，请勿将速度扰动等同于推力。

[逐场结果](paired.csv) · [汇总及 H84 对照](summary.json) · [模型输出核对](parity.json) · [视频参数](video.json) · [完整参数说明](repro/README.md)

Isaac Lab 结果来自冻结时的历史记录。复跑包可在 CPU 上独立重算 MuJoCo 结果，不含 Isaac Lab 重训和评估程序。compare.py 逐次核对 68 场的通过状态、时长与换脚次数。每 15 秒分段和独立短推只提供存档。原场景与复跑场景的网格路径不同，核对复跑包请以 repro/SHA256SUMS 为准。

任务参考 [DrEureka](https://arxiv.org/abs/2406.01967)。模型和网格由 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) 提供，保留 [Unitree 许可](repro/third_party/unitree_go2/LICENSE)。
