# Go2 球上行走实验

## 2026-12-31 交付版 · G124 球上连续行走 60 秒

**[单文件 HTML 报告](g124/Go2-G124.html)**　·　[打包下载与视频（Releases · g124）](https://github.com/Strein-Hans/go2-ball-walking/releases/tag/g124)　·　[复跑说明与目录](g124/README.md)　·　[打包索引页](g124/index.html)

同一份冻结控制器在 Isaac Lab 和 MuJoCo 两套物理引擎里各自根据观测逐步决策，在自由滚动的刚体球上连续行走 60 秒。建议配置（每批 192 个 Isaac 环境 × 2 批）下，128 个起点同起点双端通过 128/128；换 128 个从未参与开发的新起点重跑仍为 128/128；单批 384 个 Isaac 环境的压力测试为 53/128；12 N 短推下双端同时通过 5/64。详细结果、训练与验证环境差异、参考与自研划分和不足见报告。下方 Phase 18 E1 与 H145 是更早的版本，模型和记录各自独立。

![G124 在 MuJoCo 中行走](g124/Go2-G124/preview.png)

## 换电脑复现一分钟行走 · Phase 18 E1

**[从零开始运行仿真](phase18/README.md)**　·　[下载完整仓库 ZIP](https://github.com/Strein-Hans/go2-ball-walking/archive/refs/heads/main.zip)　·　[逐局数据与抗推诊断](phase18/evidence/README.md)

完整解压后进入 `phase18`。Windows 安装 Python 3.12 x64 后双击 `start-windows.cmd`。程序在 CPU 上运行 MuJoCo，自动生成本次仿真的三维回放。默认种子 205000，参考球心前移约 2.58 米。全程无额外外推，使用自由刚体球。下方 H145 的模型、命令和统计保持独立。

![Phase 18 E1 在自由刚体球上行走](phase18/evidence/preview.png)

## 2026-12-31 交付候选 · H145 RC1

**复跑 H145 请进入 [h145/repro](h145/repro)。** 这是冻结的单个 ONNX 控制器，包含 57 维观测和 3 维记忆，目标为在自由滚动刚体球上以 0.04 m/s 低速直行。20 个起点中有 19 个在 Isaac Lab 和 MuJoCo 都达到一分钟行走标准，要求每个 15 秒窗口都达标时为 13 个。仅验证了仿真，未验证真机或充气球。

[候选版下载与视频](https://github.com/Strein-Hans/go2-ball-walking/releases/tag/h145-rc1) · [运行步骤与验收数据](h145/README.md) · [逐次对照](h145/paired.csv)

![H145 在 MuJoCo 中行走，种子 185501](h145/preview.png)

## 早期版本 · P2-500 加 24 维近邻修正

下文和根目录的 `reproduce.py` 只用于复现早期对照版本。

**一个可在 CPU 上复跑的 MuJoCo 直行实验。** 给 Go2 输入 0.04 m/s 的前进指令，检查它能否保持平衡、交替迈步，并让球和机身一起向前移动。需要单独研究原地站稳和抗推，可看 [go2-ball-balance](https://github.com/Strein-Hans/go2-ball-balance)。

早期版本固定第十阶段的 **P2-500 + 24 维近邻动作修正** 版本。基础网络在 Isaac Lab 训练，修正来自 MuJoCo 辅助步态示范。报告中的成绩属于这个组合控制器。这里只测试自由滚动的刚体球，四脚从球面起步，尚未验证任意速度跟踪、绕桩、软球或真机。

## 在 CPU 上复跑

下载仓库 ZIP 并解压，或使用下方的 Git 命令。在仓库根目录执行。使用 64 位 Python 3.12。安装完成后可离线验证，无需显卡、Isaac 或机器人。

```sh
git clone https://github.com/Strein-Hans/go2-ball-walking.git
cd go2-ball-walking
```

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

Linux 或 macOS

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

下文 `python` 指上述虚拟环境中的解释器。参考环境为 Windows x64、Python 3.12.16、MuJoCo 3.3.7、NumPy 2.2.6、ONNX Runtime 1.23.2。[完整 Windows 依赖列表](requirements-windows-py312.txt)可用于排查环境差异。其他平台未实测，Linux 若缺少 libGL.so.1 请安装系统的 libgl1。仿真采用浮点接触求解，跨平台可能产生轨迹差异。

默认在种子 136710 上运行 15 秒。预期显示 `walk True`，球心前移约 0.606 m，最后显示 `PASS`。有图形桌面时用 `python view_trial.py runs/demo/test` 回放刚生成的轨迹，空格暂停，R 重播。重复运行请指定新目录，例如 `python reproduce.py --out runs/demo2`。

## 重建动作修正数据并运行全部测试

```sh
python -m unittest -v test_validate_walk
python reproduce.py --full --rebuild --workers 4
```

第一条命令用八个合成案例检查步态判定。第二条从 10 条示范重新恢复训练观测，逐项比对修正表的特征与动作，再用随附发布版执行 32 次新仿真。只跑测试可去掉 `--rebuild`。重建要求轨迹逐点相同，在不同平台上可能失败。结果在 `runs/full`，每组保留逐次轨迹和 results.json，首条为 trace.npz。differences.json 比较成败、行走判定、失败原因、时长与施力时长。通过时为空数组。

| 测试 | 种子 | 行走通过 | 全程平均球心前移 |
|---|---|---:|---:|
| [15 秒直行](expected/test.json) | 136710–136729 | 20/20 | 0.612 m |
| [60 秒直行](expected/minute.json) | 136710–136713 | 4/4 | 2.591 m |
| [15 秒受推直行](expected/push.json) | 136710–136717 | 8/8 | 0.613 m |

三组部分复用起点，共 20 个不同种子。初始机身速度每个水平轴在 ±0.025 m/s 内抽样。受推组在第 5 秒施加 **4 N** 水平力，持续 0.12 秒，按种子轮换四个方向。平衡仓库中的 12 N 试验是另一项任务。

## 控制器如何工作

1. [P2-500](results/phase2-train-20261229-160346/iter-0500) 接收当前 57 维观测，输出 12 个动作。观测含上一步限幅动作，以及相对球心位置、球线速度、球角速度等仿真信息。
2. [建表](reproduce.py)使用种子 57000–57009 的 [10 条辅助示范](results/phase7-reward-design/assisted)，每条 15 秒、每秒 50 步。先用已记录动作重建观测，再计算示范动作与基础网络输出的差。示范的固定节律来自 [forward_residual.py](forward_residual.py)，不是硬件采集。
3. [在线查询](phase10_feedback_policy.py)用上一步动作减去当前网络输出，再拼接 12 维缩放关节速度。正向指令下，从 [7,500 行表](policies/difference.npz) 找最近的一行，将其修正量加入当前网络输出。没有按时间播放示范，上一动作会传递时序信息。关节目标每 20 ms 更新，PD 每 2 ms 更新。
4. [验收](validate_walk.py)要求全程不倒，除首秒外球与机身的前进速度均在目标的 60%–140% 内，机身和球心水平偏差不超过 20 cm，另检查持续进展、侧偏、每脚落地与交替次数。落脚前后需要各 3 帧稳定接触，离球至少 3 帧，净空至少 5 mm。球半径 0.50 m、质量 1.50 kg，使用薄壳惯量。

## 独立对照

以下三条命令依次运行原始网络、固定节律辅助和辅助走停。它们与上表的反馈修正实验分开计分。走停序列为站 5 秒、走 15 秒、停 10 秒、走 15 秒、停 15 秒。

```sh
python validate_walk.py --policy results/phase2-train-20261229-160346/iter-0500 --out runs/base --vx .04 --duration 15 --runs 1 --seed 136710
python forward_residual.py --out runs/assist --duration 15 --runs 1 --seed 57000 --lateral-sweep .00055
python walk_switch.py --out runs/switch --seed 55000 --runs 1
```

P2 的训练入口为 train_go2_v2.py，参数保存在 [config.json](results/phase2-train-20261229-160346/iter-0500/config.json)。训练需要独立的 Linux GPU 环境、Python 3.10、Isaac Sim 4.5、Isaac Lab 2.1、rsl-rl-lib 2.3.1、PyTorch 和 onnx。以下命令按原训练里程碑导出网络。新权重需要重新验证和建表，默认复跑固定使用仓库内的 P2。随附 P4 仅用于可选的站姿混合对照。

```sh
python train_go2_v2.py --headless --num_envs 4096 --iterations 1500 --seed 42 --enable_dr 1 --milestones 100,250,500,750,1000,1500 --out runs/train-p2
```

## 研究来源与使用范围

[DrEureka 论文](https://arxiv.org/abs/2406.01967)与[公开实现](https://github.com/eureka-research/DrEureka/tree/1d4e00700423170717654516f4ef4b24cb0f3a84/globe_walking)提供了 Go1 球上任务和物理参数随机化参考。本项目采用自行训练的 Go2 策略，未加载其 Go1 策略，也未复现完整的语言模型奖励搜索、RAPP 参数筛选和自动域随机化流程。训练使用 Isaac Lab 和 RSL-RL，验证使用 MuJoCo 和 ONNX Runtime。开发中使用了 AI 编程助手。

[Go2 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2)来自 MuJoCo Menagerie，随附 [Unitree 许可](third_party/unitree_go2/LICENSE) 和[文件校验值](third_party/unitree_go2/SOURCE.json)。允许下载、复制并在本地运行本仓库自有代码及权重以复现实验。第三方内容遵循各自许可。
