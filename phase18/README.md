# 在另一台电脑上复现 Go2 球上行走一分钟

目标是用 CPU 从初始状态算出一段连续 60 秒的 MuJoCo 仿真。Go2 从四脚落在球顶的姿态出发，球和机身都能自由移动。每 20 毫秒，冻结的 Phase 18 E1 模型读取刚刚仿真出的状态并生成关节动作。整个过程中不重置、不拼接，不读取历史轨迹。回放文件在本次计算后生成。

## 下载与启动

下载[完整仓库 ZIP](https://github.com/Strein-Hans/go2-ball-walking/archive/refs/heads/main.zip)，**先全部解压**到可写目录，进入 `phase18`。保留相邻的 `h145/repro`，其中有物理场景、机器人网格和评分器。若使用独立包，进入解压后的 `Go2-minute`，相同依赖已在 `engine` 内。

需要 64 位 Python 3.12。首次安装 Python 依赖需要联网。无需 NVIDIA GPU、Isaac Lab、PyTorch 或云服务器。三维回放请使用开启 WebGL 的现代浏览器，图形不可用时可查看位移曲线。

**Windows 快速启动**　安装 [Python 3.12 x64](https://www.python.org/downloads/) 后双击 `start-windows.cmd`。脚本在当前目录建立独立环境、安装依赖、校验文件、运行仿真并打开新生成的回放。若系统策略不允许启动批处理，使用以下命令。

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -I run.py --verify
.\.venv\Scripts\python.exe -I run.py --seed 205000 --out runs/demo
Start-Process .\runs\demo\replay.html
~~~

**Linux 或 macOS 终端**

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -I run.py --verify
.venv/bin/python -I run.py --seed 205000 --out runs/demo
~~~

双击 `runs/demo/replay.html` 看本次计算的结果，可暂停、拖动时间轴和切换速度。重新运行请换一个输出文件夹，或省略 `--out` 让程序自动创建目录。若只需计算，加 `--no-html`。若 Linux 精简系统提示缺少 libGL 或其他系统库，请使用带桌面运行库的标准发行版，或按系统提示补齐对应运行库。

## 交付验收

默认起点为 205000，前进指令 0.04 m/s，全程不额外施力。打开输出目录中的 `result.json`，检查以下项目。

| 字段 | 本次验收 |
|---|---|
| `survival_s`、`frames`、`physics_steps` | 60 秒、3,001 个时刻、30,000 个物理步 |
| `minute_pass` | 必须为 true。完成全程并满足前进、跟随、步态、支撑与倾角要求 |
| `all_windows_pass` | 本次交付还要求四个连续 15 秒窗口逐段达标 |
| `ball_dx_m`、`base_dx_m` | 球心与机身的全程 X 位移，参考值为 2.582 和 2.586 米 |
| `exchanges` | 参考值 63 次有效斜对角交替。单只脚落地一次不能单独算作一次交替 |

控制台显示 `GO2_MINUTE_PASS` 表示整分钟检查通过。另看 `all_windows_pass`。CI 还要求两个位移都在 2.3–2.9 米内。换处理器或操作系统可能引入物理接触数值差异，验收看行为、持续时间和分段，逐帧字节一致不作要求。若出现 FAIL 或校验异常，保留控制台信息和输出目录，无需修改动作或放宽评分。

`trajectory.npz` 保留每一步状态、观测、记忆、动作和接触数据。每次执行只通过初始速度种子确定起点。观察向量共 57 维，记忆为 7 维，另有 12 维动作。球半径 0.5 米，质量 1.5 千克。模型使用仿真提供的球状态，未验证实物充气球、自主上球或真机部署。

## 进一步复查

- 依赖与仓库 H145 复现环境一致，固定 MuJoCo 3.3.7、NumPy 2.2.6 和 ONNX Runtime 1.23.2。用 `--seed 185501` 可复测 H145 的演示起点。本机 Phase 18 E1 在该起点走满 60 秒，球心前移 2.601 米、机身前移 2.607 米、换脚 61 次，四窗均通过。模型仍为 E1。
- 一分钟总判据沿用原速度跟踪、方向、机身跟随、落脚和支撑检查。有效交替至少 16 次，峰值倾角不超过 20°。四窗评测使用仓库原 15 秒判据，直接切分长轨迹，不在边界重置机器人或策略。跨边界落脚可能被拆分。
- SHA256SUMS 覆盖模型、控制接口、验证脚本、场景和网格等。网络校验样本只用于核对前向计算，不能驱动回放。使用 CPU 推理，仿真结束后生成的三维网页内置本次姿态和简化显示网格，离线可读。
- [仓库中的证据与抗推诊断](https://github.com/Strein-Hans/go2-ball-walking/tree/main/phase18/evidence) 另列 8 局长测与受力试验。两类试验口径分开。原始 60 秒长测在 Windows 运行，数量为 8 个起点。云端 Phase 18 对照记录只覆盖 15 秒。
- 需要分发独立包时，在已解压的完整仓库的 `phase18` 下执行 `python bundle.py Go2-minute.zip`。在新电脑解压此包后无需再获取场景或权重。打包脚本只用 Python 标准库。
- 机器人资产来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2)，保留模型许可及来源。项目参考 [DrEureka](https://arxiv.org/abs/2406.01967) 的球上任务。基于本项目的控制器、计分器和云端冻结模型，使用 Codex 辅助实现移植、回放、交叉试验和复测。
