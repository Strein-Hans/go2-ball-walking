# Go2 球上行走 H145 · MuJoCo 独立复跑

本包用于在 MuJoCo 中从初始状态重新仿真。每一帧都由冻结的 ONNX 模型根据当前状态计算动作。无窗口运行，不需要训练框架、GPU、原工程或事先保存的轨迹。包内没有 Isaac Lab 评测和训练程序，单独运行本包不能证明跨引擎迁移或真机表现。

## 开始运行

解压后进入含 run.py 的 repro 目录。建议使用 64 位 Python 3.12。以 Windows PowerShell 为例，首次安装依赖需要可用安装源。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py --verify
python run.py --seed 185521 --out single
~~~

如果无法激活虚拟环境，将后续命令的 python 换成 .\.venv\Scripts\python.exe。Linux 和 macOS 可用 python3.12 -m venv .venv 创建环境，再执行 source .venv/bin/activate。不要加 -O 参数，它会禁用仿真检查。

## 选择测试

~~~sh
# 一条新起点，尝试连续 60 秒
python run.py --seed 185521 --duration 60 --out long

# 15 秒固定测试，按顺序运行 20 场常规、24 场微扰和 4 场零指令
python run.py --suite all --workers 4 --out batch

# 也可以分别运行各组
python run.py --suite regular --out regular
python run.py --suite perturbed --out perturbed
python run.py --suite zero --out zero

# 20 场 60 秒延长测试
python run.py --suite minute --out minute

# 单独复查一场，例如对球施加一次 +Y 方向的速度变化
python run.py --seed 185501 --cmd 0.04 --direction byp --out one_pulse
~~~

- 每次请用新的输出目录。省略 --out 时自动在 runs 下新建。--test 等价于 --suite all。--workers 1 可串行运行。
- 前进指令是每秒 4 厘米。常规组种子为 185501–185520，微扰组和零指令组各复用前 4 个初始条件。每个种子控制机身初始水平速度，两个方向各自在 ±0.025 米/秒内抽样。种子 0 表示完全静止起步，与零速度指令含义不同。
- 微扰组在第 2 秒改变一次速度。xm、xp、yp、ym 分别给机身世界坐标 −X、+X、+Y、−Y 方向 0.05 米/秒的速度变化。byp 和 bym 给球 ±Y 方向 0.03 米/秒的速度变化。这项测试不能直接换算成真机推力。none 表示不加微扰。

## 读懂结果

meta.json 的 summary 按组汇总，trials 保存每场成绩。每个 trial-*.npz 含轨迹、接触、观测、限幅前动作和模型记忆，可用 NumPy 读取。场次失败也会保存。脚本正常退出只表示计算完成。

- success 表示坚持到时限，reason 记录提前结束的原因。walk_pass 检查球速、身体跟进、持续向前与交替落脚。15 秒行走另有 stage0_pass，检查至少四次完整对角换脚、倾角与支撑稳定性。汇总的 both_pass 是本引擎内同一场满足两项检查的次数。60 秒不套用固定 15 秒检查。零指令只看能否站住和球的净漂移。
- dx_ball_m 和 dx_base_m 是评分窗口内的球心和机身前移。满时场次略过第一秒，提前结束的场次只保留诊断窗口。汇总位移仅统计满时场次。all_ball_dx_m 表示从起点到终点的前移。exchanges 表示完整对角换脚次数。

## 边界与来源

Go2 在半径 0.50 米、质量 1.50 千克的自由滚动刚体球上运行，未模拟球体形变。每 2 毫秒推进物理，每 20 毫秒更新一次控制。模型读入 57 个观测值和 3 个记忆值，输出 12 个关节动作和更新后的记忆。每场记忆清零。动作先限幅，再按关节位置和速度误差计算力矩。部分输入直接取自仿真中的球和机身状态，真机还需另行解决感知问题。

基础策略来自 Isaac Lab 强化学习，行走修正利用了 MuJoCo 中带手写步态辅助的示教数据。测试时使用单一冻结模型，不播放示教动作。不同 CPU、数学库或仿真版本可能产生数值差异。SHA256SUMS 用于核对包内文件。

Go2 模型及网格基于 MuJoCo Menagerie 的 unitree_go2，版本及上游校验见 third_party/unitree_go2/SOURCE.json。原始版权和 BSD 3-Clause 许可见 [LICENSE](third_party/unitree_go2/LICENSE)。本场景加入地面、球和力矩控制，网格路径已改为包内相对路径。
