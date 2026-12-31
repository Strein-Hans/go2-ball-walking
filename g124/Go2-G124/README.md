# Go2 在自由滚动球上连续行走 60 秒

**复跑版本 G124。** 打开 [双端原速视频](Go2-60s.mp4) 可看 Isaac Lab 与 MuJoCo 同步行走。要独立验证，请从下面的命令开始。该策略在固定的分批配置下通过 128 个配对起点。一次开启 384 个 Isaac 环境会明显降低成功率。

## 实测结果

| 测试 | 起点数 | Isaac 严格通过 | MuJoCo 严格及几何通过 | 同一起点全部通过 |
|---|---:|---:|---:|---:|
| 建议配置，每批 192 个环境，共两批 | 128 | 384/384 | 128/128 | **128/128** |
| 压力测试，单批 384 个环境 | 128 | 309/384 | 128/128 | 53/128 |

[分批配对表](evidence/split/pairs.csv) · [单批配对表](evidence/wide/pairs.csv) · [分批统计](evidence/split/summary.json) · [MuJoCo 本机复核](evidence/mujoco-windows.json)

两行使用同一份冻结策略、同一批起点 826000–826127、同一份 MuJoCo 记录。改变的是 Isaac 并行数量与对应的场景排列。每个起点在 Isaac 的三个并行位置都通过，并且 MuJoCo 通过整分钟、各分段和足端几何检查，才计一次成功。共 128 个不同初速度。分批设置是在观察到单批失效后测试的，不能用这组数据推断任意电脑或任意初始状态都能成功。单批测试三个位置组分别通过 128、128、53 局。具体物理原因尚未确认。

分批实测球心沿 X 轴平均前进 2.533 米（Isaac）和 2.284 米（MuJoCo），机身平均前进 2.538 米和 2.289 米。两端平均横向位移分别为 0.342 米和 0.036 米。行走轨迹存在差异。Isaac 每局 40–80 次有效对角交替，MuJoCo 原始计数 68–70 次，额外几何复核 63–69 次。

## 在另一台电脑重新仿真

解压至可写目录，在含 run.py 的文件夹打开 PowerShell。已验证 Windows 64 位 Python 3.12.10 和固定版本依赖。安装时需要联网或本地 wheel。之后可离线使用 CPU 运行 MuJoCo。

~~~powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe run.py
~~~

默认从 826000 开始，重新执行 30,000 次物理步与 3,000 次策略决策。每次在 runs 下新建目录。summary.json 记录结果，s826000.npz 是新计算的轨迹，audit_826000.json 是足端几何复核。进程返回 0 表示本轮所有起点通过，返回 2 表示存在未通过局。切换起点或批量复测可运行下面的命令。

~~~powershell
& .\.venv\Scripts\python.exe run.py --seed 826000 --count 24 --workers 2
& .\.venv\Scripts\python.exe run.py --seed 826000 --count 128 --workers 3
& .\.venv\Scripts\python.exe verify.py
~~~

verify.py 检查文件清单、跨引擎推理误差、保存的配对记录与示例轨迹。它只复核归档。run.py 重新运行 MuJoCo，读取 Isaac 记录作对照。非归档起点只报告 MuJoCo。云端 Linux 用 MuJoCo 3.3.7、NumPy 2.2.6、ONNX Runtime 1.23.2 测试 128 个起点，本机 Windows 用 requirements.txt 复跑前 24 个，逐局通过判定和换脚计数一致，浮点轨迹存在微小差异。

## 重跑 Isaac Lab

需要可用的 Isaac Lab 2.1、Isaac Sim 4.5、对应 PyTorch CUDA 环境和 Unitree Go2 USD 资产。使用原训练环境中的 Python，在解压目录执行。输出目录必须尚不存在。Isaac 运行采用 PyTorch 冻结状态，MuJoCo 运行采用同源导出 ONNX。两端输入为 57 维观测和 7 维记忆，输出为 12 维关节动作及下一步记忆。运行前核对模型校验值。evidence/checks.npz 保存了实际 Isaac 输入输出。

~~~bash
python phase20/isaac_eval.py --headless --device cuda:0 --model model --out isaac-new --first 826000 --count 64 --blocks 3 --batches 2 --save 1
python phase20/pair_report.py --ai isaac-new --mu evidence/mujoco-linux.json --model model/walk.onnx --out pairs-new
~~~

每批 64 个起点，各有 3 个位置，共 192 个环境。两批各自独立初始化，每局内禁止重置后续算。相同设置的两批可一次完成。压力测试使用 --count 128 --blocks 3 --batches 1 并指定另一个输出目录。包内不含 Isaac 软件、USD 资产与训练环境。复跑冻结策略无需重新训练。保留模型和脚本的原字节，换行转换会影响校验。

## 判据和限制

- 从四脚已在球上的初始姿态开始，机身初速度 X、Y 分量各在 ±0.025 m/s 内按编号抽取。零外力，目标球心前进速度 0.04 m/s。自由刚体球半径 0.5 米，质量 1.5 千克。按 500 Hz 物理步、50 Hz 控制步运行。
- 连续 60 秒，四个 15 秒窗口分别通过，检查球速、机身跟随、持续前进、四脚换步、支撑和倾角。整分钟至少 16 次有效对角交替，每段至少 4 次。Isaac 用足端净力，MuJoCo 用足球法向力。MuJoCo 另要求连续两个采样点无接触、间隙至少 3 毫米，球面材料坐标中落点弧距至少 5 毫米等。
- 策略采用已有 PPO 平衡网络、周期步态参考和状态反馈，反馈参数由双端仿真搜索得到。每个引擎根据自身观测逐步计算动作。视频取单批对照的第一个起点 826000，左侧为 Isaac 位置组 0，右侧为本机 MuJoCo。画面用两端各自的姿态数据和同一简化网格重绘，未拼接，25 帧每秒，最后画面 59.96 秒，终点评测 60.00 秒。足端亮条表示超过 1 N。
- 结论限于上述仿真设置。未覆盖真实瑜伽球形变、上球过程、抗推鲁棒性或实机安全。禁止直接用于真机。Go2 模型许可和来源见 mj/third_party/unitree_go2。
