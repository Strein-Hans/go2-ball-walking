# G124 · Go2 在自由滚动球上连续行走 60 秒（交付版）

**报告（单文件 HTML，内嵌 60 秒视频）**：[Go2-G124.html](Go2-G124.html)
**打包下载**：[Releases · g124](https://github.com/Strein-Hans/go2-ball-walking/releases/tag/g124)（`Go2-G124-256.zip`、`Go2-G124.html`、`Go2-60s.mp4`）
**演示视频**：[Go2-G124/Go2-60s.mp4](Go2-G124/Go2-60s.mp4)（原速 60 秒，左右两侧分别是 Isaac Lab 与 MuJoCo 在同一局里的姿态重绘，未剪辑）

同一份冻结控制器（`Go2-G124/model/walk.onnx`，SHA-256 `648f9c8e…b35b7fd`）在 Isaac Lab 和 MuJoCo 两套物理引擎里各自根据观测逐步决策，在自由滚动的刚体球（半径 0.5 m、质量 1.5 kg）上连续行走 60 秒。

## 结果摘要

| 测试 | 起点 | Isaac Lab 严格通过 | MuJoCo 严格+几何通过 | 同起点双端通过 |
|---|---:|---:|---:|---:|
| 建议配置：每批 192 环境 × 2 批 | 826000–826127（128） | 384/384 | 128/128 | **128/128** |
| 复核：独立新起点，同一配置 | 910000–910127（128） | 384/384 | 128/128 | 128/128 |
| 压力测试：单批 384 环境 | 826000–826127（128） | 309/384 | 128/128 | 53/128 |
| 受推 12 N × 0.12 s（第 5 秒，按方向） | 846000–846127（取 64） | 111/192 | 48/64 存活、21/64 通过 | 5/64 |

- 无推力时球心平均前移约 2.53 米（Isaac）和 2.28 米（MuJoCo），每局约 63 次和 69 次有效对角换脚；全部试次最大倾角 5.43°（Isaac）和 3.75°（MuJoCo）。
- 单批 384 个 Isaac 环境时显著变差（三个位置组分别通过 128、128、53 局），物理原因尚未确认；建议配置是在观察到单批失效后确定的。
- 受推是明显弱项：沿 +Y 侧推 MuJoCo 16 局全部提前失稳，沿 −X 推 16 局都能坚持到结束但没有一局通过全部分段检查。
- 独立复核（2026-12-31）：用 128 个从未参与开发的新起点重跑完整流程，结果与上表相同；Windows 全新解压后 `verify.py` 与 `run.py` 默认起点 826000 通过；归档的 12 N 受推结果在本机重跑 846000–846003 逐局一致。

## 复跑 MuJoCo（CPU 即可）

需要 64 位 Python 3.12。解压仓库 ZIP 或 `git clone` 后在仓库根目录执行：

Windows PowerShell

```powershell
cd g124\Go2-G124
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe run.py
```

Linux / macOS 把最后三行换成 `python3.12 -m venv .venv`、`.venv/bin/pip install -r requirements.txt`、`.venv/bin/python verify.py`、`.venv/bin/python run.py`。

- `verify.py` 只核对归档：文件清单、跨引擎推理误差、保存的配对记录与示例轨迹。
- `run.py` 默认用起点 826000 重新仿真一分钟（30,000 个物理步、3,000 次策略决策），结果写到 `runs/` 下的新目录；返回 0 表示通过，2 表示存在未通过局。
- 换起点或批量：`run.py --seed 910000 --count 4 --workers 2`；整组：`run.py --seed 910000 --count 128 --workers 3`。
- 受推复测：`python phase20/rollout.py --model model/walk.onnx --checks evidence/checks.npz --first 846000 --count 64 --workers 4 --force 12 --onset 5 --out push-check`。
- 跨设备复核记录见 `independent-910000/`（128 个新起点的双端配对汇总）。

## 重跑 Isaac Lab

需要 Isaac Lab 2.1、Isaac Sim 4.5、Go2 USD 资产和 CUDA 显卡。在有 GPU 的机器上：

```bash
python phase20/isaac_eval.py --headless --device cuda:0 --model model --out isaac-new --first 826000 --count 64 --blocks 3 --batches 2 --save 1
python phase20/pair_report.py --ai isaac-new --mu evidence/mujoco-linux.json --model model/walk.onnx --out pairs-new
```

## 目录说明

| 路径 | 内容 |
|---|---|
| `Go2-G124.html` | 交付报告（单文件，内嵌视频和封面，无外链脚本） |
| `Go2-G124/` | 发布包：冻结模型 `model/walk.onnx`、`state.npz`、`params.npy`，MuJoCo 复跑 `run.py` / `run_local.py` / `verify.py`，评测脚本 `phase20/`，MuJoCo 场景 `mj/`（含 Unitree Go2 模型，保留原许可），归档证据 `evidence/`，视频 `Go2-60s.mp4`，`README.md`，`SHA256SUMS`（69 个文件） |
| `fresh/`、`all-256.csv`、`manifest.sha256`、`index.html`、`复核说明.txt` | 发布包外的对照资料：第二组 128 个起点（846000–846127）的双端记录、256 局配对总表、打包清单（85 个文件，在 `g124/` 目录下 `sha256sum -c manifest.sha256` 可核对，清单为 CRLF 换行）、打包索引页 |
| `independent-910000/` | 本次复核用新起点 910000–910127 重跑的结果汇总 |
| `training/` | 训练与搜索用的原始研究脚本和权重（`policy.pt`、`train.npz`），不能一键复现训练，见 [training/README.md](training/README.md) |

说明：根目录的 `index.html` 是压缩包内的概览页（视频和表格直接引用 `Go2-G124/` 下的文件）；完整报告是 `Go2-G124.html`，它把视频和封面内嵌在一个文件里，可以单独发送。

## 问题与限制（如实说明）

- 只在仿真里验证过；没有验证真实瑜伽球的形变、上球过程、真机安全，禁止直接用于真机。
- 结果依赖 Isaac 并行配置：单批 384 环境时只有 53/128 通过，建议配置是在看到失败后选择的。
- 抗推弱：12 N 短推下双端同时通过的只有 5/64。
- 训练和验证环境不同：训练用域随机化（球质量 1–3 kg、摩擦、弹性、负载、电机强度、延迟、随机推），验证是固定球参数、无随机化、固定指令 0.04 m/s；接触判定也不同（见报告“训练和验证的环境有什么不同”一节）。
- 视频画面按两端各自的姿态数据用同一简化网格重绘（25 帧每秒，1500 帧），不是仿真器渲染截图；两侧都没有中途复位。
- 训练脚本是原始研究脚本，没有做成一键复现；本次复核没有重新训练。

## 与本仓库其它版本的关系

- **G124**（本目录，2026-12-31）：最新的行走交付，无推力慢走 128/128 双端通过。
- `phase18/`（E1）：更早的 CPU 分钟演示，8 个起点、球心前移约 2.58 米；受推后平衡的数据可参考它的诊断。
- `h145/`（H145 RC1）：另一个候选（19/20 双端通过、13/20 四个窗口全过、12 N 推 MuJoCo 6/20）。

三者的模型不同，不要混用权重与记录。
