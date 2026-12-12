# SlugReach

[Phase 3 综合报告](docs/phase3_study.md) · [推理、复现和继续训练](docs/phase3_reproduce.md) · [实机定向结果](docs/phase3_rooms.md)。学习实验另需 Python 3.13 与 CPU 版 PyTorch 等依赖。

用本机 Rain World v1.11.8 运行可重复的蛞蝓猫物理实验。Python 控制输入和物理步数，C# Mod 调用游戏自身的世界更新。本阶段交付独立的竞技场实验环境、房间生成器、逐步运动数据和实机基准。

## 环境

Windows 11、PowerShell 7、.NET SDK 8、Python 3.11+，以及带 BepInEx 和游戏 Hook 程序集的合法 Rain World v1.11.8 安装。Python 部分使用标准库。本机游戏位于 `D:\Steam\steamapps\common\Rain World`，实验副本约需 4.1 GiB 磁盘空间。

## 运行

从 SlugReach 仓库根目录执行以下命令，按实际情况替换游戏安装路径。

```powershell
.\tools\prepare_game.ps1 -GameDirectory 'D:\Steam\steamapps\common\Rain World'
python -m environments.generators.room outputs/rooms all
python -m tools.launch_game
```

安装脚本在 `outputs/game` 生成私有游戏副本并启用 SlugReach Lab。启动脚本设置本地会话令牌，写入 `outputs/endpoint.json`。等游戏到达主菜单后，在另一个终端运行实验脚本。若在 Remix 手动应用导致重启，关闭重启后的实验窗口，再通过启动脚本打开一次，以恢复桥接启动参数。

```powershell
python -m experiments.run experiments/example.json
python -m tools.benchmark --seconds 8
$trial = Get-ChildItem outputs/dataset/trials/*.json | Select-Object -First 1
python -m tools.view_trial $trial.FullName outputs/trajectory.html
Start-Process outputs/trajectory.html
```

`--wait` 可让启动脚本持续附着在游戏进程上。关闭实验游戏窗口即可停止。更新 Mod 时先关闭该窗口，再运行安装脚本。游戏副本和生成结果保存在 Git 忽略的 `outputs/`。竞技场实验禁止写入剧情进度，Unity 用户设置目录仍由游戏管理。

## Python 接口

```python
from simulator.bridge import RainWorldEnvironment

with RainWorldEnvironment() as env:
    env.set_mode("training")
    env.load_room("LAB_GAP_01")
    initial = env.reset(character="Survivor", spawn=(25, 4), items=["spear"], seed=42)
    env.step(ticks=40)
    result = env.step({"x": 1, "jump": True}, ticks=10)
    print(result["actual_ticks"], result["state"]["chunks"], result["events"])
```

`reset` 加载房间并返回实验的第 0 步。`step` 从暂停状态执行批量物理更新，默认逐步采样。`terrain` 单独获取一次房间地形。`pause` 和 `resume` 可切换暂停与无输入的连续运行。`debug` 采用原版 40 Hz 的基础节奏，`fast` 和 `training` 批量调用同一个游戏更新，并降低画面刷新率。

## 常用入口

- 用 `python -m environments.generators.room --help` 查看六种房间和生成参数。
- 用 `python -m unittest discover -s tests -v` 做离线检查。性能和游戏行为由实机基准验证。
- [接口与数据格式](docs/protocol.md)
- [架构与后续接口](docs/architecture.md)
- [候选项目与许可证](docs/references.md)
- [Phase 1 验收报告](docs/phase1_report.md)
- [Phase 2 E00 训练、评估与实机回放](docs/phase2_e00_report.md)
- [E00-B 运动泛化与鲁棒性诊断](docs/phase2_e00b_report.md)
- [Phase 2 运动学习与地形势函数研究](docs/phase2_study.md)
- [实机数据样例](datasets/examples/README.md)
- [地形势场实验与本地热力图查看器](docs/potential_field_report.md)
