# SlugReach

[当前研究状态](docs/research_state.md) · [研究索引与操作指南](docs/research.md) · [Phase 3 综合报告](docs/phase3_study.md)

用本机 Rain World v1.11.8 研究蛞蝓猫运动学习。Python 控制输入与采样，C# Mod 调用游戏自身的世界更新。Phase 3 已完成技能学习、目标驱动组合、独立原版地形定向和轨迹复放。新任务从研究入口查询已有资产或启动隔离实验。

```powershell
python -m tools.research status
python -m tools.research --help
```

## 环境

Windows 11、PowerShell 7、.NET SDK 8、Python 3.11+，以及带 BepInEx 和游戏 Hook 程序集的合法 Rain World v1.11.8 安装。桥接和只读查询使用标准库。Phase 2/3 学习环境使用 Python 3.13，在 `.venv` 安装 [CPU 版依赖](experiments/phase2/requirements-cpu.txt)。本机游戏位于 `D:\Steam\steamapps\common\Rain World`，实验副本约需 4.1 GiB 磁盘空间。

## 准备私有游戏与基础房间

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

## 研究入口

- 用 `python -m tools.research check` 确认本机环境和归档位置。
- 在 [研究索引与操作指南](docs/research.md) 查模型、数据、运行、恢复与验证命令。
- 按原配置重建历史资产时，查看 [Phase 3 复现顺序](docs/phase3_reproduce.md)。
- 开发桥接和房间时，查看 [接口与数据格式](docs/protocol.md)、[运行时架构](docs/architecture.md)、[实机数据样例](datasets/examples/README.md) 和 [候选项目与许可证](docs/references.md)。
