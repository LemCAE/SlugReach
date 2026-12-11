# SlugReach

默认用简洁中文。先读 README 和 docs/phase1_report.md。更改游戏 Mod 或数据格式时，同时查看 docs/architecture.md 和 docs/protocol.md。

- 项目目标是用原版 Rain World 建立可重复的本机物理实验。C# Mod 在 simulator/mod，Python 接口在 simulator/bridge，房间生成在 environments/generators，批量记录在 experiments。
- SlugGPS 仅作只读参考。无须修改它的工作区、分支或已有导航逻辑。
- 游戏程序集来自本机安装。游戏副本、运行日志、房间产物、反编译文件和大体量数据只放在忽略的 outputs。提交示例只使用自建实验房间的地形和实机观测。
- 保持桥接只监听 127.0.0.1。同一个游戏实例一次执行一个请求。Unity 和 Rain World 对象由游戏线程读写。
- 物理步数以游戏实际更新及 game_clock 核对。不同模式改调度和渲染，运动状态来自游戏。未命中实验目标只代表该次试验结果。
- Python 检查入口为 python -m unittest discover -s tests -v。与真实游戏行为有关的变更需重跑 tools.benchmark 或针对性的实机实验。
- 当前阶段的实测范围与待验证项见 docs/phase1_report.md。更新报告时写明命令、硬件、指标范围和实际覆盖的房间。
