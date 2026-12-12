# Phase 3 研究进度

基线为干净的 ffddf23，本地 codex/phase3-study。实验根目录 outputs/phase3。使用 .venv/Scripts/python。主副本端口 27847，气量观测副本端口 27848，后者在单独终端设置 `$env:SLUGREACH_P3_WATER='1'`。同一实例一次一个采样命令。中断时先确认进程和对应桥接已退出再重新启动。

```powershell
.venv/Scripts/python -m tools.launch_game --endpoint outputs/phase3/endpoint.json --port 27847 --wait
.venv/Scripts/python -m tools.launch_game --runtime outputs/game-water --endpoint outputs/phase3/water-bridge/endpoint.json --port 27848 --wait
.venv/Scripts/python -m experiments.phase3.core
.venv/Scripts/python -m experiments.phase3.water
.venv/Scripts/python -m experiments.phase3.course
```

- P03 → E01 已复测。原清单 verify 168/42/3286/35。固定→自适应教师 27→29，local11 24→26，timed11 26→28，分母均 30。爬行与横杆由推进超时转成功。组合 0/6 与 6/6。D9 回归 9/12。
- D01 教师 577/640、37/40、75/80。T01/T02 第一批三种子已完成。L01 教师接管 35/58。S01/S02 旧组合 6/6，A3 与 A4 最终格均 21/28。F01 已测 800 个原版房间与预设组合。
- W01 已跑 W0–W5、独立气量副本 wet 系列。气量版相同按键跨版本回放 13/20 双块精确，主要偏差在水中和管道。GRU 从第 4 轮恢复到第 8 轮，模型、优化器和随机状态逐值相同。
- 主实例续跑顺序为 `ppo --rounds 196`、`evaluate 11`、`exploration regression test replay-valid replay-test replay-regression`，查看 longrun.log。气量副本查看 side.log，补充种子和回放。长训练从最新轮边界恢复。评估按回合原子保存，重跑跳过已存同配置轨迹。新增控制器使用新组名。
