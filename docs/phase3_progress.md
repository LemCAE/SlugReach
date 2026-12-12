# Phase 3 研究进度

基线为干净的 ffddf23，本地 codex/phase3-study。实验根目录 outputs/phase3。使用 .venv/Scripts/python，单个私有实例，端口 27847。中断时先检查 endpoint.json 对应的桥接，实例退出后用下列第一行重启。一次只允许一个采样命令运行。

```powershell
.venv/Scripts/python -m tools.launch_game --endpoint outputs/phase3/endpoint.json --port 27847 --wait
.venv/Scripts/python -m experiments.phase3.core
.venv/Scripts/python -m experiments.phase3.water
.venv/Scripts/python -m experiments.phase3.course
```

- P03 → E01 已复测。原清单 verify 168/42/3286/35。固定→自适应教师 27→29，local11 24→26，timed11 26→28，分母均 30。爬行与横杆由推进超时转成功。组合 0/6 与 6/6。D9 回归 9/12。
- W01 诊断 W0–W4 已运行，自动选点配旧模型和反馈教师均有实机命中。剩余问题是泛化、状态扰动和氧气观测缺失。
- D01 正在采集。按回合原子保存，重跑跳过已有同配置轨迹。下一步为 T01/T02、L01/W5 → S01/S02 → J01/V01，另从 BC 分出 R01 和 F01/F03 对照。每个实验保留独立目录。
