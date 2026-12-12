# SlugReach 当前研究状态

用原版 Rain World v1.11.8 的物理研究运动学习。Phase 3 已完成，现有实机证据和模型在本机 `outputs`。用 `python -m tools.research --help` 查操作，用 `python -m tools.research knowledge` 列研究主题。

- 单次 topology 在 60 个独立原版地形竞技场探针中命中 23 个，允许重置一次的 joint 命中 24 个。所有方法并集 27 个，其中 26 个有至少一条逐帧复现。结论限于记录的任务方向、出生条件和竞技场。超时或搜索失败记 UNKNOWN。 [Phase 3 综合报告](phase3_study.md)
- 下一步优先验证真实入口姿态、动量与出房事件，保留 25 个未解的出口方向。再用长预算检查仍在推进的轨迹，并在新地形上验证 topology 首发和互补重试。 [房间和失败清单](phase3_rooms.md)
- 先用 `research list`、`compare`、`evidence` 和 `verify` 查看已有材料。新增采集或续训用独立运行名，保存在 `outputs/research/runs`。模型操作使用 `.venv/Scripts/python`。 [查询、实机与恢复](research.md)
- 游戏数据、本地令牌与大体量产物留在忽略的 `outputs`。本机环回端口每个实例串行请求。SlugGPS 只读。保持原始尝试、复放和重试各自的含义。 [接口与时钟](protocol.md)
