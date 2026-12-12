# SlugReach 研究索引与操作指南

[当前状态和下一步](research_state.md)。本页是主题索引。报告提供适用条件，原始轨迹与提交提供核验依据。

## 原版采样与房间

`simulator/mod` 在游戏线程推进物理，`simulator/bridge` 是串行 TCP 客户端，`environments/generators` 生成房间。Phase 2 的 `native.py` 已是 Phase 3 的逐帧采样、压缩记录读写和时钟校验基础。Phase 3 `core.py` 增加环境摘要、失败诊断和索引，`course.py` 定义本阶段训练题。基础轨迹的格式样例在 `datasets/examples`。 [架构](architecture.md) · [协议](protocol.md) · [Phase 1](phase1_report.md) · [吞吐 P01](p01_throughput_report.md) · [重置 P02](p02_reset_arena_report.md)

## 动作、课程与模型

E00/E00-B 是早期原生物理基线和分布外诊断。E00 的支撑判据、动作接口和模型观测有自己的定义。Phase 2 `learn.py` 复用 E00 的动作与动画枚举，扩展为技能、时序与局部地形特征。Phase 3 预训练和预算标定依赖 Phase 2 `expert-train`、`expert-test`、`chain-expert` 及 `local11`、`timed11`、`d911`。Phase 3 的 `models.py` 使用已有编码器并在独立课程上训练。额外预算曾挽回爬行与横杆题，对从未挂杆的题收益有限。 [E00](phase2_e00_report.md) · [E00-B](phase2_e00b_report.md) · [Phase 2](phase2_study.md) · [Phase 3 数据与预算](phase3_datasets.md) · [时序与模型](phase3_learning.md)

## 势场与 PPO

`experiments/potential_field` 实现势场，Phase 2 `fields.py` 提供游戏地形适配，Phase 3 直接复用。SlugGPS 仅作地图参考，相关历史对照见 Phase 2。Phase 3 `ppo.py` 复用 Phase 2 `timed11` 和奖励势函数，以本阶段课表训练。D9 在双入口有实证，60 间的两次搜索中 D9 与 D0 同为 15。三种子 PPO 对照尚不足以支持替换基础 BC。 [独立势场工具](potential_field_report.md) · [Phase 2 分项](phase2_fields.md) · [Phase 3 搜索](phase3_fields.md) · [PPO](phase3_rl.md)

## 目标控制与真实路线

Phase 3 `infer.py` 是给定出生格和目标格的推理入口，`navigator.py`、`compose.py` 和 `aquatic.py` 提供局部导航、技能组合与水下控制。GW_A10 中单个人工点仍失败，分段下潜与横移成功。深水仍缺主动换气策略。房间划分来自 `outputs/phase3/rooms.json`，`reachability.jsonl` 可按原版房名定位尝试和复放。 `routes.json` 保留全重试链，`replay.json` 保留再命中及逐帧一致性。原版地形放在私有竞技场，真实跨房动量与剧情出房事件仍待验证。 [技能组合](phase3_skills.md) · [水下与气量](phase3_water.md) · [逐房间结果](phase3_rooms.md)

## 本地资产与证据查询

在仓库根目录执行。只读命令使用系统 Python。用 `--help` 查看命令或某个子命令，用模式缩小 `list` 范围。

```powershell
python -m tools.research check
python -m tools.research knowledge PPO
python -m tools.research list phase3 experiment 'rooms-*'
python -m tools.research list phase3 model 'timed*'
python -m tools.research list phase3 dataset
python -m tools.research list e00 model 'ppo-*'
python -m tools.research compare timed-test long-test --skill transfer
python -m tools.research evidence GW_A10 --details
python -m tools.research verify phase3 rooms-test/routes.json
python -m tools.research verify phase3 models/timed.pt
```

旧归档在 `outputs/e00/e00-first`、`outputs/e00b/diagnostic`、`outputs/phase2` 和 `outputs/phase3`。Phase 2/3 的 catalogue 用于按文件或组验证已有字节，`verify` 只读原清单。历史 `complete` 表示所查范围的清单哈希均匹配，`incomplete` 表示缺文件，`invalid` 表示内容变化，`unverified` 表示缺少清单记录。历史结果可作为原实验的证据。仅有历史名称、索引或输出哈希，无法证明当前代码、权重、环境和输入与旧执行一致。需要当时的严格源码核验与原配置续训时，使用对应提交及独立输出副本。 [Phase 2 原入口](phase2_study.md) · [Phase 3 复现顺序](phase3_reproduce.md)

Phase 3 `results.py`、`comparison.py` 与 `ledger.py` 各自负责原研究的汇总、配对比较和逐探针记录。通常先用 `compare` 查所需计数。按轨迹、方法结果或房间计数有不同分母，复用和复放记录仍需按报告规则去重或配对。

## 新实验与中断恢复

主副本 `main` 与气量副本 `water` 使用独立端点。启动前关闭同一副本的旧实例。启动后等到主菜单，再检查桥接。使用 [已安装的游戏副本和学习环境](../README.md)。

```powershell
$py = '.venv/Scripts/python'
& $py -m tools.research launch main
& $py -m tools.research check --live main
& $py -m tools.research infer direction-01 LAB_C6_GW_A10 --spawn 20 16 --goal 29 17 --limit 110
& $py -m tools.research evaluate gap-check test --model timed --skill gap
& $py -m tools.research fit new-bc --arm gru --epochs 24
& $py -m tools.research resume new-bc
& $py -m tools.research evaluate new-bc-gap test --model-from new-bc --skill gap
```

确需新 PPO 时用 `research ppo NAME --version 0 --rounds N`，D9 用 `--version 9`。新运行目录含 `run.json`、逐次尝试日志与 `artifacts/`。用 `list managed experiment`、`list managed model`、`show NAME --details` 和 `verify managed NAME --current` 检查。研究结果 UNKNOWN 仍可出现在已完成运行中。中断或异常则记录 incomplete 或 failed。

- 完整运行只有在命令配置、输入身份和产物哈希都匹配时才跳过执行。身份包括相关源码、房间、数据与权重、Python 和依赖版本、宿主环境，以及实机副本的核心二进制、已启用 Mod 和启动开关。与本次训练或评估无关的历史清单和报告可单独更新。实机身份以私有副本和所列文件为范围，其他素材、驱动或 Unity 用户设置的变化需在专项实机验证中处理。
- `resume` 使用原参数和目标轮数。BC 从最后原子提交的检查点恢复模型、优化器和 RNG。PPO 从最后完整的 512 决策轮恢复，未提交的轨迹移到同运行的 `interrupted-*`，本轮从游戏重置开始。评估沿用当前同身份运行已落盘的完整轨迹。单目标推理保留旧尝试并另起一次。运行期间避免修改其数据、源码、房间或游戏副本，也避免用历史入口同时连接同一实例。
- 输入改变时用新运行名，或恢复原输入后再续跑。回合内的 Unity 世界没有快照。历史实验恢复遵循原模块的检查点约定，Harness 不将旧目录自动接入新运行。 `verify managed` 核对证据完整性，附加 `--current` 才核对当前执行身份。

## 图表、回放和分级验证

图表与回放复用 Phase 3 `plot.py` 和 Phase 2 的离线播放器，下面的命令只写 `outputs/research/views`。实机开环复放仍用原模块和对应副本，参照 [复现说明](phase3_reproduce.md)。

```powershell
& $py -m tools.research replay infer-demo --name demo-view
& $py -m tools.research replay '@direction-01/infer-try-001' --name direction-view
& $py -m tools.research plot bc --name learning-view
& $py -m tools.research audit-trial infer-demo 0.json.gz
& $py -m tools.research test tests.test_research tests.test_phase3
```

| 变更 | 验证 |
|---|---|
| 指南、路径、索引或只读查询 | 检查引用、命令帮助、目录或一个已知资产，必要时校验哈希 |
| 共用逻辑、运行身份、恢复或报表 | 跑对应模块测试，覆盖变更、损坏、中断和既有输入等相关边界 |
| 游戏、控制、数据语义 | 在私有实例选代表性房间核对输入、`game_clock`、判据和终止。涉及调度或性能时再跑 `tools.benchmark` |
| 科研结论 | 用独立任务和必要的配对／开环复放，记录预算、覆盖范围和负结果。额外种子、对照和消融由待决问题决定 |

新增实验通常只需使用已有入口和独立目录。研究主题出现新证据时，把结论、适用范围和原报告入口补到对应段落。稳定的重复操作再沉淀到工具，运行状态与内容摘要由代码生成。
