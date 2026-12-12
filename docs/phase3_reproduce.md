# Phase 3 复现与继续训练

本页记录历史实验的复现顺序。新推理、选定模型评估与训练使用 [研究入口](research.md)，可在独立目录验证和恢复。历史清单保留当时的源码摘要。跨提交核验旧产物可用 `python -m tools.research verify phase3 <文件或组>`。

在仓库根目录运行 PowerShell。使用 Python 3.13.6 和 [Phase 2 CPU 依赖](../experiments/phase2/requirements-cpu.txt)。本机的权重、房间与实机证据已在 outputs 中，源码仓库不分发游戏资源或大文件。复跑不会主动清空历史目录。若需从头比较不同代码版本，请使用独立检出和独立输出副本。

## 先确认实例

已运行的实验进程可以复用。每个端口一次只跑一个采样命令。启动器用独立终端，确认指向私有副本。实例启动时端点文件含本地令牌，不能发布。主实验使用加入气量观测前的 8273241 父提交版本 Mod，气量副本使用新增只读字段的 Mod。两者都是 SlugReach Lab、Survivor、数字轴、Training、协议 1。新检出可用当前 Mod 完成流程，历史轨迹有可能漂移。

```powershell
$py = '.venv/Scripts/python'
& $py -m unittest discover -s tests -v
& $py -m tools.launch_game --endpoint outputs/phase3/endpoint.json --port 27847 --wait
```

Phase 2 清单校验依赖当时的源码与 HEAD，只在 ffddf23 运行 `experiments.phase2.catalogue --verify`。本分支的完整性检查见文末。若没有旧资产，先按 [Phase 2](phase2_study.md) 重建 expert-train、expert-test、chain-expert、local11、timed11、d911 及配套竞技场。新副本准备见 [README](../README.md)。本机第二个副本使用过以下命令，已有副本运行期间不要重新安装。

```powershell
.\tools\prepare_game.ps1 -GameDirectory 'D:\Steam\steamapps\common\Rain World' -Runtime outputs/game-water
.venv/Scripts/python -m tools.launch_game --runtime outputs/game-water --endpoint outputs/phase3/water-bridge/endpoint.json --port 27848 --wait
```

## 给一个目标

从已生成房间选择出生格和最终头块目标格。每次换用新的实验名，避免覆盖已有路径。joint 首轮使用 A4，未命中可在相同出生条件重置后用 topology 再试一次。每次最多 100 个 K2 决策。只需单次连续运动时用 A4 或 topology。调用端提供地形文件名只是为了加载竞技场和查网格，策略网络不接收名称。

```powershell
$py = '.venv/Scripts/python'
& $py -m experiments.phase3.infer example LAB_C6_GW_A10 --spawn 20 16 --goal 29 17 --limit 110
& $py -m experiments.phase3.review infer-example --name example
```

输出在 outputs/phase3/infer-example/result.json、对应的 json.gz 和 example.html。坐标为左下原点，1 格等于 20 游戏单位。单独试技能条件控制器可用 `--mode base --skill transfer --model active`，水域专用模型用 `--mode diver`，混合介质组合用 `--mode compose`，学习型高层用 `--mode learned`，双候选搜索用 `--mode rank`。该入口所有模式只判活体离管的精确目标格。需要技能专用条件时运行 models.evaluate。重置后另一次尝试不算在线恢复。

## 实验顺序

以下为可重入入口。第一次运行需依次完成依赖。相同环境中已经有同名记录时，batch 按案例和 k 校验并复用，不会把已有证据当作新的重复测量。重复写入相同训练配置的房间文本会让首次烘焙耗时改变。不要在实机流程运行时重建正在使用的房间。

```powershell
$py = '.venv/Scripts/python'
$env:SLUGREACH_P3_WATER='0'
& $py -m experiments.phase3.core
& $py -m experiments.phase3.water
& $py -m experiments.phase3.course
& $py -m experiments.phase3.study screen water confirm fields scale recover
& $py -m experiments.phase3.rooms
& $py -m experiments.phase3.spatial
& $py -m experiments.phase3.exploration auto valid
& $py -m experiments.phase3.selector
& $py -m experiments.phase3.ranking
& $py -m experiments.phase3.repeat noid
& $py -m experiments.phase3.repeat fit
& $py -m experiments.phase3.ppo --simple --rounds 3 --arms 0
& $py -m experiments.phase3.ppo --rounds 20
& $py -m experiments.phase3.ppo --rounds 196
& $py -m experiments.phase3.evaluate 11
& $py -m experiments.phase3.exploration regression test replay-valid replay-test replay-regression
```

仅离线模型已拟合、评估被中断时，`& $py -m experiments.phase3.evaluate` 可复用检查点评估三种子主模型、时间协议、规模与势场。带数字参数则是 PPO 末轮评估。副本差异与复放记录以实际生成的索引为准。

```powershell
$env:SLUGREACH_P3_WATER='1'
& $py -m experiments.phase3.aquatic
& $py -m experiments.phase3.check parity resume
& $py -m experiments.phase3.repeat select
& $py -m experiments.phase3.advanced auto valid
& $py -m experiments.phase3.exploration replay-valid-advanced
foreach ($seed in @(23,47)) {
    & $py -m experiments.phase3.ppo --rounds 20 --seed $seed
    & $py -m experiments.phase3.evaluate $seed
}
& $py -m experiments.phase3.repeat evaluate
& $py -m experiments.phase3.check within
& $py -m experiments.phase3.recovery
& $py -m experiments.phase3.forks
& $py -m experiments.phase3.compose
& $py -m experiments.phase3.advanced test
& $py -m experiments.phase3.exploration replay-test-advanced
$env:SLUGREACH_P3_WATER='0'
& $py -m experiments.phase3.check within
& $py -m experiments.phase3.transfer
```

transfer 在主副本上对原版房间追加 compose 并复放。两端的证据按组区分，advanced 中已有同名候选会复用主副本实测，记录带 reused 路径。这种复用同样消耗算法的尝试预算。全新采集时先完成主副本组，再执行 advanced。训练组中的 active、uniform、recovery 由 study recover 产生，名字不带种子时为 11。仅重跑观察器时无需启动游戏。

## 检查点与时间边界

主模型每 4 轮及末轮原子替换 models/名称.pt，保存参数、Adam、Torch CPU RNG、输入版本、动作表、数据签名和曲线。随机课表由确定性种子生成，补采用固定随机流从头重算。GRU 分段恢复回归见 resume.json。PPO 每 512 次决策保存组目录 latest.pt，完整采样轮开始于游戏重置。相同参数重跑从上次完成轮继续；不支持在半条轨迹恢复 Unity 世界。旧轮次保留逐帧证据与验证记录，latest 仅保留最新权重。扩大轮数前复制本次结果到独立实验副本，避免变更本次验收包。

```powershell
& $py -m experiments.phase3.ppo --arms 9 --rounds 196 --seed 11
& $py -c "from experiments.phase3.models import fit; fit('timed','timed',epochs=24)"
```

## 汇总与复核

```powershell
& $py -m experiments.phase3.results
& $py -m experiments.phase3.comparison
& $py -m experiments.phase3.ledger
& $py -m experiments.phase3.plot
& $py -m experiments.phase3.review
& $py -m experiments.phase3.audit audit
& $py -m experiments.phase3.audit manifest
& $py -m experiments.phase3.audit verify
```

回放均在 outputs/phase3。budgets.html 比较原预算与加时，timing.html 查看教师与不同时间协议，water.html 看下潜、气量和横移切换，joint.html 看目标驱动的技能选择，composition.html 看新组合与双管口，real.html 收录独立房间成功尝试及 A4、topology 的失败。选择同任务叠加可比较轨迹。候选和概率只在记录提供时显示，完整排序见 routes.json。D0、D8、D9 颜色层为显示量化，数值分析使用原数组。若要看训练组可单独运行 `& $py -m experiments.phase3.review train --name training`，文件会较大。

检查现有交付时只运行最后一行，重新生成清单会覆盖参考摘要。audit 对逐帧时钟、实际请求、成功判据、奖励、源房间和成功回放复核。manifest 对输出、Mod、代码、依赖及检查点做摘要，不收录游戏本体、端点令牌或 Unity 日志。groups 的轨迹索引为 index.jsonl，真实任务使用 routes.json，复放见 replay.json，阶段边界及前后状态见 segments.jsonl。审计以输入文件为准，不能保证未来实机仍逐帧相同。
