# 实机数据样例

两条记录均来自 Rain World v1.11.8 和 SlugReach 0.1.0 的私有竞技场。

| 实验 | 结果 |
|---|---|
| [平地移动、跳跃、投矛](trials/56621b9f3eeeaff16cbd6845086ab2082a4865809a444621974d8bdf64f72533.json) | Debug，121 个物理更新，第 71 步投出矛，触发指定目标 |
| [接近间隙并尝试跳跃](trials/a0d946f9cca81afe0fabacbd6a6d413107c671cc4215768e65f1388138df07d1.json) | Training，70 个物理更新，记录下降到间隙内的轨迹 |

`terrain/` 存放按 SHA-256 寻址的实验场地地形。可用 `python -m tools.view_trial <样例 JSON 路径> outputs/trajectory.html` 导出轨迹查看器。样例保留真实观测，无须游戏运行即可查看。
