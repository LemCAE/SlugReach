# 技术调研与许可证

以下记录按固定提交查看源码。兼容性结论以本项目在 Rain World v1.11.8 的实机验证为准。

| 项目 | 源码观察 | 可复用性 |
|---|---|---|
| Reinforced Rain World | Python 用 TCP 传指令和观测，含 Gymnasium 包装。C# 介入 `RawUpdate` 和 `Player.MovementUpdate`，并有额外调用运动更新的路径。 | 参考同步请求和接口形状。查看的提交未发现仓库级许可证。 [源码](https://github.com/XRTG074/reinforced-rain-world/tree/79319f0e8407d91cf0eb9dd35f2e915365d15703) |
| Cordyceps | 对 `RainWorldGame.RawUpdate` 挂 IL Hook 调整 `framesPerSecond`，并监听 `Update` 与 `GrafUpdate`。 | MIT。参考原版时钟的观察点。它的帧计数用于 TAS，SlugReach 的命令明确约束整个游戏更新的次数。 [源码与许可证](https://github.com/Error-String-Expected-Got-Nil/Cordyceps/tree/6b5f25055b81d9c2bdd07ae4f8cdaa9e0b072f1b) |
| DevConsole | `ObjectSpawner` 通过抽象房间对象创建原版物品，再进入实体化流程。 | 参考对象与房间坐标的 API。查看的提交未发现仓库级许可证。 [源码](https://github.com/SlimeCubed/DevConsole/tree/92ba34ef3c657bd2e1b23d20e4b231c370e09f69) |
| Rained | C# 编辑器提供矩形和路径自动铺设，包含 Drizzle 相关导出流程。 | MIT。适合后续需复杂美术或更通用编辑器源文件时使用。Phase 1 直接生成原版可读竞技场文件。 [源码与许可证](https://github.com/pkhead/rained/tree/f103fa87cd9a14061b96875dc94bff14fa22cac5) |
| Drizzle | 官方关卡编辑器的移植和重写，提供命令行无界面渲染及关卡逻辑。 | MIT。适合后续渲染真实风格的训练地形。上游编辑器带有的资源需单独核对版权。 [源码与许可证](https://github.com/PJB3005/Drizzle/tree/bd941bec31392a949a637d04aa2c9693d6b9ae98) |
| RW-SlugBrain | `InputSpoofer` 排队和合并原版 `Player.InputPackage`。 | 参考输入载荷。SlugReach 直接用原版 `PlayerController` 在输入采样点给定动作。查看的提交未发现仓库级许可证。 [源码](https://github.com/casheww/RW-SlugBrain/tree/bd213ee140f4f66d8f9c60dc9a5a604b8607d51f) |
| Rain Meadow | `RealizedPlayerState` 对玩家状态和舌头、藤蔓、骑乘等引用做专门同步。 | 可为快照研究整理字段和引用图。查看的提交仅发现个别组件许可证。联网同步的字段覆盖范围由其网络用途决定。 [源码](https://github.com/henpemaz/Rain-Meadow/tree/6bb0dc0c0dc19ecea16ccaf4d2d79ac962dfc7aa) |

本阶段未引入上述项目的代码或资源，也未安装这些项目来验证彼此兼容性。游戏代码和美术由使用者自己的安装提供。仓库只提交 SlugReach 的源码、生成规则、基准与自建场地的采集样例。

## SlugGPS 本地参考

SlugGPS 的 [运动采集器](<D:/Project/SlugGPS/mod/src/MovementRecorder.cs>) 验证了游戏更新中读取输入和两个身体块的途径。本阶段沿用游戏原生坐标语义。它的 [地图导出](<D:/Project/SlugGPS/docs/NAVIGATION_BUILDER.md>) 可为后续真实房间索引提供输入。[运动校准](<D:/Project/SlugGPS/research/movement/README.md>) 的自由空间模型适合离线对照，SlugReach 的报告使用真实游戏采样。原有导航、资产、Mod 和分支均在现有独立项目中。
