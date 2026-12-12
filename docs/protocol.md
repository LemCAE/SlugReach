# Phase 1 接口

## 动作和命令

TCP 在 `127.0.0.1` 上监听。每行是 UTF-8 JSON，所有请求带 `schema=1`、会话 `token` 和命令 `op`。相应回复有 `schema=1`、`ok`、`error`、`game_version`、`mode`、`ready` 和 `paused`。同一连接内依次发送并等待回复。连接失败或超时后应重连并重置。

| 命令 | 参数和结果 |
|---|---|
| `ping`、`main_ping` | 测量用的认证命令，在 TCP 线程或游戏主线程立即返回，不构建状态 |
| `status` | 查询会话，房间就绪时携带 `state` |
| `mode` | `debug`、`fast` 或 `training` |
| `reset` | `room`、`character`、`seed`、`items`，可用 `custom_spawn` 及 `spawn_x`、`spawn_y` 选起点 |
| `step` | `action`、1–4096 的整数 `ticks`、布尔型 `trace` |
| `pause`、`resume` | 暂停与恢复无输入连续运行 |
| `terrain` | 当前房间的地形尺寸和编码 |

动作轴 `x`、`y` 取 -1、0、1，正方向向右、向上。`jump`、`grab` 和 `throw_item` 为布尔量。Python 也接受 `throw`。未设置的方向为 0，按钮为 false。跨命令按住同一按钮会延续游戏输入历史。要释放按钮，下一指令将它设为 false。

`reset` 的 Python 参数 `spawn="start"` 取生成器设置的默认格，也可传入整数二元组。种子为有符号 32 位整数。道具 `rock` 或 `spear` 最多两个，加载时置于手中。基本角色别名为 Survivor、Monk 和 Hunter。选填 DLC 取决于本地模块和竞技场可用角色。

`step` 返回 `actual_ticks`、最终 `state`、`frames`、合并的 `events` 和 `termination`。开启逐步采样时，`frames` 逐步追加，顺序从调用前实验步加一开始。关掉逐步采样时 `frames` 为 null。正常批次以 `tick_limit` 结束。死亡、玩家缺失及竞技场结束可提前终止。测量字段包括 `elapsed_ms`、`unity_frames`、`render_frames` 和 `render_calls`。重置额外提供 `room_load_ms`，从新会话构造到房间完全就绪。

请求可以携带 `profile: true` 取得回复的 `profile`。服务器按接收剩余请求行、JSON 解析、排队、主线程处理和回复序列化分段计时。物理与观测耗时是主线程段的子项。发包、唤醒及本机 TCP 的剩余开销可用 Python 同一进程的收发时长减去服务器各段总和估计。服务器统计处理段内第 0 代 GC 次数。普通客户端无需启用计时。

开启计时的 RESET 另返回 `reset_metrics`。`id` 是本进程内带计时的重置序号，对应 Unity 日志的 `SlugReach reset N`。`shutdown_ms`、`clean_ms`、`construct_ms`、`spawn_ms` 分别计量旧游戏退出、资源清理调用、新游戏构造和实验角色生成。`clean_ms` 只覆盖同步调用，Unity 日志另记资源卸载的 MarkObjects。各段有包含关系，不能直接相加。

`managed` 和 `allocated` 分别为托管堆读数和 Unity 分配器已分配字节数，`collections` 为进程累计第 0 代回收计数。`stage`、`removed`、`listeners` 为舞台直接子节点数、本次移除数、Futile SignalUpdate 订阅数（无法读取时为 -1）。`rooms`、`loading`、`unloading`、`side` 为活动房间、加载与卸载队列、附属进程计数。`clock` 为出生时游戏时钟。`tracked` 为最近最多 128 组带计时的退出样本，`old_rooms` 和 `old_players` 是其中仍可通过弱引用访问的对象数，统计不会主动触发 GC。

## 观测

| 分类 | 字段与含义 |
|---|---|
| 游戏直接读取 | `game_clock`、`room`、角色 `character`、`body_mode`、`animation`、`facing`、`input` |
| 碰撞块 | `chunks` 中的两个碰撞块，按游戏数组顺序。每块有 `position`、`velocity`、`contact_x` 与 `contact_y` |
| 跳跃和杆 | `can_jump`、`can_wall_jump`、`want_to_jump`、蓄力计时 `charge`、`jump_boost`、`wall_slide`。攀杆状态可从 `animation` 读取，例如 `ClimbOnBeam` |
| 道具 | `held` 是两个手位的类型，空字符串表示空位。`thrown` 和 `throw_mode` 在实际调用投掷并进入 Thrown 时记录 |
| 角色与环境 | `dead`、`stun`、`malnourished`、`run_speed_factor`、`pole_climb_factor`、`throwing_skill`、`gravity`、`has_water`、角色位置处的 `water_level` |
| 实验字段和推导 | `tick` 是重置后的实验步号，从 0 开始。`requested` 是外部请求输入。`shortcut` 来自游戏，`shortcut_enter`、`shortcut_exit`、`room_changed` 由相邻物理步比较 |
| Phase 3 水域观测 | `air_in_lungs`、`lungs_exhausted` 和 `head_submersion` 分别原样读取 Player 气量、耗尽标志和前块浸没比例。旧版 schema 1 不带这些键。不能把缺失值当作 0。 |
| 当前缺失 | 出口目标节点 ID、管道内完整位置、物品飞行轨迹、DLC 全部能力计时、环境物体的完整状态 |

房间坐标原点在左下，1 格等于 20 游戏单位。速度单位为每游戏物理步。接触向量直接来自身体块，例如 `contact_y=-1` 表示下方接触。无水时水位填 0，解释时同时检查 `has_water`。

`terrain.tiles` 是逐行编码字符串，自底向上、每行从左到右。字符表为 `ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_`。每字符的索引提供 6 位数，低 3 位是原版地形类型（0 空气、1 实心、2 斜坡、3 单向地面、4 管口）；第 3、4、5 位分别表示竖杆、横杆和快捷管道标记。地形保存在独立文件。

## 批量记录

`trials/<sha256>.json` 含数据版本、协议版本、游戏版本、采样规则、实验配置、初始状态、计划动作、逐步实测状态、事件、终止原因及目标结果。每步中可查 `requested` 和游戏实际的 `input`。相同地形共用 `terrain/<sha256>.json`，完整内容相同的试验共用一条记录。哈希以排序键、紧凑、ASCII 转义的 JSON 编码计算，不包含结尾换行。

目标可以按头块所在格、房间或事件匹配。给出多项时同时满足才算触发。`target_triggered=false` 仅表示本次轨迹没有触发。没有配置目标时该值为 null。示例和 JSON Schema 位于 `datasets/`。

## Phase 2 数字方向键

`reset(digital_axes=True)` 要求游戏在该回合按原版键盘轴语义将 (x,y) 的向量模限制为 1，向下时将 downDiagonal 设为 x。返回同名标志确认，旧 Mod 不支持时 Python 报错。默认关闭以重放 E00。协议仍为 1，Phase 2 轨迹 native-v3 记录开关、逐决策请求及每个物理帧，native-v2 试跑使用旧输入。模型键序按投掷、拾取、x、y、跳跃依次嵌套，共 72 项，前 18 项保持 E00 的顺序。
