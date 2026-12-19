# 按抓取姿态的 open_length 驱动平行夹具

设计草案 · 基于 `c7a128a92` · 入口为 [Atomic Skill 示例](../../examples/sim/atomic_skill/README.md)。下文的接口、命令和验收阈值均为拟议方案。本次只做现状核查与小规模可行性试验。

## 1. 目标与默认行为

对使用 GraspValidator 标签的每一次抓取，**标注时按该姿态的宽度实际试夹，规划时按最终选中的标签读取试夹过的关节目标，持物时持续发送该目标，直到释放**。示例不需要逐个物体调 `close_qpos`。保留现有 PD 增益、力矩或力上限、接近姿态和物理成功判据。

设 `g(q)` 表示在夹具有效接触区、沿开合轴测得的两侧碰撞面净距。所有长度用米，移动关节用米，转动关节用弧度。

```text
w          = open_length[label_id]
g_max      = g(q_open)
preload    = 0.10 × g_max
g_target   = clamp(w − preload, g_min, g_max)
q_close    = inverse_gap(g_target)
```

- `w` 是一对物体采样接触点间的**总宽度**，由 [Antipodal 采样器](../../embodichain/toolkits/graspkit/pg_grasp/_antipodal_backend.py#L854) 给出。预紧量只对总宽度扣一次，原始宽度始终保留。
- 建议将 `max_open_length` 定义为当前绑定及开姿下的物理最大净距。配置里的 `max_opening_width` 继续用于生成候选，可能和实距不同。若显式限制了开姿，按该开姿重新标定。
- `g_min ≥ 0` 是沿合法闭合行程到首个接触或行程终点时的最小可用净距。先检查 `w` 有限、为正且可夹。过宽、窄到碰不到、无法建立有效预紧的候选剔除。仅预紧后超行程时截到 `g_min`，记录实际预紧量和饱和标记，再做物理验证。无候选则该行失败，禁止回退到全闭。
- `q_close` 是无物体时对应目标净距的**位置指令**。有物体时，实际指距通常大于目标值，误差给 PD 留出施力余量。10% 是行程策略，无法保证恒力。关节增益、速度、传动比、接触材料和物体质量都会影响夹持结果。

### 已做的可行性检查

在 `py312` 的本机验证缓存中，抽查到同一文件内不同标签的宽度覆盖 **58.26–121.24 mm**。37 份文件中有 18 份带完整试验记录，逐份核对均满足 `open_length == trials.widths[representative_trial_index]`。

另用现有 GraspValidator 的 Default 后端读取两款独立夹具加载后的凸碰撞体，按命名关节 FK，在各自默认接触坐标系中心沿 X 测距。用这些截面值估算闭合指令，手动传给现有 `close_qpos` 参数。两款各测试一个居中、竖直向下的抓取姿态，方块边长 50 mm、质量 50 g、静/动摩擦系数 0.99/0.97，闭合后等待 60 步。

| 夹具 | 全开截面净距 | 目标净距 | 手动试验指令 | 单次结果 |
|---|---:|---:|---|---|
| DH PGI 140-80，平移 | 74.129 mm | 42.587 mm | 两指各 0.015771 m | 提起、扰动、保持 3 s 均通过 |
| Robotiq 2F-140，旋转连杆 | 128.535 mm | 37.147 mm | 主关节约 0.51222 rad，联动按原生符号展开 | 提起、扰动、保持 3 s 均通过 |

以 PGI 为例，两指沿相反方向等量平移，单指行程约为 `(74.129 − 42.587) / 2 = 15.771 mm`。带物保持结束时两指实测位置约为 10.804 和 10.772 mm。若后续搬运将实测值当成位置目标，原来的预紧误差就会消失。旋转连杆夹具需用下述非线性反解。

这两次试验仅说明现有接口可以接受这类目标。它们没有覆盖示例装配、自动查表、成批候选或跨技能执行，也没有建立夹飞率或力度改善的结论。表中单截面数据用于复核数量级，最终数值以接触区标定为准。

## 2. 从示例追到执行

| 环节 | 已核实的行为 | 拟改动 |
|---|---|---|
| [pickup.py](../../examples/sim/atomic_skill/pickup.py#L141) → [support.py](../../examples/sim/atomic_skill/support.py#L1966) | 场景指定固定闭合值，组装模型、TCP、控制顺序、驱动和缓存 | 由共享工厂启用按宽度闭合，传入实际夹具标定。把历史固定命令和机械行程分开 |
| [labeling.py](../../embodichain/lab/sim/affordance/grasp/labeling.py#L402) → [grasp_validation.py](../../embodichain/lab/sim/affordance/grasp/grasp_validation.py#L804) | 候选有宽度，试验只传姿态，所有环境共用 `self.closed` | 每个试验行带宽度，批量算出并施加独立闭合目标 |
| [labeling.py](../../embodichain/lab/sim/affordance/grasp/labeling.py#L544) → [cache.py](../../embodichain/lab/sim/affordance/grasp/cache.py#L741) | 完整标签保留宽度，精简导出会删除。排序接口只交付姿态、顺序和键 | 两种格式都保留宽度与试验目标，内部候选池按同一行组织数据 |
| [\_grasp_selection.py](../../embodichain/lab/sim/atomic_skills/_grasp_selection.py#L704) → 各技能 | 选姿、镜像、IK 和重试都可能改变最终标签 | 在构建与检查轨迹之前绑定该标签的指令，重试同步替换 |
| [state.py](../../embodichain/lab/sim/atomic_skills/state.py#L179) → [effects.py](../../embodichain/lab/sim/atomic_skills/effects.py#L168) | 持物状态主要保存关系位姿和掩码，后续技能可能重读固定值 | 持物状态一起保存按行、按手的目标，随持物关系更新和释放 |

## 3. 夹具标定与反解

### 3.1 确定有效行程

1. 从模型或挂载绑定获取 `root_link`、`pad_links`、`root_from_contact_frame`、实际开姿、关节轴与限位、主从关系及原生到控制端点的关节名映射。复用 [with_commands](../../embodichain/lab/sim/affordance/grasp/cache.py#L670) 的命名、mimic 展开和限位校验。接触系 X 是开合轴，不能假设与 TCP X 或世界 X 重合。
2. 对单主关节，从开姿沿已声明的闭合方向走到主从联合限位。多主动关节需声明同步路径或机械闭合端点，按同一行程参数 `s` 生成 `q(s)`。支持负方向、mimic 的 multiplier/offset、单动指和不对称行程。遇到方向不明或联动不一致时返回具体关节错误。
3. 手动调过的 `grasp` 只代表旧抓取命令。例如 PGI 目录默认值是 0.024 m，限位是 0.040 m，示例还会用 0.013 或 0.036 m。不能用这些物体相关值截断标定区间。明确配置的限制仍须遵守。若调用方显式覆盖最终闭合值，走独立固定模式并使用对应的验证缓存，避免覆盖被静默忽略。

### 3.2 在碰撞面上测宽

把仿真适配放在 [utility/gripper_geometry.py](../../embodichain/lab/sim/utility/gripper_geometry.py)，数值测距和反查表放在 [compute/geometry/gripper.py](../../embodichain/compute/geometry/gripper.py)。复用已有行程采样和 [批量射线](../../embodichain/compute/geometry/raycast.py#L79)。已有 `build_gripper_closing_geometry` 保留原语义，避免改变其他碰撞筛选。

- 在夹具准备完成后，用 [get_link_collision_shapes](../../embodichain/lab/sim/objects/articulation.py#L1695) 读取两个 pad link 的实际物理形状，保留各凸块、局部变换及已应用的缩放。用命名 FK 把形状变换到接触系。剔除验证台平移轴，标定过程不写场景的活动关节状态。独立工具也应加载同一后端。仅 URDF 的预览须标明近似来源。
- 只测两片相向指垫的有效接触区。优先用在指垫局部坐标系声明的接触面范围，缺省由接触系、相向法向、连通面和双侧覆盖自动识别，沿 FK 跟踪。锁定左右面身份，不能逐帧重排。若出现多个相隔较远的候选面或无可靠覆盖，要求补充夹具接触区标定。
- 在两侧共同覆盖的 YZ 区域取多条平行 X 的测线。每条线只配对同一 YZ 上相向的内表面交点，按各侧碰撞体并集求内边界。对包含标定抓取点的有效区域，用最小稳定净距代表首先接触的宽度，记录对应交点与区域内距离范围。对斜面或曲面做局部加密。若距离随位置变化过大导致单一宽度无法确定接触，应按明确的接触带单独标定，无法确定时拒绝自动换算。
- 该步骤直接影响结果。PGI 全开时，整根手指的 X 极值因指根交叠会得到 **−18.44 mm**，接触中心的物理净距却约为 **74.13 mm**。Robotiq 指垫沿 Z 也会随闭合移动，示例把接触原点设在 0.21 m 时，全开中心线可能从指尖外掠过。因此不能直接取整指包围盒、关节原点距离或仅一条固定射线。

### 3.3 得到可复用的反函数

按 `s` 采样得到 `(g, q, 测量点)`。只保留从开姿连续可达、净距递减的区间，在首次碰撞或零净距处截断。遇到反向、平台或接触面切换时加密复核，仍有歧义则拒绝该区间。禁止把非单调样本直接排序后求逆。

- 平移型在验证为线性后可直接插值。旋转型按 FK 曲线做分段反插，必要时二分加密。Robotiq 在 0、0.35、0.70 rad 的中心净距约为 128.535、68.369、−0.176 mm，全程线性折算会有毫米级偏差，末端穿透区不可用于下发。
- 每种实际几何、后端、标定和行程组合在准备阶段建表一次。按宽度批量查表，输出原生关节顺序的 `[B,D]`，再按绑定投影到控制端点。仅控制主关节时只下发主关节。按当前默认 2,400 个验证环境分批，使用同设备查表和掩码，避免每个候选重读网格或每个控制步做射线检测。

## 4. 从物理试验到缓存

1. **统一入口。** 在夹具绑定和验证配置中声明闭合模式与预紧比例。示例工厂和 [Task Program 的缓存工厂](../../embodichain/lab/task_program/integrations/_configured_services.py#L499) 共用相同解析逻辑。普通采样标签默认按宽度闭合。保留直接调用 `validate(poses)` 的原固定指令行为，按宽度标注时必须带 `open_length[B]`。模式、行程与预紧参数须能穿过标注子进程配置、独立标注 CLI 和断点续跑。
2. **逐行试夹。** 在 `_validate_groups` 中按同一组 `(group, row)` 取姿态、宽度和摆放，尾批补位、缺失重试、半转扩展同步处理。先筛掉不可夹宽度，作为确定性失败记录，避免进入缺失证据重试。验证器在循环前算好整批目标，仅替换夹具对应列，三个 `stage_*` 轴继续由移动轨迹控制。保留现有平滑闭合和等待，在提起、扰动和保持阶段持续发同一目标。接触期间只发送驱动目标，不直接写实际关节状态。
3. **保存试验所用的命令。** 用相同 `representative_trial_index` 在 NMS 后保留 `grasp_pose[N,4,4]`、`open_length[N]`、`target_gap[N]`、`close_qpos[N,D]`。表头带原生关节名顺序、有效开度范围、策略和标定指纹。保留 `variant_pairs`、`authored_mask`。精简和完整格式都含执行必需数据，完整格式另存试验和物理证据。同步更新精简字段白名单、外部文件读取及内部校验，检查行数、有限性、关节顺序、限位和标定匹配。执行时直接复用通过验证的目标，禁止二次扣减。
4. **隔离旧缓存。** 将 [VALIDATION_REVISION](../../embodichain/lab/sim/affordance/grasp/config.py#L30) 从 6 升版。键和 checkpoint 指纹加入模式、比例、接触区、开姿、行程、轴向及联动、几何来源与算法版本，保留原有目标、TCP、后端、驱动和接触参数。使用准备时可获得的资产及配置摘要定位缓存，并核对实际碰撞体标定指纹。挂载手与独立验证手需在统一的手根系下检查等价性，排除前缀和验证台差异。不同几何的环境分组处理。
5. **迁移和回放。** 旧标签即使带宽度，也只证明旧指令通过。示例在 prepare 阶段自动按新键生成，不覆盖旧文件。外部标签不兼容时给出重新生成命令。旧完整数据可作为重新试夹的候选来源，缺少宽度和摆放依据时重新采样。规划保持只读。同步修改 [视频读取](../../embodichain/lab/sim/affordance/grasp/visualization.py#L60)、`_video_worker.py` 和 [回放](../../embodichain/lab/sim/affordance/grasp/_video.py#L206)，过滤、补位与播放共用同一批索引。

## 5. 选姿、轨迹和持物

### 5.1 用最终标签决定闭合目标

在 `ValidatedGraspCache` 增加内部结构化查询，保留原三元组接口供只读姿态及第三方提供方使用。对不同命令分池后，姿态、宽度与目标按同一顺序拼接，并保留原文件键和文件内行号。按实际 `env_ids`、端点及最终 `ids[row, group, side]` 取值。先屏蔽无效行和 `-1`，不要用排序名次、近似位姿或未选中的另一侧反查宽度。

将位姿、标签 ID、宽度和关节目标作为同一个选择结果传给 `check_selection`、完整轨迹生成与重试回调。优先姿态匹配、关节行程重排、碰撞拒绝、半转重试和双手组合重试均须一起更新。只合并重试成功行，保留先前成功行。诊断字段只用于查看，控制路径直接使用张量。

### 5.2 六个直接使用物理标签的技能

范围以 [SAMPLED_GRASP_SKILLS](../../embodichain/lab/sim/atomic_skills/_grasp_selection.py#L55) 为准。改动集中在生产代码，示例负责传入夹具标定和展示结果。

| 示例与生产技能 | 必须使用所选指令的执行段 |
|---|---|
| [pickup → PickUp](../../embodichain/lab/sim/atomic_skills/primitives/pick_up.py#L877) | 完整轨迹预检、闭合、等待、提起起始状态和提起全段。预检轨迹复用条件包含标签及指令，防止同姿态串用目标 |
| [axis_align → AxisAlign](../../embodichain/lab/sim/atomic_skills/primitives/axis_align.py#L323) | 将手指插值移入候选轨迹回调，闭合后在抬升和对齐中保持，写入持物状态 |
| [open_door → OpenDoor](../../embodichain/lab/sim/atomic_skills/primitives/open_door.py#L303) | 以门把手标签闭合，拉门弧线全段保持，从该目标释放。保留在线铰链检查和无需开门的分支 |
| [slide → Slide](../../embodichain/lab/sim/atomic_skills/primitives/slide.py#L612) | 用本次指令计算预闭合、闭合、平移保持和释放起点。先拉后推时每次按实测状态重选 |
| [handover → HandOver](../../embodichain/lab/sim/atomic_skills/primitives/hand_over.py#L1380) | 交出手和接收手独立选姿与查表。交出手抓取、搬运并保持到接收手夹稳，接收手维持到放置或移交后续技能。覆盖分行交换角色、从已持物开始和恢复分支 |
| [coordinated_pickment → CoordinatedPickment](../../embodichain/lab/sim/atomic_skills/primitives/coordinated_pickment.py#L636) | 左右手独立使用各自标签、标定和关节顺序。分区域搜索、换侧与组合重试后按成功行装配闭合、提升、移动、保持及释放 |

### 5.3 跨技能不丢失预紧

- 在 `HeldObjectState` 增加可选的持握指令，含端点关节标识、逐行目标和有效掩码。双手各存各的值，涉及协调状态时同样保留两份。快照、部分成功合并、状态投影、重规划和 [实测位姿对账](../../embodichain/lab/task_program/runtime/executor.py#L2077) 均保留目标。按原验证规则提交持物关系，释放、失持或重置时只清除对应行。
- `MoveHeldObject`、`Place`、`Pour`、`CoordinatedPlacement` 和已有持物的 `HandOver` 共用持握命令读取逻辑。已知目标优先，缺少目标的历史持物状态保留原行为。实测 qpos 继续用于观测，直接拿来保持会消掉 PD 误差。同步检查名义轨迹的保持断言、语义重建路径和 `_prototype_refinement.py` 的缓存选姿。
- 显式固定位姿、独立接触抓取、无标签的提供方、原始录制回放、Press、PushObject、Twist 保留原约定。轨迹扩增、控制网格重采样、速度生成和回放必须保留手指目标及接触边界，禁止在播放器末端临时替换几帧。

## 6. 独立换算工具和 Viser

拟在 `scripts/tools/gripper_open_length.py` 提供薄入口，调用生产代码中的同一标定与反解函数。支持目录夹具 ID、可选 variant 或自定义夹具描述。自定义输入同时提供 URDF、指垫、接触系和行程约束。按示例挂载方式复核时，允许从示例导出的夹具描述恢复实际 TCP、端点和后端。

以下为**拟新增**的用法。命令行长度使用米，面板使用毫米。

```bash
conda activate py312
python scripts/tools/gripper_open_length.py --gripper DHPGI14080 --open-length 0.050
python scripts/tools/gripper_open_length.py --gripper RobotiqArg2F140 --open-length 0.050 --viser --test-block
python scripts/tools/gripper_open_length.py --hand-config hand.json --labels labels.pt --label-id 12 --object-mesh target.obj --viser
```

| 功能 | 用户应能看到或操作的内容 |
|---|---|
| 终端换算 | 输出夹具、物理后端、开度范围、输入宽度、预紧量、目标净距、按关节名和单位列出的 `close_qpos`、反算误差和饱和状态。支持 JSON 输出 |
| 运动学预览 | 切换外观与半透明碰撞体，标出实际参与测量的内侧区域、接触系、交点和距离线。把开姿、物体等宽姿态和目标姿态叠加显示。滑动宽度和预紧比例，可在 0% 与 10% 间切换 |
| PD 试夹 | 对等宽试块执行张开、接近、闭合、等待、提起、扰动和释放，可暂停、单步、复位。并排显示指令和实测 qpos、目标和实测净距、左右接触、物体位移与滑移。目标虚影可以进入试块，实体应被接触阻挡 |
| 缓存回放 | 按文件内标签 ID 选姿，显示该行原始宽度、目标和姿态。用匹配的物体、夹具和摆放重放。精简文件缺少摆放时明确标注当前摆放来源。修改比例后显示为新试验，不能沿用旧成功标记 |

沿用 [Viser 后端](../../embodichain/lab/visualization/backends/viser.py) 的命令队列和可视化线程。滑条事件只入队，仿真线程执行和采集，实际净距从实测两侧 link 位姿及碰撞体重新测量。PD 试夹中，除复位外只写位置目标，避免用强设 qpos 的动画代替动力学。

## 7. 实施顺序与验收

| 阶段 | 交付条件 |
|---|---|
| ① 标定、反解、工具和 Viser | 先验证 PGI、PGC、Robotiq 2F-140 和开合方向相反的 Franka 手。用未参与建表的中间点独立测距，建议初始标准为有效区内最大反算误差 ≤ 0.5 mm。覆盖多凸块、偏转 TCP、mimic、非单调、接触区缺失、极窄和过宽输入 |
| ② 验证与标签 | 同批放入不同宽度，验证每行手指指令不同、平移台不受影响。覆盖尾批、重试、断点恢复、配对 NMS、精简导出与旧缓存隔离。观察加载和批量查表开销 |
| ③ 选姿与六个技能 | 先打通 PickUp，再覆盖其余五个。对重排、换侧、异构双手、混合交接方向和部分失败，逐段比较最终标签、验证指令与实际下发指令。手指保持段与验证目标按命名映射一致 |
| ④ 持物与回归 | 验证 PickUp → MoveHeldObject → Place、PickUp → Pour、已持物 → HandOver、双手协同放置。检查跨段没有跳回静态闭合值，释放后无残留。在 Default 和 Newton 上分别检查支持的示例及真实接触结果 |

优先补充现有生产测试 [夹具几何](../../tests/sim/utility/test_gripper_geometry.py)、[验证器](../../tests/sim/test_grasp_validation.py)、[标注与缓存](../../tests/toolkits/test_label_grasps.py)、[原子技能](../../tests/sim/atomic_skills/test_actions.py)、[引擎](../../tests/sim/atomic_skills/test_engine.py) 和 [Viser](../../tests/visualization/test_viser_backend.py)。示例用于端到端复核，以下为现有入口。

```bash
embodichain run-example sim/atomic_skill --skill pickup --robot ur5 --viser --headless --keep-alive
embodichain run-example sim/atomic_skill --skill pickup --robot ur10 --variants 2 --headless
embodichain run-example sim/atomic_skill --skill axis_align --headless
embodichain run-example sim/atomic_skill --skill open_door --headless
embodichain run-example sim/atomic_skill --skill slide --headless
embodichain run-example sim/atomic_skill --skill handover --headless
embodichain run-example sim/atomic_skill/handover --is_horizontal --headless
embodichain run-example sim/atomic_skill/coordinated_pickment --object plastic_tray --headless
```

**判断有没有减轻夹飞**时，固定候选姿态、初始摆放、质量、摩擦、驱动和控制周期，比较原固定指令、零预紧和 10% 预紧。分别记录从接触到提起前的物体峰值速度、横向位移、飞出次数，以及提起成功率、双侧接触率、扰动滑移和 3 秒保持率。按夹具、物体宽度及后端分组，避免只统计通过筛选的标签。特别注意 [PickUp 的提起前回调](../../examples/sim/atomic_skill/pickup.py#L220) 会清除物体运动，应在清零前采集，并用无该回调的独立验证器复核。

验收以实测持物和任务结果为准。若 10% 在某型号上仍夹飞或易滑脱，先检查接触带、速度和有效行程，再单独评估该夹具的比例或闭合时长。所有影响试夹的变更都要重新验证对应标签。
