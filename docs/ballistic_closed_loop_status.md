# 弹道闭环（AimCorrector）交接状态

> 整理日期：2026-12-10（首版 2026-12-09，下午补充 §0.5 与 §4/§5 的重排）。记录仿真弹道闭环与近距命中率的当前状态、已修复问题、遗留问题与下一步。
> 适用分支：`ballistic-closed-loop`（基于已同步的 master）。
>
> **阅读须知**：§4 中标注“候选方向”的内容是上一轮推测，**未经验证，不要当作结论**（用户已明确提醒不要迷信）。接手后先看 §0 的最新进展，再决定从哪里继续。
> 自动化测试请用 `docs/local_dev_platform.md` §11 的简单场景（只有地面 + 我方车 + 一台敌方步兵，环境变量自动小陀螺/自瞄），不要用比赛地图手动操作。

## 0. 2026-12-10 进展（最新，优先看）

### 0.1 近距小陀螺命中率：已解决（仿真）

- **用户标准**：3 m 左右小陀螺步兵命中率应 `>95%`，最好接近 `99%`。当时实测 `sim_hit` 86%~91%。
- **归因方法**：`sim_standard --dump-shots=out.csv` 导出逐发数据（落点偏移 `gt_y`、预测落点 `pred_y`、`yaw_err`、`p_phys` 等），按结算结果分类。
- **结论**：
  - 出膛时重新评估、落点预测在装甲板内（`|pred_y|<0.5`）的 796 发，命中率 `100%`；未命中全部是出膛时预测已落板外的发射。
  - 落点偏移 `gt_y` 全部偏向 `+y` 一侧（均值 `+0.24` 个板半宽），是系统性滞后，不是随机散布。
  - 原因：开火决策到弹丸真正出膛约有 `25 ms` 确定性延迟（指令经共享内存、仿真帧相位、冷却），小陀螺切向速度约 `1.5 m/s`，`10 ms ≈ 1.6 cm ≈ 0.24 板半宽`。判据按“此刻出膛”评估，放行了边缘弹。
  - **不是**近战最大 DPS 阈值（`fire_prob_thresh=0.70`）放行了低概率弹；也**不是** `air_k` / 仿真阻力开关（对照无差别）。
- **修复**：`Planner` 新增 `fire_latency_s`（默认 `0`，行为不变）与 `set_fire_latency()`，`check_ballistic_hit` 用的 `hit_now` 额外推进该时间，按出膛时刻评估。`configs/sim.yaml` 设 `0.025`。
- **扫描结果**（3 m 小陀螺，每组约 100 s）：

  | `fire_latency_s` | 命中率 | 每秒命中数 | 落点均值偏移 |
  |---|---|---|---|
  | 0（原状） | 88.7% | 9.04 | +0.24 |
  | 0.008 | 87.9% | 8.50 | +0.09 |
  | 0.015 | 95.9% | 9.90（峰值） | +0.08 |
  | **0.025（选用）** | **98.6%** | 9.29 | -0.02（过零） |
  | 0.035 | 98.7% | 7.02 | -0.16 |
  | 0.045 | 95.5% | 4.12 | -0.36 |

  落点偏移在 `0.025` 过零，说明这是仿真里“对准”的值，每秒命中数也不低于原状。更看重每秒命中数可取 `0.015`。
- **验证**：简单场景重启 6 次，5 次 `sim_hit` `98.1%~100%`；离线单测 5/5（`shoot_on_move_test` 显式置 0，因其模拟即时出膛）。
- **实机**：`standard3.yaml` 未改。实机决策到出膛延迟包含串口、下位机拨弹，必须单独标定，不能照搬 `0.025`。

### 0.2 EKF 偶发错误收敛：已修复（KI-005，2026-12-10）

修复前约 `1/10`（此前口头报 `1/5`，样本小）的启动会卡在 `r≈0.110`、`w≈16 rad/s`（真值 `r≈0.213`、`w≈7.4`），位置偏 `0.3 m`，**一直不恢复**，`sim_hit` 掉到 17%~52%。详见 [`known_issues.md`](known_issues.md) KI-005。根因是单板可见时 `r`/`w` 不可分且 `r` 的初始先验过宽；`tracker.cpp` 里 `r` 的 `P0` 从 `0.01` 改为 `0.0009`，40 次仿真全部正常。斜面英雄/重装场景未验证。

### 0.3 配置不一致（待用户决定，已有对照数据）

`.sim/run/config.toml` 的 `[projectile.aerodynamics] enabled = false`（仿真弹丸无阻力），但 `configs/sim.yaml` 的 `air_k: 0.0098` 按有阻力计算，本文 §2 也写“仿真开启阻力”。该文件 12-09 17:41 被改过，用户确认不是自己改的。

**2026-12-10 平地对照（静止靶，`ep` 中位数，°）**：

| 距离 | 仿真无阻力 | 仿真有阻力 |
|---|---|---|
| 2 m | -0.214 | -0.287 |
| 3 m | -0.226 | -0.249 |
| 4 m | -0.216 | -0.236 |
| 5 m | -0.199 | -0.164 |
| 6 m | -0.173、-0.174 | -0.198、-0.208、-0.202 |

两种配置下都稳定在约 `-0.2°`，最多差 `0.07°`，不随距离发散；`ey` 都约 `+0.02°`。所以 `air_k` 与仿真阻力不一致**不是**主要误差来源，但仍需二选一：`enabled = true`，或 `air_k: 0.0`。实机弹丸有阻力，`air_k` 应保留。做完阻力对照后 `config.toml` 已还原为 `enabled = false`。

### 0.4 仿真简单场景

见 [`local_dev_platform.md`](local_dev_platform.md) §11：`DAEDALUS_SCENE=simple` 等环境变量、pitch 符号约定（`muzzle_pitch = -25° - 仿真器 pitch`，默认炮口朝天，要水平设 `DAEDALUS_GIMBAL_PITCH=-25`）。

### 0.6 `ep ≈ -0.2°` 的来源（2026-12-10 晚，已定位两项，仿真）

**结论**：静止靶固定的 `ep ≈ -0.2°` 是两个误差部分抵消的结果。修正后 `ep` 在 2~4 m 都落在 `+0.05°~+0.08°`（约 2 px），跨度 `0.33° → 0.03°`，小陀螺 `ey` 的 `wy` 相关项来源也同时找到。

1. **虚拟弹丸出膛点用错旋转（12-09 的“出膛点基准修复”是反向修改）**。daedalus 生成弹丸用 `gimbal.rotation() * launch_offset.translation`，相对云台枢轴（ROS）实测 `(0.0604, 0.0024, 0.0929)`；视觉 `solver.R_gimbal2world() * muzzle_in_gimbal`（含 25° `pose_correction`）为 `(0.0604, 0.0023, 0.0929)`，吻合到 0.1 mm。原来的 `R_muzzle2world * muzzle_in_gimbal` 为 `(0.0155, 0.0020, 0.1097)`，前向少 4.5 cm、垂直多 1.7 cm。改后 AimCorrector 默认用前者（`MUZZLE_ORIGIN_ROT=muzzle` 还原旧算法；规划线程的 `muzzle_origin` 未改）。
2. **仿真器发射计数晚一帧发布（根因在 daedalus 调度，不在视觉）**。daedalus 的 `publish_talos_runtime_state_system` 只排在 `advance_talos_frame_stamp` 之后，没有排在发射（`process_subscription`，同在 `Last`）之后：该帧若先发布、后发射，`launch_count` 要到下一帧才出现，视觉用的 `t_feedback` 就晚一帧。修复前同一帧里弹丸从生成到被渲染的真实飞行时间中位数 `76.3 ms`，视觉按 `t_img - t_fire` 算得 `61.2 ms`，差 `+8.7 ms`（物理固定步长时钟 `+8.68 ms`、墙钟 `+8.79 ms` 一致），沿航迹真值-虚拟差 `+198 mm`。
   - 修复：`.sim/daedalus/src/talos/plugin.rs` 让 `publish_talos_runtime_state_system` 排在 `process_subscription` 之后。修复后墙钟差 `-0.18 ms`、物理时钟差 `+0.50 ms`、沿航迹差 `+24 mm`。**`fire_delay` 保持 `0.0`，不需要负值**（`fire_delay` 的语义是机械延迟，不应为负；我曾用 `-0.0087` 临时补偿，已撤销）。
   - 这与 §0.5 / §4 里一直没找到来源的 `-8.6 ms`（`ey` 对 `wy` 的回归斜率）量级一致，大概率是同一原因，但小陀螺下还没复测。
   - 旧结论“launch_count 与 SHM 姿态同帧同戳，没有差一帧”与此不符，以本节为准。§0.5 里“直接改 `fire_delay` 让 `ep` 变坏”是在出膛点还错着时测的，不再适用。

**结果（平地静止靶，`zero_offset` + `clear` 后，每发 `ep` 中位数；仿真器调度已修、`fire_delay=0`、出膛点已改对）**：

| 目标距离 | 旧（出膛点错、发射计数晚一帧）`ep` | 本节两项都修后 `ep` | `ey` 中位数 / 标准差 |
|---|---|---|---|
| 2 m | -0.164° | **+0.047°** | +0.019° / 0.002° |
| 3 m | -0.207° | **+0.070°** | +0.018° / 0.002° |
| 4 m | -0.216° | **+0.055°** | +0.018° / 0.015° |
| 5 m | -0.180° | **+0.018°** | +0.022° / 0.108° |

只改出膛点、不修时间戳时，`ep` 为 `+0.412° / +0.182° / +0.078°`（2/3/4 m），随距离衰减；两项都修后跨度 `0.05°`。早先用 `fire_delay=-0.0087` 补偿时得到的 `+0.074° / +0.081° / +0.054°` 与此一致，说明两种修法等价，但仿真器修复才是正确位置。

**已排除**：敌车高度。平台 `0~0.8 m`（3 m 静止靶）`ep` 为 `-0.204/-0.204/-0.203/-0.211/-0.203°`，与高度无关（0.8 m 平台挡住装甲板，未用）。相机外参/内参的俯仰：平台顶面前后沿的世界坐标经 `solver.world2pixel` 投影，与渲染边缘在 y 方向差 `<1 px`（约 0.03°）；`undistortPoints` 与 `projectPoints` 往返误差 `0.000 px`。

**未解决 / 未验证**：
- 残余 `ep` 约 `+0.02°~+0.07°`（约 1~2 px）、`ey` 约 `+0.018°` 常数来源未查。
- 5 m 的 `ey` 标准差 `0.108°`，明显大于 2~4 m，原因未查（可能与识别距离上限/KI-006 同类）。
- 小陀螺下 `ey` 与 `wy` 的回归未复测（预期斜率应接近 0，需验证）。
- 修正出膛点后 `ep` 的每发中位数与目标距离有关（近距样本占比不同），做距离对比要按逐样本 `range` 分桶，不要直接比较不同目标距离的每发中位数。
- `configs/sim.yaml` 的 `fire_delay` 保持 `0.0`。实机的发射反馈延迟必须单独标定，不能照搬仿真结论。

**新增诊断（默认关闭，仿真器在 `.sim/daedalus`，gitignored）**：
- `AIM_CORR_DUMP` 追加列 `frame_seq,det_u,det_v,sim_u,sim_v,Px,Py,Pz`；`DAEDALUS_BULLET_DUMP=路径` 逐帧导出弹丸世界坐标与物理时钟（`frame_seq,实体,x,y,z,timestamp_ns,fixed_elapsed`），并在 daedalus 日志写 `[BulletSpawn] id fixed_elapsed wall_ns`。
- `DAEDALUS_ENEMY_PLATFORM_H/SIZE`（平台，橙色）；`PLATFORM_DBG=高度,边长,距离`（平台角点投影存 `/tmp/opencode/plat_dbg.png`）；`MUZZLE_DBG=1`（打印出膛点候选）。

### 0.7 碰撞后弹丸与错配（2026-12-10 晚，仿真）

5 m 静止靶 `ey` 标准差 `0.108°`、每发 `ey` 中位数里 18% 超过 `0.1°`，原因是视觉样本被污染，真实弹道没有偏（`|ey|>0.3°` 的 133 发里，真值弹丸与虚拟弹丸横向偏差仅 `+0.003°`，与正常发相同）。

1. **碰撞后的弹丸被计入**：945/948 发在 `x≈4.81 m`（装甲前表面）撞板弹开，碰撞后的样本约占 13%、`ep` 中位数 `+0.26°`。原因是 `stop_r = distance - 0.15` 用的是目标**中心**距离（日志 `dist=5.20 m`），比装甲前表面远约 0.24 m。改为 `stop_r = target_front - 0.30`（`target_front = 中心距离 - r1`，余量含 EKF 深度偏差约 0.17 m 与炮口前移 0.06 m；0.10 m 的余量实测仍剩 500 个碰撞后样本）。结果：自己这发碰撞后的样本 `875 → 61`，每发 `ey>0.5°` 的发 `43 → 17`。
2. **配到别发弹丸的亮点**：满射频时画面里有多发弹丸，原配对门限 `corrector_gate_px: 70` 过宽。配对距离（检测-虚拟投影）分位数 `P50=8.9 / P75=32 / P90=52 / P95=60 px`；距离 ≤12 px 的配对中 `|ey|>0.3°` 只占 `0.76%`，≤20 px 升到 `11.6%`，70 px 为 `38%`。`configs/sim.yaml` 改为 `corrector_gate_px: 15`。裁剪图可见：被拉偏的样本检测半径只有 2.5~2.9 px（正常 8~12 px），或是撞板瞬间与灰色装甲面粘连的不规则斑块。
3. **门限对比（有效发数不减）**：

| 门限 | 5 m 静止靶 `ey` 标准差 | 3 m 小陀螺 `ey` 标准差 | 小陀螺 `ey` 对 `wy` 斜率（相关） |
|---|---|---|---|
| 70（旧） | 0.102° | 0.094° | -0.064（-0.32） |
| 25 | 0.025° | 0.092° | - |
| 15（选用） | 0.027° | 0.061° | -0.040（-0.25） |
| 12 | 0.021° | 0.046° | - |
| 8 | - | 0.029° | -0.013（-0.17） |

4. **小陀螺 `ey`–`wy` 相关已基本消失**：门限 70 下斜率 `-0.49 → -0.064°/(rad/s)`（等效 `-8.6 → -1.1 ms`），相关 `-0.91 → -0.32`，说明 §0.6 的发射计数晚一帧修复同时解释了这项。

**未解决**：
- 门限 8 时发数少约 6%，更紧的取值没有采用；实机弹丸更小更模糊、帧率与姿态延迟不同，`corrector_gate_px` 需实机单独标定，`standard3.yaml` 未改。
- “自己这发 / 其他弹丸”的分类比较的是真值弹丸与虚拟投影的距离，不是检测斑块的身份；错配的证据是像素偏差分布与检测半径。
- 还没对检测半径做一致性检查（拒绝与该距离预期弹丸半径相差过大的斑块）。

### 0.5 静止靶与小陀螺误差排查（2026-12-10 下午）

**测试环境**：`.sim/daedalus/src/scene.rs` 的简单场景默认改为 400×400 m 平板（`DAEDALUS_FLAT_GROUND=0` 恢复比赛地面）。比赛地面有坡，敌车在 5 m 左右会滑动，不能做距离扫描。扫描脚本思路：每个距离重启仿真，`zero_offset` + `clear` 后抓 50 s 的 `/ws` corrector 状态，按 `id` 去重。识别上限约 6 m（`min_confidence=0.78`，8 m 完全检不出；降到 0.40 会误检地板，不要用）。6 m 偶发识别错误见 `known_issues.md` KI-006。

**静止靶（2~6 m，仿真无阻力 / 有阻力）**：`ey ≈ +0.02°`；`ep` 中位数约 `-0.2°`，不随距离漂移，阻力开关最多差 `0.07°`。估计稳定收敛，但不是 0。逐样本按飞行距离分桶（0.8~3.6 m）`ep` 也是平的。

**`ep ≈ -0.2°` 的排查（已排除；最终来源见 §0.6，本段“出膛点基准”一条的结论已被推翻）**：阻力开关；`sim_camera_model`（关掉、内参换回仿真针孔，不变）；帧差（`bullet_diff:-1`，不变）；相机位置/朝向配置（与 SHM 发布值一致）；弹丸质心（放大裁剪图显示检测质心在弹丸正中心，虚拟投影在其上方约 7 px）；发射方向（真实弹丸方向与虚拟弹丸方向差 <0.002°）；重力常数与半隐式欧拉（<0.02°）；出膛点基准（`R_muzzle` 与含 +25° 的云台系只改变 `1/r` 项，常数项都是 `-0.22°`）。
**弹速实验**（3 m）：15/20/25/30 m/s 的 `ep` 为 `-0.306/-0.268/-0.226/-0.201°`，既不是纯 `1/v` 也不是常数。`fire_delay` ±4.5 ms 只改变 `∓0.04°`（约 0.01°/ms）。**来源仍未定位**，剩下的怀疑只有仿真弹丸物理本身。

**小陀螺 `ey`**：`ey` 对出膛时刻云台 yaw 角速度 `wy`（`status().results[].wy`）线性回归，斜率 `-0.49°/(rad/s)`（等效 `-8.6 ms`，2~5 m 一致，相关 `-0.91`）。新增 `fire_pose_offset`（`aim_corrector`，默认 0，行为不变）只平移取姿态的时刻，不移虚拟弹丸出膛时间；取 `-0.0086` 后斜率 `-0.03`，`ey` 标准差 `0.265°→0.103°`，`ep` 不变。直接改 `fire_delay` 会同时让虚拟弹丸多飞 21 cm，近距 `ep` 变坏（2 m 到 `-0.405°`）。**8.6 ms 的来源：见 §0.6（仿真器发射计数晚一帧发布，已在 daedalus 修复，小陀螺下待复测）**。旧记录：daedalus 里弹丸 `PostUpdate` 在 `Propagate` 之后生成，`launch_count` 与 SHM 姿态同帧同戳，没有差一帧；`sim_camera_model` 的 `-2 ms` 偏移方向相反。该值不要写进 `configs/sim.yaml`，实机需单独标定。

**参考实现对照**：上交 `rm.cv.fans` 把发射朝向时刻与发射时间分开（朝向取命令历史里 `img_t + control_to_fire` 后的记录，出膛时间取整条延迟链之和），并用观测弹丸视半径在虚拟轨迹上二分出对应时刻；`fire_pose_offset` 对应前者。

**诊断开关（默认关闭，不改行为）**：`AIM_CORR_DUMP=路径`（逐样本 `id,t_flight,range,ey,ep`）；`AIM_CORR_CROPS=目录`（配对弹丸放大裁剪图，洋红 `+` 为检测、黄 `×` 为虚拟投影，前 60 张）。

## 1. 弹道闭环原理与数据流

**思路**（移植自 SJTU rm.cv.fans，对接本仓库）：
1. 每次发射事件（实机 `bullet_count` / 仿真 `launch_count` 跳变）生成一颗"虚拟弹丸"：出射方向 = 发射时刻姿态（**不是指令**），弹速 = 实测，阻力 = `air_k`。虚拟弹丸代表"按弹道模型，这一发本该怎么飞"。
2. 每帧在虚拟弹丸投影附近的小 ROI 里找真实荧光弹丸（IMU 旋转补偿帧差 ∩ 绿色检测 → 形态学 → 轮廓）。
3. 配对后比较"从出膛点看过去"的 yaw/pitch 角差 `E`（对深度误差不敏感）。
4. 每发取中位数、最近 N 发再取中位数；建议补偿 = `−E`（吸收枪管安装误差、相机外参误差、弹速/阻力模型误差在当前距离上的等效）。

**关键文件**：
- `tasks/auto_aim/aim_corrector.{hpp,cpp}`：核心（检测 `BulletDetector` + 闭环 `AimCorrector`）。
- `tools/trajectory.{hpp,cpp}`：弹道模型（2D `Trajectory`/`ballistic_point`，3D 跑打 `Trajectory3D`/`ballistic_point_3d`，二次空气阻力 RK4）。
- `src/sim_standard.cpp`：仿真接入（planner 100Hz 线程 + 视觉主循环）。
- `src/standard_mpc.cpp`：实机接入（`--corrector` 可选启用，默认关闭，见 §5 第 5 项）。

## 2. 已修复问题（本轮，全部验证）

| 问题 | 根因 | 修复 | 验证 |
|---|---|---|---|
| **pitch 恒定偏低 −0.19°**（2026-12-10 注：此修复方向相反，见 §0.6，当时 pitch 变好是与另一误差抵消） | 出膛点 `muzzle_origin` 用 `solver.R_gimbal2world()`（含 +25° pose_correction）乘 `muzzle_in_gimbal`，与出膛方向 `R_muzzle2world`（原始 SHM muzzle 姿态）旋转基准不一致，出膛点被压低 ~6.4mm | `muzzle_origin = R_muzzle2world * muzzle_in_gimbal`（同基准） | 静态靶 pitch −0.19° → **+0.03°**，散布 sp 0.13~0.19° → **0.06°** |
| **弹道模型阻力不一致**（2026-12-10 注：当前 `.sim/run/config.toml` 实际是 `enabled=false`，平地对照显示对 `ep` 最多影响 `0.07°`，见 §0.3） | daedalus 开 `[projectile.aerodynamics]`（ρ=1.225, Cd=0.22516）弹丸有二次阻力，视觉 `air_k: 0.0` 按无阻力飞 | `configs/sim.yaml` `air_k: 0.0 → 0.0098`（=0.5·ρ·Cd·A/m） | 8m 模型/真实落点差由 26mm/0.19° 消除 |
| **fire_delay 误用实机值** | 仿真弹丸即时出膛，无实机拨弹机械延迟，之前 `fire_delay: 0.040` 人为后移虚拟弹丸 40ms | `fire_delay: 0.040 → 0.0` | — |
| **旋转靶 yaw 振荡** | 发射反馈时刻用"视觉当前帧时刻"，比发射帧晚 0~2 帧，敌方旋转时 × 云台角速度 = yaw 振荡 | 发射反馈时刻改用 SHM `runtime_state.timestamp_ns`（与弹丸出膛 `gimbal.rotation`、姿态历史同 frame_stamp） | 见 §4 遗留 |
| **姿态历史缺失（实机同源）** | 之前 `add_shot` 直接用"发现跳变那帧"的姿态冒充出膛姿态 | `AimCorrector` 新增 `push_pose` 姿态历史 + `sample_pose` 回溯（二分 + slerp/lerp），实机同源接口 `add_shot(t_feedback,...)` | 5/5 离线单测 |
| **发射帧姿态未入史丢弹** | planner 线程先于视觉线程拿到发射计数，`sample_pose` 失败 | `pending_shots_` 挂起队列，`push_pose` 推进后补发，0.5s 超时丢弃 | — |
| **帧率被仿真器拖垮** | daedalus `present_mode = immediate` 本机 Wayland/Mutter 不支持回退 Fifo 锁刷新率 ~88 FPS | `present_mode = "mailbox"`（不锁刷新率丢旧帧）+ `WINIT_UNIX_BACKEND=wayland` | daedalus avg ~88 → **~128 FPS** |
| **网页无帧率显示** | — | `ViewerFrame.vision_fps`（帧间隔 EMA）→ 网页相机左上 HUD（`<90` 标红） | 已生效 |

## 3. 实机同源设计（关键架构）

弹道闭环在仿真和实机走**同一条路径**，保证仿真验证的就是实机性能：

- **姿态历史**：`AimCorrector::push_pose(t, R_gimbal2world, origin)` 每帧/每次姿态到达时推入环形历史（默认保留 2s，需 > `max_flight + fire_delay`）。
  - 仿真：视觉主循环每帧推 SHM muzzle 姿态（`R_muzzle2world` + `muzzle_origin`）。
  - 实机：每次串口 IMU 姿态到达推（`io::Gimbal` 已有姿态队列 + SLERP）。
- **发射反馈**：发射计数跳变（实机 `bullet_count` / 仿真 `launch_count`）→ `add_shot(t_feedback, v0, k, stop_range)`，内部 `t_fire = t_feedback + fire_delay` 后从历史插值出膛姿态。
- **fire_delay 语义**：实机 = 拨弹机械延迟 + 通信延迟（需标定）；仿真 = 0（即时出膛）。

## 4. 遗留问题（未解决，按优先级）

### P0（已定位，待决定）：小陀螺时 `ey` 与云台 yaw 角速度相关

- 2026-12-10 干净复测（平地、`zero_offset` + `clear`、无阻力、2~5 m）：`ey` 均值 `+0.13~+0.22°`、标准差 `0.14~0.39°`，近距更大。逐发对出膛时刻云台 yaw 角速度 `wy` 回归：`ey ≈ -0.49°/(rad/s)·wy + 0.04°`，相关 `-0.91`，2~5 m 斜率一致（`-0.49~-0.54`），等效时间错位 `-8.6 ms`。纯时间错位，不是几何。
- 已加 `fire_pose_offset`（默认 0）：只平移取出膛姿态的时刻，虚拟弹丸出膛时间不动。取 `-0.0086` 后斜率 `-0.03`、`ey` 标准差 `0.265° → 0.103°`、`ep` 不变。直接改 `fire_delay` 同样压低 `ey`，但虚拟弹丸多飞约 21 cm，近距 `ep` 变坏（2 m 到 `-0.405°`），不要这样用。
- **8.6 ms 来源未找到**：daedalus 里弹丸在 `PostUpdate` 的 `Propagate` 之后生成，`launch_count` 与 SHM 姿态同帧同戳，没有差一帧；`sim_camera_model` 的 `-2 ms` 偏移方向相反。未查的方向：`gimbal_pid_controls` 与 `sim_gimbal_model`（500 Hz）里 muzzle 姿态的计算时机。
- **不要把 `-0.0086` 写进 `configs/sim.yaml`**：来源不明，实机必须单独标定。
- 旧 P0（旋转靶 yaw 振荡，逐发 `±0.9°`）：量级与本次近距 `ey` 离散（2 m 标准差 `0.39°`）同类，但旧数据当时被手动 offset 与 `add_shot` 失败污染，**没有对照过是不是同一现象**。

### P0（现象已修正）：静止靶 `ep ≈ -0.2°`，来源未找到

- **旧结论作废**：本节原写“静态 pitch 在 2.6 m 以内 ≈0，2.9 m+ 偏 -0.28°，4.7 m 偏 -0.31°”。该测试在带坡的比赛地面上做，敌车高度与滑动影响了结果。平地重测显示 `ep` 在 2~6 m 都约 `-0.2°`，**不随距离漂移**，逐样本按飞行距离分桶（0.8~3.6 m）也是平的。
- 大小：3 m 处约 11 mm，小于 17 mm 弹丸直径。放大裁剪图显示检测质心在弹丸正中心，虚拟投影在其上方约 7 px。
- 已排除（均有对照）：阻力开关；`sim_camera_model` 畸变/内参/模糊；帧差；相机位置与朝向（与 SHM 发布值一致）；发射方向（真实与虚拟差 `<0.002°`）；重力常数与半隐式欧拉（`<0.02°`）；出膛点基准（只改变 `1/r` 项，常数项仍 `-0.22°`）；弹开的弹丸（`stop_r = 目标距离-0.15 m` 提前结算，`range>3.3 m` 的异常样本是匹配到了别的弹丸）。
- 弹速实验（3 m）：15/20/25/30 m/s 为 `-0.306/-0.268/-0.226/-0.201°`，非 `1/v` 也非常数；`fire_delay` ±4.5 ms 只改 `∓0.04°`。
- **未解释**：仿真真实出膛点（相对云台枢轴，ROS）`(0.058, 0.002, 0.094)` 与视觉 `p0` `(0.013, 0.002, 0.110)` 差垂直 1.6 cm、前向 4.5 cm，但 `ep` 没有 `1/r` 衰减，猜测被相机位置一侧的反向误差抵消，**未验证**。剩下的怀疑只有仿真弹丸物理（接触、自旋、摩擦）。
- 实机意义：它是弹道模型/观测的稳定偏差，`auto_apply` 可补偿；但仿真里它不一定对应真实误差，先别照搬到实机。

### P1：视觉处理耗时（帧率 78~96 波动）
- daedalus 已解锁 ~128 FPS，瓶颈转到视觉处理：`--profile` 实测 model 退化 5.0ms + detect 3.9ms + corrector ~0.5ms + track 0.15ms。
- **CUDA 预处理在 x86 无法启用**：`tasks/auto_aim/CMakeLists.txt:61` 限定 `CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64"`（仅 Jetson），且本机只有 CUDA 运行时库（libcudart）无 nvcc 编译器，装 CUDA Toolkit 也只能省 ~1ms，不值。
- 候选优化：① SimCameraModel 退化降质量（motion blur / noise / 几何重映射分辨率，最大头 5ms）；② detect 里 `use_traditional_: true` 的传统角点精修（在全图上每块板跑传统方法）开销评估；③ SimCameraModel `target_fps=100` 的 pace 网格在 mailbox 高帧率输入下是否帮倒忙。
- **corrector 不是主因**（对照实验：不开 corrector 也是 ~89 FPS）。

## 5. 下一步（交接清单）

0. **（2026-12-10）EKF 偶发错误收敛（KI-005）已修复**：`r` 的初始方差 `0.01 -> 0.0009`，40 次仿真全部正常。剩余待办：在斜面英雄/重装场景验证，并把转储回放做成仓库内的回归测试。详见 `known_issues.md` KI-005。
   **配置不一致**：先让用户决定 §0.3。
   **6 m 偶发识别错误**：`known_issues.md` KI-006，未查，测试暂不用 6 m；识别上限约 6 m，8 m 以上检不出，不要降 `min_confidence` 扩距（会误检地板）。

1. **（已解决，见 §0.6）小陀螺 `ey` 的 `-8.6 ms`**：来源是 daedalus 发射计数晚一帧发布，已在仿真器修复，`ey` 对 `wy` 斜率 `-0.49 → -0.064°/(rad/s)`。剩余待办：用 `--dump-shots` 复测小陀螺命中率是否因此变化（`fire_latency_s: 0.025` 是在修复前扫的，可能需要重扫）。
2. **（已大幅缩小，见 §0.6）静止靶 `ep ≈ -0.2°`**：由出膛点旋转基准错误与发射时刻错误叠加抵消造成，修正后 2~5 m 为 `+0.02°~+0.07°`。残余常数（约 1~2 px）和 `ey ≈ +0.018°` 未查，收益有限。
3. **验证闭环**：只验证了“估计稳定”，没有开 `auto_apply`、把 `-ep` 写回 offset 看残差是否收敛到 0，也没有在小陀螺下做这一步。
4. **（已处理，见 §0.7）弹开/前一发弹丸污染**：`stop_r` 改为 `target_front - 0.30`，`corrector_gate_px` 70→15。剩余待办：检测半径一致性检查（拒绝与预期弹丸半径相差过大的斑块）；`corrector_gate_px` 与 `stop_r` 余量在实机需单独标定，实机经验见 [`real_robot_tuning_guide.md`](real_robot_tuning_guide.md) §5.1。
5. **（已可选接入，实机待验证）standard_mpc 接入 AimCorrector**：`--corrector`（默认关闭，`run_standard.sh --corrector`）。串口 1 kHz 回调 `push_pose` + `bullet_count` 跳变 `add_shot`，主循环每帧 `update`，只估计不写零偏。`io::Gimbal::set_sample_callback` 改为可叠加，`--sync-record` 可同时用。详见 [`real_robot_tuning_guide.md`](real_robot_tuning_guide.md) §5.1。**剩余**：上车确认 `q` 是否等价于 `R_gimbal2world`、`bullet_count` 与出膛的先后、`fire_delay`/`fire_pose_offset`/`corrector_gate_px` 标定；`muzzle_z_offset` 实测；开 `auto_apply` 做残差收敛验证。
6. **视觉帧率（P1）**：降 SimCameraModel 退化质量或恢复 detect 传统精修开销评估。

## 6. 常用操作速查

```bash
# 启动仿真闭环（Wayland + 弹道闭环）
./scripts/run_sim.sh --wayland --corrector

# 弹道闭环 API（网页或 curl）
curl "http://127.0.0.1:8090/api/corrector/zero_offset"   # 归零 yaw/pitch offset（清除误应用的假偏差）
curl "http://127.0.0.1:8090/api/corrector/clear"         # 清空样本
curl "http://127.0.0.1:8090/api/corrector/apply"         # 应用建议零偏
curl "http://127.0.0.1:8090/api/corrector/auto?v=1"      # 开/关自动闭环

# 关键配置（configs/sim.yaml）
#   air_k: 0.0098            # 对齐 daedalus aerodynamics Cd=0.22516
#   fire_delay: 0.0          # 仿真即时出膛
#   corrector_pose_history_s # 姿态历史保留时长（默认 2.0，需 > max_flight + fire_delay）

# 仿真器配置（.sim/run/config.toml，gitignored）
#   present_mode = "mailbox" # 解锁帧率（immediate 本机不支持回退 Fifo）
```

**简单场景无人值守启动**（详见 `local_dev_platform.md` §11）：
```bash
DAEDALUS_SCENE=simple DAEDALUS_AUTO_SPIN=1 DAEDALUS_AUTO_AIM=1 DAEDALUS_GIMBAL_PITCH=-25 \
  ./scripts/run_sim.sh --wayland --corrector --profile
curl "http://127.0.0.1:8090/api/metrics/reset"   # 清零命中率统计，预热后再开始计量
```

**逐发归因**（命中率调试首选）：`sim_standard --dump-shots=/tmp/opencode/shots.csv`，对 CSV 按 `gt_outcome` 分类，对比 `gt_y`（落点偏移，单位板半宽）、`pred_y`（出膛时重评估的预测落点）、`yaw_err_deg`、`p_phys`。落点偏移单边偏向说明有系统性时序滞后。

**逐样本与裁剪图诊断**（默认关闭，不改行为）：
```bash
AIM_CORR_DUMP=/tmp/opencode/samples.csv ./scripts/run_sim.sh --wayland --corrector   # id,t_flight,range,ey,ep
AIM_CORR_CROPS=/tmp/opencode/crops    ./scripts/run_sim.sh --wayland --corrector      # 配对弹丸放大图，洋红+检测/黄×虚拟投影
```
`status().results[]` 每发含 `wy`/`wp`（出膛时刻云台 yaw/pitch 角速度，rad/s），可对 `ey` 做回归。`corrector.fire_pose_offset`（yaml `fire_pose_offset`，运行时可调）只移取姿态的时刻。

**调试工具**（已移入 `tools/`）：
```bash
python3 tools/ws_corrector.py [秒数]   # 抓 AimCorrector 逐发误差 ey/ep/sp/range + 最近完整状态
python3 tools/ws_geom.py               # 抓 geom 几何（camera/muzzle in gimbal）与 muzzle/gimbal 姿态
```
