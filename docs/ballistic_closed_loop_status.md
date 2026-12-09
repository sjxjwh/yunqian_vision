# 弹道闭环（AimCorrector）交接状态

> 整理日期：2026-12-09。记录仿真弹道闭环的当前状态、已修复问题、遗留问题与下一步。
> 适用分支：`ballistic-closed-loop`（基于已同步的 master）。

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
- `src/standard_mpc.cpp`：**实机接入（尚未接 AimCorrector，见 §5）**。

## 2. 已修复问题（本轮，全部验证）

| 问题 | 根因 | 修复 | 验证 |
|---|---|---|---|
| **pitch 恒定偏低 −0.19°** | 出膛点 `muzzle_origin` 用 `solver.R_gimbal2world()`（含 +25° pose_correction）乘 `muzzle_in_gimbal`，与出膛方向 `R_muzzle2world`（原始 SHM muzzle 姿态）旋转基准不一致，出膛点被压低 ~6.4mm | `muzzle_origin = R_muzzle2world * muzzle_in_gimbal`（同基准） | 静态靶 pitch −0.19° → **+0.03°**，散布 sp 0.13~0.19° → **0.06°** |
| **弹道模型阻力不一致** | daedalus 开 `[projectile.aerodynamics]`（ρ=1.225, Cd=0.22516）弹丸有二次阻力，视觉 `air_k: 0.0` 按无阻力飞 | `configs/sim.yaml` `air_k: 0.0 → 0.0098`（=0.5·ρ·Cd·A/m） | 8m 模型/真实落点差由 26mm/0.19° 消除 |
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

### P0：旋转靶 yaw 振荡未验证修复
- 现象：敌方旋转时 ey（yaw 误差）均值 −0.36°、逐发 ±0.9° 振荡（静态 yaw 完美 ±0.02°）。
- 已做的修复：发射时刻改 `runtime_state.timestamp_ns` + 姿态历史回溯 + 挂起补发。
- **未验证**：需要清零 offset + 清样本后，干净状态下重打旋转靶看 yaw 是否收敛。**这是下一步第一优先。**
- 注意：之前测试被"手动应用 offset 污染测量基准"和"add_shot 全部失败"两次干扰，数据不可信。

### P0：pitch 随距离漂移（疑似弹道前向模型）
- 现象：offset 归零后，静态 pitch 在 2.6m 以内 ≈0，2.9m+ 偏 −0.28°，4.7m 偏 −0.31°。yaw 不受影响。
- 已排除：阻力模型（Cd 要到 0.6 才能解释，物理不可能；真实 Cd=0.47 在 4.7m 只产生 −0.075°）；出膛几何（恒定偏差，已修好）。
- 候选方向：① 虚拟弹丸时间基准 t_fire（相位落后随距离放大垂直下坠差）；② 弹丸检测的 blob 质心随距离/运动模糊垂直偏移；③ daedalus 刚体弹丸 vs 视觉解析弹丸的系统性弹道差异。
- **需要先解决 P0 旋转 yaw（可能同源 t_fire），再评估此项。**

### P1：视觉处理耗时（帧率 78~96 波动）
- daedalus 已解锁 ~128 FPS，瓶颈转到视觉处理：`--profile` 实测 model 退化 5.0ms + detect 3.9ms + corrector ~0.5ms + track 0.15ms。
- **CUDA 预处理在 x86 无法启用**：`tasks/auto_aim/CMakeLists.txt:61` 限定 `CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64"`（仅 Jetson），且本机只有 CUDA 运行时库（libcudart）无 nvcc 编译器，装 CUDA Toolkit 也只能省 ~1ms，不值。
- 候选优化：① SimCameraModel 退化降质量（motion blur / noise / 几何重映射分辨率，最大头 5ms）；② detect 里 `use_traditional_: true` 的传统角点精修（在全图上每块板跑传统方法）开销评估；③ SimCameraModel `target_fps=100` 的 pace 网格在 mailbox 高帧率输入下是否帮倒忙。
- **corrector 不是主因**（对照实验：不开 corrector 也是 ~89 FPS）。

## 5. 下一步（交接清单）

1. **验证旋转靶 yaw（P0）**：重启 → `curl /api/corrector/zero_offset` + `curl /api/corrector/clear` → 打旋转靶 → 看 ey 是否收敛到静态水平。若仍振荡，往 daedalus 物理帧出膛时序查（弹丸 `PostUpdate` 出膛姿态 vs SHM 姿态发布是否严格同帧）。
2. **standard_mpc 实机接入 AimCorrector（实机同源最后一块）**：`io::Gimbal` 已有姿态历史 + SLERP + `bullet_count`。接入模式与仿真一致——每帧 `push_pose`、`bullet_count` 跳变时 `add_shot(t_feedback,...)`，实机 `fire_delay` 标定为拨弹机械延迟。**会改变实机行为，需实机在场。** 参考 sim_standard.cpp 的接法。
3. **pitch 随距离漂移（P0）**：在旋转 yaw 修好后评估，可能需要按距离建模补偿（SJTU 设计中 E 本来就吸收"当前距离上的模型误差"，可考虑分距离段 offset）。
4. **视觉帧率（P1）**：降 SimCameraModel 退化质量或恢复 detect 传统精修开销评估。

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

**调试工具**（已移入 `tools/`）：
```bash
python3 tools/ws_corrector.py [秒数]   # 抓 AimCorrector 逐发误差 ey/ep/sp/range + 最近完整状态
python3 tools/ws_geom.py               # 抓 geom 几何（camera/muzzle in gimbal）与 muzzle/gimbal 姿态
```
