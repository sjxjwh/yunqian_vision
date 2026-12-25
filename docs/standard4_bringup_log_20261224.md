# 四号步兵（Standard #4 / Orin NX + STM32H7）上车与实弹联调记录

- **日期**：2026-12-24
- **算力平台**：Orin NX（`jetson@192.168.55.1`，TensorRT + CUDA 12.6 + Hikrobot MVS SDK；OpenVINO 2024.6 ARM64 隔离在 `~/yunqian_vision/.deps/`）
- **视觉分支**：`standard4-orin`（基于 `ballistic-closed-loop` `2c93f08`）
- **云台电控仓库**：`betarobot_all_rudder_gimbal`（本地隔离工具链 `.tools/`：CMake 3.31.6、Ninja 1.12.1、Arm GNU Toolchain 14.2.1；EmberProbe SWD 烧录/在线诊断）

---

## 1. 协议迁移与底层修复

### 1.1 电控迁移至 SP 串口协议（`betarobot_all_rudder_gimbal`）
- `app/app_cmd_visual.h`、`app_comm_proto_visual/app_proto_visual.c`：由旧版 `PROTO_VISUAL`（50B/57B）迁移为 `yunqian_vision` SP 协议（帧头 `'S','P'` + RM CRC16，RX `vision_recv_t` 29B、TX `vision_send_t` 43B，弧度制，Pitch 抬头为正）。
- `app_cmd/cmd_reference.c`、`app_gimbal/app_gimbal.c`：上传上 Pitch 末端世界系 ENU 四元数（`(yaw, -pitch_up, roll)`）；使用栈对齐 `float q_enu[4]` + `memcpy` 修复 Cortex-M7 `UNALIGNED` HardFault（`CFSR=0x01000000`）。
- `app_cmd/cmd_control.c`：接入 `vision_ctrl_mode_e`（`0` 离线/不控、`1` 跟随、`2` 允许开火），保留遥控器 CH9 实弹互锁。

### 1.2 视觉端稳定性与部署（`yunqian_vision`）
- `io/gimbal/gimbal.cpp`：补充 `serial::Timeout::simpleTimeout(10)` 并将重连计数阈值由 `5000` 降至 `100`，消除 1 秒周期性画面卡顿，Orin NX 稳定 **`100.0 fps`**、CPU 由 `233%` 降至 `133%`、零重连。
- 检测模型：部署 22 列 `yolov5_nms.fp16.engine`（`EfficientNMS_TRT`），复用 `~/dz_new/src/auto_aim/config/detector.yaml` 实测内参（1440×1080）与手眼外参。
- 提示：Orin NX 上旧版 `auto_aim.service` 仅 `systemctl stop`（保留开机自启，未 `disable`），NX 重启后需先停一次 `auto_aim.service` 再拉起 `./scripts/run_standard.sh -c configs/standard4.yaml --live --web`。

---

## 2. 物理参数标定与实弹排查记录（目标距离 `d ≈ 3.90 m`）

### 2.1 已实测对齐的物理参数

| 参数 | 位置 | 实测值 | 标定方法与证据 |
|---|---|---|---|
| `camera_latency_ms` | `configs/standard4.yaml` | `0.0 ms` | 相机与 IMU 采集传输同步（实测改 `20 ms` 会破坏同步导致 EKF 发散，严格锁死 `0.0 ms`） |
| `high/low_speed_delay_time` | `configs/standard4.yaml` | `0.040 s` | 补齐完整物理链路延迟 `T_sensor + T_tx + T_servo`（此前 `ref_yaw` vs `gimbal_yaw` 互相关 `12 ms` 抵消了相机/IMU 共模延迟 `T_sensor`） |
| `bullet_speed` | `app_cmd/cmd_reference.c` | `22.0 m/s` | 48 kHz 麦克风静止靶“出膛声 → 装甲板清脆撞击声”实测时间差 `193~204 ms`（扣 `11.4 ms` 声波回传得 `TOF = 182~193 ms @ 3.91 m`，对应 `v0 ≈ 21.5~22.4 m/s`） |
| `yaw_offset / pitch_offset` | `configs/standard4.yaml` | `+0.8° / +0.9°` | 静止靶解耦复核：`+1.5°/+1.5°` 偏左上 → 回调至 `+0.8°/+0.9°` 命中正中 |
| `gun_sigma_yaw/pitch_deg` | `configs/standard4.yaml` | `0.20° / 0.20°` | 机械组确认 `5 m` 静止散布在单块小装甲板内（`3σ ≤ 67.5 mm`） |
| 摩擦轮连发转速 | SWD `friction_ctrl.data.speed` | 均值 `597.9 rad/s` | `10 Hz` 连发期间设定 `600 rad/s`，瞬时最低 `450.8 rad/s`，排除严重掉速 |

### 2.2 火控与拨盘关键问题修复

1. **视觉概率火控窗内闪断（Chatter）**：
   - `tasks/auto_aim/planner/planner.{hpp,cpp}`：为 Layer 2 概率火控新增 `-0.06` 断开滞回（`mutable bool last_prob_fire_`），`configs/standard4.yaml` 设 `max_fire_angle: 30°`、`fire_prob_thresh: 0.65 / 0.72`、`max_yaw_acc: 55.0`、`max_pitch_acc: 55.0`。
   - 效果：短闪断毛刺从 20 次降至 1~4 次，高速 `-8.46 rad/s` 下单板开火窗整齐维持 `90 ~ 110 ms`。
2. **电控 `TRIGGER_SETTLING` 停火多甩废弹**：
   - 原 `app_shoot/app_shoot.c` 在视觉喊停火时用 `ceilf(...)` 强行以 `TRIGGER_TRAJ_VMAX` 全速补完下一整格，导致 42% 的出弹发生在停火后，肉眼表现为“装甲板移过去还在吐弹”。
   - 已修复：① `TRIGGER_SETTLING` 期间收到视觉重新开火可直接无缝续接回 `TRIGGER_AUTO`；② 新增 `trigger_stop_visual()`，视觉停火改为四次 Hermite 原地急刹（`stop_amax = 12000 rad/s²`、`stop_jmax = 480000 rad/s³`，刹停滑行由 `56 ms / 0.28 格` 压至 `16 ms / 0.08 格`）；③ `app_parameter.h` 调整 `TRIGGER_FIRE_RATE_HZ = 10.0f`、`TRIGGER_TRAJ_VMAX = 140.0f`、`TRIGGER_TRAJ_AMAX = 3600.0f`、`TRIGGER_TRAJ_JMAX = 96000.0f`。
3. **500 Hz MCU 硬件探针直测真实发弹延迟（`shoot_lat_probe`）**：
   - 在 `app_shoot/app_shoot.c` 500 Hz 循环中加入无侵入只读探针，以 2 ms 分辨率捕获 `command.fire_mode` 上升沿至摩擦轮掉速（`dip > 12 rad/s`）的真实出膛延迟。
   - 实测 44 发样本：首发出膛延迟均值 **`79 ms`**、中位数 **`81 ms`**（远大于此前估计的 `20 ms`）。
   - 将 `fire_latency_s` 从 `0.020` 调至 `0.065` 后，用户实测 `-3.5 rad/s` 下**已零脱靶**（仍略偏右）；继续调至 **`0.080`** 后，用户反馈仍略偏右未完全居中。

4. **摩擦轮震动（`600 rad/s ≈ 95.5 Hz`）导致开火窗变碎的排查与软件缓解**：
   - 4 s 同工况 A/B 对照实测：开摩擦轮后相机垂直像素抖动 `+57%`（`0.608 → 0.956 px`）、规划指令高频抖动 `+29%`、IMU 俯仰均值漂移 `-0.54°`、短闪断翻倍（`4 → 8`），叠加长 `fire_latency_s = 0.080 s` 下的无约束恒速外推过冲，导致装甲板中心出现 `20~40 ms` 假断火并触发急刹漏轮。
   - 软件缓解（`tasks/auto_aim/planner/planner.{hpp,cpp}` & `configs/standard4.yaml`）：
     - 云台角速度低通滤波由 `12 Hz` 降至 **`6 Hz`**；
     - 将 `lead_dy / lead_dp` 外推限幅在 MPC 闭环规划位置 `sol(now + fire_latency_s)` 以内，消除换板中心过冲假断火；
     - 概率火控断开滞回扩至 **`-0.09`**，新增 **2 帧（`20 ms`）合法入射角内震动防抖桥接**，`fire_prob_thresh` 调至 **`0.58 / 0.72`**。
   - 实测效果：开火占比由 `48.6%` 恢复至 **`55.6%`**，单板主窗 `220~370 ms`，开火窗内跟踪精度 `yaw_rms = 0.45°`、`pitch_rms = 0.12°`。

### 2.3 裁判系统（200 血）与终验实测记录

| 轮次 | 工况 | 关键参数 | SWD 发弹 | 裁判系统命中 | 备注 |
|---|---|---|---|---|---|
| 低速 20s | `w = +2.51 rad/s`, `2 Hz` | `fire_latency_s=0.020`, `v=22.0` | 19 | 9 (`47.4%`) | 摄像头实拍未中球偏左（滞后） |
| 高速 R1 (5s) | `w = -8.46 rad/s`, `10 Hz` | `p=0.68`, `acc=45`, `AMAX=3600`, `lat=0.020` | 27 | 12 (`44.4%`) | 停火滑行占比 ~28% + 延迟欠补 |
| 高速 R2 (5s) | `w = -8.46 rad/s`, `10 Hz` | `p=0.74`, `acc=55`, `AMAX=3600`, `lat=0.020` | 25 | 7 (`28.0%`) | `p=0.74` 切碎高速窗（毛刺 4→10） |
| 延迟对齐测试 | `w = -3.6 rad/s`, `10 Hz` | `p=0.65`, `lat=0.065 → 0.080`, `stop_amax=12000` | — | 零脱靶 | 仍略偏右（缺 `T_sensor` 提前量） |
| **终验（静止+高低速正反转）** | **静止 / 低速 / 高速 / 反转** | **`yaw/pitch=0.8°/0.9°`, `delay=0.040`, `lat=0.080`, `p=0.58`** | — | **全工况稳定命中** | 静止靶正中；高速、低速、反转均稳定命中，无漏轮 |

---

## 3. 静态偏置复盘与几何核对记录（2026-12-25 更新）

1. **偏置来源复盘（`d = 3.90 m` 调出 `+0.8° / +0.9°` 偏大）**：
   - 同源 IMU 闭环条件下，摩擦轮 `95.5 Hz` 震动引起的 `-0.54°` 稳态俯仰漂移在视觉变换与电控反馈中**一阶相互抵消**（残余仅约 `-0.001°`），不是 `+0.9°` 的主因；且 `95.5 Hz` 在 `100 Hz` 采样下会混叠为 `4.5 Hz` 伪波。
   - **SW 几何与官方手册核对（2026-12-25 已确认）**：
     - 机械 SW 测得 Pitch `基准轴2` 至 17mm 测速模块瞄准器最高点垂直距离为 `25.2 mm`；对照《RoboMaster 2027 机器人制作规范手册 V1.0.0》`图 3-26`（总高 `42.40 mm`）与 `附录 1`（底面至枪管孔中心 `17.20 mm`），测速模块孔中心至最高点恰为 `42.40 - 17.20 = 25.20 mm`，且机械确认枪管与摩擦轮同轴线 → **`muzzle_z_offset = 0.0 m`**（已显式写入 `configs/standard4.yaml`），彻底排除出膛偏心视差嫌疑；
     - 相机位于枪管右侧（云台系 `-Y`），与 `t_camera2gimbal: [0.1536, -0.061325, 0.0097]` 符号一致（无反号）；相机测量基准为镜头最前面中心点，与光心仅存在 `+X` 轴向差异（约 `15~30 mm`，折算重力下坠 `< 0.02°` 可忽略，对 `Y/Z` 无视差影响）。
   - 综上，剩余静态偏置主因聚焦为**真实弹速误差**与未标定的 **`R_camera2gimbal` 相机安装倾角**（初速误差 `±0.5 m/s` 贡献 `±0.109°`，阻力系数 `±20%` 仅贡献 `±0.026°`）。
2. **待场测多距离解耦标定计划**：
   - **弹速初始值调整为 `19.3 m/s`**（待同步更新电控仓 `app_cmd/cmd_reference.c` 中的 `bullet_speed`，本仓 `docs/standard4_calib_template.csv` 与 `tools/fit_static_ballistic.py` 默认模板已同步为 `19.3`）。
   - 待具备场地条件后，用可移动靶在 **4 个不同距离（推荐 `1.8 / 3.0 / 4.0 / 6.0 m`）** 填报 `docs/standard4_calib_template.csv`，运行：
     ```bash
     python3 tools/fit_static_ballistic.py --csv docs/standard4_calib_template.csv --muzzle-z 0.0 --yaml configs/standard4.yaml
     ```
     反推有效弹速 `v_eff`、检验残余 `1/d` 项，并获取候选 `R_camera2gimbal` 修正。

---

## 4. 后续可继续优化项

1. **机械与电控治本**：检查摩擦轮动平衡、相机支架刚度与 IMU 减震垫；电控侧可在摩擦轮开启时适当提高 ESKF `GIMBAL_IMU_R_ACC` 抑制 `95.5 Hz` 震动引起的 `-0.54°` 俯仰偏置。
2. **远近距与高速切板进一步提优**：
   - 按第 3 节填入 CAD `muzzle_z_offset` 与多距离标定结果，在近距（`~2 m`）与远距（`~6 m`）复核高低落点；
   - 运行 `real_gimbal_sysid` 标定实车不超调峰值角加速度，放开当前保守 `max_yaw_acc: 55.0` 并参考 `sim.yaml` 加入速度权重，压低高速换板 `START` 误差。
3. **清理临时探针**：待电控合入并完成最终裁判系统 200 血量化验收后，移除 `app_shoot.c` 中的只读 `shoot_lat_probe` 诊断代码。
