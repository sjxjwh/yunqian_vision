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
| `camera_latency_ms` | `configs/standard4.yaml` | `0.0 ms` | SWD + 100 fps 互相关（非负约束最优） |
| `high/low_speed_delay_time` | `configs/standard4.yaml` | `0.012 s` | WebViewer `ref_yaw` vs `gimbal_yaw` 互相关零相位（`2 ms` 滞后 `30 ms`，`25 ms` 超前 `20 ms` → `12 ms` 零相位，开火段 `yaw_rms = 0.37°~0.47°`、`pitch_rms = 0.08°~0.13°`） |
| `bullet_speed` | `app_cmd/cmd_reference.c` | `22.0 m/s` | 48 kHz 麦克风静止靶“出膛声 → 装甲板清脆撞击声”实测时间差 `193~204 ms`（扣 `11.4 ms` 声波回传得 `TOF = 182~193 ms @ 3.91 m`，对应 `v0 ≈ 21.5~22.4 m/s`） |
| `yaw_offset / pitch_offset` | `configs/standard4.yaml` | `+1.5° / +0.7°` | `3.91 m` 静止靶摄像头叠加实拍正中 `4` 号中心 |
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

### 2.3 裁判系统（200 血）阶段实测记录

| 轮次 | 工况 | 关键参数 | SWD 发弹 | 裁判系统命中 | 备注 |
|---|---|---|---|---|---|
| 低速 20s | `w = +2.51 rad/s`, `2 Hz` | `fire_latency_s=0.020`, `v=22.0` | 19 | 9 (`47.4%`) | 摄像头实拍未中球偏左（滞后） |
| 高速 R1 (5s) | `w = -8.46 rad/s`, `10 Hz` | `p=0.68`, `acc=45`, `AMAX=3600`, `lat=0.020` | 27 | 12 (`44.4%`) | 停火滑行占比 ~28% + 延迟欠补 |
| 高速 R2 (5s) | `w = -8.46 rad/s`, `10 Hz` | `p=0.74`, `acc=55`, `AMAX=3600`, `lat=0.020` | 25 | 7 (`28.0%`) | `p=0.74` 切碎高速窗（毛刺 4→10） |
| 延迟对齐测试 | `w = -3.6 rad/s`, `10 Hz` | `p=0.65`, `lat=0.065 → 0.080`, `stop_amax=12000` | — | 零脱靶 | 仍略偏右，待下次继续标定 |

---

## 3. 下次上车继续收尾清单

1. **彻底查清 `fire_latency_s = 0.080` 下 `-3.5 rad/s` 仍略偏右的原因**：
   - 用**正转（`+3.5 rad/s`）与反转（`-3.5 rad/s`）各打一组**对照：
     - 若正转偏左、反转偏右 → 说明总延迟仍大于 `80 ms`（排查 `planner.cpp` `fire_latency_s_` `0.10 s` 上限、串口+视觉帧延迟，以及 12 Hz `gimbal_vel_filt_` 相位滞后）；
     - 若正转也偏右、反转也偏右 → 说明 `yaw_offset = +1.5°` 在实弹高速连发时略小，需微调 `yaw_offset`（如 `+1.8° ~ +2.0°`）。
2. **补齐剩余 Sim-to-Real 物理参数**：
   - 用尺子实测 `muzzle_z_offset`（炮管中心相对 pitch 轴高度差）填入 `configs/standard4.yaml`，并在近距（`~2 m`）与远距（`~4 m`）复核静止靶高低落点；
   - 运行 `real_gimbal_sysid` 标定四号步兵云台实际不超调峰值角加速度（替换当前保守 `max_yaw_acc: 55.0`），并将 `Q_yaw` 参照 `sim.yaml` 加入速度/加速度权重抑制高速换板 `START` 误差。
3. **高速小陀螺（`±8.5 rad/s`，`10 Hz`）裁判系统 200 血最终验收**，验收通过后清理 `app_shoot.c` 中的临时 `shoot_lat_probe` 诊断变量并整理提交两仓代码。
