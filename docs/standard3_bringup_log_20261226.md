# 三号步兵（`standard3`）实车联调与弹道/发射延迟复盘记录（2026-12-26）

> 适用平台：Orin NX (`yq11@192.168.55.1`) + STM32F4 云台板（`27-wheel-leg-wbc-gimbal`）+ Hikrobot MV-CS016-10UC (`2bdf:0001`)  
> 关联配置：`configs/standard3.yaml`（本地与 Orin NX 已同步）

---

## 1. 终态生效参数

### 1.1 视觉 `configs/standard3.yaml`

| 参数 | 终值 | 说明 |
|---|---|---|
| `camera_matrix` | `[1842.970060, 0.0, 667.992169, 0.0, 1841.196709, 545.179238, 0.0, 0.0, 1.0]` | Stage 1 自动摆姿 `13×8` 棋盘格 20 姿态（2080 角点，`RMSE = 0.4856 px`） |
| `distort_coeffs` | `[-0.05070821, -0.00278745, -0.00162322, -0.00261598, 0.0]` | `CALIB_FIX_K3` |
| `R_camera2gimbal` | `[0.004262, -0.002828, 0.999987, -0.999836, 0.017588, 0.004311, -0.017600, -0.999841, -0.002753]` | `PARK` 手眼标定，旋转一致性 `mean = 0.209°`、`max = 0.407°` |
| `t_camera2gimbal` | `[-0.015, 0.0, 0.09336]` | 机械 CAD：相机在摩擦轮出口后约 `15 mm`、居中（`Δy=0`）、高 `93.36 mm` |
| `yaw_offset` / `pitch_offset` | `0.55°` / `0.60°` | 机械修整散布后 `@3.0 m` 静止靶残余零偏 |
| `high_speed_delay_time` / `low_speed_delay_time` | `0.000 s` / `0.000 s` | `planner.cpp` 按 `DT = 0.01 s` 量化（`0.008` 与 `0.014` 同为 `1` 步） |
| `fire_latency_s` | `0.026 s` | `10 Hz` 稳态连发下在 `0.020 s`（略滞后）与 `0.032 s`（略超前）间二分 |
| `camera_latency_ms` / `use_euler_q` | `4.0 ms` / `true` | 保持串口世界系 `yaw/pitch` 姿态 |
| `air_k` | `0.02043` | 17 mm 弹丸二次空气阻力系数 |
| `fire_thresh` / `fire_margin` / `max_fire_angle` | `0.0035` / `0.60` / `50°` | 兼顾命中率与连发窗口 |
| `max_yaw_acc` / `max_pitch_acc` | `120.0` / `150.0` | Stage 4 辨识能力 `301.3` / `208.9 rad/s²` |
| `gimbal_yaw_wn` / `gimbal_pitch_wn` | `0.0` / `0.0` | 前馈已开，避免叠加过冲 |

### 1.2 电控 `27-wheel-leg-wbc-gimbal`

| 文件 | 改动内容 |
|---|---|
| `modules/master_machine/master_process.{h,c}` | `VISION_DEFAULT_BULLET_SPEED_MPS` `24.0f → 18.7f → 17.7f`（对应实弹 `17.4–18.0 m/s`）；`GimbalToVision` 扩为 `59 B`（透传底盘 IMU 4 个 float） |
| `application/robot_def.h` | `SHOOT_TUNE_BURST_RATE_HZ = 10.0f`；`FRICTION_READY_EXIT_RATIO` `0.960f → 0.930f`；`LOADER_ACCEL_LIMIT_RPS2` `15.0f → 35.0f`；`LOADER_RETRACT_BULLETS` `0.5f → 0.25f`；`Shoot_Ctrl_Cmd_s` 新增 `loader_fire_armed` |
| `application/cmd/robot_cmd.c` | `knob_r` 三段式联锁；`shoot_stage == 2` 时置位 `loader_fire_armed = 1`；转发 `0x021` 底盘 IMU |
| `application/shoot/shoot.c` | `LOADER_STATE_FIRE_VEL` 入口补 `ShootEventLog(1U, ...)`；区分“真停火退弹”与“摩擦轮短暂掉速 / 自瞄换板间隙 `FIRE=0` 原地刹停（不倒转退弹）” |

---

## 2. 实测诊断与关键结论

### 2.1 已定位并修复的两个隐藏缺陷
1. **每发过弹误触发倒转退弹（电控）**：
   - 原 `FRICTION_READY_EXIT_RATIO = 0.960f`（`5155 rpm @ 5370`），而实弹过摩擦轮正常掉速 **`220–257 rpm`（最低 `5110–5150 rpm`）**，恰好低于阈值；
   - 结果每打一发都触发 `LOADER_STATE_RETRACT_POS`（倒转 `-0.25/0.5` 发），导致 `25` 发触发了 `35` 次 `START`、实际连发掉到 `3–4 Hz`、退弹末段堵转电流顶到 **`-8105`**；
   - 修复为 `0.930f` + `loader_fire_armed` 换板原地刹停后，4.0 s 空载追旋转靶（`400` 点 `@100 Hz`）**`400/400` 保持 `FIRE_VEL`、`retractCount = 0`**，出窗稳刹至 `0.00 rev/s`。
2. **视觉延时参数量化与稳态延迟错配（视觉）**：
   - `tasks/auto_aim/planner/planner.cpp:1322` 中 `delay_steps = round(active_delay_time_ / DT)`（`DT = 0.01 s`），因此 `0.008 s` 与 `0.014 s` 完全等价（同为 `1` 步）；
   - `10 Hz` 稳态连发时拨盘已持续运转，初填 `fire_latency_s = 0.050 s` 偏大导致提前放行偏右；调至 `0.026 s` 后命中显著改善。

### 2.2 摩擦轮与拨盘实测数据
- **1 Hz 29 发过弹统计**：掉速均值 **`240.3 ± 8.4 rpm`**（相对 std `3.5%`）；左右轮差 **`+5.8 ± 20.7 rpm`**（高度对称）。
- **200 Hz 双轮同步录波（7 发实弹）**：
  - `dt_onset = 0 ms`、`dt_min = 0 ms`（5 ms 分辨率内左右完全同步接触）；
  - 7/7 发最低点右轮均略深，`min_fl - min_fr` 均值 **`+16.3 rpm`**（范围 `+6 ~ +30 rpm`，约 `0.3%`）；
  - 单轮空载稳速：左轮 `5359–5384 rpm`（峰峰值 `25 rpm`），右轮 `5339–5410 rpm`（峰峰值 `71 rpm`）。
- **拨盘爬行死区验证（250 Hz `shoot_trace_log`）**：
  - `1.0 Hz`（`ref = 0.142 rev/s`，325 点）：实测 **`0.090 ± 0.038 rev/s`**（相对波动 **`42.2%`**，范围 `-0.001 ~ +0.177`）；
  - `10.0 Hz`（`ref = 1.428 rev/s`）：实测 **`~1.37 rev/s`**（`1.24 ~ 1.49`，相对波动 **`~4.5%`**），起步斜坡 `41 ms` + 跟踪滞后 `~16 ms`。
- **弹速波动影响核算（`@3.00 m`、`17.4–18.0 m/s`）**：
  - 飞行时间差 **`5.7 ms`**（`±2.9 ms`）；
  - 在 `w = 2.4 rad/s, r = 0.30 m` 慢转下横向误差仅 **`4.1 mm`**（竖直 `9.5 mm`），不是慢转时“既提前又滞后”的主因。

### 2.3 物理外参消除假零偏
- 填入机械 CAD **`t_camera2gimbal = [-0.015, 0.0, 0.09336]`** 后，`pitch_offset` 立刻从 **`2.00°` 降至 `0.0°–0.60°`**（理论 `atan(0.09336 / 3.00) = 1.78°`）；
- `yaw_offset` 在机械修整散布与对齐 `delay_time` 后从 **`1.85°` 降至 `0.55°`**。

---

## 3. 硬件踩坑记录
- Orin NX 上海康相机曾因 USB 口接触问题掉到 `Bus 001`（USB 2.0，帧率 `24.1 fps`），内核报 `error -110` / `error -71`；换到好口并重启后恢复 `Bus 002 (5000M)`、`150.0 fps`。
- 烧录后若 `hUsbDeviceFS.dev_state == 4 (USBD_STATE_SUSPENDED)` 且 `lsusb` 无 `0483:00ca`，为 USB-CDC 物理链路断开而非固件故障。

---

## 4. 下次复盘待办（提升实战命中率）
1. **同步录包 + 慢动作视频定量归因**：开启 `--sync-record=auto` 录 20–30 s 并用高速手机拍靶板，将每发空弹精确归因到：① 机械散布、② 换板边缘 `FIRE` 误放行、③ EKF 预测误差（尤其变速小陀螺）。
2. **多距离一致性复核**：在 `2.0 m` 与 `5.0–5.5 m` 复核 `t_camera2gimbal = [-0.015, 0.0, 0.09336]` + `pitch_offset = 0.60°` 是否全距离一致。
3. **拨盘相位与出弹确定性**：`10 Hz` 连续转拨盘仍有 `0–100 ms` 随机相位；评估“预测来板相位对齐”或更紧的 `fire_margin` / `fire_prob_thresh` 概率火控门控。
4. **云台动态跟踪裕度**：实测 `a_max = 301.3 rad/s²`，当前保守限幅 `max_yaw_acc = 120.0`；在录包确认无过冲后评估适度放宽。
