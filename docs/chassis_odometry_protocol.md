# 底盘里程计与 IMU 融合通信协议草案（CAN + USB CDC）

> 目标：在零破坏现有 `SP` 协议单包 `<= 64 B` 约束的前提下，为 `tools/base_motion_estimator.hpp`（`BaseMotionEstimate` 契约）定义实车可落地的「底盘 MCU → 云台板 CAN → 小电脑 USB CDC」最小字段布局与时钟对齐规范。

## 1. 分层解算职责（混合架构）

| 节点 | 频率 | 职责 | 关键延迟 |
|---|---|---|---|
| **底盘 MCU** | `1 kHz`（本地）/ `200~500 Hz`（上报） | 4 舵轮正运动学 `[vx_B, vy_B, ωz_kin]`、轮速一致性/转矩电流残差计算 `slip_detected` 标志 | `0 ms`（源头） |
| **云台 MCU** | `500~1000 Hz` | **统一单调时钟枢纽**：记录 `base_age_ms`（CAN 传输+等待年龄），将底盘状态与同拍云台四元数 `q`（及 IMU 去重力加速度）**原子打包**经 USB CDC 上报 | `~1~2.5 ms`（CAN） |
| **小电脑（Orin NX / NUC）** | `100 Hz` | 运行 `BaseMotionEstimator` 融合 `[v_W, a_W, P_va]`、可选残差修正网络、驱动 `Planner` 前瞻与 `AimCorrector` | `~1~2 ms`（USB 均值，偶发 `5~10 ms` 抖动） |

---

## 2. CAN 标准帧布局（底盘 MCU → 云台板，1 Mbps，8 B）

### 帧 ID：建议 `0x210`（周期 `2~5 ms` / `200~500 Hz`）

| 字节偏移 | 类型 | 字段 | 物理量 / 缩放 | 范围 |
|---:|---|---|---|---|
| `0..1` | `int16_t` | `vx_B_mms` | 车体系前向速度（`1 mm/s` / LSB） | `±32.767 m/s` |
| `2..3` | `int16_t` | `vy_B_mms` | 车体系左向速度（`1 mm/s` / LSB） | `±32.767 m/s` |
| `4..5` | `int16_t` | `wz_kin_mrads` | 运动学偏航角速度（`1 mrad/s` / LSB） | `±32.767 rad/s` |
| `6` | `uint8_t` | `sample_seq` | 底盘采样滚动序号（每次 +1，用于丢包/重复检测） | `0..255` |
| `7` | `uint8_t` | `flags` | `bit0: initialized`, `bit1: vel_valid`, `bit2: slip_detected`, `bit3: degraded` | — |

> **说明**：若底盘板额外配有独立 6 轴 IMU（建议避开云台高频震动），可增加可选帧 `0x211` 上报去重力加速度 `ax_B_mms2 / ay_B_mms2 / az_B_mms2`（各 `int16_t`，`1 mm/s²` / LSB，范围 `±32.767 m/s²`）与 `uint16_t sample_dt_us`。

---

## 3. USB CDC 扩展布局（云台板 → 小电脑，`GimbalToVision`）

当前 `io/gimbal/gimbal.hpp` 中 `GimbalToVision` 字节账本：
- 已有字段：`head[2](2) + mode(1) + q[4](16) + yaw(4) + yaw_vel(4) + pitch(4) + pitch_vel(4) + bullet_speed(4) + bullet_count(2) + crc16(2)` = **`43 bytes`**。
- 剩余单包可用空间：`64 - 43 = 21 bytes`。

### 建议在 `bullet_count` 与 `crc16` 之间追加（`+13 bytes`，总计 **`56 bytes <= 64 bytes`**，仍留 8 B 裕度）：

| 类型 | 字段 | 物理量 / 缩放 | 字节数 |
|---|---|---|---:|
| `int16_t` | `base_vx_mms` | 车体系/世界系约定 X 速度（`1 mm/s`） | 2 |
| `int16_t` | `base_vy_mms` | 车体系/世界系约定 Y 速度（`1 mm/s`） | 2 |
| `int16_t` | `base_ax_mms2` | 去重力 X 加速度（`1 mm/s²`） | 2 |
| `int16_t` | `base_ay_mms2` | 去重力 Y 加速度（`1 mm/s²`） | 2 |
| `int16_t` | `base_wz_mrads` | 底盘世界系偏航角速度（`1 mrad/s`） | 2 |
| `uint8_t` | `base_flags` | `bit0: init`, `bit1: vel_valid`, `bit2: acc_valid`, `bit3: slip`, `bit4: degraded` | 1 |
| `uint8_t` | `base_age_ms` | 底盘样本相对本包 `q` 的年龄（`0..255 ms`，小电脑据此回溯时间戳） | 1 |
| `uint8_t` | `fire_mode` | 火控战术档位（`0=Normal`, `1=ForceBurst`, `2=Eco`） | 1 |

> **兼容要求**：修改 `io/gimbal/gimbal.hpp` 时必须与电控仓 `betarobot_all_rudder_gimbal` 同步升级协议版本号或帧头校验，严禁单侧改结构长度。

---

## 4. 时钟对齐与仿真延迟测试开关

小电脑接收端在 `update_velocity / update_acceleration` 前统一计算有效采样时间戳：

```text
t_sample_ns = t_packet_ns - (base_age_ms * 1e6 + fixed_usb_delay_ns)
```

仿真器（`src/sim_standard.cpp`）已内置默认关闭的通信延迟模拟环境变量，用于定量评估 CAN + USB 链路延迟与抖动影响：

- `SIM_CHASSIS_DELAY_MS`：固定单向延迟（默认 `0.0`，建议实车典型值 `4.0`）
- `SIM_CHASSIS_JITTER_MS`：随机抖动标准差（默认 `0.0`，建议实车典型值 `1.0`）
- `SIM_CHASSIS_RATE_HZ`：CAN 采样保持频率（默认 `0` 不限频，典型值 `200`）
