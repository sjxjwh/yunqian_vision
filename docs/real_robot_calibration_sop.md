# 实车自瞄参数标定标准流程（SOP）

> 适用分支：`ballistic-closed-loop` 及后续合并分支（NUC / Orin NX 通用）。  
> **核心原则**：严格按**物理因果依赖链**从上游到下游逐级标定与冻结；**严禁用下游参数（如 `acc_tau_s`、`fire_prob_thresh`）掩盖上游未标定的外参、延迟或里程计误差**。

---

## 标定总览与依赖顺序

| 阶段 | 标定对象 | 核心产物/参数 | 通过判据（硬门控） |
|---|---|---|---|
| **Stage 0** | 安全基线与同步录包 | `SyncRecorder` 数据集（图像 + 500/1000 Hz IMU + 底盘里程计） | 零丢帧、时钟单调、云台限位安全 |
| **Stage 1** | 内参 + 手眼外参 + 炮口偏置 | `camera_matrix`、`R_camera2gimbal`、`t_camera2gimbal`、`muzzle_in_gimbal` | 重投影误差 `< 0.5 px`，多距离（2/3.5/5.5 m）静态瞄准零系统偏置 |
| **Stage 2** | 传感器与链路延迟 | `camera_latency_ms`、`base_age_ms`、`fire_latency_s` | 甩枪时重投影与 IMU 同步无相位滞后；`S2` 横向残差均值 `< 5 mm` |
| **Stage 3** | 底盘里程计 + 6 轴 IMU + `BaseMotionEstimator` | `jerk_psd`、`acc_tau_s`、`slip_detected` 阈值、姿态倾角误差 `σ_tilt` | 留出轨迹 2D `NEES/2 ∈ [0.8, 1.2]`、`95%` 覆盖率 `∈ [90%, 98%]` |
| **Stage 4** | 云台伺服动力学与四象限 T-N 包络 | `wn`、`zeta`、`tau_d`、`MotorTNConfig` (`J, tau_peak, omega_corner`) | `gimbal-sysid` 6 项质量门控全过，阶跃无超调震荡 |
| **Stage 5** | 弹道初速、空气阻力与 `AimCorrector` | `bullet_speed`、`air_k`、`yaw_offset / pitch_offset` | 静态 2/3.5/5.5 m + 横移跑打落点偏差 `< 0.2°` |
| **Stage 6** | 预测器与概率门控最终验收 | `spin_alpha_lookahead_gain`、`trans_tau_a`、`fire_prob_thresh(_far)` | `D_edge = 0%`，`mean(p_phys)` 与实测 `R_success` 偏差 `< 5%`，`NEES2/2 ≈ 1.0` |

---

## Stage 0：安全红线与同步录包准备

1. **安全启动**：实车调试默认使用 `./scripts/run_standard.sh --no-fire --web --sync-record=auto`，严禁在未确认云台限位与坐标系符号前开启实弹或电机闭环。
2. **相机帧率与曝光初始工作点**（基于三阶因果卡尔曼 DARE + 光学运动模糊 + Orin NX `T_inf ≈ 3.5 ms` 与 USB 3.0 带宽联合推导）：
   - **优化优先级**：① 压短曝光控制运动拖影（$\le 4.5\ \mathrm{px}$）→ ② 消灭排队延迟与时间戳偏移 → ③ 拉高满幅帧率至甜点区；
   - **满幅 `1440×1080`（Bayer8）**：推荐 **`180 ~ 205 FPS`**（默认 **`200 FPS`**，相对 USB 3.0 极限 `225 FPS` 留 10~20% 余量）；
   - **传感器硬件 ROI**：推荐 **`210 ~ 240 FPS`**（默认 **`220 FPS`**；切勿追求 `300 FPS`，在 `3.5 ms` 推理下会队列过载且理想 RMSE 边际收益仅 `2~3%`）；
   - **曝光时间**：常规 `1 rad/s` 取 **`2.0 ~ 2.5 ms`**，高速双旋 `1.5~2.0 rad/s` 取 **`1.2 ~ 1.7 ms`**（最优近似 $t_{\text{opt}}[\mathrm{ms}] \approx 2.49 / |\omega_{\text{img}}|$），暗光低速不超过 `3.5~4.0 ms`；
   - **最优区验收门槛**：有效观测率 $\eta = f_{\text{eff}} / f_{\text{cam}} > 98\%$、GPU 推理利用率 `< 85%`、曝光中点至消费端额外排队延迟 `P95 < 1 ms` / `P99 < 2 ms` 且无持续漂移；`SyncRecorder` 统计相机 `frame_dt` 须满足 **`P95 - P50 < 0.5 ms`**（200 FPS 下中位 `5.0 ms`，无周期性丢帧毛刺）；再提 `20~25%` 帧率后固定前瞻 RMSE 改善 `< 2~3%` 即进入饱和甜点区。
3. **数据齐备性检查**：
   - 确认下位机已按 [`docs/chassis_odometry_protocol.md`](chassis_odometry_protocol.md) 上报 `GimbalToVision`（含 `q`、`v_chassis_body`、`base_age_ms`、`slip_flag`、6 轴 IMU 比力）。
   - 录制 4 段基础包（每段 20~30 s，供离线 `SyncPlayer` 反复回放验证）：
     - `bag_static`：我静止，目标分别置于 `2.0 m / 3.5 m / 5.5 m` 静止；
     - `bag_pan`：手动平滑左右甩枪（`1~3 rad/s`）扫过静止装甲板（用于延迟与外参验证）；
     - `bag_strafe`：我方做 `0.3~0.5 Hz` 左右横移 + 急停变向 + 小陀螺自旋（用于 `BaseMotionEstimator` 独立验证）；
     - `bag_slope`：上下 RMUC 斜坡 + 坡顶/坡底过渡（验证斜坡 `2D` 轮速 + 法向软约束 `v_{B,z}≈0` 与 `σ_tilt`）。

---

## Stage 1：静态几何、内参与手眼外参

1. **相机内参**：棋盘格/标定板覆盖画面四角与中心，要求重投影均方根误差 `< 0.35 px`。
2. **手眼外参 `R_camera2gimbal` & `t_camera2gimbal`**：
   - 从 CAD 获取 `t_camera2gimbal` 与 `muzzle_in_gimbal` 初值（注意炮口前伸杆臂长度，高速甩枪时 $\boldsymbol{\omega}_G \times \mathbf{r}_{\text{muzzle}}$ 不可忽略）。
   - 用 `bag_static` 在 `2.0 m / 3.5 m / 5.5 m` 核查 PnP 测距偏差与水平/俯仰零点：若远近距离出现与距离成反比的固定偏置，优先修正 `t_camera2gimbal` / `muzzle_in_gimbal`，不要用角度 `offset` 硬凑。

---

## Stage 2：时间戳与全链路延迟标定

1. **视觉-IMU 延迟 `camera_latency_ms`**：
   - 回放 `bag_pan`，扫描 `camera_latency_ms`（步长 `1 ms`），最小化静止目标在世界系下重构位置的横向抖动标准差 `std(y_world)`。
   - 通过标准：左右甩枪 `2 rad/s` 时，目标世界系位置无明显“往返滞后环（滞回）”。
2. **底盘里程计年龄 `base_age_ms`**：
   - 核查 CAN `0x210` → 云台 MCU 打包 → USB CDC 的实测年龄分布（中位数、P95、抖动），确保 `BaseMotionEstimator` 使用的是**采样时刻戳**而非上位机接收时刻戳。
3. **发射延迟 `fire_latency_s`**：
   - 对比视觉发弹指令时间戳与下位机 `launch_count` / 拨弹轮光电反馈时间戳，并叠加摩擦轮加速/出膛机械时间（典型 `15~35 ms`）；在 `S2` 匀速小陀螺下核查横向落点均值 `mean(gt_y - pred_y)`，归零至 `< 5 mm`。

---

## Stage 3：底盘里程计、6 轴 IMU 与 `BaseMotionEstimator` 校准

> **严禁反向调参**：`jerk_psd` 与 `acc_tau_s` 必须通过**留出轨迹的前瞻位移残差**独立标定，绝不能为了提高远距放行率而把 `acc_tau_s` 人为压小。

1. **符号与尺度核验（`bag_strafe` + `bag_slope`）**：
   - 确认车体系 2D 轮速 `(vx_B, vy_B)` 与世界系速度方向一致；
   - 静止水平放置时核查 6 轴 IMU 比力读数是否为 `(0, 0, +9.80665)`（与 `update_acceleration_body` 约定一致）；
   - 验证急启/碰撞时下位机 `slip_detected` 标志能及时置位（触发观测方差放大 `slip_vel_var_scale`）。
2. **留出轨迹 NEES / 95% 覆盖率标定**：
   - 以高精度外置参考或高帧率平滑轨迹为真值，分别在 `T_b = 0.16 s`（中距）和 `T_b = 0.25 s`（远距）计算：
     - 2D 归一化位移 NEES：$\mathrm{NEES}_{2D}/2 = \frac{1}{2} e_{\Delta p}^\top P_{\Delta p}^{-1} e_{\Delta p}$（理想值 **`1.0`**）；
     - 95% 置信椭圆覆盖率：$P(e^\top P^{-1} e \le 5.991)$（理想值 **`95%`**）。
   - 先锁定 `jerk_psd`（纯轮速典型 `50~100`，融合 6 轴 IMU 后可下调），再按真实机动加速度自相关时间标定 `acc_tau_s`（实测 RMUC 变向典型 `0.10~0.20 s`）。
3. **斜坡复核（`bag_slope`）**：
   - 核查上/下坡及坡顶过渡时 `v_{B,z} ≈ 0` 软约束与姿态泄漏项 $v_{xy}^2 \sigma_{\text{tilt}}^2$ 不引起 `sigma_z` 异常膨胀或竖直位移漂移。

---

## Stage 4：云台伺服动力学与四象限 T-N 辨识

1. **电控端（1 kHz）**：使用 `gimbal-sysid` 工作流辨识云台转动惯量 `J` 与粘性阻尼 `B`，把阻尼与动力学前馈下沉电控闭环。
2. **上位机端**：运行 `real_gimbal_sysid` 获取闭环 `wn`、`zeta`、`tau_d`，填入 `configs/<robot>.yaml`。
3. **四象限 T-N 约束（`MotorTNConfig`）**：填入电机实测峰值力矩 `tau_peak`、拐点角速度 `omega_corner`、最大空载转速 `omega_max` 与有效母线电压比 `voltage_ratio`，确保底盘高速反旋时 MPC 不产生不可达加速度指令。

---

## Stage 5：弹道与动态 `AimCorrector` 闭环标定

1. **初速与阻力**：用测速仪实测当前摩擦轮平均初速 `bullet_speed` 与标准差；分别在 `2.5 m` 与 `5.5 m` 静靶实弹微调 `air_k` 与 `pitch_offset`，确保近远距俯仰同时命中中心。
2. **动基座 `AimCorrector` 验证**：
   - 先静止打靶验证静态 `yaw_offset / pitch_offset` 收敛（6 发内收敛，误差 `< 0.2°`）；
   - 再以 `1.5~2.0 m/s` 横移跑打静靶，核查 `AimCorrector` 梯形位移积分与 3D 耦合阻力未引入额外横向系统偏置。

---

## Stage 6：预测器与概率火控最终验收

1. **目标预测器核查**：
   - 匀速/变速小陀螺测试确认 `use_harmonic_predictor: true` 与 `spin_alpha_lookahead_gain`（仿真基准 `0.75`，若实车观测噪声大可回调至 `0.45~0.60`）不引起过冲；
   - 敌方横移测试确认 `use_trans_predictor: true`（`trans_tau_a: 0.15`）降低 `yaw_rms` 并提升有效吞吐量。
2. **三轴解耦与概率门控验收**：
   - 确认严格闭合：`D_edge = 0%`，`D_geo · D_conf ≡ fire_duty`；
   - 在 `3.5 m` 与 `5.5 m` 各统计 `>= 60` 发实弹或高质量回放样本，核查：
     - 概率校准：`|mean(p_phys) - R_success| <= 5%`；
     - 2D 残差一致性：`NEES2/2 ∈ [0.8, 1.2]`、`cov95 ∈ [90%, 98%]`；
   - **最后一步**才按比赛战术（爆发 DPS vs 远距省弹）微调 `fire_prob_thresh`（基准 `0.55`）与 `fire_prob_thresh_far`（基准 `0.58`）。
