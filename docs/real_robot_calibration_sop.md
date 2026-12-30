# 实车自瞄参数标定标准流程（SOP）

> 适用分支：`master`（已含 `SP_WITH_OPENVINO` 解耦、UVL `R` 参数化、IAE 水平衰减、Singer/OU 精确离散与各向异性 `Q_disp`；NUC / Orin NX 通用）。  
> **核心原则**：严格按**物理因果依赖链**从上游到下游逐级标定与冻结；**严禁用下游参数（如 `acc_tau_s`、`disp_q_normal_ratio`、`fire_prob_thresh`）掩盖上游未标定的外参、延迟或里程计误差**。  
> **当前比赛基线备注**：联盟赛暂定继续使用**老装甲板**，因此 `standard3.yaml` / `standard4.yaml` 保持默认 `small_armor_width: 0.135` / `big_armor_width: 0.230` / `lightbar_length: 0.056`（上车仅用卡尺复核实际灯条中心距；切新装甲板时再单独实测）；`configs/sim.yaml` 专属参数（如 `0.13035 / 0.05557`、`disp_q_normal_ratio: 0.15`、`air_k: 0.0098`）**不得直接覆盖实车 YAML**。

---

## 标定总览与依赖顺序

| 阶段 | 标定对象 | 核心产物/参数 | 通过判据（硬门控） |
|---|---|---|---|
| **Stage 0** | 平台构建、安全基线与同步录包 | Orin NX `-DWITH_OPENVINO=OFF` + `SyncRecorder` 数据集 | 零 `libopenvino` 依赖、零丢帧、时钟单调、云台限位安全 |
| **Stage 1** | 内参 + 手眼外参 + 装甲灯条 3D 几何 | `camera_matrix`、`R/t_camera2gimbal`、`muzzle_in_gimbal`、`small/big_armor_width`、`lightbar_length` | 重投影误差 `< 0.5 px`，多距离（2/3.5/5.5 m）深度相对偏差 `≤ 1%` |
| **Stage 2** | 传感器与链路延迟 | `camera_latency_ms`、`base_age_ms`、`fire_latency_s` | 甩枪时重投影与 IMU 同步无相位滞后；`S2` 横向残差均值 `< 5 mm` |
| **Stage 2.5** | EKF 观测噪声 `R` 与 IAE 衰减 | `ekf_measurement_noise`（先 `A` 后 `B_fix`）、`variance_scale: 1.0`、`iae_tau_down_xy/w` | 平均归一化 `NIS ∈ [0.8, 1.2]`，白化创新 `std ∈ [0.85, 1.15]`，`LLT` 异常 0 次 |
| **Stage 3** | 底盘里程计 + 6 轴 IMU + Singer/OU + 各向异性 `Q_disp` | `acc_tau_s`、`jerk_psd`、`disp_q_normal_ratio`（按舵轮/全向轮/轮腿分级） | 留出轨迹 2D `NEES/2 ∈ [0.8, 1.2]`、`95%` 覆盖率 `∈ [90%, 98%]` |
| **Stage 4** | 云台伺服动力学与四象限 T-N 包络 | `wn`、`zeta`、`tau_d`、`MotorTNConfig` (`J, tau_peak, omega_corner`) | `gimbal-sysid` 6 项质量门控全过，阶跃无超调震荡 |
| **Stage 5** | 弹道初速、空气阻力与 `AimCorrector` | `bullet_speed`、`air_k`（实车 17mm 候选 `0.02043`）、`yaw/pitch_offset` | 静态 2/3.5/5.5 m + 横移跑打落点偏差 `< 0.2°` |
| **Stage 6** | 预测器与概率门控最终验收 | `spin_alpha_lookahead_gain`、`trans_tau_a`、`fire_prob_thresh(_far)` | `D_edge = 0%`，`mean(p_phys)` 与实测 `R_success` 偏差 `< 5%`，`NEES2/2 ≈ 1.0` |

### 参数语义与单位硬核对表（迁移前必查）

| 参数 | 语义与单位 | 严禁混淆 |
|---|---|---|
| `variance_scale` | **乘方差**（非标准差），新配置统一 `1.0` | 不可与旧 `0.5*` 折半语义混用 |
| `disp_q_normal_ratio` | **法向/切向方差比**（`0.15` 对应标准差比 `38.7%`） | 不是标准差比；轮腿严禁直接照搬 `0.15` |
| `jerk_psd` | 连续白噪声 **PSD**（`m²/s⁵`），满足 $\sigma_{a,\infty}^2 = q_j \tau / 2$ | 不是离散单步方差 |
| `acc_tau_s` | Singer/OU 连续相关时间（`s`），`<=0` 退化无阻尼白 jerk | 单独改 `τ` 而不重算 `q_j` 会改变稳态加速度方差 |
| `iae_tau_down_xy/w` | IAE 指数下降时间常数（`s`），约 $3\tau$ 恢复 95% | 不是 ms |
| `small/big_armor_width`、`lightbar_length` | **被观测关键点物理中心距**（`m`） | 不是塑料外壳外廓尺寸 |

---

## Stage 0：平台构建、安全红线与同步录包准备

1. **Orin NX 构建切换**：
   - Orin NX 建议使用 `cmake -DWITH_OPENVINO=OFF` 构建纯 CUDA + TensorRT 版本（`.engine` 须在目标平台生成），NUC 保持 OpenVINO 默认基线；
   - 切换后端时**不要同时改动几何与 EKF 参数**，先用同一批图像核对关键点输出差异（中位数 `< 0.5 px`、P95 `< 1.5 px`、无 NaN）。
2. **安全启动**：实车调试默认使用 `./scripts/run_standard.sh --no-fire --web --sync-record=auto`，严禁在未确认云台限位与坐标系符号前开启实弹或电机闭环。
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
   - 用 `bag_static` 在 `2.0 m / 3.5 m / 5.5 m` 核查 PnP 测距偏差与水平/俯仰零点：若远近距离出现与距离成反比的固定偏置，优先修正 `t_camera2gimbal` / `muzzle_in_gimbal`，不要用角度 `offset` 硬凑；
3. **装甲板灯条 3D 中心距复核（`small/big_armor_width`、`lightbar_length`）**：
   - 联盟赛沿用老装甲板，先保持默认 `0.135 / 0.230 / 0.056 m`，上车用卡尺量**灯条中心距**（非塑料外壳外廓）复核；若出现线性比例深度偏置 $\hat Z / Z - 1 \approx W_{\text{model}} / W_{\text{true}} - 1$，再写入对应实车 YAML；后续切换新装甲板时须重新实测关键点物理间距。

---

## Stage 2：时间戳与全链路延迟标定

1. **视觉-IMU 延迟 `camera_latency_ms`**：
   - 回放 `bag_pan`，扫描 `camera_latency_ms`（步长 `1 ms`），最小化静止目标在世界系下重构位置的横向抖动标准差 `std(y_world)`。
   - 通过标准：左右甩枪 `2 rad/s` 时，目标世界系位置无明显“往返滞后环（滞回）”。
2. **底盘里程计年龄 `base_age_ms`**：
   - 核查 CAN `0x210` → 云台 MCU 打包 → USB CDC 的实测年龄分布（中位数、P95、抖动），确保 `BaseMotionEstimator` 使用的是**采样时刻戳**而非上位机接收时刻戳。
3. **发射延迟 `fire_latency_s`**：
   - 对比视觉发弹指令时间戳与下位机 `launch_count` / 拨弹轮光电反馈时间戳，并叠加摩擦轮加速/出膛机械时间（典型 `15~35 ms`）；在 `S2` 匀速小陀螺下核查横向落点均值 `mean(gt_y - pred_y)`，归零至 `< 5 mm`。
   - **全队 17 mm 发射系统（平台 A: 2006/7 齿、平台 B: 3508/12 齿；不含重装 42 mm）完整交付验收与 `V1~V10` 标定流程**见 [`launcher_delivery_spec.md`](launcher_delivery_spec.md)。

---

## Stage 2.5：EKF 观测噪声 `R` 与 IAE 时间常数迁移

> 必须在 **Stage 1（含灯条中心距卡尺复核）** 与 **Stage 2（延迟）** 通过后执行；**观测噪声 Profile 与 IAE 时间常数严禁同时修改**。

1. **UVL 观测噪声 `ekf_measurement_noise`**（保持 `variance_scale: 1.0`）：
   - 起步先启用保守 **Profile `A`**（`variance_scale: 1.0`），使用 `ekf_consistency_audit` 离线回放检查：平均归一化 `NIS ∈ [0.8, 1.2]`、白化创新 `std ∈ [0.85, 1.15]`、`|mean| < 0.2`、`LLT/LDLT` 异常 `0` 次（同时统计门控前与门控后创新）。
   - Profile `A` 通过后，再用同一批录包 A/B 对比候选 **`B_fix`（`variance_scale: 1.0`）**；若实车模糊/抖动导致门控误拒或发散，立即回退 Profile `A` 或原实车基线。
2. **IAE 水平下降时间常数 `iae_tau_down_xy` / `iae_tau_down_w`**（固定 Profile 后逐档验证）：
   - 阶梯推进：**`0.16 / 0.32 s`**（保守过渡）→ **`0.12 / 0.24 s`**（中间档）→ **`0.08 / 0.16 s`**（仿真候选档）；
   - 验收判据：机动结束后创新尺度稳定恢复，静止段无持续抖动、无周期性 NIS 反弹、不增加发散/误关联；失败则回退上一档。

---

## Stage 3：底盘里程计、6 轴 IMU、Singer/OU 与各向异性 `Q_disp` 校准

> **严禁反向调参**：`jerk_psd`、`acc_tau_s` 与 `disp_q_normal_ratio` 必须通过**留出轨迹的前瞻位移残差**独立标定，绝不能为了提高远距放行率而压小。  
> **联合约束**：按 $(\tau, \sigma_{a,\infty})$ 思考并用 $q_j = 2 \sigma_{a,\infty}^2 / \tau$ 换算 `jerk_psd`，避免单独改 `acc_tau_s` 时意外改变稳态加速度方差。

1. **符号与尺度核验（`bag_strafe` + `bag_slope`）**：
   - 确认车体系 2D 轮速 `(vx_B, vy_B)` 与世界系速度方向一致，且底盘 `q_WB`（非云台姿态）正确透传至 `BaseMotionEstimator`；
   - 静止水平放置时核查 6 轴 IMU 比力读数是否为 `(0, 0, +9.80665)`（与 `update_acceleration_body` 约定一致）；
   - 验证急启/碰撞时下位机 `slip_detected` 标志能及时置位（触发观测方差放大 `slip_vel_var_scale`）。
2. **三类底盘差异化候选初值**（首次旁路回放先设 `disp_q_normal_ratio: 1.0`）：

| 底盘类型 | `acc_tau_s` (s) | `jerk_psd` (m²/s⁵) | 候选 `disp_q_normal_ratio` | 搜索区间（`τ` / `q_j` / `α`） | 关键核查点 |
|---|---:|---:|---:|---|---|
| **舵轮** | `0.180` | `50` | `0.25` | `0.12~0.30` / `25~100` / `0.15~0.50` | 转向过渡轮速残差、坡道法向误差 |
| **全向轮** | `0.120` | `75` | `0.35` | `0.08~0.22` / `40~160` / `0.20~0.65` | 滚子高频振动勿当机动 jerk、横纵打滑差异 |
| **轮腿** | `0.100` | `125` | `0.80`（首轮 **`1.0`**） | `0.06~0.25` / `50~250` / `0.50~1.00` | 主动俯仰/悬挂伸缩导致 $n_W \neq n_{\text{ground}}$，**严禁直接照搬 `0.15`** |

3. **各向异性 `disp_q_normal_ratio` 逐档迁移**：
   - 固定通过验证的 `acc_tau_s`/`jerk_psd` 后，按 **`1.00 → 0.70 → 0.50 → 0.30 → 0.20 → 0.15`** 渐进测试（并非所有底盘都要走到 `0.15`）；
   - 验收：法向归一化残差与切向量级一致、斜坡及坡顶过渡无异常低置信或发散；若姿态失效或坡道异常，立即回退 `1.0`。
4. **留出轨迹 NEES / 95% 覆盖率标定**：
   - 以高精度外置参考或高帧率平滑轨迹为真值，分别在 `T_b = 0.16 s`（中距）和 `T_b = 0.25 s`（远距）计算：
     - 2D 归一化位移 NEES：$\mathrm{NEES}_{2D}/2 = \frac{1}{2} e_{\Delta p}^\top P_{\Delta p}^{-1} e_{\Delta p}$（理想值 **`1.0`**）；
     - 95% 置信椭圆覆盖率：$P(e^\top P^{-1} e \le 5.991)$（理想值 **`95%`**）。
5. **斜坡复核（`bag_slope`）**：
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
3. **冻结观测项（实车回放后再决定是否立项）**：
   - **`body_blocked` / 换板重尾**：不通过全局放大 `sig_y` 掩盖；回放时区分“全样本 / 非重尾主分布 / 换板事件 / 遮挡真值一致率”独立统计；
   - **`recon_y - pred_y ~ target_w` 小正斜率**（仿真 `+10~+17 mm/(rad/s)`，已排除自身自旋一阶耦合）：暂不加入经验相位补偿，待实车同步回放复现后再定位。

---

## 视觉小电脑 + EmberProbe 双端联合标定工作流（台架阶段主流程）

> 适用场景：开发机同时连上**视觉小电脑（Orin NX SSH / 串口）**与**云台 MCU 下载器（EmberProbe）**时，将 Stage 0 / 1 / 2 / 4 的采样、延迟对齐、动力学辨识与辅助排查尽可能自动化；人工主要负责**举标定板 + 当安全员**。

### 1. 联合采集与自动化分工矩阵

| 阶段 | 自动化方式 | 视觉小电脑侧 | EmberProbe（MCU 侧）联合获取 | 仍需人工 |
|---|---|---|---|---|
| **Stage 0** 安全基线 / IMU | 半自动 | 串口压测、`calib_imu_health.py`、`frame_dt` 门控 | 静止采 `INS.Accel[0..2]` / `INS.Gyro[0..2]` 核查安装朝向与零偏；烧录前核查模式/力矩/速度 | 确认软限位、遥控器切无力 |
| **Stage 1** 内参 + 手眼外参 | 半自动 | 串口发多组 yaw/pitch 安全姿态并抓**无损 PNG** + 四元数，拟合 `camera_matrix` / `distort_coeffs` / `R_camera2gimbal` / `t_camera2gimbal` | 并行采原始电机编码器角与四元数，交叉核验 `use_euler_q` / `R_gimbal2imu` 与慢摆斜率 | 举标定板并按需挪到画面四角；卡尺量灯条中心距与 CAD 查 `muzzle_in_gimbal` |
| **Stage 2** 全链路延迟 | 高度自动 | 并行记录视觉帧时间戳与重构目标角 | 采 IMU/编码器角算 **`camera_latency_ms`**；采 CAN 接收/打包时刻算 **`base_age_ms`**；采拨弹轮/`launch_count` 算 **`fire_latency_s`** 前半段 | 仅实弹复核出膛飞行时间 |
| **Stage 2.5** EKF 噪声 `R` / IAE | 全自动（离线） | `ekf_consistency_audit` + `calib_armor_and_noise.py noise` | — | 确认是否写入 YAML |
| **Stage 3** 底盘里程计 / `Q_disp` | 半自动 | `SyncRecorder` 录包 + NEES 离线评估 | 台架/慢速先验证底盘 6 轴 IMU、轮速原始值、`slip_flag` | 动态开车录 `bag_strafe` / `bag_slope` |
| **Stage 4** 云台动力学 / 同步带 / T-N | 高度自动 | `real_gimbal_sysid` + `fit_gimbal_tf.py` | 高频采 **IMU vs 电机编码器**（喂 `calib_belt_flex.py` 辨识 `f_r`/`zeta`/回差）、采**力矩/电流/转速/`v_bus`**（辨识 `MotorTNConfig`）、监控 `>30 Hz` 扭振与 5–7 Hz 振铃 | 启动前确认无遮挡、摩擦轮关闭、软限位安全 |
| **Stage 5** 弹道 / `AimCorrector` | 半自动 | `fit_static_ballistic.py` 解耦拟合 | 同步采摩擦轮实时转速、拨弹电流/光电、裁判系统弹速，区分弹速波动与模型偏置 | 测速、摆靶、安全实弹打靶录入落点 |

### 2. ChArUco 自动摆姿抓拍规范（内参 + 手眼联标）
- **三号步兵标定板规格**：ChArUco **`14×9` 方格（`13×8` 内角点，`DICT_5X5`）**，方格边长 **`20 mm`（`0.020 m`，整板有效区 `280×180 mm`）**。
- **采集方式**：
  1. 人工将平整标定板举在相机正前方合适距离（占画面约 1/3～1/2）；
  2. 由视觉小电脑串口在软限位内以 `--no-fire` 安全模式控制云台逐点摆姿（如 Yaw `±20°`、Pitch `-12°~+15°`），停稳 `0.5~1.0 s` 后自动检测角点并保存**无损 PNG** + 对应云台姿态四元数（中间按需请操作员平移标定板以覆盖画面四角）；
  3. 一次采集同时输出内参（重投影 `< 0.5 px`，`CALIB_FIX_K3`）与手眼外参 `R/t_camera2gimbal`；若使用仓库 `calibration/calibrate_camera.cpp`，注意其默认为旧 `10×7` 圆点板 + 手动按键流程，ChArUco 优先走 Python 流程（复用 `tools/eval_sim_camera_charuco.py` 检测逻辑）。

### 3. EmberProbe 安全门控与会话路由
- **桥接路由**：VS Code 中需打开对应电控仓库并启用 EmberProbe Agent 访问；视觉会话如未命中桥接，按需切换工作目录以匹配目标电控仓库。
- **烧录/暂停硬门控**（严禁跳过）：① 先停视觉控制输出（`pkill -x standard_mpc`）→ ② 请操作员将遥控器切至无力/失能状态 → ③ 调用 `emberprobe.variables_read` 确认力矩为 `0` 且角速度接近 `0` → ④ 方可执行 `flash_program` 或暂停调试；烧录复位后等待 `/dev/ttyACM0` 重新枚举再启动上位机。
- **禁令**：绕过 EmberProbe 自行调用裸 `openocd` / `gdb`；在 `AUTO_AIM` 运动中或力矩非零时热烧录。

---

## 附录：三号步兵（`standard3-orin`）实车调试交接卡

> **当前基线**：分支 `standard3-orin`（已 fast-forward 合并 `master`，含 `SP_WITH_OPENVINO`、UVL `R` / IAE 参数化、Singer/OU 精确离散、各向异性 `Q_disp` 及全套零依赖标定脚本）。`configs/standard3.yaml` **尚未改动**，待实车采样拟合后写入。

### 1. 硬件构型与 CAD 初值（来源：`~/桌面/rm2027/RL_WheelLeg/12/总装_urdf_export/robot.urdf`）
- **底盘**：轮腿（`hip / knee / wheel` + 气弹簧）；**联盟赛暂用老装甲板**，默认 `small_armor_width: 0.135` / `big_armor_width: 0.230` / `lightbar_length: 0.056 m`（上车卡尺复核灯条中心距）。
- **云台传动**：Yaw 为**张紧同步带**；Pitch 为**精确平行四杆连杆**（理想传动比 **1:1**，`yaw_link → pitch_joint = (0, 0, 0.152 m)`）。
- **CAD 等效惯量初值**：`J_yaw ≈ 0.0097 kg·m²`（`yaw_link` 0.876 kg + `pitch_link` 1.127 kg 移轴合计）、`J_pitch ≈ 0.0075 kg·m²`。
- **缺失项**：URDF 不含 `camera_link` / `muzzle_link`，相机外参 `t_camera2gimbal` 与 `muzzle_z_offset` 需实测/CAD 补填。

### 2. 初始趴地调试分工（轮腿趴地、导轮接地）
- **趴地可直接定下来的项**：
  1. `tools/calib_imu_health.py`：IMU 零偏/白噪声/漂移率/重力/`use_euler_q` 判定/`frame_dt` 门控（`P95 - P50 < 0.5 ms`）；
  2. `tools/calib_belt_flex.py`：Yaw 同步带柔性谐振峰 $f_r$ / 阻尼 $\zeta$、Pitch 平行四杆回差；
  3. `real_gimbal_sysid` + `tools/fit_gimbal_tf.py`：`wn / zeta / tau_d` 与有效角加速度上限（若导轮受反作用力矩轻微滑移，优先用零直流 `yaw_prbs` 或减小扫频幅值）；
  4. **底盘独立 IMU 利用**：三号步兵底盘也装有 IMU，做 `calib_belt_flex.py` / `real_gimbal_sysid` 时可同步记录底盘 IMU 角速度 $\omega_{\text{chassis}}$，计算相对角速度 $\omega_{\text{gimbal,rel}} = \omega_{\text{gimbal,imu}} - R_{GB}\,\omega_{\text{chassis,imu}}$ 彻底扣除趴地反作用晃动，同时也可在站立运行阶段直接作为 `BaseMotionEstimator` 的 6 轴 IMU 输入。
- **站立跑车后必须补复核的项**：
  1. `disp_q_normal_ratio` 站起后先保持 **`1.0`**（辨识后再酌情放至 `0.80`，**严禁直接抄仿真 `0.15`**）；
  2. `BaseMotionEstimator`（`acc_tau_s` / `jerk_psd`）须在站立横移 + 升降/坡道录包（`bag_strafe` + `bag_slope`）上重验 NEES。

### 3. 下次重开对话直接可用的命令
```bash
# 查看完整清单与安全命令
./scripts/calib_standard3.sh --mode checklist

# 本地/Orin NX 自测 3 个标定脚本
./scripts/calib_standard3.sh --mode self-test

# Orin NX 纯 CUDA + TensorRT 编译（免装 OpenVINO）
cmake -B build -DWITH_OPENVINO=OFF && cmake --build build -j
```
- 相关工具：`tools/calib_belt_flex.py`、`tools/calib_imu_health.py`、`tools/calib_armor_and_noise.py`、`scripts/calib_standard3.sh`。
- 采完 CSV 后直接发给下一次对话做拟合，按输出逐项更新 `configs/standard3.yaml`（**一次只改一个参数族**）。

---

## 附录 B：发弹延迟抖动与冷热双态拨盘辨识步骤

> 配套代码：`io/sim/sim_delay_model.hpp`、`tasks/auto_aim/planner/fire_latency_supervisor.hpp`、`tasks/auto_aim/planner/delay_rect_prob.hpp`（`use_correlated_fire_prob` 默认开启；均匀相位/重尾尖峰默认关闭）、`tasks/auto_aim/planner/fire_dp_scheduler.hpp`（`fire_dp_horizon_steps` 默认 `0` 关闭，待实测校准后开启）。

### 1. 必采字段（保存到仓库外或 `records/`，勿随清理丢失）
至少记录 **100+ 次** 触发样本（**上升沿 `0→1` 前**必须先记录 `pre_idle_ms`，再清零）：

| 字段 | 说明 |
|---|---|
| `t_cmd_tx_us` | 视觉侧实际发出 `fire_advice` 上升/下降沿的时间戳 |
| `t_mcu_rx_us` | 电控收到并真正应用该边沿的时间戳（分离通信延迟 `cmd_delay / cmd_jitter`） |
| `t_launch_us` | 实际出膛时刻（500 Hz 摩擦轮掉速探针 / 光电门 / 高速视频） |
| `pre_idle_ms` | 该次 `0→1` 上升沿**之前**的连续停火时长 |
| `edge_type` | `1` = 上升沿（`start`），`0` = 下降沿（`stop`） |

### 2. 分档激发与辨识步骤
1. **扫停火时长 `pre_idle_ms`**（覆盖冷热分界）：
   `{0, 10, 20, 40, 60, 80, 100, 110, 120, 130, 150, 200, 300, 500} ms`，每档建议 ≥ 10 次重复。
2. **先拆均值偏差，再拆残差分布**：
   - 分别统计每档 `delay = t_launch - t_mcu_rx` 的 `mean / median / std / P95 / P99 / max`；
   - **区分冷/热双态**：若在 `T_idle`（如 `120 ms`）附近明显跳变，取热态均值作 `fire_latency_s`、冷态均值作 `fire_cold_latency_s`、跳变点作 `fire_cold_idle_s`；若呈连续平滑过渡，再考虑一阶指数拟合。
3. **检查是否含拨盘均匀相位与重尾尖峰**：
   - 画残差直方图与 `delay mod T_tooth`（如 `10 Hz` 对应 `100 ms`）：
     - 若接近平坦矩形 → 确认 `fire_latency_s` 是否**已经包含**相位等待均值 `T_tooth/2`（**严禁重复叠加**），再填入 `fire_delay_uniform_s = T_tooth`；
     - 若存在明显离散高延迟尾部 → 记录发生率 `p` 与附加均值 `Delta_s`，填入 `fire_delay_spike_prob` / `fire_delay_spike_s`；
     - 检查 lag-1 及 `10` 拍倍数自相关，排除 100 Hz 视觉与 10 Hz 拨盘整数比混叠。
4. **独立测通信与停火延迟**：
   - 通信链路：`t_mcu_rx - t_cmd_tx` 的均值/标准差 → 仅用于仿真 `SIM_CMD_DELAY_MS` / `SIM_CMD_JITTER_MS`；
   - 停火延迟：下降沿 `1→0` 到实际停转 → `SIM_FIRE_STOP_DELAY_MS`（不要假设等于起转延迟）。
5. **隔离机械非线性误差**：
   - 在仿真 `sim_delay_model` 中填入辨识出的同分布参数复测命中率；若真机掉点仍远大于仿真，则剩余差距主要来自**机械背隙、摩擦死区或结构共振**，而非时间抖动。

### 3. 回写配置示例（`configs/<robot>.yaml`）
```yaml
# 实机启用前先用 --sync-record 与探针原始 CSV 复核
fire_latency_s: 0.026          # 热态持续连发均值 (s)
fire_delay_jitter_s: 0.010     # 高斯残差标准差 (s)
fire_cold_latency_s: 0.080     # 冷启动首弹均值 (s)；设为 -1 关闭三态锁存
fire_cold_idle_s: 0.120        # 冷/热判定停火阈值 (s)
fire_cold_abort_lock_s: 0.020  # 仅冷启动中止时的防抖关断锁 (s)
fire_delay_uniform_s: 0.0      # 仅当确认存在未计入的均匀相位宽度时启用 (s)
fire_delay_spike_prob: 0.0     # 重尾尖峰概率 [0, 1)
fire_delay_spike_s: 0.0        # 重尾尖峰附加延迟 (s)
```
