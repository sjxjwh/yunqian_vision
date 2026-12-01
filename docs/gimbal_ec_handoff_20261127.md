# 三号步兵自瞄联调——电控端修改与参数交接文档（2026-11-27）

> **说明**：2026-11-27 视觉-电控实车自瞄联调中，在 `27-wheel-leg-wbc-gimbal` 上所做的改动均属于**临时验证补丁**，不作为正式代码合入。本文提取了本次联调中电控端实际生效的改动、确定下来的参数、IMU 姿态解算重构要求，以及后续性能优化方向，供直接合入正式代码。

---

## 1. 正式代码需合入的改动与参数

### 1.1 Yaw 轴 LQR 增益（已验证生效）

- **位置**：`application/gimbal/gimbal.c` → `gimbal_lqr_gain`
- **改动**：**仅将 Yaw 位置积分增益 `K_i` 从 `120.00f` 降至 `35.00f`**，其余全部保持不变。

| 轴 | 参数顺序 `[pos, vel, acc, integral]` | 原值 | **建议正式值** | 说明 |
|---|---|---|---|---|
| **Yaw** | `{K_pos, K_vel, K_acc, K_i}` | `{24.00f, 0.96f, 0.0f, 120.00f}` | **`{24.00f, 0.96f, 0.0f, 35.00f}`** | 减小 5~6 Hz 积分相位滞后，消除换板后 `+1.94° / -1.40°` 的 `6.25 Hz` 振铃 |
| **Pitch** | `{K_pos, K_vel, K_acc, K_i}` | `{20.00f, 0.82f, 0.0f, 85.00f}` | **`{20.00f, 0.82f, 0.0f, 85.00f}`** | 保持不变（实测跟踪 RMS 稳定在 `0.40° ~ 0.42°`） |

> **⚠️ 调参红线：当前结构下切勿拉高 Yaw `K_vel`（必须保持 `0.96f`）**
> 实测将 `K_vel` 提高至 `1.35f` / `1.60f` 会直接激起云台 **55 Hz 同步带柔性扭振自激异响**（`±6 Nm` 满力矩振荡）。在机械张紧并重新对齐陷波器之前，不要动 `K_vel`。

---

### 1.2 给视觉的 Yaw 反馈与误差基准：必须使用 IMU 世界系

- **问题根因**：
  - 电机编码器只能测“云台相对底盘”的角度，感知不到车体/底盘晃动。
  - 实测在底盘无力状态下，云台加减速反作用力矩会引起车体 `±0.8°` 晃动，导致 `IMU - Encoder` 存在 `RMS = 0.89°`（峰值 `1.83°`）的同相误差，视觉观测锯齿被拉歪至 `0.874°` 并触发 EKF 发散；实战中小陀螺、急启停和碰撞时该问题会更严重。
  - 切回 IMU 世界系后，观测锯齿线性度直接从 `0.874°` 降至 `0.339°`（最终精调至 `0.227°`），EKF 彻底零发散。
- **正式代码要求**（`application/gimbal/gimbal.c`）：
  1. **视觉上行状态 `VisionSetYawState(yaw_rad, yaw_vel)`** 以及 **`GimbalControl()` 中计算视觉误差 `yaw_err_rad` 的基准角**，均必须使用 **IMU 世界系航向角** 和 **绕世界 Z 轴（重力轴）的角速度**（左正右负，单位 `rad`、`rad/s`）。
     - *注：本次临时补丁中因 IMU 侧装未在解算前旋转，临时读了 `INS.Yaw` 和 `INS.Gyro[1]`；按第 2 节完成 IMU 重构后，应统一改为标准的 `INS.Yaw` 和 `INS.Gyro[Z]`。*
  2. **Pitch 轴**：当前继续保留电机编码器反馈与软限位（`[-20°, +30°]`，抬头为正，零点按现有标定）。
  3. **Yaw 机械软限位**（如整车需要）：仍基于电机编码器，与世界系视觉反馈解耦。

---

### 1.3 云台其他关键参数现状（暂保持不变）

以下参数在本次联调中验证稳定，**暂维持现状**（后续重做辨识时再统一更新）：

| 参数宏 / 配置 | 当前值 | 说明 |
|---|---|---|
| `GIMBAL_LQR_CONTROL_FREQ_HZ` | `500.0f` | 云台控制频率 500 Hz |
| `YAW_TORQUE_LIMIT` / `PITCH_TORQUE_LIMIT` | `6.0f` / `4.5f` N·m | 力矩限幅 |
| `GIMBAL_YAW_INERTIA_KGM2` | `0.0146f` kg·m² | Yaw 等效惯量前馈 |
| `GIMBAL_YAW_COULOMB_FF_NM` | `0.25f` N·m | Yaw 库仑摩擦前馈 |
| `GIMBAL_YAW_COULOMB_SMOOTH_RADPS` | `0.25f` rad/s | Yaw 摩擦平滑速度 |
| `GIMBAL_YAW_VISCOUS_FF_NM_PER_RADPS` | `0.042f` N·m/(rad/s) | Yaw 粘性阻尼前馈 |
| `GIMBAL_YAW_ACTUATOR_LEAD_S` | `0.010f` s | Yaw 执行器前馈超前（限幅 `2.00f` N·m） |
| `GIMBAL_PITCH_INERTIA_KGM2` | `0.0115f` kg·m² | Pitch 等效惯量前馈 |
| `GIMBAL_PITCH_COULOMB_FF_NM` / `VISCOUS` | `0.12f` / `0.098f` | Pitch 摩擦/粘性前馈 |
| `GIMBAL_PITCH_GRAVITY_M_CX_NM` / `M_CZ_NM` | `0.0f` / `0.0f` | Pitch 重力前馈（当前静平衡清零） |
| `GIMBAL_LESO_BANDWIDTH_RADPS` | `18.0f` rad/s | LESO 带宽（限幅 `2.0f` N·m） |
| `GIMBAL_POSITION_INTEGRAL_LIMIT_RAD_S` | `0.20f` rad·s | 位置积分限幅 |
| `GimbalYawNotchApply` | `f0 = 54 Hz, BW = 24 Hz, -20 dB` | Yaw 扭振陷波器（仅作用于 LQR 反馈通道） |

---

## 2. 重点重构：IMU 安装旋转必须在姿态解算之前完成

> **核心要求：禁止“先用芯片原始轴跑完 QEKF 姿态解算，再在解算结果上乘旋转矩阵 / 手动换轴取负”。**

### 2.1 为什么不能“解算完再过旋转矩阵”

1. **当前实测朝向导致 QEKF 处于奇异区**：
   - 实测静止加速度为 `INS.Accel = [-0.32, +9.77, -0.07] m/s²`，说明 IMU 侧装使芯片 `+Y` 轴竖直向上（重力在 `+Y` 而非 `+Z`）。
   - `IMU_QuaternionEKF_Update` 与 `InitQuaternion` 均假设输入已处于**`+Z` 朝上的标准机体系**，并按 `Z-Y-X` 提取欧拉角。
   - 若直接把侧装原始数据送进 QEKF：
     - 水平静止时欧拉角即处于 `±90°` 附近，极易触发**万向锁（Gimbal Lock）**与角度跳变；
     - 重力更新、卡方检验、角速度零偏收敛等内部逻辑与实际物理轴不一致；
     - 解算出的 `INS.q`、`INS.Pitch`、`INS.Roll`、`INS.Gyro[Z]` 全部错位，下游只能到处打补丁（如用 `-INS.Roll` 凑 Pitch、用 `INS.Gyro[1]` 凑 Yaw 角速度、视觉被迫开 `use_euler_q: true` 丢弃四元数 `q`）。

### 2.2 正确的正式实现方式

在 `modules/imu/ins_task.c` 中，把安装旋转放到**最前端（传感器原始数据 → 标准云台机体系）**：

1. **定义固定的安装旋转矩阵 $R_{\text{imu}\to\text{gimbal}}$**（将 BMI088 芯片系转换到标准云台右手系：**`+X` 朝前、`+Y` 朝左、`+Z` 朝上**）。
   - 按当前实测朝向（`+Y_imu` 朝上，`+X_imu` 朝前，`+Z_imu` 朝右），对应关系为：
     $$\begin{bmatrix} v_x \\ v_y \\ v_z \end{bmatrix}_{\text{gimbal}} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & -1 \\ 0 & 1 & 0 \end{bmatrix} \begin{bmatrix} v_x \\ v_y \\ v_z \end{bmatrix}_{\text{imu}}$$
     *(注：若后续机械再次改动板子朝向，只需修改这一个常矩阵，下游代码零改动；可直接用该矩阵或规范化调用 `IMU_Param_Correction`，但务必保证 `InitQuaternion()` 与 `INS_Task()` 使用同一变换。)*
2. **两处入口必须同步做前置旋转**：
   - **`InitQuaternion()` 中**：读取 `BMI088.Accel` 计算初始四元数**之前**，先将加速度矢量旋转到标准云台系；
   - **`INS_Task()` 中**：`BMI088_Read(&BMI088)` 之后、**`IMU_QuaternionEKF_Update()` 之前**，将 `INS.Gyro[3]` 和 `INS.Accel[3]` 旋转到标准云台系。
3. **清理下游换轴补丁**：
   - 旋转前置后，`INS.Yaw`、`INS.Pitch`、`INS.Roll`、`INS.q`、`INS.Gyro[0..2]` 天然全部处于标准云台右手系；
   - `VisionSetImuState` 直接传标准 `INS.q`、`INS.Yaw`、`INS.Gyro[Z]`（不再用 `Gyro[1]` 或 `-INS.Roll` 凑轴）。

### 2.3 上电验证标准（改完后务必自检）

- [ ] **水平静止**：变换后 `INS.Accel ≈ [0, 0, +9.81] m/s²`，`INS.Pitch ≈ 0°`，`INS.Roll ≈ 0°`；
- [ ] **水平左转云台**：`INS.Gyro[Z] > 0`，`INS.Yaw` 增大（左正右负）；
- [ ] **云台抬头**：`INS.Gyro[Y] < 0`（右手系绕左轴 `+Y`），串口上报给视觉的 `pitch` 增大（抬头为正）；
- [ ] **四元数一致性**：水平静止时 `INS.q ≈ [cos(yaw/2), 0, 0, sin(yaw/2)]`，通知视觉将 `configs/standard3.yaml` 中 `use_euler_q` 切回 `false` 后，即可直接用 `q`（支持大仰角与车体倾斜补偿）。

---

## 3. 临时调试补丁清单（正式代码不要合入 / 须设为 `0`）

以下两处仅用于本次桌面未走线、防底盘乱动的安全保护，**正式代码不要保留（或宏置 `0`）**：

| 文件 | 临时宏 | 临时作用 | 正式代码处理 |
|---|---|---|---|
| `application/gimbal/gimbal.c` | `GIMBAL_YAW_SOFT_LIMIT_ENABLE = 1` | 以开机首帧编码器位置为原点，对手动/视觉统一施加 Yaw `±30°` 软限位，并禁用扫频辨识 | 走线完成后改回 `0`（或移除） |
| `application/cmd/robot_cmd.c` | `CMD_FORCE_CHASSIS_ZERO_FORCE = 1` | 强制锁死底盘为 `CHASSIS_ZERO_FORCE`、`vx = wz = 0`、`ROBOT_STOP` | 整车联调时改回 `0`（或移除） |

---

## 4. 视觉侧当前对齐参数（供联调参考）

当前视觉（`configs/standard3.yaml`）已与上述电控参数完成闭环匹配，实测小陀螺（`4.46 rad/s` @ `2.2 m`）执行器跟踪误差 **`0.69°`**、线性段 **`0.50°`**、端到端滞后 **`+0.0 ms`**、Pitch 跟踪 **`0.42°`**：

- 串口协议：1000 Hz 上行，`yaw` 左正右负（IMU 世界系），`pitch` 抬头为正（`pitch_up_positive: true`），下发位置 + 速度/加速度前馈（`zero_vel_ff: false`）。
- 视觉延迟与规划：`camera_latency_ms: 4.0`、`high/low_speed_delay_time: 0.002`、`max_yaw_acc: 45.0`、`Q_yaw: [2.0e6, 0]`、`gimbal_yaw_wn: 0.0`、`gimbal_pitch_wn: 0.0`。
- 四元数模式：当前暂设 `use_euler_q: true`（由串口 `yaw + pitch` 构造）；**待第 2 节 IMU 重构完成后，请通知视觉改回 `use_euler_q: false` 并联调核验**。

---

## 5. 下一阶段提速优化建议（非阻塞，后续迭代）

目前云台 Yaw 物理加速度上限达 `226.5 rad/s²`，但视觉暂限幅在 `45.0 rad/s²`，主要受限于：① 闭环欠阻尼（`zeta = 0.538`）叠加 `55 Hz` 同步带柔性模态卡死 `K_vel` 上限；② 装机后实测等效前馈比 `ff_ratio = 0.740`（前馈偏低约 26%）。

后续如需释放 Yaw 加速度至 `80 ~ 120 rad/s²`，建议按以下顺序推进：
1. **机械侧**：适度提高 Yaw 同步带张紧力（消除急换向松边背隙，同时保证断电手转顺滑无卡滞），推高 `55 Hz` 扭振模态频率。
2. **重辨识前馈 & 更新陷波器**：用 `gimbal_id.c` 重扫多正弦 FRF，回归最新装机态的 `J`、`b`、`τ_c` 和 `ACTUATOR_LEAD_S` 将 `ff_ratio` 校准至 `≈ 1.0`；并**根据张紧后漂移的新谐振峰频率同步更新 `GimbalYawNotchApply` 陷波中心频率**（当前写死 `54 Hz`）。
3. **提阻尼再通知视觉放限幅**：陷波对齐后逐步提高 `K_vel` 使 Yaw 阻尼比达 `zeta = 0.75 ~ 0.90`（阶跃超调 `≤ 15%`），完成后通知视觉重跑一次 `real_gimbal_sysid` 并阶梯放开 `max_yaw_acc`。
