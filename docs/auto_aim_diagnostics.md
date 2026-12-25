# 自瞄全链路三轴解耦诊断与量化排查框架

> 基于 `math-reasoner` 评审意见结合本仓模块结构整理，用于**仿真验收**与**实车联调**时精准定位瓶颈，避免将「门控过度保守」误判为「云台跟不上」，或将「跟踪滞后」误判为「预测模型不准」。

---

## 1. 核心公式：从单一结果指标拆解为 4 个串联/正交量

定义每拍控制周期的四个事件：
- **$V$（观测有效）**：目标成功跟踪、无长丢帧/解算异常（`control == true`）
- **$G$（几何可达）**：不看概率门控/协方差，实际炮口姿态落入参考轨迹允许的几何容差内（如 `|yaw_err|`, `|pitch_err|` 折算到靶面 ≤ 板半宽）
- **$C$（概率放行）**：预测命中概率通过门控阈值（`p_hit >= eff_thresh`）
- **$F = V \cap G \cap C$（实际开火）**，$S$（真实命中）

则有效开火占空比与命中率分解为（严格代数闭合）：

```text
fire_duty   = D_geo · D_conf + D_edge
D_eff       = P(V) · fire_duty
  where:
    P(V)    = 跟踪有效率             -> 归因：YOLO / Solver / Tracker
    D_geo   = N(G ∩ V) / N(V)        -> 归因：Planner MPC / 云台电机 / 延迟对齐（严格板内 |y_norm|<=1 && |z_norm|<=1）
    D_conf  = N(F ∩ G ∩ V) / N(G∩V)  -> 归因：EKF 协方差 / BaseMotion / 门控阈值
    D_edge  = N(F ∩ ¬G ∩ V) / N(V)   -> 归因：边缘滞回/保持放行（目标值恒为 0%）
R_success   = P(S | F)               -> 归因：预测均值 / 弹道 / 概率校准（F=0 时记 N/A，不记 0%）
J_throughput = fire_duty · R_success -> 综合有效吞吐量
```

---

## 2. 诊断矩阵与本仓排查入口

| `P(V)` | `D_geo` | `D_conf` | `R_success` | 首要根因判断 | 本仓优先排查模块 |
|---|---|---|---|---|---|
| **低** | — | — | — | 检测/匹配/失锁 | `tasks/auto_aim/yolo`、`solver`、`tracker`、`focus_roi` |
| 高 | **低** | 高 | — | 云台跟不上或轨迹不可达 | `planner` MPC 权重、`yaw_motor_tn`、云台 PID/前馈、`high_speed_delay_time` |
| 高 | **高** | **低** | — | 协方差过度膨胀或远距阈值过紧（如 `S7` 5.9 m `T⁵` 爆炸哑火） | `BaseMotionEstimator` (`jerk_psd`/`acc_tau_s`)、`fire_prob_thresh_far`、`P_phys` 斜投影 |
| 高 | 高 | 高 | **低** | **预测均值偏差** 或 **方差严重低估（过度自信）** | `cal_bias = mean(p - y)` 与 `E[r²] = E[(e_y / σ_y)²]`（见 §3） |
| 高 | 低 | 低 | 低 | 极端机动、通信延迟/抖动或多模块共同退化 | `SIM_CHASSIS_DELAY_MS`、`BaseMotionEstimator` 延迟对齐、`AimCorrector` |

---

## 3. 当 `R_success` 偏低时的二阶正交拆解

1. **先分「重建」还是「预测」**：
   ```text
   gt_y - pred_y = (gt_y - recon_y) + (recon_y - pred_y)
   ```
   - `gt_y - recon_y` 偏大/斜率非零 → 相机标定、时间戳错位、`R_camera2gimbal`、`Solver` 测距；
   - `recon_y - pred_y` 偏大 → `Target` EKF、`SpinPredictor`、`TranslationPredictor`、`BaseMotionEstimator`、`fire_latency_s`。
2. **再分「均值偏置」还是「方差低估」**：
   - `|median(e_y)|` 显著偏离 0 → 优先修**均值模型**（延迟常量、加速度前瞻、`AimCorrector` 静态零偏），**不要**靠扩大协方差或抬阈值掩盖；
   - `cal_bias = mean(p - y) > +5%` 且 `E[r²] >> 1.0` → 协方差缺项（如移动底盘残余协方差、云台动态跟踪误差、未建模扰动）；
   - `E[r²] ≈ 1.0` 且 `cal_bias ∈ [-3%, +3%]` → 概率模型已校准，此时若需更高命中率才考虑调整业务阈值 `fire_prob_thresh`（并同步监控单位时间有效命中率 `hits/s` 防止 DPS 崩塌）。

---

## 4. 关键防误判守则

1. **永远不要把 0 发开火的命中率写成 `0%`**，应记录 `N/A` 并检查 `D_geo` 与 `D_conf`。
2. **同时监控 Pareto 指标**：`R_success`（命中率）+ `hits/s`（有效 DPS）+ `D_geo` + `D_conf` + `Brier Score` + `E[r²]`。
3. **小样本相关性警示**：`16 s` 低频横移仅约 `6` 个完整周期，比较两个配置优先使用多轮配对 A/B（如 `paired_ab.py`），避免单次相位运气误导调参。

---

## 5. 长期冻结方法论：先定上限，再独立定标，最后调业务阈值

> 以后所有仿真与实车自瞄调参统一按本节 4 步执行，杜绝盲目扫参和用下游参数掩盖上游误差。

### Step 1：三层信息权限 × 两种门控（先定位上限与主瓶颈）
在动任何参数前，先在同一运动场景集（`S2 / S4 / S5 / S6 / S7`）、同一执行器动力学与同一 MPC 下运行分层对照：
- **L2（Future Oracle）**：已知未来解析轨迹（MPC 逐节点查询或固定点端点代理），关闭概率门控（`G0`），衡量硬件+MPC 的物理上限 $J_{\text{oracle}} = J_{2,0}$；
- **L1（Causal GT）**：仅提供与 `L0` 同阶的当前零噪声真值（禁止窥视未来、禁止中心差分）；可选增加 `L1+`（含敌方平动加速度 $a$）与 `L1++`（含 $a$ 与角加速度 $\alpha$）以量化高阶预测器价值；
- **L0（Actual）**：完整感知/EKF/里程计链路，分别跑 `G0`（纯几何旁路）与 `G1`（原概率门控）。

严格闭合归因恒等式（使用同时间块配对 Block Bootstrap 给差值 95% CI，块长 $\ge$ 主运动周期）：
```text
J_actual (L0_G1) = J_oracle (L2_G0)
                 - Δ_pred (L2_G0 - L1_G0)    // 因果预测损失
                 - Δ_est  (L1_G0 - L0_G0)    // 感知/状态估计损失
                 + Δ_gate (L0_G1 - L0_G0)    // 概率门控净效应
```

### Step 2：闭合三轴占空比并先堵结构性漏口
- 必保 `D_geo · D_conf + D_edge ≡ fire_duty`（误差 `< 0.1%`）且 **`D_edge = 0%`**（滞回/保持严禁越过严格板边 `|y_norm|<=1 && |z_norm|<=1`）。
- 按 Step 1 哪一项吃掉最多 `J_throughput = fire_duty · R_success`，就只修哪一层，不同时乱动多个模块。

### Step 3：独立校准不确定度模型（严禁以命中率反推物理噪声）
- `BaseMotionEstimator` 的 `jerk_psd` 与 `acc_tau_s` 必须在**留出轨迹**（同时包含平滑正弦与随机急停变向）上按前瞻位移残差独立校准，满足：
  - 2D 归一化位移 NEES：$\mathrm{NEES}_{2D}/2 \in [0.8, 1.2]$（理想 `1.0`）；
  - 95% 置信椭圆覆盖率：$\in [90\%, 98\%]$（理想 `95%`）。
- 严禁把 `acc_tau_s` 压到远小于物理机动相关时间去强行穿透高阈值；须先保 `|mean(p_phys) - R_success| <= 5%`，再按战术需要单独设定 `fire_prob_thresh(_far)`。

### Step 4：实车严格按因果依赖链逐级标定
上实车后严格按 [`docs/real_robot_calibration_sop.md`](real_robot_calibration_sop.md) 的 **Stage 0 → Stage 6** 顺序冻结每一级（安全录包 → 内参/手眼/炮口偏置 → 视觉/CAN/发射延迟 → 2D 轮速+6 轴 IMU+NEES/cov95 → 云台 `gimbal-sysid`+四象限 T-N → 初速/阻力/`AimCorrector` → 预测器与概率门控）。
