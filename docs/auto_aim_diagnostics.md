# 自瞄全链路三轴解耦诊断与量化排查框架

> 基于 `math-reasoner` 评审意见结合本仓模块结构整理，用于**仿真验收**与**实车联调**时精准定位瓶颈，避免将「门控过度保守」误判为「云台跟不上」，或将「跟踪滞后」误判为「预测模型不准」。

---

## 1. 核心公式：从单一结果指标拆解为 4 个串联/正交量

定义每拍控制周期的四个事件：
- **$V$（观测有效）**：目标成功跟踪、无长丢帧/解算异常（`control == true`）
- **$G$（几何可达）**：不看概率门控/协方差，实际炮口姿态落入参考轨迹允许的几何容差内（如 `|yaw_err|`, `|pitch_err|` 折算到靶面 ≤ 板半宽）
- **$C$（概率放行）**：预测命中概率通过门控阈值（`p_hit >= eff_thresh`）
- **$F = V \cap G \cap C$（实际开火）**，$S$（真实命中）

则有效开火占空比与命中率分解为：

```text
D_eff       = P(V) · D_geo · D_conf
  where:
    P(V)    = 跟踪有效率             -> 归因：YOLO / Solver / Tracker
    D_geo   = N(G ∩ V) / N(V)        -> 归因：Planner MPC / 云台电机 / 延迟对齐
    D_conf  = N(C ∩ G ∩ V) / N(G∩V)  -> 归因：EKF 协方差 / BaseMotion / 门控阈值
R_success   = P(S | F)               -> 归因：预测均值 / 弹道 / 概率校准（F=0 时记 N/A，不记 0%）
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
