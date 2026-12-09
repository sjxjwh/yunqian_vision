---
name: gimbal-sysid
description: 云台三阶段系统辨识工作流（吸收北科大 Reborn 战队开源方案）。适用于新云台/换结构/改电控参数后，定量辨识上位机端到端传递函数（tau_d、wn、zeta、a_max）或指导电控端 1 kHz 辨识转动惯量 J 与阻尼 B，涵盖零直流反码重复 PRBS 激励、Welch 非参数频响与相干度、传感器一致性自检、复频响反查与 6 项质量拒收门控。
---

# 云台三阶段系统辨识 Skill（Gimbal SysID）

本 Skill 沉淀了一套**“先选零直流 PRBS 激励 → 再做非参数频响与传感器自检 → 最后做参数拟合、复频响反查与硬性质量门控”**的三阶段云台系统辨识工作流，融合了：
- **上位机端（100 Hz 端到端闭环辨识）**：本仓库 `tests/real_gimbal_sysid.cpp`、`tests/sim_gimbal_sysid.cpp`、`tools/run_real_sysid.sh`、`tools/fit_gimbal_tf.py`、`tests/sysid_fit_test.py`；
- **电控板端（1 kHz 物理对象 $J, B$ 辨识参考）**：北京科技大学 Reborn 战队开源三阶段纯 C11 框架（`LYHrmer/gimbal-lqr-eso/experimental/prbs_isid`）。

---

## 1. 先分清两类辨识边界（绝不混用）

| 维度 | 上位机端到端 SysID（本仓库工具） | 电控板端物理对象 SysID（MCU 1 kHz） |
|---|---|---|
| **输入 → 输出** | 视觉下发 `(pos, vel, acc)` → 实测炮口 `(angle, vel)` | 实际限幅后力矩 $\tau_{\text{act}}$ → 原始陀螺仪角速度 $\omega_{\text{gyro}}$ |
| **辨识目标** | 纯延迟 `tau_d`、闭环带宽 `wn`、阻尼比 `zeta`、前馈比 `ff_ratio`、有效峰值加速度 `a_max` | 转动惯量 $J$、粘性阻尼 $B$、库仑摩擦参考 $C$、常值/重力偏置 $d$ |
| **用途** | 整定视觉 `high/low_speed_delay_time`、`max_yaw/pitch_acc`（纯位置环方案 B 才填 `gimbal_*_wn/zeta`） | 整定电控离散 LQR 增益（`tune_lqr.py`）、动力学前馈与 ESO |
| **硬规则** | **下位机已接速度/加速度前馈时，视觉 `gimbal_*_wn` 必须保持 `0.0`**，避免双重前馈放大过冲 | 辨识期间**必须关闭该轴 LESO 补偿（`comp_gain = 0`）**，且**必须喂原始陀螺仪**（不经控制环低通滤波） |

---

## 2. 安全前提（辨识前必查）

1. **物理安全**：架稳车架、清空云台四周干涉物、**关闭摩擦轮与拨弹盘电源**；随时准备拨出 `AUTO_AIM` 或 `Ctrl+C` 急停。
2. **软限位与幅值预算**：
   - 必须显式输入并二次核对 `--yaw-min / --yaw-max / --pitch-min / --pitch-max`（默认预留 `2°` 余量）；
   - 上位机 PRBS 默认微幅（Yaw `±4°`、Pitch `±2.5°`），电控力矩 PRBS 须从力矩上限扣除重力负载与位置环余量后再打六折。
3. **联调烧录红线**：若需通过 EmberProbe 修改电控固件再辨识，必须先遵循 `real-robot-co-tuning` Skill 的**伺服电机防甩飞协议**（停视觉 → 切无力 → 确认力矩/角速度归零 → 再烧录）。

---

## 3. 上位机端三阶段一键辨识流程

### Stage 1：零直流反码重复 PRBS + 阶跃/扫频激励

```bash
# 1. 编译实机辨识程序
cmake --build build --target real_gimbal_sysid -j$(nproc)

# 2. 推荐 full 模式（阶跃超调 + 对数扫频 + 2 周期零直流 PRBS，支持 --axis yaw|pitch|both）
./tools/run_real_sysid.sh configs/standard3.yaml \
  --bus gimbal --mode full --axis both \
  --yaw-min -30 --yaw-max 30 --pitch-min -15 --pitch-max 15 \
  --yaw-amp 12 --pitch-amp 6 --prbs-yaw-amp 4 --prbs-pitch-amp 2.5 \
  --prbs-periods 2 --rate 100
```

- **为什么用 7 级反码重复 PRBS（$x^7 + x^6 + 1$）**：127 拍 m 序列 + 127 拍取反 = 254 拍完整周期，**严格零直流**，云台只围绕中心小幅抖动，绝不向限位漂移；每拍 `40 ms`（跳变沿 `15 ms` 余弦整形防冲击，首尾 `10` 拍缓启停），2 周期共 `20.32 s`，可在 `0.4 ~ 6.0 Hz` 提供平稳宽带激励并攒出 `6~7` 段重叠 Welch 谱。
- 仅做快速宽带频响与相干度复测时可用 `--mode prbs`；仿真端对应 `./build/sim_gimbal_sysid -m=full -o=/tmp/opencode/gimbal_sysid.csv configs/sim.yaml`。

### Stage 2：非参数辨识与传感器一致性自检（`tools/fit_gimbal_tf.py` 自动执行）

在看任何拟合参数之前，**必须先看 Stage 2 输出的三项指标**：
1. **Welch 重叠 Hann 窗频响与相干度 $\gamma^2(\omega)$**：
   - 在 `0.40 ~ 6.00 Hz`（覆盖云台转折频率与 `4.7 Hz` 小陀螺换板频段）计算 $\hat{G}(j\omega_m) = \hat{S}_{uy}/\hat{S}_{uu}$ 与 $\gamma^2(\omega_m)$。
   - 正常应满足平均相干度 **$\bar{\gamma}^2 > 0.85$**；若掉到 `< 0.50`，说明噪声过大、机械卡滞或外力干扰，直接拒收。
2. **免模型脉冲峰值延迟 `peak_lag_ms`**：
   - 通过差分互相关直接读出从下发指令到云台响应的峰值延迟，用来交叉核对参数拟合的 `tau_d`。
3. **角度-角速度一致性自检（40 ms 窗积分回归 $\alpha, \text{corr}$）**：
   - 对比 40 ms 窗内角度增量 $\Delta\theta$ 与角速度梯形积分 $\int\omega_{\text{meas}}\,dt$：
     - 健康标准：**$\alpha \in [0.85, 1.15]$ 且 $\text{corr} > 0.95$**；
     - $\alpha < 0$：**角度与角速度正方向反接**；
     - $|\alpha| < 0.75$：角速度被过度低通滤波衰减或单位/标度错误；
     - $\text{corr} < 0.90$：串口丢帧、时戳错拍或数据源混用。

### Stage 3：参数拟合、复频响反查与 6 项质量门控

`tools/fit_gimbal_tf.py` 自动执行双通道 `(角度, 角速度)` 联合拟合后，会用 Stage 2 的实测非参数频响做**复频响反查**：
- 在高相干频点（$\gamma^2 \ge 0.70$）对比 $G_{\text{param}}(j\omega)$ 与 $\hat{G}(j\omega)$，输出**整体、低频（`≤ 1.6 Hz`）与高频（`≥ 2.5 Hz`）复频响相对误差 `frf_match_err_pct`**。
- **核心防坑（破除“99% $R^2$ 骗局”）**：当存在库仑摩擦/死区/线束拉扯时，时域 $R^2$ 仍可能高达 `0.98~0.99`，但低频复频响误差会显著飙升（如 `> 20%~35%`），一眼就能区分“低频非线性摩擦”与“高频共振/延迟错拍”。
- **6 项硬性拒收门控**（任一不满足输出 `[REJECT]` 并拒绝生成 YAML 建议）：
  1. `INSUFFICIENT_SAMPLES`（有效样本 `< 200`）
  2. `LOW_COHERENCE`（多段 Welch 平均相干度 `< 0.50`）
  3. `LOW_R2`（二阶时域拟合 $R^2 < 0.80$）
  4. `HIGH_FRF_MISMATCH`（高相干复频响误差 `> 35%`；`> 20%` 告警）
  5. `SENSOR_SIGN_FLIP / SENSOR_MISMATCH`（$\alpha < 0$，或 $\alpha \notin [0.75, 1.30]$ / $\text{corr} < 0.90$）
  6. `HIGH_SATURATION / PARAM_OUT_OF_RANGE`（限幅饱和 `> 5%` 或 `wn / zeta` 越界）

---

## 4. 电控板端 $J, B$ 辨识协作检查清单（Reborn 方案要点）

当联调需要电控侧重测 $J, B$ 以更新 LQR/前馈增益时，按以下 6 条核对：
1. **一窗一拍严格对齐**：PRBS 必须在积分窗口（如 `40 ms`）结束时切拍，禁止窗口跨过激励跳变沿（否则会把阻尼 $B$ 虚抬 `18%~27%`）。
2. **关掉该轴 LESO 补偿（`comp_gain = 0`）**：LESO 扰动项高频放大正比于 $J\omega_0^3$，开着会把高频噪声灌进力矩导致 VAF 跌破门限。
3. **只吃原始陀螺仪与限幅后实际力矩**：速度不经控制环低通；窗口内力矩超限幅 `98%` 时剔除该窗。
4. **先看陀螺 vs 编码器比例 $\alpha$，再核对力矩标度 $K_t$**：$J, B, K_t$ 同比例缩放时拟合曲线完全不变，拟合好不能证明 $K_t$ 对；可用 Pitch 重力零点斜率 $ml$ 与 CAD 估算交叉核对 $J$ 量级。
5. **用批量去均值双精度 ISID，三参 $(J, B, d)$ 发布、四参 $(J, B, C, d)$ 只作参考**：小幅摆动时 $\tanh(\omega/\varepsilon)$ 与 $\omega$ 强共线，直接发布四参易出负阻尼。
6. **多跑 2~3 轮取均值**：实车上 $J$ 重复性极好（极差 `< 1%`），而 $B$ 受线束与库仑摩擦影响波动较大，必须多轮取均值；重力前馈误差会落进常数项 $d$，不会显著带歪 $J, B$。

---

## 5. 离线回归验证

修改辨识脚本后，务必运行离线正反例测试（覆盖正常工况、符号反接、速度衰减、低相干噪声、限幅饱和、死区非线性）：

```bash
python3 tests/sysid_fit_test.py
```
