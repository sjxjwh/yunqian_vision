---
name: sim-auto-aim-tuning
description: 仿真环境自瞄多模态闭环调参工作流（Hydrogen 快脑日常调参 + Neon 慢脑根因诊断）。适用于在 daedalus + sim_standard 仿真中自动运行无人值守评估、抓取 WebViewer 标注画面与遥测摘要、定位检测/EKF/延迟/火控问题并做 A/B 对比调参。
---

# 仿真自瞄多模态闭环调参 Skill（Sim Auto-Aim Tuning）

本 Skill 用于在**仿真环境（`daedalus` + `sim_standard`）**下构建“**看图 + 读遥测 + 改配置/代码 + 复测对比**”的自动化调试闭环，对应 **Gemini 4 Hydrogen（快脑高频调参）+ Gemini 4 Neon（慢脑代码排障）** 双脑分工。

---

## 1. 环境与安全约束

- **默认不留孤儿进程**：始终通过 `./scripts/sim_eval_run.sh` 触发无人值守评估（内置 `trap cleanup EXIT`，退出自动清理 `sim_standard` 与 `daedalus`）。
- **配置可回滚**：修改 `configs/sim.yaml` 前先确认 `git status` 干净或保留基线值；每次只改 1–2 个相关参数，指标变差立即用 `git checkout -- configs/sim.yaml` 回退。
- **单测门禁**：若涉及 C++ 代码修改（`tasks/`、`tools/`、`src/`），改完后必须运行 `./scripts/run_tests.sh --build` 全部通过，再跑仿真复测。

---

## 2. 标准闭环流程（Hydrogen 主导快循环）

### 第 1 步：采集基线（Run & Observe）

运行无人值守仿真评估（默认 `simple` 场景、3 m 小陀螺、自动自瞄）：

```bash
./scripts/sim_eval_run.sh --dist 3.0 --duration 8 --out /tmp/opencode/sim_eval_base
```

完成后，**同时**检查两类输出：
1. **结构化遥测**：读取 `/tmp/opencode/sim_eval_base/summary.json`（关注 `detection_ratio`、`tracked_ratio`、`vision_fps_mean`、`metrics.yaw_err_rms`、`metrics.sim_hit_rate`、`anomalies`）。
2. **多模态视觉帧**：使用 `read` 工具同时查看 `/tmp/opencode/sim_eval_base/frame_latest_annotated.jpg`（2D 相机投影）与 `/tmp/opencode/sim_eval_base/recon_topdown.jpg`（X-Y 俯视数字孪生重建 + `Ref/Muzzle` 跟踪波形 + `target_w` 波形）。
   - **青色框**：YOLO 原始检测 `detections`
   - **绿色框 / 黄色粗框**：EKF 投影装甲板 `armor_pixels`（黄色为 `current_armor`）
   - **顶部 HUD**：`tracked`、`fps`、`w`、`yaw_rms`、`hit`、`shoot`

### 第 2 步：症状 → 参数映射（一次只调一类）

| 观察到的现象 / `anomalies` | 常见根因 | 优先调整 `configs/sim.yaml` 参数 |
|---|---|---|
| `LOW_DETECTION_RATIO` 或画面中无青色框 | 置信度过严或传统灯条二值化阈值偏高 | `min_confidence`、`threshold`（仿真纯蓝灯条推荐 ~60） |
| 有青色框但 `LOW_TRACKED_RATIO` | 连续检出帧数门槛或丢帧容忍度不合适 | `min_detect_count`、`max_temp_lost_count` |
| 黄色 EKF 框相对青色检测框系统性滞后/超前 | 端到端总延迟估计不准 | `high_speed_delay_time`、`low_speed_delay_time` |
| `HIGH_YAW_ERR_RMS`（> 2.5°）且目标在高速/变速小陀螺 | 小陀螺角加速度过程噪声不足或跟随滞后 | `use_adaptive_spin_q`、`high_speed_delay_time` |
| 跟踪稳但 `shoot_ratio` 过低或 `LOW_SIM_HIT_RATE` | 概率火控阈值过严/过松或 `air_k` / 零偏 | `fire_prob_thresh`、`fire_prob_thresh_far`、`fire_margin`、`air_k` |

### 第 3 步：A/B 复测对比

修改参数后，用**相同场景参数**输出到新目录复测：

```bash
./scripts/sim_eval_run.sh --dist 3.0 --duration 8 --out /tmp/opencode/sim_eval_exp1
```

对比基线与实验的 `summary.json` 核心指标（`tracked_ratio`、`yaw_err_rms`、`sim_hit_rate`、`vision_fps_mean`），仅在关键指标有明确提升且无新 `anomalies` 时保留改动。

---

## 3. 何时升级到 Neon（慢脑深诊断）

出现以下任一情况时，停止盲目调 YAML，切换至 **Gemini 4 Neon** 做代码级根因排查：
1. **连续 2–3 轮调参不收敛**，指标无改善或此消彼长。
2. **标注画面出现结构性错位**：例如青色框准确贴合装甲板，但黄色/绿色 EKF 投影框整体偏移、翻转或比例明显不对（疑似外参、坐标符号、PnP 或 `Target` 状态异常）。
3. **EKF 发散 / `vision_fps_mean` 骤降**：需排查 `tasks/auto_aim/target.cpp`、`tracker.cpp` 或 `planner` 代码。

升级时提供：基线与实验的 `summary.json`、`frame_latest_annotated.jpg`、`/tmp/opencode/sim_eval_*/run_sim.log` 末尾日志及 `git diff configs/sim.yaml`。
