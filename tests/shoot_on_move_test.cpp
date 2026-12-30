#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <vector>

#include "io/sim/sim_gimbal_model.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tools/base_motion_estimator.hpp"
#include "tools/math_tools.hpp"
#include "tools/sim_metrics.hpp"
#include "tools/trajectory.hpp"

namespace
{

struct ScenarioResult
{
  double hit_rate = 0.0;
  double fire_duty = 0.0;
  uint32_t shots = 0;
  uint32_t hits = 0;
  uint32_t resolved = 0;
  double yaw_rms_deg = 0.0;
};

ScenarioResult run_closed_loop(
  const std::string & config_path, double dist_m, double target_w,
  const Eigen::Vector3d & v_self_true, double roll_true_rad, bool pass_self_vel, bool pass_roll,
  double duration_s = 6.0)
{
  auto_aim::Planner planner(config_path);
  // 跑打补偿单元测试固定使用几何 fire_margin，避免受 YAML 远距 Peek 阈值影响断言
  planner.set_fire_prob_thresh(0.0);
  // 本测试的发弹是即时出膛（无决策到出膛延迟），不应受 YAML 里仿真 fire_latency_s 影响
  planner.set_fire_latency(0.0);
  auto gimbal_model = io::SimGimbalModel::from_yaml(config_path);
  const double bullet_speed = 25.0;
  const double air_k = planner.air_k();
  tools::SimMetrics metrics(20.0, air_k);

  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.12);
  auto_aim::Target target(dist_m, target_w, 0.22, 0.03);
  target.name = auto_aim::ArmorName::three;
  target.armor_type = auto_aim::ArmorType::small;

  const double dt = 0.01;  // 100 Hz
  const int steps = static_cast<int>(duration_s / dt);
  gimbal_model.reset(0.0, 0.0, 0ULL);
  const auto t_base = target.timestamp();

  tools::SimMetricsSnapshot last_snap{};
  for (int k = 0; k < steps; ++k) {
    const double t_sec = k * dt;
    const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);

    if (k > 0) {
      // 真实世界：敌方旋转且位置相对我方移动（我方以 v_self_true 跑打），同步推进 target 时间戳
      const auto tk = t_base + std::chrono::milliseconds(static_cast<int64_t>(k * 10));
      target.predict(tk, v_self_true);
      // 单元测试无视觉 update()，清空持续累加的过程噪声协方差 P，避免 6s 纯预测导致 P 发散到数十米
      const_cast<tools::ExtendedKalmanFilter &>(target.ekf()).P.setZero();
    }

    const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
    auto_aim::SelfMotion sm;
    sm.vel = pass_self_vel ? v_self_true : Eigen::Vector3d::Zero();
    sm.roll = pass_roll ? roll_true_rad : 0.0;
    sm.muzzle_in_gimbal = muzzle_in_gimbal;

    auto plan = planner.plan(target, bullet_speed, cur_yp, sm);
    const Eigen::Vector2d next_yp = gimbal_model.step(
      plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);

    // 构造当前帧真实装甲板列表
    std::vector<tools::SimArmorPlate> plates;
    for (const auto & a : target.armor_xyzayp_list()) {
      tools::SimArmorPlate p;
      p.center = a.head<3>();
      p.yaw = a[3];
      p.ring_roll = a[4];
      p.ring_pitch = a[5];
      p.mount_pitch = 15.0 * M_PI / 180.0;
      p.width = 0.135;
      p.height = 0.125;
      plates.push_back(p);
    }

    // 真实炮口位置受 roll_true_rad 影响
    const Eigen::Matrix3d R_g2w =
      (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(roll_true_rad, Eigen::Vector3d::UnitX()))
        .toRotationMatrix();
    const Eigen::Vector3d muzzle_origin = R_g2w * muzzle_in_gimbal;

    // 暖机 0.4s 后开始统计（等待云台收敛）
    const bool fire_cmd = (t_sec >= 0.4) && plan.fire;
    last_snap = metrics.update(
      t_sec, Eigen::Vector3d(cur_yp[0], cur_yp[1], roll_true_rad), t_sec >= 0.4 && plan.control,
      plan.ref_yaw, plan.ref_pitch, fire_cmd, bullet_speed, plates, muzzle_origin, v_self_true);
    (void)next_yp;
  }

  ScenarioResult res;
  res.hit_rate = last_snap.hit_rate;
  res.fire_duty = last_snap.fire_duty;
  res.shots = last_snap.shots;
  res.hits = last_snap.hits;
  res.resolved = last_snap.resolved;
  res.yaw_rms_deg = last_snap.yaw_err_rms * 180.0 / M_PI;
  return res;
}

}  // namespace

int main()
{
  int failures = 0;

  // 1. 验证 Trajectory3D 与 ballistic_point_3d 闭环一致性（无阻力 & 17mm 二次阻力）
  for (double k1 : {0.0, tools::RM_17MM_DRAG_K}) {
    const Eigen::Vector3d target_pos(3.2, -0.8, 0.35);
    const Eigen::Vector3d v_self(-0.7, 2.6, 0.15);
    const double v0 = 24.0;
    tools::Trajectory3D traj(v0, target_pos, v_self, k1);
    if (traj.unsolvable) {
      std::cerr << "[FAIL] Trajectory3D unsolvable for k1=" << k1 << "\n";
      return 1;
    }
    const Eigen::Vector3d hit =
      tools::ballistic_point_3d(v0, traj.yaw, traj.pitch, v_self, k1, traj.fly_time);
    const double err = (hit - target_pos).norm();
    std::printf(
      "[Test 1] Trajectory3D (k1=%.5f): t=%.4fs yaw=%.2f° pitch=%.2f° err=%.4fmm\n", k1,
      traj.fly_time, traj.yaw * 180.0 / M_PI, traj.pitch * 180.0 / M_PI, err * 1000.0);
    if (err > 2e-3) {
      std::cerr << "[FAIL] Trajectory3D error too large: " << err << " m\n";
      failures++;
    }
  }

  const std::string cfg = "configs/sim.yaml";

  // 2. 静止打小陀螺：命中率 > 90%，开火占空比高
  auto r_static = run_closed_loop(cfg, 2.0, 6.0, Eigen::Vector3d::Zero(), 0.0, true, true);
  std::printf(
    "[Test 2] 静止小陀螺(w=6): hit_rate=%.1f%% (%u/%u) fire_duty=%.1f%% yaw_rms=%.2f°\n",
    r_static.hit_rate * 100.0, r_static.hits, r_static.resolved, r_static.fire_duty * 100.0,
    r_static.yaw_rms_deg);
  if (r_static.hit_rate < 0.90 || r_static.fire_duty < 0.55 || r_static.resolved < 30) {
    std::cerr << "[FAIL] Static spin target did not meet >90% hit rate & high fire duty\n";
    failures++;
  }

  // 3. 高速横移跑打（2.5 m/s）：对比开/关底盘速度融合
  const Eigen::Vector3d v_strafe(-0.3, 2.5, 0.0);
  auto r_move_off = run_closed_loop(cfg, 2.5, 5.0, v_strafe, 0.0, false, true);
  auto r_move_on = run_closed_loop(cfg, 2.5, 5.0, v_strafe, 0.0, true, true);
  std::printf(
    "[Test 3] 横移跑打(2.5m/s) 关闭补偿: hit_rate=%.1f%% (%u/%u) fire_duty=%.1f%%\n",
    r_move_off.hit_rate * 100.0, r_move_off.hits, r_move_off.resolved,
    r_move_off.fire_duty * 100.0);
  std::printf(
    "[Test 3] 横移跑打(2.5m/s) 开启补偿: hit_rate=%.1f%% (%u/%u) fire_duty=%.1f%%\n",
    r_move_on.hit_rate * 100.0, r_move_on.hits, r_move_on.resolved, r_move_on.fire_duty * 100.0);
  if (r_move_on.hit_rate < 0.90 || r_move_on.hit_rate <= r_move_off.hit_rate + 0.15) {
    std::cerr << "[FAIL] Shoot-on-move velocity compensation did not meet >90% hit rate\n";
    failures++;
  }

  // 4. 机身大滚转角（roll = 18°）补偿
  const double roll_rad = 18.0 * M_PI / 180.0;
  auto r_roll_off = run_closed_loop(cfg, 2.0, 5.0, Eigen::Vector3d::Zero(), roll_rad, true, false);
  auto r_roll_on = run_closed_loop(cfg, 2.0, 5.0, Eigen::Vector3d::Zero(), roll_rad, true, true);
  std::printf(
    "[Test 4] 车身滚转(roll=18°) 关闭补偿: hit_rate=%.1f%% (%u/%u) fire_duty=%.1f%%\n",
    r_roll_off.hit_rate * 100.0, r_roll_off.hits, r_roll_off.resolved,
    r_roll_off.fire_duty * 100.0);
  std::printf(
    "[Test 4] 车身滚转(roll=18°) 开启补偿: hit_rate=%.1f%% (%u/%u) fire_duty=%.1f%%\n",
    r_roll_on.hit_rate * 100.0, r_roll_on.hits, r_roll_on.resolved, r_roll_on.fire_duty * 100.0);
  if (r_roll_on.hit_rate < 0.90) {
    std::cerr << "[FAIL] Roll compensation did not meet >90% hit rate\n";
    failures++;
  }

  // 5. 联合工况：斜向跑打 + 滚转 + 高速小陀螺 (w=7 rad/s)
  const Eigen::Vector3d v_combo(0.6, -2.0, 0.0);
  auto r_combo =
    run_closed_loop(cfg, 2.2, 7.0, v_combo, -12.0 * M_PI / 180.0, true, true);
  std::printf(
    "[Test 5] 联合跑打+滚转+小陀螺(w=7): hit_rate=%.1f%% (%u/%u) fire_duty=%.1f%%\n",
    r_combo.hit_rate * 100.0, r_combo.hits, r_combo.resolved, r_combo.fire_duty * 100.0);
  if (r_combo.hit_rate < 0.90 || r_combo.fire_duty < 0.45) {
    std::cerr << "[FAIL] Combined shoot-on-move + roll + spin failed\n";
    failures++;
  }

  // 6. 四象限 Yaw 电机 T-N 包络不变量测试
  {
    auto_aim::MotorTNConfig tn;
    tn.enabled = true;
    tn.inertia = 0.0146;
    tn.tau_peak = 6.0;
    tn.omega_corner = 12.0;
    tn.omega_max = 22.0;
    tn.tau_c = 0.08;
    tn.viscous_B = 0.01;
    tn.omega_eps = 0.2;
    tn.eta = 0.85;
    tn.tau_reserve = 0.30;
    tn.omega_base_err = 0.5;
    const double alpha_cfg = 400.0;

    // 6.1 中心对称性: tau_min(-w) + tau_max(w) == 0, alpha_min(-w) + alpha_max(w) == 0
    for (double w : {0.0, 5.0, 12.0, 18.0, 22.0}) {
      const auto t_pos = auto_aim::Planner::motor_torque_bounds(tn, w, 1.0);
      const auto t_neg = auto_aim::Planner::motor_torque_bounds(tn, -w, 1.0);
      double amin_p = 0.0, amax_p = 0.0, amin_n = 0.0, amax_n = 0.0;
      const bool ok_p = auto_aim::Planner::yaw_tn_accel_bounds(
        tn, alpha_cfg, w - tn.omega_base_err, w + tn.omega_base_err, 1.0, amin_p, amax_p);
      const bool ok_n = auto_aim::Planner::yaw_tn_accel_bounds(
        tn, alpha_cfg, -w - tn.omega_base_err, -w + tn.omega_base_err, 1.0, amin_n, amax_n);
      if (
        !ok_p || !ok_n || std::abs(t_neg.first + t_pos.second) > 1e-9 ||
        std::abs(t_neg.second + t_pos.first) > 1e-9 || std::abs(amin_n + amax_p) > 1e-9 ||
        std::abs(amax_n + amin_p) > 1e-9) {
        std::cerr << "[FAIL] Test 6.1 symmetry failed at w=" << w << "\n";
        failures++;
      }
    }

    // 6.2 相对转速平移不变性: (w_g + delta, w_b + delta)
    const double w_g = -6.0;
    const double w_b = 12.0;
    const double delta = 7.5;
    double a0_min = 0.0, a0_max = 0.0, a1_min = 0.0, a1_max = 0.0;
    const double wm0 = w_g - w_b;
    const double wm1 = (w_g + delta) - (w_b + delta);
    const bool ok_t0 = auto_aim::Planner::yaw_tn_accel_bounds(
      tn, alpha_cfg, wm0 - tn.omega_base_err, wm0 + tn.omega_base_err, 1.0, a0_min, a0_max);
    const bool ok_t1 = auto_aim::Planner::yaw_tn_accel_bounds(
      tn, alpha_cfg, wm1 - tn.omega_base_err, wm1 + tn.omega_base_err, 1.0, a1_min, a1_max);
    if (
      !ok_t0 || !ok_t1 || std::abs(a0_min - a1_min) > 1e-9 || std::abs(a0_max - a1_max) > 1e-9) {
      std::cerr << "[FAIL] Test 6.2 shift invariance failed\n";
      failures++;
    }

    // 6.3 enabled == false 严格退化为 [-max_yaw_acc, +max_yaw_acc]
    auto_aim::MotorTNConfig tn_off = tn;
    tn_off.enabled = false;
    double off_min = 0.0, off_max = 0.0;
    const double max_acc = 180.0;
    const bool ok_off =
      auto_aim::Planner::yaw_tn_accel_bounds(tn_off, max_acc, -18.5, -17.5, 1.0, off_min, off_max);
    if (!ok_off || std::abs(off_min + max_acc) > 1e-9 || std::abs(off_max - max_acc) > 1e-9) {
      std::cerr << "[FAIL] Test 6.3 disabled degradation failed\n";
      failures++;
    }

    // 6.4 高速底盘自旋非对称约束: w_b=+12, w_g=-6 => w_m=-18 rad/s
    // 负向电动严重降额，正向制动保留高能力
    double hi_min = 0.0, hi_max = 0.0;
    const bool ok_hi = auto_aim::Planner::yaw_tn_accel_bounds(
      tn, 180.0, -18.0 - tn.omega_base_err, -18.0 + tn.omega_base_err, 1.0, hi_min, hi_max);
    double hi_min_unclipped = 0.0, hi_max_unclipped = 0.0;
    const bool ok_hi_u = auto_aim::Planner::yaw_tn_accel_bounds(
      tn, alpha_cfg, -18.0 - tn.omega_base_err, -18.0 + tn.omega_base_err, 1.0, hi_min_unclipped,
      hi_max_unclipped);
    std::printf(
      "[Test 6] 四象限 T-N 包络(w_b=+12, w_g=-6, w_m=-18): "
      "alpha_cfg=180 -> [%.1f, %.1f], alpha_cfg=400 -> [%.1f, %.1f] rad/s^2\n",
      hi_min, hi_max, hi_min_unclipped, hi_max_unclipped);
    if (
      !ok_hi || !ok_hi_u || !(std::abs(hi_min) < 120.0) || !(hi_max > 179.9) ||
      !(hi_max_unclipped > std::abs(hi_min_unclipped) * 2.5)) {
      std::cerr << "[FAIL] Test 6.4 asymmetric spinning constraint failed\n";
      failures++;
    }
  }

  // 7. 各向异性前瞻位移过程噪声 Q_disp 数学不变量测试
  {
    const double q = 0.04;
    const double alpha = 0.05;
    Eigen::Matrix3d Q;
    bool ok = true;

    // 7.1 alpha=1.0 等价各向同性 q*I
    ok &= auto_aim::Planner::make_disp_process_cov(q, 1.0, Eigen::Vector3d::UnitZ(), true, Q);
    ok &= (Q - q * Eigen::Matrix3d::Identity()).norm() < 1e-12;

    // 7.2 平地 n=(0,0,1) => diag(q, q, q*alpha)
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, Eigen::Vector3d::UnitZ(), true, Q);
    Eigen::Matrix3d Q_flat = Eigen::Vector3d(q, q, q * alpha).asDiagonal();
    ok &= (Q - Q_flat).norm() < 1e-12;

    // 7.3 绕法向纯 yaw 不变
    const Eigen::Quaterniond q_yaw(Eigen::AngleAxisd(0.87, Eigen::Vector3d::UnitZ()));
    Eigen::Matrix3d Q_yaw;
    ok &= auto_aim::Planner::make_disp_process_cov(
      q, alpha, q_yaw * Eigen::Vector3d::UnitZ(), true, Q_yaw);
    ok &= (Q_yaw - Q_flat).norm() < 1e-12;

    // 7.4 15° pitch 斜坡 Q_ZZ / q ≈ 0.11364，且对称
    const double pitch = 15.0 * M_PI / 180.0;
    const Eigen::Quaterniond q_pitch(Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()));
    const Eigen::Vector3d n_pitch = q_pitch * Eigen::Vector3d::UnitZ();
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, n_pitch, true, Q);
    const double qzz_ratio = Q(2, 2) / q;
    const double exp_ratio = 1.0 - (1.0 - alpha) * std::cos(pitch) * std::cos(pitch);
    ok &= std::abs(qzz_ratio - exp_ratio) < 1e-12 && std::abs(qzz_ratio - 0.11364) < 1e-5;
    ok &= (Q - Q.transpose()).norm() < 1e-12;

    // 7.5 q_WB 取反 (-q_WB) 不变（经 BaseMotionEstimator::estimate）
    tools::BaseMotionEstimator bme;
    Eigen::Quaterniond q_neg = q_pitch;
    q_neg.coeffs() = -q_neg.coeffs();
    bme.set_attitude(q_pitch, Eigen::Vector3d::Zero());
    const auto e1 = bme.estimate();
    bme.set_attitude(q_neg, Eigen::Vector3d::Zero());
    const auto e2 = bme.estimate();
    Eigen::Matrix3d Q1, Q2;
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, e1.normal_w, e1.normal_valid, Q1);
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, e2.normal_w, e2.normal_valid, Q2);
    ok &= e1.normal_valid && e2.normal_valid && (Q1 - Q2).norm() < 1e-12;

    // 7.6 非法/零/NaN 法向或 normal_valid=false 回退各向同性 q*I
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Eigen::Matrix3d Q_iso = q * Eigen::Matrix3d::Identity();
    Eigen::Matrix3d Qf;
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, n_pitch, false, Qf) &&
          (Qf - Q_iso).norm() < 1e-12;
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, Eigen::Vector3d::Zero(), true, Qf) &&
          (Qf - Q_iso).norm() < 1e-12;
    ok &= auto_aim::Planner::make_disp_process_cov(q, alpha, Eigen::Vector3d(nan, 0.0, 1.0), true, Qf) &&
          (Qf - Q_iso).norm() < 1e-12;
    ok &= auto_aim::Planner::make_disp_process_cov(q, nan, n_pitch, true, Qf) &&
          (Qf - Q_iso).norm() < 1e-12;

    // 7.7 负/NaN q_var 返回 false
    ok &= !auto_aim::Planner::make_disp_process_cov(-1e-3, alpha, n_pitch, true, Qf);
    ok &= !auto_aim::Planner::make_disp_process_cov(nan, alpha, n_pitch, true, Qf);

    std::printf(
      "[Test 7] 各向异性 Q_disp: flat_zz/q=%.3f, pitch15_zz/q=%.5f (exp=%.5f), status=%s\n",
      Q_flat(2, 2) / q, qzz_ratio, exp_ratio, ok ? "PASS" : "FAIL");
    if (!ok) {
      std::cerr << "[FAIL] Test 7 anisotropic Q_disp invariant check failed\n";
      failures++;
    }
  }

  // Test 8: 三态发弹延迟混合自动机（COLD / STARTING / WARM）不变量校验
  {
    using Sup = auto_aim::FireLatencySupervisor;
    Sup::Config cfg;
    cfg.warm_delay_us = 26000;
    cfg.cold_delay_us = 80000;
    cfg.idle_thresh_us = 120000;
    cfg.abort_lock_us = 20000;
    Sup sup(cfg);
    sup.reset(1000000, true);  // 1.0s，初始冷态

    bool ok = true;
    const Sup::TimeUs ms = 1000;
    const Sup::TimeUs t0 = 1000 * ms;

    // 8.1 初始冷态 -> 80ms
    ok &= (sup.mode() == Sup::Mode::COLD);
    ok &= (sup.eval_delay_us(t0) == 80 * ms);

    // 8.2 冷启动上升沿锁存 t_act = t0 + 80ms，剩余延迟严格单调递减 80,70,...,10,0
    sup.commit_output(t0, true);
    ok &= (sup.mode() == Sup::Mode::STARTING);
    for (int k = 1; k <= 7; ++k) {
      ok &= (sup.eval_delay_us(t0 + k * 10 * ms) == (80 - k * 10) * ms);
      sup.commit_output(t0 + k * 10 * ms, true);
      ok &= (sup.mode() == Sup::Mode::STARTING);
    }
    ok &= (sup.eval_delay_us(t0 + 80 * ms) == 0);
    sup.commit_output(t0 + 80 * ms, true);
    ok &= (sup.mode() == Sup::Mode::WARM);
    ok &= (sup.eval_delay_us(t0 + 90 * ms) == 26 * ms);

    // 8.3 停火 119ms -> 仍为热态 (26ms)；停火 120ms -> 切回冷态 (80ms)
    sup.commit_output(t0 + 100 * ms, false);
    ok &= (sup.mode() == Sup::Mode::WARM);
    ok &= (sup.eval_delay_us(t0 + 219 * ms) == 26 * ms);
    ok &= (sup.eval_delay_us(t0 + 220 * ms) == 80 * ms);

    // 8.4 热启动序列 26, 16, 6, 0（不把 26ms 量化为 30ms）
    const Sup::TimeUs tw = t0 + 150 * ms;
    sup.commit_output(tw, true);
    ok &= (sup.mode() == Sup::Mode::STARTING);
    ok &= (sup.eval_delay_us(tw + 10 * ms) == 16 * ms);
    sup.commit_output(tw + 10 * ms, true);
    ok &= (sup.eval_delay_us(tw + 20 * ms) == 6 * ms);
    sup.commit_output(tw + 20 * ms, true);
    ok &= (sup.eval_delay_us(tw + 30 * ms) == 0);
    sup.commit_output(tw + 30 * ms, true);
    ok &= (sup.mode() == Sup::Mode::WARM);

    // 8.5 STARTING 中止 -> 回到 WARM/OFF 并触发 20ms abort_lock
    sup.commit_output(t0 + 300 * ms, false);
    sup.commit_output(t0 + 500 * ms, true);  // 冷启动 80ms
    ok &= (sup.mode() == Sup::Mode::STARTING);
    sup.commit_output(t0 + 510 * ms, false);  // 中止
    ok &= (sup.mode() == Sup::Mode::WARM);
    ok &= sup.is_locked_out(t0 + 520 * ms);
    ok &= !sup.is_locked_out(t0 + 530 * ms);

    // 8.6 审计守恒校验（五态划分、边沿守恒、起步守恒、零单调/恒等违规）
    const auto & a = sup.audit();
    ok &= (a.ticks_total == a.state_partition_sum());
    ok &= (a.cold_rising_edges + a.warm_rising_edges == a.rising_edges);
    ok &= (a.cold_rising_edges == 2 && a.warm_rising_edges == 1);
    ok &= (a.completed_cold == 1 && a.completed_warm == 1);
    ok &= (a.aborted_cold == 1 && a.aborted_warm == 0);
    ok &= (a.lockout_entries == 1);
    ok &= (a.remaining_increased == 0 && a.deadline_identity_errors == 0);
    ok &= (sup.startup_remaining_us(t0 + 520 * ms) == 0);

    std::printf("[Test 8] 三态发弹延迟混合自动机(COLD/STARTING/WARM): %s\n", ok ? "PASS" : "FAIL");
    if (!ok) {
      std::cerr << "[FAIL] Test 8 FireLatencySupervisor invariant check failed\n";
      failures++;
    }
  }

  // Test 9: 二维正态 + 秩一均匀分布 + 伯努利重尾尖峰 精确剪切降维验证
  {
    namespace dp = auto_aim::delay_prob;
    bool ok = true;

    // 9.1 退化为独立二维高斯乘积
    {
      dp::RectProblem rp{0.01, -0.005, 0.02, 0.015, 0.0, 0.0, 0.0, 0.0675, 0.0625};
      const double p_shear = dp::probability_shear(rp);
      const double p_ref =
        dp::uniform_gaussian_interval(-rp.h_y, rp.h_y, rp.mu_y, rp.sigma_y, 0.0) *
        dp::uniform_gaussian_interval(-rp.h_z, rp.h_z, rp.mu_z, rp.sigma_z, 0.0);
      ok &= (std::abs(p_shear - p_ref) < 1e-12);
    }

    // 9.2 大位移反例：h/D = 0.1 且 sigma_y 极小 -> 精确值 0.1000（矩匹配会高估到 ~0.1375）
    {
      dp::RectProblem rp{0.0, 0.0, 1e-4, 0.01, 0.0, 0.10, 0.0, 0.01, 1.0};
      const double p = dp::probability_shear(rp);
      ok &= (std::abs(p - 0.1000) < 1e-3);
    }

    // 9.3 非零相关系数 rho=0.7 中心小矩形 -> 与独立因子比值逼近 1/sqrt(1-rho^2)
    {
      dp::RectProblem rp_corr{0.0, 0.0, 0.05, 0.05, 0.7, 0.0, 0.0, 0.002, 0.002};
      dp::RectProblem rp_ind = rp_corr;
      rp_ind.rho = 0.0;
      const double ratio = dp::probability_shear(rp_ind) / dp::probability_shear(rp_corr);
      const double exp_ratio = std::sqrt(1.0 - 0.7 * 0.7);
      ok &= (std::abs(ratio - exp_ratio) < 5e-3);
    }

    // 9.4 伯努利尖峰混合精确凸组合
    {
      dp::RectProblem rp{0.0, 0.0, 0.02, 0.02, 0.3, 0.02, 0.01, 0.05, 0.05};
      dp::RectProblem rp_s = rp;
      rp_s.mu_y += 0.06;
      rp_s.mu_z += 0.03;
      const double p0 = dp::probability_shear(rp);
      const double p1 = dp::probability_shear(rp_s);
      const double pm = dp::probability_shear_with_spike(rp, 0.25, 0.06, 0.03);
      ok &= (std::abs(pm - (0.75 * p0 + 0.25 * p1)) < 1e-12);
    }

    // 9.5 符号反转不变性 d -> -d
    {
      dp::RectProblem rp1{0.01, -0.01, 0.02, 0.015, 0.4, 0.04, 0.02, 0.06, 0.05};
      dp::RectProblem rp2 = rp1;
      rp2.d_y = -rp2.d_y;
      rp2.d_z = -rp2.d_z;
      ok &= (std::abs(dp::probability_shear(rp1) - dp::probability_shear(rp2)) < 1e-9);
    }

    std::printf("[Test 9] 精确剪切降维 + 伯努利尖峰混合概率: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) {
      std::cerr << "[FAIL] Test 9 delay_prob shear reduction check failed\n";
      failures++;
    }
  }

  // Test 10: 间歇冷热交替工况基准（30 周期，每周期 = 冷启动槽 50ms -> 短间隔 60ms -> 热启动槽 50ms -> 长间隔 200ms）
  {
    using Sup = auto_aim::FireLatencySupervisor;
    const std::int64_t ms = 1000;
    const std::int64_t dt = 10 * ms;
    const std::int64_t t_cold = 80 * ms;
    const std::int64_t t_warm = 26 * ms;
    const std::int64_t t_idle = 120 * ms;
    const std::int64_t slot_len = 50 * ms;
    const std::int64_t warm_gap = 60 * ms;  // < 120ms -> 热启动
    const std::int64_t cold_gap = 200 * ms; // >= 120ms -> 冷启动
    const int n_cycles = 30;
    const std::int64_t period = slot_len + warm_gap + slot_len + cold_gap;
    const std::int64_t total_t = n_cycles * period;

    auto slot_open = [&](std::int64_t t) -> bool {
      if (t < cold_gap || t >= total_t) return false;
      const std::int64_t phase = (t - cold_gap) % period;
      return (phase < slot_len) ||
             (phase >= slot_len + warm_gap && phase < slot_len + warm_gap + slot_len);
    };

    auto eval_policy = [&](int mode, std::int64_t & out_hit, std::int64_t & out_miss,
                           std::int64_t & out_cold_rises, std::int64_t & out_warm_rises,
                           std::int64_t & out_err) {
      Sup sup({t_warm, t_cold, t_idle, 20 * ms});
      sup.reset(1000 * ms, true);
      std::int64_t last_on_t = -10000 * ms;
      bool prev_cmd = false;
      out_hit = 0;
      out_miss = 0;
      for (std::int64_t t = 0; t < total_t; t += dt) {
        const std::int64_t now = 1000 * ms + t;
        std::int64_t eval_d = (mode == 0) ? t_warm : (mode == 1 ? t_cold : sup.eval_delay_us(now));
        const bool fire = slot_open(t + eval_d);
        if (mode == 2) sup.commit_output(now, fire);
        // 物理执行器：上升沿按真实 idle 决定冷/热延迟，并判定激活瞬间是否仍在有效窗内
        if (fire && !prev_cmd) {
          const bool is_cold = (t - last_on_t) >= t_idle;
          const std::int64_t act_t = t + (is_cold ? t_cold : t_warm);
          if (slot_open(act_t)) {
            ++out_hit;
          } else {
            ++out_miss;
          }
        }
        if (fire) last_on_t = t;
        prev_cmd = fire;
      }
      out_cold_rises = (mode == 2) ? static_cast<std::int64_t>(sup.audit().cold_rising_edges) : 0;
      out_warm_rises = (mode == 2) ? static_cast<std::int64_t>(sup.audit().warm_rising_edges) : 0;
      out_err = (mode == 2)
                  ? static_cast<std::int64_t>(
                      sup.audit().remaining_increased + sup.audit().deadline_identity_errors)
                  : 0;
    };

    std::int64_t hA = 0, mA = 0, hB = 0, mB = 0, hC = 0, mC = 0, cC = 0, wC = 0, eC = 0;
    std::int64_t d1 = 0, d2 = 0, d3 = 0;
    eval_policy(0, hA, mA, d1, d2, d3);
    eval_policy(1, hB, mB, d1, d2, d3);
    eval_policy(2, hC, mC, cC, wC, eC);

    const bool ok = (cC == n_cycles && wC == n_cycles && eC == 0 && hC == 2 * n_cycles && mC == 0 &&
                     mA > 0 && mB > 0);
    std::printf(
      "[Test 10] 间歇冷热交替(30冷+30热): A(26ms)=%lld/%lld | B(80ms)=%lld/%lld | "
      "C(3-state)=%lld/%lld (cold=%lld, warm=%lld, err=%lld) -> %s\n",
      static_cast<long long>(hA), static_cast<long long>(hA + mA), static_cast<long long>(hB),
      static_cast<long long>(hB + mB), static_cast<long long>(hC), static_cast<long long>(hC + mC),
      static_cast<long long>(cC), static_cast<long long>(wC), static_cast<long long>(eC),
      ok ? "PASS" : "FAIL");
    if (!ok) {
      std::cerr << "[FAIL] Test 10 intermittent cold-start benchmark failed\n";
      failures++;
    }
  }

  if (failures == 0) {
    std::printf("ALL SHOOT-ON-MOVE & FIRE WINDOW TESTS PASSED!\n");
    return 0;
  }
  return 1;
}
