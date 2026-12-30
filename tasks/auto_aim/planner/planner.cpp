#include "planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "tools/math_tools.hpp"
#include "tools/runtime_params.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace auto_aim
{
namespace
{
// 连续二阶传递函数 G(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2) 的精确 ZOH 离散化。
// 状态 x = [y, y_dot]^T，控制 u = 位置指令；使用标度平方法计算 exp(A_c * dt)，高 wn 同样稳定。
void discretize_second_order_zoh(
  double wn, double zeta, double dt, Eigen::MatrixXd & A_d, Eigen::MatrixXd & B_d)
{
  Eigen::Matrix2d A_c;
  A_c << 0.0, 1.0, -wn * wn, -2.0 * zeta * wn;
  Eigen::Vector2d B_c(0.0, wn * wn);

  // 选缩放幂次使 ||A_c * dt / 2^s|| < 0.25，6 阶泰勒截断误差 < 1e-10
  const double norm_a = A_c.norm() * dt;
  int s = 0;
  while ((norm_a / (1 << s)) > 0.25 && s < 16) s++;
  const Eigen::Matrix2d M = A_c * (dt / static_cast<double>(1 << s));

  Eigen::Matrix2d E = Eigen::Matrix2d::Identity();
  Eigen::Matrix2d term = Eigen::Matrix2d::Identity();
  for (int k = 1; k <= 6; ++k) {
    term = (term * M) / static_cast<double>(k);
    E += term;
  }
  for (int i = 0; i < s; ++i) E = E * E;

  A_d = E;
  B_d = A_c.inverse() * (E - Eigen::Matrix2d::Identity()) * B_c;
}

// 与 solver.cpp::reproject_armor / sim_metrics.cpp 同一套装甲板旋转矩阵
Eigen::Matrix3d armor_plate_rotation(
  double ring_roll, double ring_pitch, double yaw, double mount_pitch)
{
  const double cr = std::cos(ring_roll), sr = std::sin(ring_roll);
  const double cp = std::cos(ring_pitch), sp = std::sin(ring_pitch);
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const double cm = std::cos(mount_pitch), sm = std::sin(mount_pitch);
  // clang-format off
  Eigen::Matrix3d R_roll{
    {1,  0,   0},
    {0, cr, -sr},
    {0, sr,  cr}
  };
  Eigen::Matrix3d R_pitch{
    { cp, 0, sp},
    {  0, 1,  0},
    {-sp, 0, cp}
  };
  Eigen::Matrix3d R_mount{
    {cy * cm, -sy, cy * sm},
    {sy * cm,  cy, sy * sm},
    {    -sm,   0,      cm}
  };
  // clang-format on
  return R_pitch * R_roll * R_mount;
}

bool segment_hits_cylinder(
  const Eigen::Vector3d & p0, const Eigen::Vector3d & p1, const Eigen::Vector3d & center,
  double radius, double z_min, double z_max, double & out_alpha)
{
  const Eigen::Vector2d d = (p1 - p0).head<2>();
  const Eigen::Vector2d f = (p0 - center).head<2>();
  const double a = d.squaredNorm();
  if (a < 1e-12) return false;
  const double b = 2.0 * f.dot(d);
  const double c = f.squaredNorm() - radius * radius;
  const double disc = b * b - 4.0 * a * c;
  if (disc < 0.0) return false;
  const double s = std::sqrt(disc);
  const double t1 = (-b - s) / (2.0 * a);
  const double t2 = (-b + s) / (2.0 * a);
  const double t = (t1 >= 0.0 && t1 <= 1.0) ? t1 : ((t2 >= 0.0 && t2 <= 1.0) ? t2 : -1.0);
  if (t < 0.0) return false;
  const double z_hit = p0.z() + t * (p1.z() - p0.z());
  if (z_hit < z_min || z_hit > z_max) return false;
  out_alpha = t;
  return true;
}
}  // namespace
std::pair<double, double> Planner::motor_torque_bounds(
  const MotorTNConfig & c, double omega_m, double voltage_ratio)
{
  const double K = c.tau_peak / (c.omega_max - c.omega_corner);
  const double omega_zero = voltage_ratio * c.omega_max;
  // 双侧夹紧保证深度超速区连续饱和到最大制动转矩（与 SimGimbalModel 一致，避免空集）
  const double tau_lo = std::clamp(-K * (omega_zero + omega_m), -c.tau_peak, c.tau_peak);
  const double tau_hi = std::clamp(K * (omega_zero - omega_m), -c.tau_peak, c.tau_peak);
  return {tau_lo, tau_hi};
}

double Planner::motor_friction_torque(const MotorTNConfig & c, double omega_m)
{
  return c.tau_c * std::tanh(omega_m / c.omega_eps) + c.viscous_B * omega_m;
}

bool Planner::yaw_tn_accel_bounds(
  const MotorTNConfig & c, double alpha_max_cfg, double omega_m_lo, double omega_m_hi,
  double voltage_ratio, double & u_min_out, double & u_max_out)
{
  if (!c.enabled) {
    u_min_out = -alpha_max_cfg;
    u_max_out = alpha_max_cfg;
    return true;
  }

  if (
    !std::isfinite(c.inertia) || c.inertia <= 0.0 || !std::isfinite(c.tau_peak) ||
    c.tau_peak <= 0.0 || !std::isfinite(c.omega_corner) || c.omega_corner < 0.0 ||
    !std::isfinite(c.omega_max) || c.omega_max <= c.omega_corner || !std::isfinite(c.omega_eps) ||
    c.omega_eps <= 0.0 || !std::isfinite(c.eta) || c.eta <= 0.0 || c.eta > 1.0 ||
    !std::isfinite(c.tau_c) || c.tau_c < 0.0 || !std::isfinite(c.viscous_B) || c.viscous_B < 0.0 ||
    !std::isfinite(c.tau_reserve) || c.tau_reserve < 0.0 || !std::isfinite(c.omega_base_err) ||
    c.omega_base_err < 0.0 || !std::isfinite(alpha_max_cfg) || alpha_max_cfg < 0.0 ||
    !std::isfinite(omega_m_lo) || !std::isfinite(omega_m_hi) || omega_m_lo > omega_m_hi ||
    !std::isfinite(voltage_ratio) || voltage_ratio <= 0.0) {
    return false;
  }

  const auto t_lo = motor_torque_bounds(c, omega_m_lo, voltage_ratio);
  const auto t_hi = motor_torque_bounds(c, omega_m_hi, voltage_ratio);
  if (t_lo.first > t_lo.second || t_hi.first > t_hi.second) return false;

  const double L = (t_lo.first - motor_friction_torque(c, omega_m_lo) + c.tau_reserve) / c.inertia;
  const double U = (t_hi.second - motor_friction_torque(c, omega_m_hi) - c.tau_reserve) / c.inertia;
  if (!std::isfinite(L) || !std::isfinite(U) || L > U) return false;

  const double center = std::clamp(0.0, L, U);
  const double L_s = center + c.eta * (L - center);
  const double U_s = center + c.eta * (U - center);

  double u_min = std::max(-alpha_max_cfg, L_s);
  double u_max = std::min(alpha_max_cfg, U_s);
  if (u_min > u_max) {
    const double rec = std::clamp(0.0, L, U);
    u_min = rec;
    u_max = rec;
  }
  u_min_out = u_min;
  u_max_out = u_max;
  return true;
}

bool Planner::make_disp_process_cov(
  double q_var, double alpha_z, const Eigen::Vector3d & normal_w, bool normal_valid,
  Eigen::Matrix3d & Q_disp)
{
  if (!std::isfinite(q_var) || q_var < 0.0) return false;
  Q_disp = q_var * Eigen::Matrix3d::Identity();
  if (
    q_var > 0.0 && std::isfinite(alpha_z) && alpha_z > 0.0 && alpha_z < 1.0 && normal_valid &&
    normal_w.allFinite() && normal_w.squaredNorm() >= 1e-12) {
    const Eigen::Vector3d n = normal_w.normalized();
    Eigen::Matrix3d Q =
      q_var * (Eigen::Matrix3d::Identity() - (1.0 - alpha_z) * (n * n.transpose()));
    Q = 0.5 * (Q + Q.transpose()).eval();
    if (Q.allFinite()) Q_disp = Q;
  }
  return true;
}

Planner::Planner(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  yaw_offset_.store(tools::read<double>(yaml, "yaw_offset") / 57.3, std::memory_order_relaxed);
  pitch_offset_.store(tools::read<double>(yaml, "pitch_offset") / 57.3, std::memory_order_relaxed);
  if (yaml["muzzle_z_offset"]) muzzle_z_offset_ = yaml["muzzle_z_offset"].as<double>();
  if (yaml["air_k"]) air_k_ = yaml["air_k"].as<double>();
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  if (yaml["shoot_offset"]) shoot_offset_ = yaml["shoot_offset"].as<int>();
  if (yaml["fire_margin"]) fire_margin_ = yaml["fire_margin"].as<double>();
  if (yaml["outpost_fire_margin"]) {
    outpost_fire_margin_ = std::clamp(yaml["outpost_fire_margin"].as<double>(), 0.1, 1.1);
  }
  if (yaml["max_fire_angle"]) {
    const double v = yaml["max_fire_angle"].as<double>();
    if (std::isfinite(v)) max_fire_angle_ = std::clamp(v, 10.0, 82.0) / 57.3;
  }
  if (yaml["stationary_max_fire_angle"]) {
    const double v = yaml["stationary_max_fire_angle"].as<double>();
    if (std::isfinite(v)) stationary_max_fire_angle_ = std::clamp(v, 10.0, 82.0) / 57.3;
  }
  if (yaml["stationary_angle_w_lo"]) {
    const double v = yaml["stationary_angle_w_lo"].as<double>();
    if (std::isfinite(v) && v >= 0.0 && v < 1e3) stationary_angle_w_lo_ = v;
  }
  if (yaml["stationary_angle_w_hi"]) {
    const double v = yaml["stationary_angle_w_hi"].as<double>();
    if (std::isfinite(v) && v > 0.0 && v < 1e3) stationary_angle_w_hi_ = v;
  }
  // 联合校验过渡区间契约：避免缺省单侧键时将过渡宽度压到 1e-3 rad/s（近似阶跃）
  if (!(stationary_angle_w_hi_ > stationary_angle_w_lo_ + 1e-3)) {
    stationary_angle_w_hi_ = stationary_angle_w_lo_ + 1.0;
  }
  if (yaml["outpost_max_fire_angle"]) {
    const double v = yaml["outpost_max_fire_angle"].as<double>();
    if (std::isfinite(v)) outpost_max_fire_angle_ = std::clamp(v, 10.0, 82.0) / 57.3;
  }
  if (yaml["select_tb_max"]) {
    select_tb_max_ = std::clamp(yaml["select_tb_max"].as<double>(), 0.0, 0.06);
  }
  if (yaml["select_hyst_rad"]) {
    select_hyst_rad_ = std::clamp(yaml["select_hyst_rad"].as<double>(), 0.0, 0.25);
  }
  if (yaml["analytic_zero_phase_switch"]) {
    analytic_zero_phase_switch_ = yaml["analytic_zero_phase_switch"].as<bool>();
  }
  if (yaml["fire_prob_thresh"]) {
    fire_prob_thresh_.store(
      std::clamp(yaml["fire_prob_thresh"].as<double>(), 0.0, 0.999), std::memory_order_relaxed);
  }
  if (yaml["fire_prob_thresh_far"]) {
    fire_prob_thresh_far_.store(
      std::clamp(yaml["fire_prob_thresh_far"].as<double>(), 0.0, 0.999), std::memory_order_relaxed);
  }
  if (yaml["outpost_fire_prob_thresh"]) {
    outpost_fire_prob_thresh_.store(
      std::clamp(yaml["outpost_fire_prob_thresh"].as<double>(), 0.0, 0.95),
      std::memory_order_relaxed);
  }
  if (yaml["fire_prob_dist_near"]) {
    fire_prob_dist_near_ = std::max(0.1, yaml["fire_prob_dist_near"].as<double>());
  }
  if (yaml["fire_prob_dist_far"]) {
    fire_prob_dist_far_ =
      std::max(fire_prob_dist_near_ + 0.1, yaml["fire_prob_dist_far"].as<double>());
  }
  if (yaml["use_correlated_fire_prob"]) {
    use_correlated_fire_prob_.store(
      yaml["use_correlated_fire_prob"].as<bool>(), std::memory_order_relaxed);
  }
  if (yaml["fire_dp_horizon_steps"]) {
    fire_dp_horizon_steps_.store(
      std::clamp(yaml["fire_dp_horizon_steps"].as<int>(), 0, static_cast<int>(fire_dp::kMaxHorizon)),
      std::memory_order_relaxed);
  }
  if (yaml["fire_dp_lambda"]) {
    const double v = yaml["fire_dp_lambda"].as<double>();
    fire_dp_lambda_.store((v >= 0.0) ? std::clamp(v, 0.0, 1.0) : -1.0, std::memory_order_relaxed);
  }
  if (yaml["fire_dp_cooldown_s"]) {
    const double v = yaml["fire_dp_cooldown_s"].as<double>();
    fire_dp_cooldown_s_.store(
      (v > 0.0) ? std::clamp(v, DT, 1.0) : -1.0, std::memory_order_relaxed);
  }
  if (yaml["fire_dp_survival"]) {
    fire_dp_survival_.store(
      std::clamp(yaml["fire_dp_survival"].as<double>(), 0.5, 1.0), std::memory_order_relaxed);
  }
  if (yaml["fire_dp_switch_on_cost"]) {
    fire_dp_switch_on_cost_.store(
      std::max(0.0, yaml["fire_dp_switch_on_cost"].as<double>()), std::memory_order_relaxed);
  }
  if (yaml["fire_dp_switch_off_cost"]) {
    fire_dp_switch_off_cost_.store(
      std::max(0.0, yaml["fire_dp_switch_off_cost"].as<double>()), std::memory_order_relaxed);
  }
  if (yaml["fire_dp_p_floor"]) {
    const double v = yaml["fire_dp_p_floor"].as<double>();
    fire_dp_p_floor_.store(
      (std::isfinite(v) && v >= 0.0) ? std::clamp(v, 0.0, 1.0) : -1.0,
      std::memory_order_relaxed);
  }
  if (yaml["fire_dp_use_renewal"]) {
    fire_dp_use_renewal_.store(yaml["fire_dp_use_renewal"].as<bool>(), std::memory_order_relaxed);
  }
  if (yaml["use_gimbal_pred_var"]) {
    use_gimbal_pred_var_.store(yaml["use_gimbal_pred_var"].as<bool>(), std::memory_order_relaxed);
  }
  if (yaml["gun_sigma_yaw_deg"]) {
    gun_sigma_yaw_rad_.store(
      std::clamp(yaml["gun_sigma_yaw_deg"].as<double>(), 0.0, 5.0) * M_PI / 180.0,
      std::memory_order_relaxed);
  }
  if (yaml["gun_sigma_pitch_deg"]) {
    gun_sigma_pitch_rad_.store(
      std::clamp(yaml["gun_sigma_pitch_deg"].as<double>(), 0.0, 5.0) * M_PI / 180.0,
      std::memory_order_relaxed);
  }
  if (yaml["fire_delay_jitter_s"]) {
    fire_delay_jitter_s_ = std::max(0.0, yaml["fire_delay_jitter_s"].as<double>());
  }
  if (yaml["fire_delay_uniform_s"]) {
    fire_delay_uniform_s_ = std::max(0.0, yaml["fire_delay_uniform_s"].as<double>());
  }
  if (yaml["fire_delay_spike_prob"]) {
    fire_delay_spike_prob_ = std::clamp(yaml["fire_delay_spike_prob"].as<double>(), 0.0, 1.0);
  }
  if (yaml["fire_delay_spike_s"]) {
    fire_delay_spike_s_ = std::max(0.0, yaml["fire_delay_spike_s"].as<double>());
  }
  if (yaml["fire_latency_s"]) {
    fire_latency_s_ = std::clamp(yaml["fire_latency_s"].as<double>(), 0.0, 0.1);
  }
  if (yaml["fire_cold_latency_s"]) {
    const double v = yaml["fire_cold_latency_s"].as<double>();
    fire_cold_latency_s_ = (v >= 0.0) ? std::clamp(v, 0.0, 0.2) : -1.0;
  }
  if (yaml["fire_cold_idle_s"]) {
    fire_cold_idle_s_ = std::max(0.0, yaml["fire_cold_idle_s"].as<double>());
  }
  if (yaml["fire_cold_abort_lock_s"]) {
    fire_cold_abort_lock_s_ = std::max(0.0, yaml["fire_cold_abort_lock_s"].as<double>());
  }
  if (yaml["fire_stop_horizon_s"]) {
    const double v = yaml["fire_stop_horizon_s"].as<double>();
    fire_stop_horizon_s_ = (v >= 0.0) ? std::clamp(v, 0.0, 0.2) : -1.0;
  }
  auto apply_lat_env = [](const char * name, double & dst, double lo, double hi) {
    if (const char * env = std::getenv(name); env && *env) {
      char * end = nullptr;
      const double v = std::strtod(env, &end);
      if (end != env && std::isfinite(v)) dst = std::clamp(v, lo, hi);
    }
  };
  apply_lat_env("PLANNER_FIRE_LATENCY_S", fire_latency_s_, 0.0, 0.1);
  apply_lat_env("PLANNER_FIRE_COLD_LATENCY_S", fire_cold_latency_s_, -1.0, 0.2);
  apply_lat_env("PLANNER_FIRE_COLD_IDLE_S", fire_cold_idle_s_, 0.0, 2.0);
  apply_lat_env("PLANNER_FIRE_COLD_ABORT_LOCK_S", fire_cold_abort_lock_s_, 0.0, 0.5);
  apply_lat_env("PLANNER_FIRE_STOP_HORIZON_S", fire_stop_horizon_s_, -1.0, 0.2);
  set_fire_cold_latency(fire_cold_latency_s_, fire_cold_idle_s_, fire_cold_abort_lock_s_);
  if (latency_sup_.enabled()) {
    tools::logger()->info(
      "[Planner] 三态发弹延迟锁存已启用: warm={:.1f}ms, cold={:.1f}ms, idle={:.0f}ms, abort_lock={:.0f}ms, stop_horizon={:.1f}ms",
      fire_latency_s_ * 1000.0, fire_cold_latency_s_ * 1000.0, fire_cold_idle_s_ * 1000.0,
      fire_cold_abort_lock_s_ * 1000.0, fire_stop_horizon_s_ * 1000.0);
  }
  if (yaml["disp_q_normal_ratio"]) {
    const double v = yaml["disp_q_normal_ratio"].as<double>();
    if (std::isfinite(v)) disp_q_normal_ratio_ = std::clamp(v, 1e-3, 1.0);
  }
  if (const char * env = std::getenv("DISP_Q_NORMAL_RATIO"); env && *env) {
    char * end = nullptr;
    const double v = std::strtod(env, &end);
    if (end != env && *end == '\0' && std::isfinite(v)) {
      disp_q_normal_ratio_ = std::clamp(v, 1e-3, 1.0);
    } else {
      tools::logger()->warn(
        "[Planner] invalid DISP_Q_NORMAL_RATIO='{}', keeping disp_q_normal_ratio={:.4f}", env,
        disp_q_normal_ratio_);
    }
  }
  tools::logger()->info("[Planner] disp_q_normal_ratio={:.4f}", disp_q_normal_ratio_);
  if (yaml["bullet_radius"]) {
    const double v = yaml["bullet_radius"].as<double>();
    if (std::isfinite(v)) bullet_radius_ = std::clamp(v, 0.0, 0.05);
  }
  if (yaml["default_bullet_speed"]) {
    const double v = yaml["default_bullet_speed"].as<double>();
    if (std::isfinite(v)) default_bullet_speed_ = std::clamp(v, 10.0, 30.0);
  }
  if (yaml["max_fire_rate_hz"]) {
    max_fire_rate_hz_.store(
      std::clamp(yaml["max_fire_rate_hz"].as<double>(), 1.0, 25.0), std::memory_order_relaxed);
  }
  if (yaml["min_fire_rate_hz"]) {
    min_fire_rate_hz_.store(
      std::clamp(
        yaml["min_fire_rate_hz"].as<double>(), 1.0,
        max_fire_rate_hz_.load(std::memory_order_relaxed)),
      std::memory_order_relaxed);
  }
  decision_speed_ = tools::read<double>(yaml, "decision_speed");
  high_speed_delay_time_ = tools::read<double>(yaml, "high_speed_delay_time");
  low_speed_delay_time_ = tools::read<double>(yaml, "low_speed_delay_time");

  setup_yaw_solver(config_path);
  setup_pitch_solver(config_path);

  constexpr double R2D = 180.0 / M_PI;
  constexpr double D2R = M_PI / 180.0;
  auto & rp = tools::RuntimeParams::instance();
  rp.add(
    "planner.yaw_offset", "Planner 偏航零偏 (deg)", -15.0, 15.0,
    [this] { return yaw_offset_.load(std::memory_order_relaxed) * R2D; },
    [this](double v) { yaw_offset_.store(v * D2R, std::memory_order_relaxed); }, "yaw_offset");
  rp.add(
    "planner.pitch_offset", "Planner 俯仰零偏 (deg)", -15.0, 15.0,
    [this] { return pitch_offset_.load(std::memory_order_relaxed) * R2D; },
    [this](double v) { pitch_offset_.store(v * D2R, std::memory_order_relaxed); }, "pitch_offset");
  rp.add(
    "planner.fire_prob_thresh", "近距/固定命中概率开火阈值 (0=关闭)", 0.0, 0.99,
    [this] { return fire_prob_thresh_.load(std::memory_order_relaxed); },
    [this](double v) { fire_prob_thresh_.store(std::clamp(v, 0.0, 0.999), std::memory_order_relaxed); },
    "fire_prob_thresh");
  rp.add(
    "planner.fire_prob_thresh_far", "远距 Peek 命中概率阈值 (0=不随距离插值)", 0.0, 0.99,
    [this] { return fire_prob_thresh_far_.load(std::memory_order_relaxed); },
    [this](double v) {
      fire_prob_thresh_far_.store(std::clamp(v, 0.0, 0.999), std::memory_order_relaxed);
    },
    "fire_prob_thresh_far");
  rp.add(
    "planner.outpost_fire_prob_thresh", "前哨站最大 DPS 命中概率阈值 (0=复用常规近距阈值)", 0.0, 0.95,
    [this] { return outpost_fire_prob_thresh_.load(std::memory_order_relaxed); },
    [this](double v) {
      outpost_fire_prob_thresh_.store(std::clamp(v, 0.0, 0.95), std::memory_order_relaxed);
    },
    "outpost_fire_prob_thresh");
  rp.add(
    "planner.gun_sigma_yaw", "弹道偏航散布标准差 (deg)", 0.0, 5.0,
    [this] { return gun_sigma_yaw_rad_.load(std::memory_order_relaxed) * R2D; },
    [this](double v) {
      gun_sigma_yaw_rad_.store(std::clamp(v, 0.0, 5.0) * D2R, std::memory_order_relaxed);
    },
    "gun_sigma_yaw_deg");
  rp.add(
    "planner.gun_sigma_pitch", "弹道俯仰散布标准差 (deg)", 0.0, 5.0,
    [this] { return gun_sigma_pitch_rad_.load(std::memory_order_relaxed) * R2D; },
    [this](double v) {
      gun_sigma_pitch_rad_.store(std::clamp(v, 0.0, 5.0) * D2R, std::memory_order_relaxed);
    },
    "gun_sigma_pitch_deg");
  rp.add(
    "planner.fire_mode", "火控战术模式 (0=常规, 1=爆发收割-0.15, 2=省弹控eta+0.08)", 0.0, 2.0,
    [this] { return static_cast<double>(fire_tactical_mode_.load(std::memory_order_relaxed)); },
    [this](double v) {
      fire_tactical_mode_.store(std::clamp(static_cast<int>(std::lround(v)), 0, 2),
                                std::memory_order_relaxed);
    },
    "", 1.0);
  rp.add(
    "planner.level_phase", "步兵等级阶段 (0=未知, 1=未满级发育-0.08, 2=已封顶+0.05)", 0.0, 2.0,
    [this] { return static_cast<double>(level_phase_.load(std::memory_order_relaxed)); },
    [this](double v) {
      level_phase_.store(std::clamp(static_cast<int>(std::lround(v)), 0, 2),
                         std::memory_order_relaxed);
    },
    "", 1.0);
  rp.add(
    "planner.armor_zone", "§5.2 目标加固区 (0=默认, 1=未加固x1.5 -0.08, 2=已加固x0.5 +0.12)", 0.0, 2.0,
    [this] { return static_cast<double>(armor_zone_.load(std::memory_order_relaxed)); },
    [this](double v) {
      armor_zone_.store(std::clamp(static_cast<int>(std::lround(v)), 0, 2),
                        std::memory_order_relaxed);
    },
    "", 1.0);
  rp.add(
    "planner.heat_ratio", "下位机上报枪口热量占比 [0, 1] (>0.7 非爆发时自动抬高阈值保必中)", 0.0, 1.0,
    [this] { return heat_ratio_.load(std::memory_order_relaxed); },
    [this](double v) { heat_ratio_.store(std::clamp(v, 0.0, 1.0), std::memory_order_relaxed); },
    "", 0.05);
  rp.add(
    "planner.max_fire_rate_hz", "单块装甲板防吞弹建议射频上限 (Hz)", 1.0, 25.0,
    [this] { return max_fire_rate_hz_.load(std::memory_order_relaxed); },
    [this](double v) {
      const double hi = std::clamp(v, 1.0, 25.0);
      max_fire_rate_hz_.store(hi, std::memory_order_relaxed);
      if (min_fire_rate_hz_.load(std::memory_order_relaxed) > hi) {
        min_fire_rate_hz_.store(hi, std::memory_order_relaxed);
      }
    },
    "max_fire_rate_hz", 1.0);
}

double Planner::fire_shadow_price(double dist_m, bool is_outpost) const
{
  const double explicit_lambda = fire_dp_lambda_.load(std::memory_order_relaxed);
  if (explicit_lambda >= 0.0) {
    const auto mode =
      static_cast<FireTacticalMode>(fire_tactical_mode_.load(std::memory_order_relaxed));
    const double heat = heat_ratio_.load(std::memory_order_relaxed);
    double lam = explicit_lambda;
    if (mode == FireTacticalMode::Burst) {
      lam *= 0.65;
    } else if (heat > 0.70) {
      const double bump = is_outpost ? 0.15 : 0.08;
      lam += bump * std::clamp((heat - 0.70) / 0.30, 0.0, 1.0);
    }
    return std::clamp(lam, 0.0, 0.98);
  }
  return effective_fire_thresh(dist_m, is_outpost);
}

double Planner::effective_fire_thresh(double dist_m, bool is_outpost) const
{
  const double p_near = fire_prob_thresh_.load(std::memory_order_relaxed);
  if (p_near <= 1e-6) return 0.0;

  const auto mode = static_cast<FireTacticalMode>(fire_tactical_mode_.load(std::memory_order_relaxed));
  const double heat = heat_ratio_.load(std::memory_order_relaxed);

  // 前哨站最大 DPS 解：固定建筑不还手、不逃跑，不走远距 Peek 抬升与等级发育偏置；
  // 热量充裕时按低门槛全速拆塔，仅在热量接近上限 (>0.70) 且非爆发模式时平滑抬高阈值，
  // 把剩余热量集中分配到高 p_hit 正对窗口，最大化热量受限下的长期平均 DPS。
  if (is_outpost) {
    const double p_out = outpost_fire_prob_thresh_.load(std::memory_order_relaxed);
    double base = (p_out > 1e-6) ? p_out : p_near;
    double delta = 0.0;
    switch (mode) {
      case FireTacticalMode::Burst: delta -= 0.10; break;
      case FireTacticalMode::Eco:   delta += 0.08; break;
      default: break;
    }
    if (mode != FireTacticalMode::Burst && heat > 0.70) {
      delta += 0.15 * std::clamp((heat - 0.70) / 0.30, 0.0, 1.0);
    }
    return std::clamp(base + delta, 0.25, 0.90);
  }

  double base = p_near;
  const double p_far = fire_prob_thresh_far_.load(std::memory_order_relaxed);
  // 强制爆发模式（电控上传高 DPS 标志位）：不管远近统一按近距基准下压阈值，跳过远距省弹抬升；
  // 默认/省弹模式下，远距离平滑抬升至 fire_prob_thresh_far 以过滤低概率废弹。
  if (mode != FireTacticalMode::Burst && p_far > 1e-6) {
    const double span = std::max(0.1, fire_prob_dist_far_ - fire_prob_dist_near_);
    const double alpha = std::clamp((dist_m - fire_prob_dist_near_) / span, 0.0, 1.0);
    base = p_near + alpha * (p_far - p_near);
  }

  double delta = 0.0;
  switch (static_cast<LevelPhase>(level_phase_.load(std::memory_order_relaxed))) {
    case LevelPhase::Leveling: delta -= 0.08; break;
    case LevelPhase::Capped:   delta += 0.05; break;
    default: break;
  }
  switch (mode) {
    case FireTacticalMode::Burst: delta -= 0.20; break;
    case FireTacticalMode::Eco:   delta += 0.08; break;
    default: break;
  }
  switch (static_cast<ArmorZone>(armor_zone_.load(std::memory_order_relaxed))) {
    case ArmorZone::Unreinforced: delta -= 0.08; break;
    case ArmorZone::Reinforced:   delta += 0.12; break;
    default: break;
  }

  // 高热量保护协同：非强制爆发模式下，热量占比 > 0.70 时平滑抬高阈值（至多 +0.08），
  // 把最后宝贵热量留给高命中概率窗口；硬限幅与防超热仍由电控 1 kHz 闭环兜底。
  if (mode != FireTacticalMode::Burst && heat > 0.70) {
    delta += 0.08 * std::clamp((heat - 0.70) / 0.30, 0.0, 1.0);
  }

  const double min_thresh = (mode == FireTacticalMode::Burst) ? 0.35 : 0.45;
  return std::clamp(base + delta, min_thresh, 0.90);
}

double Planner::effective_max_fire_angle(double target_w, bool is_outpost) const
{
  if (is_outpost) return outpost_max_fire_angle_;
  const double spin_angle = max_fire_angle_;
  if (!std::isfinite(target_w)) return spin_angle;
  const double stat_angle = std::max(spin_angle, stationary_max_fire_angle_);
  const double abs_w = std::abs(target_w);
  const double w_lo = stationary_angle_w_lo_;
  const double w_hi = (stationary_angle_w_hi_ > w_lo + 1e-3) ? stationary_angle_w_hi_ : (w_lo + 1.0);
  const double span = w_hi - w_lo;
  if (!(std::isfinite(span) && span > 0.0)) return spin_angle;
  const double alpha = std::clamp((abs_w - w_lo) / span, 0.0, 1.0);
  return stat_angle + alpha * (spin_angle - stat_angle);
}

float Planner::recommend_fire_rate_hz(
  double p_hit, double eff_thresh, bool plate_switched, bool is_outpost) const
{
  const double max_hz = max_fire_rate_hz_.load(std::memory_order_relaxed);
  const double min_hz = std::min(min_fire_rate_hz_.load(std::memory_order_relaxed), max_hz);
  const auto mode = static_cast<FireTacticalMode>(fire_tactical_mode_.load(std::memory_order_relaxed));

  // 强制爆发模式（操作手按键或雷达残血触发）或刚切换至新装甲板（独立检测死区）：
  // 直接输出单板防吞弹上限射频
  if (mode == FireTacticalMode::Burst || plate_switched) {
    return static_cast<float>(max_hz);
  }

  const double heat = heat_ratio_.load(std::memory_order_relaxed);
  // 前哨站最大 DPS 解：热量充裕时满射频输出，避免窗口边缘降频损失有效 DPS
  if (is_outpost) {
    double rate = max_hz;
    if (heat > 0.70) {
      const double h_alpha = std::clamp((heat - 0.70) / 0.30, 0.0, 1.0);
      rate = rate - h_alpha * (rate - min_hz);
    }
    return static_cast<float>(std::clamp(rate, min_hz, max_hz));
  }

  const double ref_t = (eff_thresh > 1e-6) ? eff_thresh : 0.70;
  const double span = std::max(0.05, 0.92 - ref_t);
  const double alpha = std::clamp((p_hit - ref_t) / span, 0.0, 1.0);
  double rate = min_hz + alpha * (max_hz - min_hz);

  if (heat > 0.70) {
    const double h_alpha = std::clamp((heat - 0.70) / 0.30, 0.0, 1.0);
    rate = rate - h_alpha * (rate - min_hz);
  }
  return static_cast<float>(std::clamp(rate, min_hz, max_hz));
}

Eigen::Vector3d Planner::muzzle_offset_in_world(double yaw, double pitch, double roll) const
{
  Eigen::Vector3d m_in_g = active_self_motion_.muzzle_in_gimbal;
  if (m_in_g.squaredNorm() < 1e-12) {
    m_in_g = Eigen::Vector3d(0.0, 0.0, muzzle_z_offset_);
  }
  if (m_in_g.squaredNorm() < 1e-12) return Eigen::Vector3d::Zero();

  const Eigen::Matrix3d R_g2w =
    (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
     Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
     Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
  return R_g2w * m_in_g;
}

bool Planner::check_ballistic_hit(
  const Target & hit_target, double bullet_speed, double fly_time, double muzzle_yaw,
  double muzzle_pitch, FireDiagnostics * out_diag, double eff_latency_s) const
{
  const double lat_s =
    (eff_latency_s >= 0.0 && std::isfinite(eff_latency_s)) ? eff_latency_s : fire_latency_s_;
  const auto plates = hit_target.armor_xyzayp_list();
  if (plates.empty()) return false;

  const double armor_w = (hit_target.armor_type == ArmorType::big) ? 0.230 : 0.135;
  const double armor_h = (hit_target.armor_type == ArmorType::big) ? 0.127 : 0.125;
  const double half_w = 0.5 * armor_w;
  const double half_h = 0.5 * armor_h;
  const bool is_outpost = (hit_target.name == ArmorName::outpost);
  const double mount_pitch = is_outpost ? (-15.0 * M_PI / 180.0) : (15.0 * M_PI / 180.0);
  const double eff_margin = is_outpost ? outpost_fire_margin_ : fire_margin_;
  const double allow_half_w = std::max(0.0, eff_margin * half_w);
  const double allow_half_h = std::max(0.0, eff_margin * half_h);

  // 考虑我方滚转角 roll 带来的炮口 3D 偏移，以及我方世界系线速度 self_vel 与空气阻力 air_k_
  const Eigen::Vector3d muzzle_pos =
    muzzle_offset_in_world(muzzle_yaw, muzzle_pitch, active_self_motion_.roll);
  const double pitch_up = -muzzle_pitch;

  // 在 fly_time 附近取两段 3D 弹道微段（共覆盖 ±0.03s ≈ ±0.75m），既准确包含重力/阻力弯曲，
  // 也能正确检测换板过渡期间相邻装甲板的命中窗口。
  const double t_mid = std::max(0.005, fly_time);
  const double t_lo = std::max(0.001, t_mid - 0.030);
  const double t_hi = t_mid + 0.030;
  const Eigen::Vector3d p_lo =
    muzzle_pos +
    tools::ballistic_point_3d(
      bullet_speed, muzzle_yaw, pitch_up, active_self_motion_.vel, air_k_, t_lo);
  const Eigen::Vector3d p_mid =
    muzzle_pos +
    tools::ballistic_point_3d(
      bullet_speed, muzzle_yaw, pitch_up, active_self_motion_.vel, air_k_, t_mid);
  const Eigen::Vector3d p_hi =
    muzzle_pos +
    tools::ballistic_point_3d(
      bullet_speed, muzzle_yaw, pitch_up, active_self_motion_.vel, air_k_, t_hi);

  // 估算敌方机身遮挡圆柱（防止误判穿透机身打中背面/侧后装甲）
  Eigen::Vector3d body_center = Eigen::Vector3d::Zero();
  double body_radius = 0.0;
  const bool has_body = (plates.size() >= 2);
  if (has_body) {
    for (const auto & p : plates) body_center += p.head<3>();
    body_center /= static_cast<double>(plates.size());
    double min_r = 1e9;
    for (const auto & p : plates) {
      min_r = std::min(min_r, (p.head<3>() - body_center).head<2>().norm());
    }
    body_radius = std::max(0.06, min_r - 0.055);
  }

  const Eigen::Vector3d segs[2][2] = {{p_lo, p_mid}, {p_mid, p_hi}};
  const double cos_max_inc =
    std::cos(effective_max_fire_angle(hit_target.ekf_x()[7], is_outpost));
  const double prob_thresh = fire_prob_thresh_.load(std::memory_order_relaxed);
  const bool use_prob = (prob_thresh > 1e-6);

  // Layer 2 物理不确定度参数：融合弹道实测散布 + EKF 协方差 + 发弹延迟抖动
  const double bullet_radius = bullet_radius_;  // 默认 17mm (0.0085m)，42mm 通过 YAML 设为 0.021m
  constexpr double SIGMA_MIN = 0.005;           // 5 mm 最小数值保护
  const double eff_half_w = half_w + bullet_radius;
  const double eff_half_h = half_h + bullet_radius;
  const double gun_sy = gun_sigma_yaw_rad_.load(std::memory_order_relaxed);
  const double gun_sp = gun_sigma_pitch_rad_.load(std::memory_order_relaxed);

  const auto & x = hit_target.ekf_x();
  const auto & P = hit_target.ekf().P;
  const double target_w = std::abs(x[7]);
  const double target_r = std::clamp(x[8], 0.12, 0.45);
  double sig_pos_xy = 0.0, sig_pos_z = 0.0, sig_phase = 0.0, sig_r = 0.0;
  if (P.rows() >= 9 && P.cols() >= 9) {
    sig_pos_xy = std::sqrt(std::max(0.0, 0.5 * (P(0, 0) + P(2, 2))));
    sig_pos_z = std::sqrt(std::max(0.0, P(4, 4)));
    // hit_target 已经 predict 到命中时刻 (now + fly_time)，P(6,6) 已含飞行时间内的相位方差传播
    sig_phase = std::sqrt(std::max(0.0, P(6, 6)));
    sig_r = std::sqrt(std::max(0.0, P(8, 8)));
  }
  const double sig_y_delay = target_r * target_w * fire_delay_jitter_s_;
  const double sig_y_phase = target_r * sig_phase;

  auto gauss_interval_prob = [](double mu, double half_span, double sigma) -> double {
    const double inv_s2 = 1.0 / (std::sqrt(2.0) * std::max(1e-5, sigma));
    return 0.5 * (std::erf((half_span - mu) * inv_s2) - std::erf((-half_span - mu) * inv_s2));
  };

  double best_norm_r = 1e9;
  bool has_near_hit = false;
  int near_plate_id = -1;
  double near_y_norm = 0.0, near_z_norm = 0.0, near_cos_inc = 0.0, near_dist = 0.0;
  double best_p_phys = 0.0;
  double best_sig_y = SIGMA_MIN, best_sig_y_ekf = 0.0, best_sig_z = SIGMA_MIN, best_rho = 0.0;
  bool margin_hit = false;
  int margin_plate_id = -1;
  double margin_y_norm = 0.0, margin_z_norm = 0.0, margin_cos_inc = 0.0, margin_dist = 0.0;
  double margin_p_phys = 0.0, margin_sig_y = SIGMA_MIN, margin_sig_y_ekf = 0.0,
         margin_sig_z = SIGMA_MIN;

  for (int s = 0; s < 2; ++s) {
    const Eigen::Vector3d & seg_a = segs[s][0];
    const Eigen::Vector3d & seg_b = segs[s][1];
    const Eigen::Vector3d seg_dir = seg_b - seg_a;
    const double seg_len = seg_dir.norm();
    if (seg_len < 1e-6) continue;

    double body_alpha = 2.0;
    const bool hit_body =
      has_body &&
      segment_hits_cylinder(
        seg_a, seg_b, body_center, body_radius, body_center.z() - 0.16, body_center.z() + 0.22,
        body_alpha);

    for (size_t pi = 0; pi < plates.size(); ++pi) {
      const auto & plate = plates[pi];
      const Eigen::Vector3d center = plate.head<3>();
      const Eigen::Matrix3d R = armor_plate_rotation(plate[4], plate[5], plate[3], mount_pitch);
      const Eigen::Vector3d a = R.transpose() * (seg_a - center);
      const Eigen::Vector3d b = R.transpose() * (seg_b - center);

      // 仅允许正面入射（装甲局部系 -X 为正面外法向，弹丸由 -X 飞向 +X）
      const double dx = b.x() - a.x();
      if (dx <= 1e-6) continue;
      if (a.x() > 0.0 || b.x() < 0.0) continue;

      const double cos_inc = dx / seg_len;
      const double alpha = std::clamp(-a.x() / dx, 0.0, 1.0);
      if (hit_body && alpha > body_alpha + 1e-4) continue;

      const Eigen::Vector3d hit = a + alpha * (b - a);
      const double y_norm = hit.y() / half_w;
      const double z_norm = hit.z() / half_h;
      const double plate_dist = (center - muzzle_pos).norm();

      // 计算该装甲板的物理不确定度命中概率 P_phys（完整 J_x P J_x^T 斜投影 + 共享延迟抖动 + 初速抖动）
      const double cos_safe = std::max(0.25, cos_inc);
      const Eigen::Vector3d u_dir = seg_dir / seg_len;
      const Eigen::Vector3d n_in = R.col(0);
      Eigen::Matrix<double, 2, 3> E_T;
      E_T.row(0) = R.col(1).transpose();
      E_T.row(1) = R.col(2).transpose();
      const Eigen::Matrix3d M_oblique =
        Eigen::Matrix3d::Identity() - (u_dir * n_in.transpose()) / cos_safe;
      const Eigen::Matrix<double, 2, 3> A_loc = E_T * M_oblique;

      Eigen::Matrix<double, 3, 13> J_plate = Eigen::Matrix<double, 3, 13>::Zero();
      J_plate(0, 0) = 1.0;
      J_plate(1, 2) = 1.0;
      J_plate(2, 4) = 1.0;
      const double ang = plate[3];
      const double ca = std::cos(ang);
      const double sa = std::sin(ang);
      if (plates.size() == 3) {
        const double r_i = x[8];
        J_plate.col(6) = Eigen::Vector3d(r_i * sa, -r_i * ca, 0.0);
        J_plate.col(8) = Eigen::Vector3d(-ca, -sa, 0.0);
        if (pi == 1) J_plate(2, 9) = 1.0;
        if (pi == 2) J_plate(2, 10) = 1.0;
      } else {
        const bool use_lh =
          (plates.size() == 2) ? (pi == 1) : (plates.size() == 4 && (pi == 1 || pi == 3));
        const double r_i = use_lh ? (x[8] + x[9]) : x[8];
        const double cr_ring = std::cos(plate[4]);
        const double sr_ring = std::sin(plate[4]);
        const double cp_ring = std::cos(plate[5]);
        const double sp_ring = std::sin(plate[5]);
        Eigen::Matrix3d R_ring;
        R_ring << cp_ring, sr_ring * sp_ring, cr_ring * sp_ring,
          0.0, cr_ring, -sr_ring,
          -sp_ring, sr_ring * cp_ring, cr_ring * cp_ring;
        J_plate.col(6) = R_ring * Eigen::Vector3d(r_i * sa, -r_i * ca, 0.0);
        const Eigen::Vector3d d_r = R_ring * Eigen::Vector3d(-ca, -sa, 0.0);
        J_plate.col(8) = d_r;
        if (use_lh) {
          J_plate.col(9) = d_r;
          J_plate.col(10) = R_ring.col(2);
        }
      }

      Eigen::Matrix2d Sigma_loc = Eigen::Matrix2d::Zero();
      if (P.rows() >= 13 && P.cols() >= 13) {
        const Eigen::Matrix<double, 2, 13> J_x = -A_loc * J_plate;
        Sigma_loc.noalias() += J_x * P.topLeftCorner<13, 13>() * J_x.transpose();
      } else {
        const double sin_inc = std::sqrt(std::max(0.0, 1.0 - cos_inc * cos_inc));
        const double sig_y_pos = sig_pos_xy / cos_safe;
        const double sig_y_rad = sig_r * (sin_inc / cos_safe);
        Sigma_loc(0, 0) += sig_y_pos * sig_y_pos + sig_y_phase * sig_y_phase + sig_y_rad * sig_y_rad;
        Sigma_loc(1, 1) += sig_pos_z * sig_pos_z;
      }
      const double sig_y_ekf = std::sqrt(std::max(0.0, Sigma_loc(0, 0)));

      // 共享发射延迟抖动：平动与自转在三维合并后统一斜投影，保留交叉相关性
      Eigen::Vector3d v_plate(
        x[1] - active_self_motion_.vel.x(),
        x[3] - active_self_motion_.vel.y(),
        x[5] - active_self_motion_.vel.z());
      v_plate += J_plate.col(6) * x[7];
      const Eigen::Vector2d j_tau = -A_loc * v_plate;
      Sigma_loc.noalias() +=
        (fire_delay_jitter_s_ * fire_delay_jitter_s_) * (j_tau * j_tau.transpose());

      // 炮口随机散布 + 弹速抖动（0.35 m/s 重力下坠）+ 可选在线执行器预测残差二阶矩
      const double sig_y_gun = (plate_dist * gun_sy) / cos_safe;
      const double sig_z_gun = plate_dist * gun_sp;
      const double sig_z_v0 = (9.81 * fly_time * fly_time / std::max(10.0, bullet_speed)) * 0.35;
      Sigma_loc(0, 0) += sig_y_gun * sig_y_gun + SIGMA_MIN * SIGMA_MIN;
      Sigma_loc(1, 1) += sig_z_gun * sig_z_gun + sig_z_v0 * sig_z_v0 + SIGMA_MIN * SIGMA_MIN;
      if (use_gimbal_pred_var_.load(std::memory_order_relaxed)) {
        const double pmse_y = std::isfinite(gimbal_pred_mse_yaw_) ? std::max(0.0, gimbal_pred_mse_yaw_) : 0.0;
        const double pmse_p = std::isfinite(gimbal_pred_mse_pitch_) ? std::max(0.0, gimbal_pred_mse_pitch_) : 0.0;
        const double d_cos = plate_dist / cos_safe;
        Sigma_loc(0, 0) += (d_cos * d_cos) * pmse_y;
        Sigma_loc(1, 1) += (plate_dist * plate_dist) * pmse_p;
      }

      // 移动底盘前瞻位移不确定度：
      // - 若上游 BaseMotionEstimator 已提供联合协方差 P_va，则严格传播 J*P_va*J^T + q_j*T^5/20*I；
      // - 否则回退为经验膨胀（静止时严格为零）；
      // 两种路径均保留完整 2x2 斜投影矩阵 A_loc * cov * A_loc^T 的非对角交叉项。
      const double base_v_xy = active_self_motion_.vel.head<2>().norm();
      const double base_a_xy = active_self_motion_.acc.head<2>().norm();
      const Eigen::Matrix2d A_xy = A_loc.leftCols<2>();
      if (active_self_motion_.has_cov_va) {
        const double T_b = std::max(0.0, fly_time + lat_s);
        Eigen::Matrix3d cov_disp = Eigen::Matrix3d::Zero();
        if (active_self_motion_.acc_tau_s > 1e-4) {
          const double lam = 1.0 / active_self_motion_.acc_tau_s;
          const double x = lam * T_b;
          const double coeff_a =
            (x < 1e-3) ? (0.5 * T_b * T_b * (1.0 - x / 3.0 + x * x / 12.0))
                       : ((x + std::expm1(-x)) / (lam * lam));
          Eigen::Matrix<double, 3, 6> J_ou = Eigen::Matrix<double, 3, 6>::Zero();
          J_ou.block<3, 3>(0, 0) = T_b * Eigen::Matrix3d::Identity();
          J_ou.block<3, 3>(0, 3) = coeff_a * Eigen::Matrix3d::Identity();
          cov_disp = J_ou * active_self_motion_.cov_va * J_ou.transpose();
          const double q_b = std::max(0.0, active_self_motion_.jerk_psd);
          double q_var = 0.0;
          if (x < 0.1) {
            double s = -2024.0 / 479001600.0;
            s = 1002.0 / 39916800.0 + x * s;
            s = -492.0 / 3628800.0 + x * s;
            s = 238.0 / 362880.0 + x * s;
            s = -1.0 / 360.0 + x * s;
            s = 5.0 / 504.0 + x * s;
            s = -1.0 / 36.0 + x * s;
            s = 1.0 / 20.0 + x * s;
            const double t2 = T_b * T_b;
            q_var = q_b * t2 * t2 * T_b * s;
          } else {
            const double ex = std::exp(-x);
            const double f =
              x * x * x / 3.0 - x * x + x - 2.0 * x * ex - 0.5 * std::expm1(-2.0 * x);
            q_var = q_b / std::pow(lam, 5) * std::max(0.0, f);
          }
          Eigen::Matrix3d Q_disp = Eigen::Matrix3d::Zero();
          if (make_disp_process_cov(
                q_var, disp_q_normal_ratio_, active_self_motion_.normal_w,
                active_self_motion_.normal_valid, Q_disp)) {
            cov_disp += Q_disp;
          }
        } else {
          Eigen::Matrix<double, 3, 6> J_b = Eigen::Matrix<double, 3, 6>::Zero();
          J_b.block<3, 3>(0, 0) = T_b * Eigen::Matrix3d::Identity();
          J_b.block<3, 3>(0, 3) = (0.5 * T_b * T_b) * Eigen::Matrix3d::Identity();
          cov_disp = J_b * active_self_motion_.cov_va * J_b.transpose();
          const double t5 = T_b * T_b * T_b * T_b * T_b;
          const double q_var = std::max(0.0, active_self_motion_.jerk_psd) * t5 / 20.0;
          Eigen::Matrix3d Q_disp = Eigen::Matrix3d::Zero();
          if (make_disp_process_cov(
                q_var, disp_q_normal_ratio_, active_self_motion_.normal_w,
                active_self_motion_.normal_valid, Q_disp)) {
            cov_disp += Q_disp;
          }
        }
        // 使用完整 2x3 斜投影 A_loc * cov_disp * A_loc^T，兼容 RMUC 斜坡非零 roll/pitch 时的
        // Z 方向位移方差与 XZ/YZ 交叉协方差。
        Sigma_loc.noalias() += A_loc * cov_disp * A_loc.transpose();
      } else if (base_v_xy > 0.05 || base_a_xy > 0.20) {
        const double T_b = std::max(0.0, fly_time + lat_s);
        const double d_age = std::clamp(active_self_motion_.snapshot_age_s, 0.0, 0.15);
        const double sig_vb = 0.06 * base_v_xy + 0.03;
        const double sig_ab = 0.45 * base_a_xy + 0.60;
        const double sig_pb =
          std::hypot(T_b * sig_vb, (0.5 * T_b * T_b + d_age * T_b) * sig_ab);
        Sigma_loc.noalias() += (sig_pb * sig_pb) * (A_xy * A_xy.transpose());
      }

      const double var_y =
        std::isfinite(Sigma_loc(0, 0)) ? std::max(0.0, Sigma_loc(0, 0)) : 0.0;
      const double var_z =
        std::isfinite(Sigma_loc(1, 1)) ? std::max(0.0, Sigma_loc(1, 1)) : 0.0;
      const double sig_y = std::sqrt(std::max(SIGMA_MIN * SIGMA_MIN, var_y));
      const double sig_z = std::sqrt(std::max(SIGMA_MIN * SIGMA_MIN, var_z));
      const double raw_cov = std::isfinite(Sigma_loc(0, 1)) ? Sigma_loc(0, 1) : 0.0;
      const double max_cov = std::sqrt(var_y * var_z);
      const double cov_tol = 1e-12 * std::max(1.0, var_y * var_z);
      // 仅容许浮点舍入引起的微小越界；显著非 PSD 时置零协方差避免掩盖上游异常
      const double cov_safe =
        (std::abs(raw_cov) <= max_cov + cov_tol) ? std::clamp(raw_cov, -max_cov, max_cov) : 0.0;
      const double rho = std::clamp(cov_safe / (sig_y * sig_z), -1.0, 1.0);
      const bool use_corr = use_correlated_fire_prob_.load(std::memory_order_relaxed);
      const bool has_non_gauss =
        (fire_delay_uniform_s_ > 0.0) ||
        (fire_delay_spike_prob_ > 0.0 && fire_delay_spike_s_ > 0.0);
      double p_plate = 0.0;
      if (use_corr || has_non_gauss) {
        // 精确剪切降维：保留 Sigma_loc 相关系数 rho，统一处理相关高斯 / 均匀相位 / 伯努利重尾尖峰
        const double half_tu = 0.5 * fire_delay_uniform_s_;
        // 与均值为 0 的对称展开对齐：hit 已经按期望延迟预测，均匀分量取 U(-T_u/2, T_u/2)
        delay_prob::RectProblem rp{
          hit.y(), hit.z(), sig_y, sig_z, rho, half_tu * j_tau.x(), half_tu * j_tau.y(),
          eff_half_w, eff_half_h};
        p_plate = delay_prob::probability_shear_with_spike(
          rp, fire_delay_spike_prob_, fire_delay_spike_s_ * j_tau.x(),
          fire_delay_spike_s_ * j_tau.y());
      } else {
        p_plate =
          gauss_interval_prob(hit.y(), eff_half_w, sig_y) *
          gauss_interval_prob(hit.z(), eff_half_h, sig_z);
      }

      if (cos_inc >= cos_max_inc && p_plate > best_p_phys) {
        best_p_phys = p_plate;
        best_sig_y = sig_y;
        best_sig_y_ekf = sig_y_ekf;
        best_sig_z = sig_z;
        best_rho = rho;
        near_plate_id = static_cast<int>(pi);
        near_y_norm = y_norm;
        near_z_norm = z_norm;
        near_cos_inc = cos_inc;
        near_dist = plate_dist;
        has_near_hit = true;
      } else if (!has_near_hit && std::abs(y_norm) <= 1.25 && std::abs(z_norm) <= 1.25) {
        const double nr = std::hypot(y_norm, z_norm);
        if (nr < best_norm_r) {
          best_norm_r = nr;
          has_near_hit = true;
          near_plate_id = static_cast<int>(pi);
          near_y_norm = y_norm;
          near_z_norm = z_norm;
          near_cos_inc = cos_inc;
          near_dist = plate_dist;
          best_p_phys = p_plate;
          best_sig_y = sig_y;
          best_sig_y_ekf = sig_y_ekf;
          best_sig_z = sig_z;
          best_rho = rho;
        }
      }

      // 真实 3D 入射角检查（含敌方倾角与弹道俯仰角）
      if (cos_inc < cos_max_inc) continue;

      if (!use_prob && std::abs(hit.y()) <= allow_half_w && std::abs(hit.z()) <= allow_half_h) {
        if (!margin_hit || p_plate > margin_p_phys) {
          margin_hit = true;
          margin_plate_id = static_cast<int>(pi);
          margin_y_norm = y_norm;
          margin_z_norm = z_norm;
          margin_cos_inc = cos_inc;
          margin_dist = plate_dist;
          margin_p_phys = p_plate;
          margin_sig_y = sig_y;
          margin_sig_y_ekf = sig_y_ekf;
          margin_sig_z = sig_z;
        }
      }
    }
  }

  if (use_prob) {
    const double p_hit = has_near_hit ? best_p_phys : 0.0;
    const double eff_thresh =
      has_near_hit ? effective_fire_thresh(near_dist, is_outpost) : prob_thresh;
    if (out_diag && has_near_hit) {
      out_diag->valid = true;
      out_diag->hit_y_norm = near_y_norm;
      out_diag->hit_z_norm = near_z_norm;
      out_diag->cos_inc = near_cos_inc;
      out_diag->dist = near_dist;
      out_diag->p_phys = best_p_phys;
      out_diag->delta_logit = 0.0;
      out_diag->p_hit = p_hit;
      out_diag->eff_thresh = eff_thresh;
      out_diag->hit_plate_id = near_plate_id;
      out_diag->sigma_y_m = best_sig_y;
      out_diag->sigma_y_ekf_m = best_sig_y_ekf;
      out_diag->sigma_z_m = best_sig_z;
      out_diag->rho_yz = best_rho;
      out_diag->shadow_price = fire_shadow_price(near_dist, is_outpost);
    }
    const bool in_plate_geo =
      has_near_hit && (near_cos_inc >= cos_max_inc) &&
      (std::abs(near_y_norm) <= 1.0) && (std::abs(near_z_norm) <= 1.0);
    const double hyst_thresh = last_prob_fire_ ? std::max(0.35, eff_thresh - 0.09) : eff_thresh;
    bool fire_ok = in_plate_geo && (p_hit >= hyst_thresh);
    if (fire_ok) {
      fire_hold_cnt_ = 2;
    } else if (
      fire_hold_cnt_ > 0 && in_plate_geo &&
      (p_hit >= std::max(0.30, eff_thresh - 0.18))) {
      --fire_hold_cnt_;
      fire_ok = true;
    } else {
      fire_hold_cnt_ = 0;
    }
    last_prob_fire_ = fire_ok;
    if (out_diag) {
      out_diag->geo_ok = in_plate_geo;
      out_diag->conf_ok = fire_ok;
    }
    return fire_ok;
  }

  if (margin_hit) {
    if (out_diag) {
      out_diag->valid = true;
      out_diag->hit_y_norm = margin_y_norm;
      out_diag->hit_z_norm = margin_z_norm;
      out_diag->cos_inc = margin_cos_inc;
      out_diag->dist = margin_dist;
      out_diag->p_phys = margin_p_phys;
      out_diag->delta_logit = 0.0;
      out_diag->p_hit = margin_p_phys;
      out_diag->hit_plate_id = margin_plate_id;
      out_diag->sigma_y_m = margin_sig_y;
      out_diag->sigma_y_ekf_m = margin_sig_y_ekf;
      out_diag->sigma_z_m = margin_sig_z;
    }
    return true;
  }
  if (out_diag && has_near_hit) {
    out_diag->valid = true;
    out_diag->hit_y_norm = near_y_norm;
    out_diag->hit_z_norm = near_z_norm;
    out_diag->cos_inc = near_cos_inc;
    out_diag->dist = near_dist;
    out_diag->p_phys = best_p_phys;
    out_diag->delta_logit = 0.0;
    out_diag->p_hit = best_p_phys;
    out_diag->sigma_y_m = best_sig_y;
    out_diag->sigma_y_ekf_m = best_sig_y_ekf;
    out_diag->sigma_z_m = best_sig_z;
  }
  return false;
}

namespace
{
constexpr double kPosScale = 0.10;   // rad
constexpr double kVelScale = 4.0;    // rad/s
constexpr double kAccScale = 160.0;  // rad/s^2

void warm_start_axis(
  TinySolver * solver, bool can_warm, double d_origin_norm, const Eigen::Vector2d & x0)
{
  auto * w = solver->work;
  const int N = w->N;
  const int M = N - 1;
  if (!can_warm || !w->x.allFinite() || !w->u.allFinite()) {
    w->x.setZero();
    w->u.setZero();
    w->v.setZero();
    w->vnew.setZero();
    w->z.setZero();
    w->znew.setZero();
    w->g.setZero();
    w->y.setZero();
    w->x.col(0) = x0;
    w->v.col(0) = x0;
    return;
  }

  for (int k = 0; k < N - 1; ++k) {
    w->x.col(k) = w->x.col(k + 1);
    w->v.col(k) = w->v.col(k + 1);
    w->g.col(k) = w->g.col(k + 1);
    w->x(0, k) += d_origin_norm;
    w->v(0, k) += d_origin_norm;
  }
  for (int k = 0; k < M - 1; ++k) {
    w->u.col(k) = w->u.col(k + 1);
    w->z.col(k) = w->z.col(k + 1);
    w->y.col(k) = w->y.col(k + 1);
  }
  w->u.col(M - 1) = w->u.col(M - 2);
  w->z.col(M - 1) = w->z.col(M - 2);
  w->y.col(M - 1).setZero();

  w->x.col(N - 1) = w->Adyn * w->x.col(N - 2) + w->Bdyn * w->u.col(M - 1);
  w->v.col(N - 1) = w->x.col(N - 1);
  w->g.col(N - 1).setZero();

  w->x.col(0) = x0;
  w->v.col(0) = x0;
}
}  // namespace

Plan Planner::plan(
  Target target, double bullet_speed, std::optional<Eigen::Vector2d> gimbal_yp,
  const SelfMotion & self_motion, std::optional<std::int64_t> sim_now_us)
{
  return plan_impl(
    std::move(target), bullet_speed, gimbal_yp, self_motion, std::nullopt, 0.0, sim_now_us);
}

Plan Planner::plan_impl(
  Target target, double bullet_speed, std::optional<Eigen::Vector2d> gimbal_yp,
  const SelfMotion & self_motion, const std::optional<Target> & target_obs, double obs_to_now,
  std::optional<std::int64_t> sim_now_us)
{
  active_self_motion_ = self_motion;

  // 统一时间域：入口处仅解析一次，避免离线仿真混用宿主机 steady_clock（且避免 value_or 提前求值）
  std::chrono::steady_clock::time_point frame_now_t;
  std::int64_t plan_now_us = 0;
  if (sim_now_us.has_value()) {
    plan_now_us = *sim_now_us;
    frame_now_t = std::chrono::steady_clock::time_point(std::chrono::microseconds(plan_now_us));
  } else {
    frame_now_t = std::chrono::steady_clock::now();
    plan_now_us = static_cast<std::int64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(frame_now_t.time_since_epoch()).count());
  }

  // 0. Check bullet speed
  if (!std::isfinite(bullet_speed) || bullet_speed < 10.0 || bullet_speed > 30.0) {
    bullet_speed = default_bullet_speed_;
  }

  // 不可变锚点：优先使用原始观测快照 target_obs，使所有未来预测严格按累计偏移单次求值（避免绕过非自治谐波预测器）
  const Target & anchor = target_obs.has_value() ? *target_obs : target;
  const double base_offset = target_obs.has_value() ? (obs_to_now + active_delay_time_) : 0.0;

  auto base_disp = [&](double dt) -> Eigen::Vector3d {
    return active_self_motion_.vel * dt + 0.5 * active_self_motion_.acc * dt * dt;
  };
  auto base_vel_at = [&](double dt) -> Eigen::Vector3d {
    return active_self_motion_.vel + active_self_motion_.acc * dt;
  };

  // 1. 迭代求解 3D 跑打飞行时间（最多 6 次，收敛阈值 1ms），融合我方速度/加速度与 roll 炮口偏移
  // 坐标约定：目标总运动时间为 base_offset + fly_time，但我方发射点云台原点仅在发射前移动了 base_offset，
  // 飞行期间的我方速度由 Trajectory3D 负责，避免重复扣除！
  double fly_time = 0.0;
  for (int iter = 0; iter < 6; ++iter) {
    Target pred = anchor;
    const double dt_total = base_offset + fly_time;
    if (std::abs(dt_total) > 1e-9) pred.predict_mean_only(dt_total);
    if (std::abs(base_offset) > 1e-9) pred.shift_position(-base_disp(base_offset));
    Eigen::Vector3d xyz;
    double min_dist = 1e10;
    for (const auto & xyza : pred.armor_xyza_list()) {
      double dist = xyza.head<2>().norm();
      if (dist < min_dist) {
        min_dist = dist;
        xyz = xyza.head<3>();
      }
    }
    const double azim_est = std::atan2(xyz.y(), xyz.x());
    const double pitch_est = -std::atan2(xyz.z() - muzzle_z_offset_, std::max(0.2, min_dist));
    const Eigen::Vector3d rel_xyz =
      xyz - muzzle_offset_in_world(azim_est, pitch_est, active_self_motion_.roll);
    auto bullet_traj =
      tools::Trajectory3D(bullet_speed, rel_xyz, base_vel_at(base_offset), air_k_);
    if (bullet_traj.unsolvable) {
      tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
      active_delay_time_ = 0.0;
      return {false};
    }
    if (std::abs(bullet_traj.fly_time - fly_time) < 1e-3) {
      fly_time = bullet_traj.fly_time;
      break;
    }
    fly_time = bullet_traj.fly_time;
  }
  const double center_offset = base_offset + fly_time;
  Target target_center = anchor;
  if (std::abs(center_offset) > 1e-9) target_center.predict_mean_only(center_offset);
  if (std::abs(base_offset) > 1e-9) {
    target_center.shift_position(-base_disp(base_offset));
  }

  // P0-4.1：带跨帧参考状态继承的因果滚动时域 MPC（默认开启，可用 PLANNER_CAUSAL_MPC=0 回退双边模式做 A/B）
  static const bool kCausalMpc = []() {
    if (const char * v = std::getenv("PLANNER_CAUSAL_MPC"); v && *v) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  // 因果 MPC 下默认将 get_trajectory 全部 100 个采样点前移至未来 [0, +0.99s]（零额外算力开销，消除 +0.50s 切线外推）
  static const bool kFutureOnlyTraj = []() {
    if (const char * v = std::getenv("PLANNER_FUTURE_ONLY_TRAJ"); v && *v) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  const bool use_causal_yaw = kCausalMpc && !use_yaw_plant_;
  const bool use_causal_pitch = kCausalMpc && !use_pitch_plant_;
  const bool future_only_traj = kFutureOnlyTraj && use_causal_yaw && use_causal_pitch;
  const int traj_origin = future_only_traj ? 0 : HALF_HORIZON;

  // 2. Get trajectory（从不可变快照按累计偏移构造，彻底打通谐波/Singer 预测窗口）
  double yaw0;
  Trajectory traj;
  try {
    yaw0 = aim(target_center, bullet_speed)(0);
    traj = get_trajectory(anchor, base_offset, fly_time, yaw0, bullet_speed, future_only_traj);
  } catch (const std::exception & e) {
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    active_delay_time_ = 0.0;
    return {false};
  }

  const auto solve_now_t = frame_now_t;
  const bool can_warm =
    has_prev_solve_ &&
    std::chrono::duration<double>(solve_now_t - prev_solve_t_).count() < 0.05;
  const double pitch0 = traj(2, traj_origin);

  const auto ref_epoch = target_obs.has_value() ? solve_now_t : target.timestamp();
  double ref_dt = 0.0;
  bool ref_cont = false;
  if (has_prev_ref_) {
    ref_dt = std::chrono::duration<double>(ref_epoch - prev_ref_t_).count();
    if (ref_dt > 1e-4 && ref_dt <= 0.08) ref_cont = true;
  }
  double p0_yaw_abs = tools::limit_rad(traj(0, traj_origin) + yaw0);
  double v0_yaw = traj(1, traj_origin);
  if (use_causal_yaw && ref_cont) {
    p0_yaw_abs = tools::limit_rad(
      prev_ref_yaw_ + prev_ref_yaw_vel_ * ref_dt + 0.5 * prev_ref_yaw_acc_ * ref_dt * ref_dt);
    v0_yaw = std::clamp(prev_ref_yaw_vel_ + prev_ref_yaw_acc_ * ref_dt, -20.0, 20.0);
  }
  double p0_pitch_abs = traj(2, traj_origin);
  double v0_pitch = traj(3, traj_origin);
  if (use_causal_pitch && ref_cont) {
    p0_pitch_abs =
      prev_ref_pitch_ + prev_ref_pitch_vel_ * ref_dt + 0.5 * prev_ref_pitch_acc_ * ref_dt * ref_dt;
    v0_pitch = std::clamp(prev_ref_pitch_vel_ + prev_ref_pitch_acc_ * ref_dt, -15.0, 15.0);
  }

  // 3. Solve yaw
  double yaw_u_lo = -1e9, yaw_u_hi = 1e9;
  if (use_yaw_plant_) {
    Eigen::VectorXd x0(2);
    x0 << traj(0, 0), traj(1, 0);
    tiny_set_x0(yaw_solver_, x0);
    // 动态盒约束：限制预补偿指令不超过当前锯齿幅值 + 少量前馈余量（±1.5°），封死切板尖峰
    const double margin = 0.026;
    yaw_u_lo = traj.row(0).minCoeff() - margin;
    yaw_u_hi = traj.row(0).maxCoeff() + margin;
    yaw_solver_->work->u_min.setConstant(yaw_u_lo);
    yaw_solver_->work->u_max.setConstant(yaw_u_hi);
    yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  } else {
    Eigen::Matrix<double, 2, HORIZON> xref_norm;
    Eigen::Vector2d x0_norm;
    if (use_causal_yaw) {
      if (future_only_traj) {
        xref_norm.row(0) = traj.row(0) / kPosScale;
        xref_norm.row(1) = traj.row(1) / kVelScale;
      } else {
        for (int k = 0; k < HALF_HORIZON; ++k) {
          xref_norm(0, k) = traj(0, HALF_HORIZON + k) / kPosScale;
          xref_norm(1, k) = traj(1, HALF_HORIZON + k) / kVelScale;
        }
        for (int k = HALF_HORIZON; k < HORIZON; ++k) {
          const double dt_tail = (k - (HALF_HORIZON - 1)) * DT;
          xref_norm(0, k) = (traj(0, HORIZON - 1) + traj(1, HORIZON - 1) * dt_tail) / kPosScale;
          xref_norm(1, k) = traj(1, HORIZON - 1) / kVelScale;
        }
      }
      const double yaw_ref0 = traj(0, traj_origin);
      const double p0_yaw_rel = yaw_ref0 + tools::limit_rad(p0_yaw_abs - (yaw0 + yaw_ref0));
      x0_norm << p0_yaw_rel / kPosScale, v0_yaw / kVelScale;
    } else {
      xref_norm.row(0) = traj.row(0) / kPosScale;
      xref_norm.row(1) = traj.row(1) / kVelScale;
      x0_norm << xref_norm(0, 0), xref_norm(1, 0);
    }
    const double d_yaw0_norm = tools::limit_rad(prev_yaw0_ - yaw0) / kPosScale;
    warm_start_axis(yaw_solver_, can_warm, d_yaw0_norm, x0_norm);
    tiny_set_x0(yaw_solver_, x0_norm);
    yaw_solver_->work->Xref = xref_norm;
    if (yaw_tn_cfg_.enabled) {
      constexpr int M = HORIZON - 1;
      const double omega_init =
        (has_prev_gimbal_ && std::isfinite(gimbal_vel_filt_[0])) ? gimbal_vel_filt_[0] : traj(1, 0);
      double omega_nom = omega_init;
      std::array<double, M> omega_nom_prof{};
      for (int k = 0; k < M; ++k) {
        omega_nom_prof[k] = omega_nom;
        const double w_lo = omega_nom - yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
        const double w_hi = omega_nom + yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
        double L_k = -max_yaw_acc_;
        double U_k = max_yaw_acc_;
        if (!yaw_tn_accel_bounds(
              yaw_tn_cfg_, max_yaw_acc_, w_lo, w_hi, active_self_motion_.voltage_ratio, L_k, U_k)) {
          L_k = -max_yaw_acc_;
          U_k = max_yaw_acc_;
        }
        yaw_solver_->work->u_min(0, k) = L_k / kAccScale;
        yaw_solver_->work->u_max(0, k) = U_k / kAccScale;
        const double a_seed =
          can_warm ? (yaw_solver_->work->u(0, k) * kAccScale) : ((traj(1, k + 1) - omega_nom) / DT);
        const double a_feas = std::clamp(a_seed, L_k, U_k);
        omega_nom += DT * a_feas;
      }
      tiny_solve(yaw_solver_);

      double omega_sol = omega_init;
      std::array<double, M> omega_sol_prof{};
      double max_viol = 0.0;
      for (int k = 0; k < M; ++k) {
        omega_sol_prof[k] = omega_sol;
        const double w_lo = omega_sol - yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
        const double w_hi = omega_sol + yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
        double L_chk = -max_yaw_acc_;
        double U_chk = max_yaw_acc_;
        if (!yaw_tn_accel_bounds(
              yaw_tn_cfg_, max_yaw_acc_, w_lo, w_hi, active_self_motion_.voltage_ratio, L_chk,
              U_chk)) {
          L_chk = -max_yaw_acc_;
          U_chk = max_yaw_acc_;
        }
        const double u_k = yaw_solver_->work->u(0, k) * kAccScale;
        if (u_k < L_chk) max_viol = std::max(max_viol, L_chk - u_k);
        if (u_k > U_chk) max_viol = std::max(max_viol, u_k - U_chk);
        omega_sol += DT * u_k;
      }
      if (max_viol > 15.0) {
        for (int k = 0; k < M; ++k) {
          const double omega_blend = 0.3 * omega_nom_prof[k] + 0.7 * omega_sol_prof[k];
          const double w_lo =
            omega_blend - yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
          const double w_hi =
            omega_blend + yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
          double L_k = -max_yaw_acc_;
          double U_k = max_yaw_acc_;
          if (!yaw_tn_accel_bounds(
                yaw_tn_cfg_, max_yaw_acc_, w_lo, w_hi, active_self_motion_.voltage_ratio, L_k,
                U_k)) {
            L_k = -max_yaw_acc_;
            U_k = max_yaw_acc_;
          }
          yaw_solver_->work->u_min(0, k) = L_k / kAccScale;
          yaw_solver_->work->u_max(0, k) = U_k / kAccScale;
        }
        tiny_solve(yaw_solver_);
      }
      // 最终求解后前向复核：对离散节点上仍轻微越界的加速度做物理包络裁剪修复
      double omega_chk = omega_init;
      for (int k = 0; k < M; ++k) {
        const double w_lo = omega_chk - yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
        const double w_hi = omega_chk + yaw_tn_cfg_.omega_base_err - active_self_motion_.chassis_wz;
        double L_fin = -max_yaw_acc_;
        double U_fin = max_yaw_acc_;
        double a_k = yaw_solver_->work->u(0, k) * kAccScale;
        if (!std::isfinite(a_k)) a_k = 0.0;
        if (yaw_tn_accel_bounds(
              yaw_tn_cfg_, max_yaw_acc_, w_lo, w_hi, active_self_motion_.voltage_ratio, L_fin,
              U_fin)) {
          const double a_safe = std::clamp(a_k, L_fin, U_fin);
          yaw_solver_->work->u(0, k) = a_safe / kAccScale;
          omega_chk += DT * a_safe;
        } else {
          // 物理/鲁棒不可行时不静默放开为全对称限幅，保持零加速保守回退
          yaw_solver_->work->u(0, k) = 0.0;
        }
      }
    } else {
      const double u_lim = max_yaw_acc_ / kAccScale;
      yaw_solver_->work->u_min.setConstant(-u_lim);
      yaw_solver_->work->u_max.setConstant(u_lim);
      tiny_solve(yaw_solver_);
    }
  }
  if (use_yaw_plant_) tiny_solve(yaw_solver_);

  // 4. Solve pitch
  double pitch_u_lo = -1e9, pitch_u_hi = 1e9;
  if (use_pitch_plant_) {
    Eigen::VectorXd x0(2);
    x0 << traj(2, 0), traj(3, 0);
    tiny_set_x0(pitch_solver_, x0);
    const double margin = 0.026;
    pitch_u_lo = traj.row(2).minCoeff() - margin;
    pitch_u_hi = traj.row(2).maxCoeff() + margin;
    pitch_solver_->work->u_min.setConstant(pitch_u_lo);
    pitch_solver_->work->u_max.setConstant(pitch_u_hi);
    pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  } else {
    Eigen::Matrix<double, 2, HORIZON> xref_norm;
    Eigen::Vector2d x0_norm;
    if (use_causal_pitch) {
      if (future_only_traj) {
        xref_norm.row(0) = (traj.row(2).array() - pitch0) / kPosScale;
        xref_norm.row(1) = traj.row(3) / kVelScale;
      } else {
        for (int k = 0; k < HALF_HORIZON; ++k) {
          xref_norm(0, k) = (traj(2, HALF_HORIZON + k) - pitch0) / kPosScale;
          xref_norm(1, k) = traj(3, HALF_HORIZON + k) / kVelScale;
        }
        for (int k = HALF_HORIZON; k < HORIZON; ++k) {
          const double dt_tail = (k - (HALF_HORIZON - 1)) * DT;
          xref_norm(0, k) = ((traj(2, HORIZON - 1) - pitch0) + traj(3, HORIZON - 1) * dt_tail) / kPosScale;
          xref_norm(1, k) = traj(3, HORIZON - 1) / kVelScale;
        }
      }
      x0_norm << (p0_pitch_abs - pitch0) / kPosScale, v0_pitch / kVelScale;
    } else {
      xref_norm.row(0) = (traj.row(2).array() - pitch0) / kPosScale;
      xref_norm.row(1) = traj.row(3) / kVelScale;
      x0_norm << xref_norm(0, 0), xref_norm(1, 0);
    }
    const double d_pitch0_norm = (prev_pitch0_ - pitch0) / kPosScale;
    warm_start_axis(pitch_solver_, can_warm, d_pitch0_norm, x0_norm);
    tiny_set_x0(pitch_solver_, x0_norm);
    pitch_solver_->work->Xref = xref_norm;
  }
  tiny_solve(pitch_solver_);

  prev_yaw0_ = yaw0;
  prev_pitch0_ = pitch0;
  prev_solve_t_ = solve_now_t;
  has_prev_solve_ = true;

  Plan plan;
  plan.control = true;

  plan.target_yaw = tools::limit_rad(traj(0, traj_origin) + yaw0);
  plan.target_pitch = traj(2, traj_origin);

  if (use_causal_yaw) {
    plan.yaw = static_cast<float>(p0_yaw_abs);
    plan.yaw_vel = static_cast<float>(v0_yaw);
    plan.yaw_acc = static_cast<float>(yaw_solver_->work->u(0, 0) * kAccScale);
  } else {
    const double yaw_cmd_rel = use_yaw_plant_
                                 ? std::clamp(yaw_solver_->work->u(0, HALF_HORIZON), yaw_u_lo, yaw_u_hi)
                                 : (yaw_solver_->work->x(0, HALF_HORIZON) * kPosScale);
    plan.yaw = tools::limit_rad(yaw_cmd_rel + yaw0);
    plan.yaw_vel =
      use_yaw_plant_ ? yaw_solver_->work->x(1, HALF_HORIZON)
                     : (yaw_solver_->work->x(1, HALF_HORIZON) * kVelScale);
    plan.yaw_acc =
      use_yaw_plant_ ? 0.0f : static_cast<float>(yaw_solver_->work->u(0, HALF_HORIZON) * kAccScale);
  }

  if (use_causal_pitch) {
    plan.pitch = static_cast<float>(p0_pitch_abs);
    plan.pitch_vel = static_cast<float>(v0_pitch);
    plan.pitch_acc = static_cast<float>(pitch_solver_->work->u(0, 0) * kAccScale);
  } else {
    plan.pitch = use_pitch_plant_
                   ? std::clamp(pitch_solver_->work->u(0, HALF_HORIZON), pitch_u_lo, pitch_u_hi)
                   : (pitch0 + pitch_solver_->work->x(0, HALF_HORIZON) * kPosScale);
    plan.pitch_vel =
      use_pitch_plant_ ? pitch_solver_->work->x(1, HALF_HORIZON)
                       : (pitch_solver_->work->x(1, HALF_HORIZON) * kVelScale);
    plan.pitch_acc =
      use_pitch_plant_ ? 0.0f : static_cast<float>(pitch_solver_->work->u(0, HALF_HORIZON) * kAccScale);
  }

  prev_ref_yaw_ = plan.yaw;
  prev_ref_yaw_vel_ = plan.yaw_vel;
  prev_ref_yaw_acc_ = plan.yaw_acc;
  prev_ref_pitch_ = plan.pitch;
  prev_ref_pitch_vel_ = plan.pitch_vel;
  prev_ref_pitch_acc_ = plan.pitch_acc;
  prev_ref_t_ = ref_epoch;
  has_prev_ref_ = true;

  const int delay_steps =
    std::clamp(static_cast<int>(std::lround(active_delay_time_ / DT)), 0, HALF_HORIZON - 1);
  const int now_idx = future_only_traj ? 0 : (HALF_HORIZON - delay_steps);
  const double now_aim_yaw = tools::limit_rad(traj(0, now_idx) + yaw0);
  const double now_aim_pitch = traj(2, now_idx);
  plan.ref_yaw = static_cast<float>(now_aim_yaw);
  plan.ref_pitch = static_cast<float>(now_aim_pitch);

  // 查询当前周期应使用的前瞻延迟：未启用三态锁存时恒等于标量 fire_latency_s_
  const double eff_fire_latency_s =
    latency_sup_.enabled() ? latency_sup_.eval_delay_s(plan_now_us) : fire_latency_s_;

  // 统一分数索引三次 Hermite 轨迹预测器（供主判据、滚动 DP、H_stop 关火前瞻与 time_to_fire_ms 共享）
  //   mode=0: 旧 LPF 恒速外推 + 固定夹紧
  //   mode=1: 实测锚定 + 纯 Hermite 相对位移 q_meas + (q_H(tau) - q_H(0))
  //   mode=2: Hermite 绝对轨迹 + 初始跟踪误差指数衰减 q_H(tau) + exp(-tau / 0.030) * e0（默认，独立姿态 RMSE 降 39%~50%）
  //   mode=3: 自适应混合（<=30ms 纯相对位移，>=55ms 过渡至 LQI 误差指数衰减）
  //   mode=4: Astra A+ 收缩型二阶欠阻尼响应（默认，以 mode=2 为先验，叠加 lambda * [(a-g)*e0 + b*ev0]）
  //   mode=5: 纯二阶位置系数 a(tau) = exp(-zeta*wn*tau)*(cos(wd*tau) + alpha*t*sinc(wd*tau))（无需测速，零噪声风险）
  static const int kHermiteLatencyMode = [] {
    const char * e = std::getenv("PLANNER_HERMITE_LATENCY");
    if (!e) return 4;
    if (e[0] == '0' || e[0] == 'f' || e[0] == 'F') return 0;
    if (e[0] == '1') return 1;
    if (e[0] == '2') return 2;
    if (e[0] == '3') return 3;
    if (e[0] == '5') return 5;
    return 4;
  }();
  auto hermite_sinc = [](double x) -> double {
    if (std::abs(x) < 1e-4) {
      const double x2 = x * x;
      return 1.0 - x2 / 6.0 + x2 * x2 / 120.0;
    }
    return std::sin(x) / x;
  };
  auto hermite_eval = [&](const auto & x_mat, int k_now, int k_last, double pos_scale,
                          double vel_scale, double pos_offset, double tau,
                          bool wrap_angle) -> std::optional<double> {
    if (!std::isfinite(tau) || tau < 0.0 || x_mat.rows() < 2 || k_now < 0 || k_last < k_now ||
        k_last >= x_mat.cols()) {
      return std::nullopt;
    }
    const int available = k_last - k_now;
    double r = tau / DT;
    if (!std::isfinite(r) || r > static_cast<double>(available) + 1e-6) return std::nullopt;
    r = std::clamp(r, 0.0, static_cast<double>(available));
    const double nearest = std::round(r);
    if (std::abs(r - nearest) <= 1e-9) r = nearest;
    const int offset = static_cast<int>(std::floor(r));
    const int k = k_now + offset;
    const double s = r - static_cast<double>(offset);
    const double q0_raw = x_mat(0, k) * pos_scale + pos_offset;
    if (!std::isfinite(q0_raw)) return std::nullopt;
    const double q0 = wrap_angle ? tools::limit_rad(q0_raw) : q0_raw;
    if (s <= 0.0 || k >= k_last) return q0;
    const double q1_raw = x_mat(0, k + 1) * pos_scale + pos_offset;
    const double w0 = x_mat(1, k) * vel_scale;
    const double w1 = x_mat(1, k + 1) * vel_scale;
    if (!(std::isfinite(q1_raw) && std::isfinite(w0) && std::isfinite(w1))) return std::nullopt;
    const double q1 = wrap_angle ? tools::limit_rad(q1_raw) : q1_raw;
    const double d = wrap_angle ? tools::limit_rad(q1 - q0) : (q1 - q0);
    const double s2 = s * s;
    const double t = 1.0 - s;
    const double h01 = s2 * (3.0 - 2.0 * s);
    const double h10 = s * t * t;
    const double h11 = -s2 * t;
    const double dq = h01 * d + DT * (h10 * w0 + h11 * w1);
    const double q_out = q0 + dq;
    if (!(std::isfinite(dq) && std::isfinite(q_out))) return std::nullopt;
    return wrap_angle ? tools::limit_rad(q_out) : q_out;
  };
  auto predict_gimbal_yp = [&](double tau, double fallback_yaw, double fallback_pitch,
                               double & out_yaw, double & out_pitch) {
    if (!gimbal_yp.has_value() || !std::isfinite(tau) || tau < 0.0 ||
        !std::isfinite((*gimbal_yp)[0]) || !std::isfinite((*gimbal_yp)[1])) {
      out_yaw = fallback_yaw;
      out_pitch = fallback_pitch;
      return;
    }
    if (kHermiteLatencyMode > 0) {
      const int k_now_y = use_causal_yaw ? 0 : now_idx;
      const int k_now_p = use_causal_pitch ? 0 : now_idx;
      const int k_last_y = static_cast<int>(yaw_solver_->work->x.cols()) - 1;
      const int k_last_p = static_cast<int>(pitch_solver_->work->x.cols()) - 1;
      const double y_scale = use_yaw_plant_ ? 1.0 : kPosScale;
      const double y_vscale = use_yaw_plant_ ? 1.0 : kVelScale;
      const double p_scale = use_pitch_plant_ ? 1.0 : kPosScale;
      const double p_vscale = use_pitch_plant_ ? 1.0 : kVelScale;
      const double p_off_pos = use_pitch_plant_ ? 0.0 : pitch0;
      const auto q_y0 = hermite_eval(
        yaw_solver_->work->x, k_now_y, k_last_y, y_scale, y_vscale, yaw0, 0.0, true);
      const auto q_yt = hermite_eval(
        yaw_solver_->work->x, k_now_y, k_last_y, y_scale, y_vscale, yaw0, tau, true);
      const auto q_p0 = hermite_eval(
        pitch_solver_->work->x, k_now_p, k_last_p, p_scale, p_vscale, p_off_pos, 0.0, false);
      const auto q_pt = hermite_eval(
        pitch_solver_->work->x, k_now_p, k_last_p, p_scale, p_vscale, p_off_pos, tau, false);
      double decay = 1.0;
      if (kHermiteLatencyMode == 2) {
        decay = std::exp(-tau / 0.030);
      } else if (kHermiteLatencyMode == 3) {
        const double blend = std::clamp((tau - 0.030) / 0.025, 0.0, 1.0);
        decay = (1.0 - blend) + blend * std::exp(-tau / 0.030);
      } else if (kHermiteLatencyMode == 4 || kHermiteLatencyMode == 5) {
        decay = std::exp(-tau / 0.030);
      }
      if (!std::isfinite(decay)) {
        out_yaw = fallback_yaw;
        out_pitch = fallback_pitch;
        return;
      }
      auto apply_axis = [&](const std::optional<double> & q0, const std::optional<double> & qt,
                            double q_meas, double w_meas, double w_h0, double fallback,
                            bool wrap_angle, double wn, double zeta) -> double {
        if (!(q0.has_value() && qt.has_value())) return fallback;
        const double e0 = wrap_angle ? tools::limit_rad(q_meas - *q0) : (q_meas - *q0);
        if (!std::isfinite(e0)) return fallback;
        const double baseline = *qt + decay * e0;
        if (!std::isfinite(baseline)) return fallback;
        if (kHermiteLatencyMode == 4 || kHermiteLatencyMode == 5) {
          const double kAlpha = zeta * wn;
          const double wd = wn * std::sqrt(1.0 - zeta * zeta);
          const double env = std::exp(-kAlpha * tau);
          const double u = wd * tau;
          const double S = tau * hermite_sinc(u);
          const double a = env * (std::cos(u) + kAlpha * S);
          const double b = env * S;
          const double g = decay;
          double corr = (a - g) * e0;
          double lambda = 1.0;
          if (kHermiteLatencyMode == 4) {
            // 默认分时域收缩（Astra P1）：短延迟(<=30ms)取 0.77 压低 RMSE/P95；长延迟(>=60ms)平滑收紧至 0.50 避免抬升 P95 尾部
            // 若显式设置环境变量 PLANNER_APLUS_LAMBDA 则覆盖为固定标量便于扫参
            static const double kLambdaEnv = [] {
              const char * e = std::getenv("PLANNER_APLUS_LAMBDA");
              if (!e || !*e) return -1.0;
              const double v = std::atof(e);
              return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : -1.0;
            }();
            const double t_blend = std::clamp((tau - 0.030) / 0.030, 0.0, 1.0);
            const double s_blend = t_blend * t_blend * (3.0 - 2.0 * t_blend);  // C^1 smoothstep
            const double lam_auto = 0.77 * (1.0 - s_blend) + 0.50 * s_blend;
            if (!has_prev_gimbal_ || !std::isfinite(w_meas) || !std::isfinite(w_h0)) {
              return wrap_angle ? tools::limit_rad(baseline) : baseline;
            }
            const double ev0 = w_meas - w_h0;
            if (!std::isfinite(ev0)) return wrap_angle ? tools::limit_rad(baseline) : baseline;
            corr = (a - g) * e0 + b * ev0;
            lambda = (kLambdaEnv >= 0.0) ? kLambdaEnv : lam_auto;
          }
          const double cand = baseline + lambda * corr;
          if (std::isfinite(cand)) return wrap_angle ? tools::limit_rad(cand) : cand;
        }
        return wrap_angle ? tools::limit_rad(baseline) : baseline;
      };
      const double w_h0_y =
        (k_now_y >= 0 && k_now_y < yaw_solver_->work->x.cols())
          ? (yaw_solver_->work->x(1, k_now_y) * y_vscale)
          : 0.0;
      const double w_h0_p =
        (k_now_p >= 0 && k_now_p < pitch_solver_->work->x.cols())
          ? (pitch_solver_->work->x(1, k_now_p) * p_vscale)
          : 0.0;
      // 仅当起点与目标时刻均成功从同一参考轨迹插值时才施加残差补偿，杜绝 fallback 被重复补偿
      out_yaw = apply_axis(
        q_y0, q_yt, (*gimbal_yp)[0], gimbal_vel_filt_[0], w_h0_y, fallback_yaw, true, 40.5, 0.81);
      out_pitch = apply_axis(
        q_p0, q_pt, (*gimbal_yp)[1], gimbal_vel_filt_[1], w_h0_p, fallback_pitch, false, 41.7,
        0.85);
    } else {
      double lead_dy = std::clamp(gimbal_vel_filt_[0] * tau, -0.35, 0.35);
      double lead_dp = std::clamp(gimbal_vel_filt_[1] * tau, -0.20, 0.20);
      const double to_sol_y = tools::limit_rad(fallback_yaw - (*gimbal_yp)[0]);
      if (lead_dy * to_sol_y > 0.0) {
        if (std::abs(lead_dy) > std::abs(to_sol_y)) lead_dy = to_sol_y;
      } else {
        lead_dy = std::clamp(lead_dy, -0.008, 0.008);
      }
      const double to_sol_p = fallback_pitch - (*gimbal_yp)[1];
      if (lead_dp * to_sol_p > 0.0) {
        if (std::abs(lead_dp) > std::abs(to_sol_p)) lead_dp = to_sol_p;
      } else {
        lead_dp = std::clamp(lead_dp, -0.006, 0.006);
      }
      out_yaw = tools::limit_rad((*gimbal_yp)[0] + lead_dy);
      out_pitch = (*gimbal_yp)[1] + lead_dp;
    }
  };

  // 优先从不可变观测快照 target_obs 严格单次正向预测到出膛命中时刻 obs_to_now + eff_fire_latency_s + fly_time，
  // 且我方云台原点仅扣除发射前位移 self_vel * (obs_to_now + eff_fire_latency_s)，飞行段由 ballistic_point_3d 负责。
  Target hit_now = anchor;
  if (target_obs.has_value()) {
    const double launch_hit = obs_to_now + eff_fire_latency_s;
    const double hit_dt = launch_hit + fly_time;
    if (hit_dt > 1e-9) hit_now.predict(hit_dt);
    if (std::abs(launch_hit) > 1e-9) hit_now.shift_position(-base_disp(launch_hit));
  } else {
    // 直接调用 plan(Target, ...) 单测入口：传入 target 位于发射参考时刻，推至出膛命中时刻
    const double launch_shift = eff_fire_latency_s - active_delay_time_;
    const double hit_dt = launch_shift + fly_time;
    if (hit_dt > 1e-9) {
      hit_now.predict(hit_dt);
    } else if (hit_dt < -1e-9) {
      hit_now.predict_mean_only(hit_dt);
    }
    if (std::abs(launch_shift) > 1e-9) {
      hit_now.shift_position(-base_disp(launch_shift));
    }
  }

  {
    const auto & x = hit_now.ekf_x();
    const auto & P = hit_now.ekf().P;
    plan.diag.fly_time = fly_time;
    plan.diag.dist = std::sqrt(x[0] * x[0] + x[2] * x[2] + x[4] * x[4]);
    plan.diag.is_big_armor = (hit_now.armor_type == ArmorType::big);
    plan.diag.target_w = x[7];
    const double xy_r = std::max(1e-3, std::hypot(x[0], x[2]));
    // 目标相对视线方向的水平切向速度 (m/s)
    plan.diag.target_v_tan = std::abs(-x[2] * x[1] + x[0] * x[3]) / xy_r;
    plan.diag.self_speed = active_self_motion_.vel.norm();
    plan.diag.self_roll = active_self_motion_.roll;
    plan.diag.target_jumped = hit_now.jumped;
    if (P.rows() >= 9 && P.cols() >= 9) {
      plan.diag.ekf_sigma_phase = std::sqrt(std::max(0.0, P(6, 6)));
      plan.diag.ekf_sigma_pos =
        std::sqrt(std::max(0.0, P(0, 0) + P(2, 2) + P(4, 4)));
      plan.diag.ekf_sigma_r = std::sqrt(std::max(0.0, P(8, 8)));
    }
  }

  if (gimbal_yp.has_value()) {
    // 估计平滑云台角速度，外推 fire_latency_s_ 后的出膛时刻姿态（限幅防测噪放大）
    const auto now_t = frame_now_t;
    if (has_prev_gimbal_) {
      const double g_dt = std::chrono::duration<double>(now_t - prev_gimbal_t_).count();
      if (g_dt > 1e-4 && g_dt < 0.1) {
        const double raw_vy =
          std::clamp(tools::limit_rad((*gimbal_yp)[0] - prev_gimbal_yp_[0]) / g_dt, -12.0, 12.0);
        const double raw_vp =
          std::clamp(((*gimbal_yp)[1] - prev_gimbal_yp_[1]) / g_dt, -8.0, 8.0);
        const double alpha_v = 1.0 - std::exp(-2.0 * M_PI * 15.0 * g_dt);
        gimbal_vel_filt_[0] += alpha_v * (raw_vy - gimbal_vel_filt_[0]);
        gimbal_vel_filt_[1] += alpha_v * (raw_vp - gimbal_vel_filt_[1]);
      } else {
        gimbal_vel_filt_.setZero();
      }
    }
    prev_gimbal_yp_ = *gimbal_yp;
    prev_gimbal_t_ = now_t;
    has_prev_gimbal_ = true;

    const int lat_idx =
      std::clamp(now_idx + static_cast<int>(std::lround(eff_fire_latency_s / DT)), 0, HORIZON - 1);
    const double sol_yaw_lat =
      use_causal_yaw
        ? ((lat_idx >= traj_origin)
             ? tools::limit_rad(yaw_solver_->work->x(0, lat_idx - traj_origin) * kPosScale + yaw0)
             : tools::limit_rad(traj(0, lat_idx) + yaw0))
        : tools::limit_rad(
            (use_yaw_plant_ ? yaw_solver_->work->x(0, lat_idx)
                            : (yaw_solver_->work->x(0, lat_idx) * kPosScale)) +
            yaw0);
    const double sol_pitch_lat =
      use_causal_pitch
        ? ((lat_idx >= traj_origin)
             ? (pitch0 + pitch_solver_->work->x(0, lat_idx - traj_origin) * kPosScale)
             : traj(2, lat_idx))
        : (use_pitch_plant_ ? pitch_solver_->work->x(0, lat_idx)
                            : (pitch0 + pitch_solver_->work->x(0, lat_idx) * kPosScale));

    double pred_yaw = (*gimbal_yp)[0];
    double pred_pitch = (*gimbal_yp)[1];
    predict_gimbal_yp(eff_fire_latency_s, sol_yaw_lat, sol_pitch_lat, pred_yaw, pred_pitch);
    // 在线延迟回环监测执行器预测残差（wrap-safe，区分 bias 与二阶矩 mse）
    if (eff_fire_latency_s > 0.002 && std::isfinite(pred_yaw) && std::isfinite(pred_pitch)) {
      std::int64_t best_dt = 12001;
      int best_idx = -1;
      for (std::size_t i = 0; i < gimbal_pred_hist_.size(); ++i) {
        const auto & e = gimbal_pred_hist_[i];
        if (e.target_us < 0) continue;
        const std::int64_t adt = std::abs(plan_now_us - e.target_us);
        if (adt < best_dt) {
          best_dt = adt;
          best_idx = static_cast<int>(i);
        }
      }
      if (best_idx >= 0) {
        const auto & e = gimbal_pred_hist_[static_cast<std::size_t>(best_idx)];
        // 补偿 10ms 采样网格量化差 (dt_err = plan_now_us - target_us)，消除横移/旋转下 4ms 伪残差
        const double dt_err_s = static_cast<double>(plan_now_us - e.target_us) * 1e-6;
        const double ref_y =
          (has_prev_gimbal_ && std::isfinite(gimbal_vel_filt_[0])) ? (e.yaw + gimbal_vel_filt_[0] * dt_err_s) : e.yaw;
        const double ref_p =
          (has_prev_gimbal_ && std::isfinite(gimbal_vel_filt_[1])) ? (e.pitch + gimbal_vel_filt_[1] * dt_err_s) : e.pitch;
        const double ey = tools::limit_rad((*gimbal_yp)[0] - ref_y);
        const double ep = tools::limit_rad((*gimbal_yp)[1] - ref_p);
        if (std::isfinite(ey) && std::isfinite(ep)) {
          constexpr double kAlpha = 0.04;  // ~0.25s 平滑窗 @100Hz
          constexpr double kMaxVarRad2 = (3.0 * M_PI / 180.0) * (3.0 * M_PI / 180.0);
          gimbal_pred_bias_yaw_ = (1.0 - kAlpha) * gimbal_pred_bias_yaw_ + kAlpha * ey;
          gimbal_pred_mse_yaw_ =
            std::clamp((1.0 - kAlpha) * gimbal_pred_mse_yaw_ + kAlpha * ey * ey, 0.0, kMaxVarRad2);
          gimbal_pred_mse_pitch_ =
            std::clamp((1.0 - kAlpha) * gimbal_pred_mse_pitch_ + kAlpha * ep * ep, 0.0, kMaxVarRad2);
        }
        gimbal_pred_hist_[static_cast<std::size_t>(best_idx)].target_us = -1;
      }
      gimbal_pred_hist_[gimbal_pred_head_] = {
        plan_now_us + static_cast<std::int64_t>(std::llround(eff_fire_latency_s * 1e6)),
        pred_yaw, pred_pitch};
      gimbal_pred_head_ = (gimbal_pred_head_ + 1) % gimbal_pred_hist_.size();
    }
    // 扣除静态零偏后得到炮口在世界系的真实出膛弹道方向
    const double y_off = yaw_offset_.load(std::memory_order_relaxed);
    const double p_off = pitch_offset_.load(std::memory_order_relaxed);
    const double cr = std::cos(active_self_motion_.roll);
    const double sr = std::sin(active_self_motion_.roll);
    const double shot_yaw = tools::limit_rad(pred_yaw - (y_off * cr - p_off * sr));
    const double shot_pitch = pred_pitch + (p_off * cr + y_off * sr);
    plan.diag.pred_fire_yaw_world = shot_yaw;
    plan.diag.yaw_err = tools::limit_rad((*gimbal_yp)[0] - now_aim_yaw);
    plan.diag.pitch_err = (*gimbal_yp)[1] - now_aim_pitch;
    plan.fire = check_ballistic_hit(
      hit_now, bullet_speed, fly_time, shot_yaw, shot_pitch, &plan.diag, eff_fire_latency_s);
  } else {
    // 无云台反馈时退回 MPC 规划状态检查
    const int fire_idx = std::clamp(now_idx + shoot_offset_, 0, HORIZON - 1);
    const double yaw_sol_fire =
      use_causal_yaw
        ? ((fire_idx >= traj_origin) ? (yaw_solver_->work->x(0, fire_idx - traj_origin) * kPosScale)
                                      : traj(0, fire_idx))
        : (use_yaw_plant_ ? yaw_solver_->work->x(0, fire_idx)
                          : (yaw_solver_->work->x(0, fire_idx) * kPosScale));
    const double pitch_sol_fire =
      use_causal_pitch
        ? ((fire_idx >= traj_origin)
             ? (pitch0 + pitch_solver_->work->x(0, fire_idx - traj_origin) * kPosScale)
             : traj(2, fire_idx))
        : (use_pitch_plant_ ? pitch_solver_->work->x(0, fire_idx)
                            : (pitch0 + pitch_solver_->work->x(0, fire_idx) * kPosScale));
    const double plan_err = std::hypot(
      traj(0, fire_idx) - yaw_sol_fire,
      traj(2, fire_idx) - pitch_sol_fire);
    const double yaw_sol_now =
      use_causal_yaw
        ? ((now_idx >= traj_origin) ? (yaw_solver_->work->x(0, now_idx - traj_origin) * kPosScale)
                                     : traj(0, now_idx))
        : (use_yaw_plant_ ? yaw_solver_->work->x(0, now_idx)
                          : (yaw_solver_->work->x(0, now_idx) * kPosScale));
    const double pitch_sol_now =
      use_causal_pitch
        ? ((now_idx >= traj_origin)
             ? (pitch0 + pitch_solver_->work->x(0, now_idx - traj_origin) * kPosScale)
             : traj(2, now_idx))
        : (use_pitch_plant_ ? pitch_solver_->work->x(0, now_idx)
                            : (pitch0 + pitch_solver_->work->x(0, now_idx) * kPosScale));
    const double planned_yaw = tools::limit_rad(yaw_sol_now + yaw0);
    const double planned_pitch = pitch_sol_now;
    plan.diag.pred_fire_yaw_world = planned_yaw;
    plan.diag.yaw_err = tools::limit_rad(planned_yaw - now_aim_yaw);
    plan.diag.pitch_err = planned_pitch - now_aim_pitch;
    const bool ballistic_ok = check_ballistic_hit(
      hit_now, bullet_speed, fly_time, planned_yaw, planned_pitch, &plan.diag, eff_fire_latency_s);
    const bool use_prob = (fire_prob_thresh_.load(std::memory_order_relaxed) > 1e-6);
    if (use_prob) {
      plan.fire = ballistic_ok;
    } else {
      const bool is_outpost = (hit_now.name == ArmorName::outpost);
      const double cos_max_inc =
        std::cos(effective_max_fire_angle(hit_now.ekf_x()[7], is_outpost));
      const bool blocked_or_steep = !plan.diag.valid || (plan.diag.cos_inc < cos_max_inc);
      plan.fire = !blocked_or_steep && ((plan_err < fire_thresh_) || ballistic_ok);
    }
  }
  // O(K) 滚动 DP 事件调度：放在 if/else 之外，确保有云台 IMU 反馈（实车/仿真）与无反馈回退两条路径均能正常生效
  {
    const bool use_prob = (fire_prob_thresh_.load(std::memory_order_relaxed) > 1e-6);
    const int dp_steps = fire_dp_horizon_steps_.load(std::memory_order_relaxed);
    if (use_prob && dp_steps > 1 && plan.control) {
      const bool is_outpost = (hit_now.name == ArmorName::outpost);
      const bool saved_last_fire = last_prob_fire_;
      const int saved_hold_cnt = fire_hold_cnt_;
      const std::size_t K =
        std::min(static_cast<std::size_t>(dp_steps), fire_dp::kMaxHorizon);
      std::array<double, fire_dp::kMaxHorizon> p_seq{};
      p_seq[0] = (plan.diag.valid && plan.diag.geo_ok) ? plan.diag.p_hit : 0.0;

      const double y_off = yaw_offset_.load(std::memory_order_relaxed);
      const double p_off = pitch_offset_.load(std::memory_order_relaxed);
      const double cr = std::cos(active_self_motion_.roll);
      const double sr = std::sin(active_self_motion_.roll);
      const double off_y = y_off * cr - p_off * sr;
      const double off_p = p_off * cr + y_off * sr;
      Target hit_k = hit_now;
      for (std::size_t k = 1; k < K; ++k) {
        // 均值与协方差同步推进，并在跑打时扣除自身位移（消除前瞻序列与主判据的模型不一致）
        hit_k.predict(DT);
        if (std::abs(DT) > 1e-9) hit_k.shift_position(-base_disp(DT));
        const int f_idx = std::min(now_idx + static_cast<int>(k), HORIZON - 1);
        const double ref_yaw = tools::limit_rad(traj(0, f_idx) + yaw0);
        const double ref_pitch = traj(2, f_idx);
        double f_yaw = ref_yaw - off_y;
        double f_pitch = ref_pitch + off_p;
        if (gimbal_yp.has_value()) {
          const double t_ahead = eff_fire_latency_s + static_cast<double>(k) * DT;
          double pred_y = ref_yaw;
          double pred_p = ref_pitch;
          predict_gimbal_yp(t_ahead, ref_yaw, ref_pitch, pred_y, pred_p);
          f_yaw = tools::limit_rad(pred_y - off_y);
          f_pitch = pred_p + off_p;
        }
        FireDiagnostics tmp_diag{};
        check_ballistic_hit(
          hit_k, bullet_speed, fly_time, f_yaw, f_pitch, &tmp_diag,
          eff_fire_latency_s + static_cast<double>(k) * DT);
        p_seq[k] = (tmp_diag.valid && tmp_diag.geo_ok) ? tmp_diag.p_hit : 0.0;
      }
      last_prob_fire_ = saved_last_fire;
      fire_hold_cnt_ = saved_hold_cnt;

      const double max_hz = std::max(1.0, max_fire_rate_hz_.load(std::memory_order_relaxed));
      const double cfg_cd = fire_dp_cooldown_s_.load(std::memory_order_relaxed);
      const double eff_cd = (cfg_cd > 0.0) ? cfg_cd : (1.0 / max_hz);
      const double eff_thresh_now = effective_fire_thresh(plan.diag.dist, is_outpost);
      const double explicit_floor = fire_dp_p_floor_.load(std::memory_order_relaxed);
      const double eff_p_floor =
        (explicit_floor >= 0.0) ? std::max(explicit_floor, 0.0) : eff_thresh_now;
      fire_dp::ScheduleConfig dp_cfg{};
      dp_cfg.shadow_price = fire_shadow_price(plan.diag.dist, is_outpost);
      dp_cfg.p_floor = eff_p_floor;
      dp_cfg.cooldown_steps = std::max(1, static_cast<int>(std::ceil(eff_cd / DT - 1e-9)));
      const bool use_renewal = fire_dp_use_renewal_.load(std::memory_order_relaxed);
      dp_cfg.survival_per_step = fire_dp_survival_.load(std::memory_order_relaxed);
      dp_cfg.rho_per_step = use_renewal ? fire_dp_rho_ema_ : 0.0;
      dp_cfg.switch_on_cost = fire_dp_switch_on_cost_.load(std::memory_order_relaxed);
      dp_cfg.switch_off_cost = fire_dp_switch_off_cost_.load(std::memory_order_relaxed);
      dp_cfg.currently_active = saved_last_fire;

      const auto dp_res = fire_dp::solve_rolling_dp(p_seq.data(), K, dp_cfg);
      plan.diag.shadow_price = dp_cfg.shadow_price;
      plan.diag.dp_advantage = dp_res.advantage;
      const bool p_ok = fire_dp::eligible_prob(plan.diag.p_hit, eff_p_floor);
      plan.fire = (plan.diag.valid && plan.diag.geo_ok && p_ok) && dp_res.fire_now;
      last_prob_fire_ = plan.fire;

      // 在线估计单位自然时间步净收益率（Astra 推荐：长度 D 滑窗均值再做 EMA，无锯齿波且天然 <= (1-lambda)/D）
      double y_t = 0.0;
      if (fire_dp_cd_left_ > 0) {
        --fire_dp_cd_left_;
      } else if (plan.fire) {
        y_t = std::max(0.0, plan.diag.p_hit - dp_cfg.shadow_price);
        fire_dp_cd_left_ = std::max(0, dp_cfg.cooldown_steps - 1);
      }
      const std::size_t win_len = static_cast<std::size_t>(
        std::clamp(dp_cfg.cooldown_steps, 1, static_cast<int>(fire_dp::kMaxHorizon)));
      fire_dp_reward_hist_[fire_dp_reward_head_] = y_t;
      fire_dp_reward_head_ = (fire_dp_reward_head_ + 1) % fire_dp::kMaxHorizon;
      double win_sum = 0.0;
      for (std::size_t w = 0; w < win_len; ++w) {
        const std::size_t idx = (fire_dp_reward_head_ + fire_dp::kMaxHorizon - 1 - w) % fire_dp::kMaxHorizon;
        win_sum += fire_dp_reward_hist_[idx];
      }
      const double win_mean = win_sum / static_cast<double>(win_len);
      constexpr double kRhoEmaAlpha = 0.02;  // ~0.5s 平滑窗 @100Hz
      fire_dp_rho_ema_ = (1.0 - kRhoEmaAlpha) * fire_dp_rho_ema_ + kRhoEmaAlpha * win_mean;
    }
  }
  if (latency_sup_.enabled()) {
    // 独立出窗关火决策前瞻（H_stop）：仅在 WARM/ON 阶段检查未来 fire_stop_horizon_s_ 是否仍在窗内，
    // 用于提前切断尾边缘甩弹而不影响入窗冷/热启动锁存。
    if (plan.fire && fire_stop_horizon_s_ > 0.0 &&
        latency_sup_.mode() == FireLatencySupervisor::Mode::WARM && latency_sup_.command()) {
      const double ds = fire_stop_horizon_s_ - eff_fire_latency_s;
      if (ds > 1e-4) {
        Target hit_stop = hit_now;
        hit_stop.predict_mean_only(ds);
        if (std::abs(ds) > 1e-9) hit_stop.shift_position(-base_disp(ds));
        const int stop_idx =
          std::clamp(now_idx + static_cast<int>(std::lround(fire_stop_horizon_s_ / DT)), 0, HORIZON - 1);
        const double stop_ref_yaw = tools::limit_rad(traj(0, stop_idx) + yaw0);
        const double stop_ref_pitch = traj(2, stop_idx);
        const double y_off = yaw_offset_.load(std::memory_order_relaxed);
        const double p_off = pitch_offset_.load(std::memory_order_relaxed);
        const double cr = std::cos(active_self_motion_.roll);
        const double sr = std::sin(active_self_motion_.roll);
        const double off_y = y_off * cr - p_off * sr;
        const double off_p = p_off * cr + y_off * sr;
        double stop_yaw = tools::limit_rad(stop_ref_yaw - off_y);
        double stop_pitch = stop_ref_pitch + off_p;
        if (gimbal_yp.has_value()) {
          double pred_y = stop_ref_yaw;
          double pred_p = stop_ref_pitch;
          predict_gimbal_yp(fire_stop_horizon_s_, stop_ref_yaw, stop_ref_pitch, pred_y, pred_p);
          stop_yaw = tools::limit_rad(pred_y - off_y);
          stop_pitch = pred_p + off_p;
        }
        FireDiagnostics stop_diag{};
        if (!check_ballistic_hit(
              hit_stop, bullet_speed, fly_time, stop_yaw, stop_pitch, &stop_diag,
              fire_stop_horizon_s_)) {
          plan.fire = false;
        }
      }
    }
    if (latency_sup_.is_locked_out(plan_now_us)) plan.fire = false;
    latency_sup_.commit_output(plan_now_us, plan.fire, false, true);
  }
  if (plan.fire) {
    const int cur_plate = plan.diag.hit_plate_id;
    const bool plate_switched =
      (cur_plate >= 0 && last_fire_plate_id_ >= 0 && cur_plate != last_fire_plate_id_);
    const bool is_outpost = (hit_now.name == ArmorName::outpost);
    plan.fire_plate_id = cur_plate;
    plan.fire_rate_hz =
      recommend_fire_rate_hz(plan.diag.p_hit, plan.diag.eff_thresh, plate_switched, is_outpost);
    plan.diag.fire_rate_hz = plan.fire_rate_hz;
    plan.time_to_fire_ms = 0;
    if (cur_plate >= 0) last_fire_plate_id_ = cur_plate;
  } else {
    plan.fire_plate_id = -1;
    plan.fire_rate_hz = 0.0f;
    plan.diag.fire_rate_hz = 0.0f;
    plan.time_to_fire_ms = 0xFFFF;
    if (plan.control && std::abs(hit_now.ekf_x()[7]) > 0.5) {
      const bool use_prob = (fire_prob_thresh_.load(std::memory_order_relaxed) > 1e-6);
      const bool is_outpost = (hit_now.name == ArmorName::outpost);
      const double cos_max_inc =
        std::cos(effective_max_fire_angle(hit_now.ekf_x()[7], is_outpost));
      const double y_off = yaw_offset_.load(std::memory_order_relaxed);
      const double p_off = pitch_offset_.load(std::memory_order_relaxed);
      const double cr = std::cos(active_self_motion_.roll);
      const double sr = std::sin(active_self_motion_.roll);
      const double off_y = y_off * cr - p_off * sr;
      const double off_p = p_off * cr + y_off * sr;
      Target hit_k = hit_now;
      constexpr int kMaxSteps = 15;  // 15 * 10 ms = 150 ms 前瞻倒计时
      for (int k = 1; k <= kMaxSteps; ++k) {
        hit_k.predict_mean_only(DT);
        const int f_idx = std::min(now_idx + k, HORIZON - 1);
        const double ref_yaw = tools::limit_rad(traj(0, f_idx) + yaw0);
        const double ref_pitch = traj(2, f_idx);
        double f_yaw = ref_yaw - off_y;
        double f_pitch = ref_pitch + off_p;
        if (gimbal_yp.has_value()) {
          const double t_ahead = eff_fire_latency_s + static_cast<double>(k) * DT;
          double pred_y = ref_yaw;
          double pred_p = ref_pitch;
          predict_gimbal_yp(t_ahead, ref_yaw, ref_pitch, pred_y, pred_p);
          f_yaw = tools::limit_rad(pred_y - off_y);
          f_pitch = pred_p + off_p;
        }
        FireDiagnostics tmp_diag{};
        const bool f_ok = check_ballistic_hit(
          hit_k, bullet_speed, fly_time, f_yaw, f_pitch, &tmp_diag,
          eff_fire_latency_s + static_cast<double>(k) * DT);
        const bool f_fire = use_prob
                              ? f_ok
                              : (tmp_diag.valid && tmp_diag.cos_inc >= cos_max_inc && f_ok);
        if (f_fire) {
          plan.time_to_fire_ms = static_cast<uint16_t>(std::lround(k * DT * 1000.0));
          break;
        }
      }
    }
  }
  active_delay_time_ = 0.0;
  return plan;
}

Plan Planner::plan(
  std::optional<Target> target, double bullet_speed, std::optional<Eigen::Vector2d> gimbal_yp,
  double frame_age_s, const SelfMotion & self_motion)
{
  if (!target.has_value()) {
    has_prev_ref_ = false;
    has_prev_solve_ = false;
    return {false};
  }

  double delay_time =
    std::abs(target->ekf_x()[7]) > decision_speed_ ? high_speed_delay_time_ : low_speed_delay_time_;
  (void)frame_age_s;
  // target->predict(future, self_motion.vel) 将目标从图像帧时刻推至 now + delay_time，
  // 同时扣除我方在这段时间内的跑打位移，使位置相对发射时刻的云台原点。
  active_delay_time_ = delay_time;

  const auto now = std::chrono::steady_clock::now();
  const Target target_obs = *target;
  const double obs_to_now = std::clamp(tools::delta_time(now, target_obs.timestamp()), 0.0, 0.25);

  return plan_impl(target_obs, bullet_speed, gimbal_yp, self_motion, target_obs, obs_to_now);
}

void Planner::setup_yaw_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_yaw_acc = tools::read<double>(yaml, "max_yaw_acc");
  max_yaw_acc_ = max_yaw_acc;
  yaw_tn_cfg_ = MotorTNConfig{};
  if (yaml["yaw_motor_tn"] && yaml["yaw_motor_tn"].IsMap()) {
    const auto tn = yaml["yaw_motor_tn"];
    if (tn["enabled"]) yaw_tn_cfg_.enabled = tn["enabled"].as<bool>();
    if (tn["inertia"]) yaw_tn_cfg_.inertia = tn["inertia"].as<double>();
    if (tn["tau_peak"]) yaw_tn_cfg_.tau_peak = tn["tau_peak"].as<double>();
    if (tn["omega_corner"]) yaw_tn_cfg_.omega_corner = tn["omega_corner"].as<double>();
    if (tn["omega_max"]) yaw_tn_cfg_.omega_max = tn["omega_max"].as<double>();
    if (tn["tau_c"]) yaw_tn_cfg_.tau_c = tn["tau_c"].as<double>();
    if (tn["viscous_B"]) yaw_tn_cfg_.viscous_B = tn["viscous_B"].as<double>();
    if (tn["omega_eps"]) yaw_tn_cfg_.omega_eps = tn["omega_eps"].as<double>();
    if (tn["eta"]) yaw_tn_cfg_.eta = tn["eta"].as<double>();
    if (tn["tau_reserve"]) yaw_tn_cfg_.tau_reserve = tn["tau_reserve"].as<double>();
    if (tn["omega_base_err"]) yaw_tn_cfg_.omega_base_err = tn["omega_base_err"].as<double>();
  }
  auto Q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  auto R_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");

  Eigen::MatrixXd A{{1.0, 0.4}, {0.0, 1.0}};
  Eigen::MatrixXd B{{0.08}, {0.40}};
  double u_limit = max_yaw_acc / kAccScale;
  double rho = 2.0;
  int max_iter = 20;

  if (yaml["gimbal_yaw_wn"] && yaml["gimbal_yaw_wn"].as<double>() > 0.0) {
    const double wn = yaml["gimbal_yaw_wn"].as<double>();
    const double zeta = yaml["gimbal_yaw_zeta"] ? yaml["gimbal_yaw_zeta"].as<double>() : 1.0;
    discretize_second_order_zoh(wn, zeta, DT, A, B);
    use_yaw_plant_ = true;
    u_limit = yaml["max_yaw_cmd_offset"] ? yaml["max_yaw_cmd_offset"].as<double>() : 0.6;
    rho = 1.0;
    max_iter = 10;
    // 位置指令模型与状态同量纲（rad），默认 Q=[80, 0], R=[1]（不惩罚切板虚假速度尖峰，稳态增益 98.8%）
    Q_yaw = yaml["Q_yaw_plant"] ? yaml["Q_yaw_plant"].as<std::vector<double>>()
                                : std::vector<double>{80.0, 0.0};
    R_yaw = yaml["R_yaw_plant"] ? yaml["R_yaw_plant"].as<std::vector<double>>()
                                : std::vector<double>{1.0};
    tools::logger()->info(
      "[Planner] Yaw 启用辨识传递函数模型: wn={:.2f} rad/s, zeta={:.3f}, Q=[{:.1f},{:.2f}], R={:.2f}",
      wn, zeta, Q_yaw[0], Q_yaw[1], R_yaw[0]);
  } else {
    // 严格等价无量纲标度化：S_x=diag(0.10, 4.0), S_u=160.0
    const double r_u = std::max(1e-9, R_yaw[0]);
    Q_yaw[0] = (Q_yaw[0] / r_u) / ((kAccScale * kAccScale) / (kPosScale * kPosScale));
    Q_yaw[1] = (Q_yaw[1] / r_u) / ((kAccScale * kAccScale) / (kVelScale * kVelScale));
    R_yaw[0] = 1.0;
  }

  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), rho, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -u_limit);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, u_limit);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  yaw_solver_->settings->max_iter = max_iter;
}

void Planner::setup_pitch_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_pitch_acc = tools::read<double>(yaml, "max_pitch_acc");
  auto Q_pitch = tools::read<std::vector<double>>(yaml, "Q_pitch");
  auto R_pitch = tools::read<std::vector<double>>(yaml, "R_pitch");

  Eigen::MatrixXd A{{1.0, 0.4}, {0.0, 1.0}};
  Eigen::MatrixXd B{{0.08}, {0.40}};
  double u_limit = max_pitch_acc / kAccScale;
  double rho = 2.0;
  int max_iter = 20;

  if (yaml["gimbal_pitch_wn"] && yaml["gimbal_pitch_wn"].as<double>() > 0.0) {
    const double wn = yaml["gimbal_pitch_wn"].as<double>();
    const double zeta = yaml["gimbal_pitch_zeta"] ? yaml["gimbal_pitch_zeta"].as<double>() : 1.0;
    discretize_second_order_zoh(wn, zeta, DT, A, B);
    use_pitch_plant_ = true;
    u_limit = yaml["max_pitch_cmd_offset"] ? yaml["max_pitch_cmd_offset"].as<double>() : 0.7;
    rho = 1.0;
    max_iter = 10;
    Q_pitch = yaml["Q_pitch_plant"] ? yaml["Q_pitch_plant"].as<std::vector<double>>()
                                    : std::vector<double>{80.0, 0.0};
    R_pitch = yaml["R_pitch_plant"] ? yaml["R_pitch_plant"].as<std::vector<double>>()
                                    : std::vector<double>{1.0};
    tools::logger()->info(
      "[Planner] Pitch 启用辨识传递函数模型: wn={:.2f} rad/s, zeta={:.3f}, Q=[{:.1f},{:.2f}], R={:.2f}",
      wn, zeta, Q_pitch[0], Q_pitch[1], R_pitch[0]);
  } else {
    const double r_u = std::max(1e-9, R_pitch[0]);
    Q_pitch[0] = (Q_pitch[0] / r_u) / ((kAccScale * kAccScale) / (kPosScale * kPosScale));
    Q_pitch[1] = (Q_pitch[1] / r_u) / ((kAccScale * kAccScale) / (kVelScale * kVelScale));
    R_pitch[0] = 1.0;
  }

  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), rho, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -u_limit);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, u_limit);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  pitch_solver_->settings->max_iter = max_iter;
}

Eigen::Matrix<double, 2, 1> Planner::aim_with_hyst(
  const Target & target, double bullet_speed, int & plate_id_io)
{
  const auto plates = target.armor_xyza_list();
  if (plates.empty()) throw std::runtime_error("Target has no armor plates!");

  const int n = static_cast<int>(plates.size());
  int sel_id = 0;
  if (n > 1) {
    const auto & state = target.ekf_x();
    const double cx = state[0];
    const double cy = state[2];
    const double vx = state[1];
    const double vy = state[3];
    const double rho2 = std::max(0.04, cx * cx + cy * cy);
    const double psi_view_dot =
      (cx * (vy - active_self_motion_.vel.y()) - cy * (vx - active_self_motion_.vel.x())) / rho2;
    const double omega_rel = state[7] - psi_view_dot;
    // 双边零相位平滑器（!use_yaw_plant_）有效过渡中心 tau_eff = 0：
    // 高速段（|omega_rel| >= 0.8 rad/s）按连续相对相位严格 45°（L/2）解析切板，无额外偏置与滚动迟滞；
    // 低速段（|omega_rel| < 0.8 rad/s）保持零偏置 + 滞回角防抖。
    const bool zero_phase_fast =
      analytic_zero_phase_switch_ && !use_yaw_plant_ && (std::abs(omega_rel) >= 0.8);
    const double tb =
      zero_phase_fast ? 0.0 : (select_tb_max_ * std::clamp((std::abs(omega_rel) - 0.8) / 3.2, 0.0, 1.0));
    const double bias = std::clamp(omega_rel * tb, -0.18, 0.18);
    const double hyst_rad = zero_phase_fast ? 0.0 : select_hyst_rad_;

    // Vector from target center to observer (origin).
    const double ox = -cx;
    const double oy = -cy;

    int best_i = 0;
    double best_cost = 1e10;
    double prev_cost = 1e10;
    double prev_abs_delta = 1e10;
    for (int i = 0; i < n; ++i) {
      // Plate outward normal in XY plane: target armor_offset uses {-r*cos(a), -r*sin(a)}.
      const double nx = -std::cos(plates[i][3]);
      const double ny = -std::sin(plates[i][3]);
      const double cross = ox * ny - oy * nx;
      const double dot = ox * nx + oy * ny;
      const double delta_i = std::atan2(cross, dot);
      const double cost_i = std::abs(tools::limit_rad(delta_i + bias));
      if (cost_i < best_cost) {
        best_cost = cost_i;
        best_i = i;
      }
      if (i == plate_id_io) {
        prev_cost = cost_i;
        prev_abs_delta = std::abs(delta_i);
      }
    }

    sel_id = best_i;
    if (
      hyst_rad > 0.0 && plate_id_io >= 0 && plate_id_io < n && prev_abs_delta < 1.15 &&
      !(best_cost + hyst_rad < prev_cost)) {
      sel_id = plate_id_io;
    }
  }
  plate_id_io = sel_id;

  const Eigen::Vector3d xyz = plates[sel_id].head<3>();
  const double yaw = plates[sel_id][3];
  const double dist_xy = xyz.head<2>().norm();
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  const double azim_est = std::atan2(xyz.y(), xyz.x());
  const double pitch_est = -std::atan2(xyz.z() - muzzle_z_offset_, std::max(0.2, dist_xy));
  const Eigen::Vector3d rel_xyz =
    xyz - muzzle_offset_in_world(azim_est, pitch_est, active_self_motion_.roll);

  auto bullet_traj = tools::Trajectory3D(bullet_speed, rel_xyz, active_self_motion_.vel, air_k_);
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  const double y_off = yaw_offset_.load(std::memory_order_relaxed);
  const double p_off = pitch_offset_.load(std::memory_order_relaxed);
  const double cr = std::cos(active_self_motion_.roll);
  const double sr = std::sin(active_self_motion_.roll);
  return {
    tools::limit_rad(bullet_traj.yaw + y_off * cr - p_off * sr),
    -bullet_traj.pitch - (p_off * cr + y_off * sr)};
}

Eigen::Matrix<double, 2, 1> Planner::aim(const Target & target, double bullet_speed)
{
  int pid = -1;
  return aim_with_hyst(target, bullet_speed, pid);
}

Trajectory Planner::get_trajectory(
  const Target & anchor, double base_offset, double fly_time, double yaw0, double bullet_speed,
  bool future_only)
{
  Trajectory traj;
  Eigen::Vector4d center_xyza = debug_xyza;

  const int center_idx = future_only ? 0 : HALF_HORIZON;
  const int num_samples = HORIZON + 2;
  std::vector<Eigen::Matrix<double, 2, 1>> yp(num_samples);
  std::vector<int> pids(num_samples, -1);
  int roll_pid = -1;

  // 每个节点均从不可变快照 anchor 按累计时间偏移独立求值，严格保持非自治谐波预测器语义一致；
  // 发射时刻云台原点偏移为 launch_k，飞行期间我方速度由 Trajectory3D 负责，绝不重复扣除。
  // future_only=true（因果 MPC）时全部 100 个节点前移至 [0, +0.99s]，消除后半段切线匀速外推。
  for (int k = 0; k < num_samples; ++k) {
    const double launch_k = base_offset + (k - (center_idx + 1)) * DT;
    const double total_k = launch_k + fly_time;
    Target tk = anchor;
    if (std::abs(total_k) > 1e-9) tk.predict_mean_only(total_k);
    if (std::abs(launch_k) > 1e-9) {
      tk.shift_position(
        -(active_self_motion_.vel * launch_k + 0.5 * active_self_motion_.acc * launch_k * launch_k));
    }
    yp[k] = aim_with_hyst(tk, bullet_speed, roll_pid);
    pids[k] = roll_pid;
    if (k == center_idx + 1) center_xyza = debug_xyza;
  }

  for (int i = 0; i < HORIZON; ++i) {
    const int k = i + 1;
    double raw_yaw_vel = 0.0;
    double raw_pitch_vel = 0.0;
    if (pids[k + 1] == pids[k - 1]) {
      raw_yaw_vel = tools::limit_rad(yp[k + 1](0) - yp[k - 1](0)) / (2.0 * DT);
      raw_pitch_vel = (yp[k + 1](1) - yp[k - 1](1)) / (2.0 * DT);
    } else if (pids[k] == pids[k - 1]) {
      raw_yaw_vel = tools::limit_rad(yp[k](0) - yp[k - 1](0)) / DT;
      raw_pitch_vel = (yp[k](1) - yp[k - 1](1)) / DT;
    } else if (pids[k + 1] == pids[k]) {
      raw_yaw_vel = tools::limit_rad(yp[k + 1](0) - yp[k](0)) / DT;
      raw_pitch_vel = (yp[k + 1](1) - yp[k](1)) / DT;
    }

    const double yaw_vel = std::clamp(raw_yaw_vel, -15.0, 15.0);
    const double pitch_vel = std::clamp(raw_pitch_vel, -10.0, 10.0);
    traj.col(i) << tools::limit_rad(yp[k](0) - yaw0), yaw_vel, yp[k](1), pitch_vel;
  }

  // 从窗口原点向两侧连续展开 yaw，避免跨 ±π 边界引入 2π 假跳变
  for (int i = center_idx + 1; i < HORIZON; ++i) {
    traj(0, i) = traj(0, i - 1) + tools::limit_rad(traj(0, i) - traj(0, i - 1));
  }
  for (int i = center_idx - 1; i >= 0; --i) {
    traj(0, i) = traj(0, i + 1) + tools::limit_rad(traj(0, i) - traj(0, i + 1));
  }

  debug_xyza = center_xyza;
  return traj;
}

}  // namespace auto_aim