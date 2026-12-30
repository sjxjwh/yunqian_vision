#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "io/sim/sim_delay_model.hpp"
#include "io/sim/sim_gimbal_model.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tools/math_tools.hpp"
#include "tools/runtime_params.hpp"
#include "tools/sim_metrics.hpp"

namespace
{

struct Scenario
{
  std::string name;
  double dist_m;
  double target_w;
  Eigen::Vector3d v_self;
  double self_roll_rad;
  bool is_big_armor;
  double gun_sigma_deg;
  double ekf_pos_sigma_m;
  double ekf_phase_sigma_rad;
  double delay_jitter_s;
};

struct EvalStats
{
  uint32_t shots = 0;
  uint32_t hits = 0;
  uint32_t resolved = 0;
  uint64_t fire_frames = 0;
  uint64_t ctrl_frames = 0;
  double sum_p_fired = 0.0;

  double hit_rate() const { return resolved > 0 ? static_cast<double>(hits) / resolved : 0.0; }
  double fire_duty() const
  {
    return ctrl_frames > 0 ? static_cast<double>(fire_frames) / ctrl_frames : 0.0;
  }
  double mean_p() const { return fire_frames > 0 ? sum_p_fired / fire_frames : 0.0; }
};

// 在精确 6DoF 真值 + 真实物理误差（枪管散布、EKF 估计误差、发弹延迟抖动）下闭环评估。
EvalStats eval_scenario(
  const std::string & config_path, const Scenario & sc, double fire_margin,
  double fire_prob_thresh, double known_gun_sigma_deg, uint32_t seed, double duration_s = 12.0,
  double fire_prob_thresh_far = 0.0, auto_aim::LevelPhase level_phase = auto_aim::LevelPhase::Unknown,
  auto_aim::FireTacticalMode tact_mode = auto_aim::FireTacticalMode::Normal)
{
  auto_aim::Planner planner(config_path);
  planner.set_fire_margin(fire_margin);
  planner.set_fire_prob_schedule(fire_prob_thresh, fire_prob_thresh_far, 3.0, 5.0);
  planner.set_level_phase(level_phase);
  planner.set_fire_tactical_mode(tact_mode);
  planner.set_gun_sigma_deg(known_gun_sigma_deg, known_gun_sigma_deg);
  planner.set_fire_delay_jitter(sc.delay_jitter_s);

  auto gimbal_model = io::SimGimbalModel::from_yaml(config_path);
  const double bullet_speed = 25.0;
  const double air_k = planner.air_k();
  tools::SimMetrics gt_metrics(20.0, air_k);

  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.12);
  auto_aim::Target gt_target(sc.dist_m, sc.target_w, sc.is_big_armor ? 0.26 : 0.22, 0.03);
  gt_target.name = sc.is_big_armor ? auto_aim::ArmorName::one : auto_aim::ArmorName::three;
  gt_target.armor_type = sc.is_big_armor ? auto_aim::ArmorType::big : auto_aim::ArmorType::small;

  std::mt19937 rng(seed);
  std::normal_distribution<double> n01(0.0, 1.0);
  constexpr double D2R = M_PI / 180.0;

  // 慢变 EKF 估计误差（AR(1)，时间常数 ~0.15s，模拟真实视觉跟踪中相关的相位/位置误差）
  double err_x = 0.0, err_y = 0.0, err_z = 0.0, err_phi = 0.0;
  const double dt = 0.01;
  const double ar_a = std::exp(-dt / 0.15);
  const double ar_b = std::sqrt(1.0 - ar_a * ar_a);

  const int steps = static_cast<int>(duration_s / dt);
  gimbal_model.reset(0.0, 0.0, 0ULL);

  EvalStats st;

  for (int k = 0; k < steps; ++k) {
    const double t_sec = k * dt;
    const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
    // 跑打采用周期 4s 的往复横移（模拟实战左右拉扯/蛇皮机动）
    const double strafe_cos = std::cos(2.0 * M_PI * t_sec / 4.0);
    const Eigen::Vector3d cur_v_self = sc.v_self * strafe_cos;

    if (k > 0) {
      gt_target.predict(dt, cur_v_self);
      err_x = ar_a * err_x + ar_b * sc.ekf_pos_sigma_m * n01(rng);
      err_y = ar_a * err_y + ar_b * sc.ekf_pos_sigma_m * n01(rng);
      err_z = ar_a * err_z + ar_b * (0.5 * sc.ekf_pos_sigma_m) * n01(rng);
      err_phi = ar_a * err_phi + ar_b * sc.ekf_phase_sigma_rad * n01(rng);
    }

    auto_aim::Target est_target = gt_target;
    auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est_target.ekf());
    ekf.x[0] += err_x;
    ekf.x[2] += err_y;
    ekf.x[4] += err_z;
    ekf.x[6] = tools::limit_rad(ekf.x[6] + err_phi);
    ekf.P.setZero();
    ekf.P(0, 0) = sc.ekf_pos_sigma_m * sc.ekf_pos_sigma_m;
    ekf.P(2, 2) = sc.ekf_pos_sigma_m * sc.ekf_pos_sigma_m;
    ekf.P(4, 4) = (0.5 * sc.ekf_pos_sigma_m) * (0.5 * sc.ekf_pos_sigma_m);
    ekf.P(6, 6) = sc.ekf_phase_sigma_rad * sc.ekf_phase_sigma_rad;
    ekf.P(7, 7) = 0.04;
    ekf.P(8, 8) = 0.008 * 0.008;

    const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
    auto_aim::SelfMotion sm;
    sm.vel = cur_v_self;
    sm.roll = sc.self_roll_rad;
    sm.muzzle_in_gimbal = muzzle_in_gimbal;

    auto plan = planner.plan(est_target, bullet_speed, cur_yp, sm);
    gimbal_model.step(
      plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);

    std::vector<tools::SimArmorPlate> gt_plates;
    for (const auto & a : gt_target.armor_xyzayp_list()) {
      tools::SimArmorPlate p;
      p.center = a.head<3>();
      p.yaw = a[3];
      p.ring_roll = a[4];
      p.ring_pitch = a[5];
      p.mount_pitch = 15.0 * M_PI / 180.0;
      p.width = sc.is_big_armor ? 0.230 : 0.135;
      p.height = sc.is_big_armor ? 0.127 : 0.125;
      gt_plates.push_back(p);
    }

    const double dyaw_gun = sc.gun_sigma_deg * D2R * n01(rng);
    const double dpitch_gun = sc.gun_sigma_deg * D2R * n01(rng);
    const double dt_jit = sc.delay_jitter_s * n01(rng);
    const double dyaw_jit =
      ((sc.is_big_armor ? 0.26 : 0.22) * sc.target_w * dt_jit) / std::max(0.5, sc.dist_m);

    const double shot_yaw = tools::limit_rad(cur_yp[0] + dyaw_gun + dyaw_jit);
    const double shot_pitch = cur_yp[1] + dpitch_gun;

    const Eigen::Matrix3d R_g2w =
      (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(sc.self_roll_rad, Eigen::Vector3d::UnitX()))
        .toRotationMatrix();
    const Eigen::Vector3d muzzle_origin = R_g2w * muzzle_in_gimbal;

    const bool active = (t_sec >= 0.4) && plan.control;
    const bool fire_cmd = active && plan.fire;
    if (active) {
      st.ctrl_frames++;
      if (fire_cmd) {
        st.fire_frames++;
        st.sum_p_fired += plan.diag.p_phys;
      }
    }

    uint64_t fired_id = 0;
    auto snap = gt_metrics.update(
      t_sec, Eigen::Vector3d(shot_yaw, shot_pitch, sc.self_roll_rad), active, plan.ref_yaw,
      plan.ref_pitch, fire_cmd, bullet_speed, gt_plates, muzzle_origin, cur_v_self, &fired_id);

    st.shots = snap.shots;
    st.hits = snap.hits;
    st.resolved = snap.resolved;
  }
  return st;
}

EvalStats sum_stats(const std::vector<EvalStats> & list)
{
  EvalStats total;
  for (const auto & s : list) {
    total.shots += s.shots;
    total.hits += s.hits;
    total.resolved += s.resolved;
    total.fire_frames += s.fire_frames;
    total.ctrl_frames += s.ctrl_frames;
    total.sum_p_fired += s.sum_p_fired;
  }
  return total;
}

struct PolicySpec
{
  std::string name;
  double fire_margin;
  double prob_near;
  double prob_far;
  auto_aim::LevelPhase level_phase;
  auto_aim::FireTacticalMode tact_mode;
};

int run_roi_eval(const std::string & cfg)
{
  constexpr double D2R = M_PI / 180.0;
  const double DUR = 15.0;  // 每工况 15 秒 (~200~300 发，低方差)
  const std::vector<Scenario> scenarios = {
    {"1.超近贴脸(1.5m,w=6)", 1.5, 6.0, {0, 0, 0}, 0.0, false, 0.18, 0.015, 0.04, 0.004},
    {"2.近距大装甲(2.0m,w=5)", 2.0, 5.0, {0, 0, 0}, 0.0, true, 0.20, 0.020, 0.05, 0.004},
    {"3.中近小陀螺(2.5m,w=7)", 2.5, 7.0, {0, 0, 0}, 0.0, false, 0.20, 0.020, 0.05, 0.005},
    {"4.中距跑打滚转(3.2m,v=2)", 3.2, 7.0, {0.3, 2.0, 0}, 12 * D2R, false, 0.22, 0.025, 0.06, 0.005},
    {"5.中距直线机动(3.5m,w=0)", 3.5, 0.0, {0.2, 1.5, 0}, 5 * D2R, false, 0.20, 0.025, 0.04, 0.004},
    {"6.远距小陀螺(4.5m,w=6)", 4.5, 6.0, {0, 0, 0}, 0.0, false, 0.20, 0.035, 0.08, 0.005},
    {"7.超远大装甲(5.5m,w=4)", 5.5, 4.0, {0, 0, 0}, 0.0, true, 0.20, 0.040, 0.08, 0.005},
    {"8.散布恶化(3.2m,sig=0.65°)", 3.2, 6.5, {0, 0.8, 0}, 6 * D2R, false, 0.65, 0.025, 0.06, 0.005},
  };

  const std::vector<PolicySpec> policies = {
    {"margin=0.85(原默认)", 0.85, 0.0, 0.0, auto_aim::LevelPhase::Unknown, auto_aim::FireTacticalMode::Normal},
    {"Burst爆发收割(-0.15)", 0.85, 0.70, 0.82, auto_aim::LevelPhase::Unknown, auto_aim::FireTacticalMode::Burst},
    {"Leveling发育期(-0.08)", 0.85, 0.70, 0.82, auto_aim::LevelPhase::Leveling, auto_aim::FireTacticalMode::Normal},
    {"Normal常规(70->82) ", 0.85, 0.70, 0.82, auto_aim::LevelPhase::Unknown, auto_aim::FireTacticalMode::Normal},
    {"Capped满级控eta(+0.05)", 0.85, 0.70, 0.82, auto_aim::LevelPhase::Capped, auto_aim::FireTacticalMode::Normal},
  };

  auto net_roi = [&](const EvalStats & s, double c_miss, double dur) {
    const double misses = static_cast<double>(s.resolved - s.hits);
    return (static_cast<double>(s.hits) - c_miss * misses) / dur;
  };

  std::vector<EvalStats> totals(policies.size());
  std::printf("================ 8 工况全维度对比（纯物理不确定度 P_phys，每工况 %.0fs）================\n", DUR);

  for (size_t si = 0; si < scenarios.size(); ++si) {
    const auto & sc = scenarios[si];
    std::printf("\n--- 工况 %s ---\n", sc.name.c_str());
    std::printf(
      "  %-22s |  hit%%  ( h / r ) | duty%% |  DPS  | XP/s | ROI(团战0.5) | ROI(常规2.0) | ROI(省弹4.0)\n",
      "策略");
    for (size_t pi = 0; pi < policies.size(); ++pi) {
      const auto & pol = policies[pi];
      auto st = eval_scenario(
        cfg, sc, pol.fire_margin, pol.prob_near, sc.gun_sigma_deg, 500 + si, DUR, pol.prob_far,
        pol.level_phase, pol.tact_mode);
      totals[pi].shots += st.shots;
      totals[pi].hits += st.hits;
      totals[pi].resolved += st.resolved;
      totals[pi].fire_frames += st.fire_frames;
      totals[pi].ctrl_frames += st.ctrl_frames;
      totals[pi].sum_p_fired += st.sum_p_fired;

      const double dps = 20.0 * st.hits / (DUR - 0.4);
      const double xp_per_s = (80.0 * st.hits + 1.0 * st.resolved) / (DUR - 0.4);
      std::printf(
        "  %-22s | %5.1f%% (%3u/%3u) | %5.1f%% | %5.1f | %4.0f |    %+6.2f    |    %+6.2f    |    %+6.2f\n",
        pol.name.c_str(), st.hit_rate() * 100.0, st.hits, st.resolved, st.fire_duty() * 100.0,
        dps, xp_per_s, net_roi(st, 0.5, DUR - 0.4), net_roi(st, 2.0, DUR - 0.4),
        net_roi(st, 4.0, DUR - 0.4));
    }
  }

  const double total_dur = scenarios.size() * (DUR - 0.4);
  std::printf("\n================ 8 工况汇总（总计 %.1fs）================\n", total_dur);
  std::printf(
    "  %-22s |  hit%%  (  h /  r ) | duty%% |  DPS  | XP/s | ROI(团战0.5) | ROI(常规2.0) | ROI(省弹4.0)\n",
    "策略");
  for (size_t pi = 0; pi < policies.size(); ++pi) {
    const auto & st = totals[pi];
    const double dps = 20.0 * st.hits / total_dur;
    const double xp_per_s = (80.0 * st.hits + 1.0 * st.resolved) / total_dur;
    std::printf(
      "  %-22s | %5.1f%% (%4u/%4u) | %5.1f%% | %5.1f | %4.0f |    %+6.2f    |    %+6.2f    |    %+6.2f\n",
      policies[pi].name.c_str(), st.hit_rate() * 100.0, st.hits, st.resolved,
      st.fire_duty() * 100.0, dps, xp_per_s, net_roi(st, 0.5, total_dur),
      net_roi(st, 2.0, total_dur), net_roi(st, 4.0, total_dur));
  }
  return 0;
}

int run_delay_bench(const std::string & cfg)
{
  // 使用真实 io::SimDelayModel 边沿延迟对比不同延迟补偿策略（固定随机种子，配对可复现）
  struct DelayCase
  {
    std::string name;
    double dist_m;
    double target_w;
    double warm_ms;
    double cold_ms;
    double jitter_ms;
    double uniform_ms;
  };
  const std::vector<DelayCase> cases = {
    {"1.稳态26ms/抖动5ms(3m,w=6)", 3.0, 6.0, 26.0, -1.0, 5.0, 0.0},
    {"2.稳态26ms/高转速(3m,w=8)", 3.0, 8.0, 26.0, -1.0, 5.0, 0.0},
    {"3.高延迟60ms/抖动10ms(3m,w=6)", 3.0, 6.0, 60.0, -1.0, 10.0, 0.0},
    {"4.高延迟80ms/抖动15ms(3m,w=6)", 3.0, 6.0, 80.0, -1.0, 15.0, 0.0},
    {"5.均匀齿距26+U30(3m,w=6)", 3.0, 6.0, 26.0, -1.0, 5.0, 30.0},
    {"6.冷热混合26/79ms(3m,w=6)", 3.0, 6.0, 26.0, 79.0, 10.0, 0.0},
  };

  auto eval_one = [&](const DelayCase & dc, double comp_lat_s, double comp_jit_s, double comp_uni_s,
                      int dp_steps, uint32_t seed) -> EvalStats {
    auto_aim::Planner planner(cfg);
    planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
    planner.set_fire_latency(comp_lat_s);
    planner.set_fire_delay_jitter(comp_jit_s);
    planner.set_fire_delay_uniform(comp_uni_s);
    planner.set_fire_dp_config(dp_steps);
    auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);

    io::SimDelayModelConfig dcfg{};
    dcfg.enabled = true;
    dcfg.fire_delay_ms = dc.warm_ms;
    dcfg.fire_cold_delay_ms = dc.cold_ms;
    dcfg.fire_cold_idle_ms = 120.0;
    dcfg.fire_jitter_ms = dc.jitter_ms;
    dcfg.fire_uniform_ms = dc.uniform_ms;
    dcfg.seed = seed;
    io::SimDelayModel delay_model(dcfg);

    const double bullet_speed = 23.0;
    tools::SimMetrics gt_metrics(10.0, planner.air_k());
    const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
    auto_aim::Target gt_target(dc.dist_m, dc.target_w, 0.23, 0.03);
    gt_target.name = auto_aim::ArmorName::three;
    gt_target.armor_type = auto_aim::ArmorType::small;

    const double dt = 0.01;
    const int steps = 2000;  // 20 s
    gimbal_model.reset(0.0, 0.0, 0ULL);
    EvalStats st;
    for (int k = 0; k < steps; ++k) {
      const double t_sec = k * dt;
      const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
      if (k > 0) gt_target.predict(dt, Eigen::Vector3d::Zero());
      auto_aim::Target est_target = gt_target;
      auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est_target.ekf());
      ekf.P.setZero();
      ekf.P(0, 0) = 0.020 * 0.020;
      ekf.P(2, 2) = 0.020 * 0.020;
      ekf.P(4, 4) = 0.010 * 0.010;
      ekf.P(6, 6) = 0.05 * 0.05;
      ekf.P(7, 7) = 0.04;
      ekf.P(8, 8) = 0.008 * 0.008;
      const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
      auto_aim::SelfMotion sm;
      sm.muzzle_in_gimbal = muzzle_in_gimbal;
      auto plan = planner.plan(
        est_target, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
      gimbal_model.step(
        plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
      const bool active = (t_sec >= 0.4) && plan.control;
      const bool raw_fire = active && plan.fire;
      const bool delayed_fire = delay_model.step_fire(ts_ns, raw_fire);
      if (active) {
        st.ctrl_frames++;
        if (raw_fire) st.fire_frames++;
      }
      std::vector<tools::SimArmorPlate> gt_plates;
      for (const auto & a : gt_target.armor_xyzayp_list()) {
        tools::SimArmorPlate p;
        p.center = a.head<3>();
        p.yaw = a[3];
        p.ring_roll = a[4];
        p.ring_pitch = a[5];
        p.mount_pitch = 15.0 * M_PI / 180.0;
        p.width = 0.135;
        p.height = 0.125;
        gt_plates.push_back(p);
      }
      const Eigen::Matrix3d R_g2w =
        (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()))
          .toRotationMatrix();
      auto snap = gt_metrics.update(
        t_sec, Eigen::Vector3d(cur_yp[0], cur_yp[1], 0.0), active, plan.ref_yaw, plan.ref_pitch,
        delayed_fire, bullet_speed, gt_plates, R_g2w * muzzle_in_gimbal, Eigen::Vector3d::Zero());
      st.shots = snap.shots;
      st.hits = snap.hits;
      st.resolved = snap.resolved;
    }
    return st;
  };

  std::printf("================ 真实拨盘延迟 A/B 基准 (20s/工况, Hermite=%s) ================\n",
    (std::getenv("PLANNER_HERMITE_LATENCY") && std::getenv("PLANNER_HERMITE_LATENCY")[0] == '0')
      ? "OFF(旧LPF)"
      : "ON(新Hermite)");
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto & dc = cases[i];
    const double mean_s = (dc.warm_ms + 0.5 * dc.uniform_ms) * 1e-3;
    const double jit_s = dc.jitter_ms * 1e-3;
    const double uni_s = dc.uniform_ms * 1e-3;
    const uint32_t seed = 202700 + static_cast<uint32_t>(i);
    const auto s0 = eval_one(dc, 0.0, 0.005, 0.0, 0, seed);
    const auto s1 = eval_one(dc, mean_s, jit_s, 0.0, 0, seed);
    const auto s2 = eval_one(dc, mean_s, jit_s, uni_s, 0, seed);
    const auto s3 = eval_one(dc, mean_s, jit_s, uni_s, 20, seed);
    std::printf(
      "\n--- %s ---\n"
      "  无补偿(0ms)        : hit=%5.1f%% (%3u/%3u) duty=%5.1f%% h/s=%.2f\n"
      "  标量延迟+抖动      : hit=%5.1f%% (%3u/%3u) duty=%5.1f%% h/s=%.2f\n"
      "  +精确均匀相位T_u   : hit=%5.1f%% (%3u/%3u) duty=%5.1f%% h/s=%.2f\n"
      "  +滚动DP(K=20)      : hit=%5.1f%% (%3u/%3u) duty=%5.1f%% h/s=%.2f\n",
      dc.name.c_str(),
      s0.hit_rate() * 100.0, s0.hits, s0.resolved, s0.fire_duty() * 100.0, s0.hits / 19.6,
      s1.hit_rate() * 100.0, s1.hits, s1.resolved, s1.fire_duty() * 100.0, s1.hits / 19.6,
      s2.hit_rate() * 100.0, s2.hits, s2.resolved, s2.fire_duty() * 100.0, s2.hits / 19.6,
      s3.hit_rate() * 100.0, s3.hits, s3.resolved, s3.fire_duty() * 100.0, s3.hits / 19.6);
  }
  return 0;
}

int run_pred_audit(const std::string & cfg)
{
  // 独立未来实测云台姿态真值评估（全样本、无门控选择偏差）：
  // 对比不同模式在 tau = 0 / 26 / 60 / 80 ms 下对真实 SimGimbalModel 未来姿态的预测误差
  // 指标：Bias / MAE / RMSE / P95 / P99 (deg)
  auto_aim::Planner planner(cfg);
  planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
  planner.set_fire_delay_jitter(0.005);
  auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);

  const char * mode_env = std::getenv("PLANNER_HERMITE_LATENCY");
  const int mode = !mode_env ? 4 : std::atoi(mode_env);
  const double bullet_speed = 23.0;
  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
  const double dt = 0.01;
  const int steps = 2000;  // 20 s = 2000 frames

  struct HorizonSpec
  {
    const char * label;
    double tau_s;
    int shift_steps;  // 若为整数倍 dt 则无插值，26ms 用真实 500Hz 子步对齐
  };
  // 为消除评估自身取整误差，使用线性插值在未来 10ms 网格间取精确时刻 t + tau
  const std::vector<double> taus_ms = {0.0, 26.0, 60.0, 80.0};

  std::printf("================ 独立未来实测姿态预测误差审计 (全样本, MODE=%d) ================\n", mode);
  for (double tau_ms : taus_ms) {
    const double tau_s = tau_ms * 1e-3;
    planner.set_fire_latency(tau_s);
    gimbal_model.reset(0.0, 0.0, 0ULL);
    auto_aim::Target gt_target(3.0, 8.0, 0.23, 0.03);
    gt_target.name = auto_aim::ArmorName::three;
    gt_target.armor_type = auto_aim::ArmorType::small;

    std::vector<double> pred_yaw_hist(steps, 0.0);
    std::vector<double> actual_yaw_hist(steps, 0.0);
    std::vector<double> e0_hist(steps, 0.0);
    std::vector<double> ev0_hist(steps, 0.0);
    std::vector<bool> valid_hist(steps, false);

    for (int k = 0; k < steps; ++k) {
      const double t_sec = k * dt;
      const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
      if (k > 0) gt_target.predict(dt, Eigen::Vector3d::Zero());
      auto_aim::Target est_target = gt_target;
      auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est_target.ekf());
      ekf.P.setZero();
      ekf.P(0, 0) = 0.020 * 0.020;
      ekf.P(2, 2) = 0.020 * 0.020;
      ekf.P(4, 4) = 0.010 * 0.010;
      ekf.P(6, 6) = 0.05 * 0.05;
      ekf.P(7, 7) = 0.04;
      ekf.P(8, 8) = 0.008 * 0.008;

      const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
      const Eigen::Vector2d cur_vyp = gimbal_model.state_vel_yp();
      actual_yaw_hist[k] = cur_yp[0];
      auto_aim::SelfMotion sm;
      sm.muzzle_in_gimbal = muzzle_in_gimbal;
      auto plan = planner.plan(
        est_target, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
      pred_yaw_hist[k] = plan.diag.pred_fire_yaw_world;
      e0_hist[k] = tools::limit_rad(cur_yp[0] - plan.yaw);
      ev0_hist[k] = cur_vyp[0] - plan.yaw_vel;
      valid_hist[k] = (t_sec >= 0.4) && plan.control && std::isfinite(plan.diag.pred_fire_yaw_world);
      gimbal_model.step(
        plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
    }

    std::vector<double> errs;
    std::vector<double> abs_errs;
    std::vector<double> r2_vec, e0_vec, ev0_vec, D_vec;
    constexpr double wn = 40.5;
    constexpr double zeta = 0.81;
    constexpr double alpha = zeta * wn;
    const double wd = wn * std::sqrt(1.0 - zeta * zeta);
    const double g_tau = std::exp(-tau_s / 0.030);
    const double env_tau = std::exp(-alpha * tau_s);
    const double s_tau = (tau_s > 1e-9) ? (std::sin(wd * tau_s) / wd) : 0.0;
    const double a_tau = env_tau * (std::cos(wd * tau_s) + alpha * s_tau);
    const double b_tau = env_tau * s_tau;

    const double r = tau_s / dt;
    const int k0 = static_cast<int>(std::floor(r));
    const double frac = r - static_cast<double>(k0);
    for (int k = 0; k < steps; ++k) {
      if (!valid_hist[k]) continue;
      const int idx0 = k + k0;
      const int idx1 = idx0 + (frac > 1e-9 ? 1 : 0);
      if (idx1 >= steps) continue;
      const double y_true =
        (frac > 1e-9)
          ? tools::limit_rad(
              actual_yaw_hist[idx0] +
              frac * tools::limit_rad(actual_yaw_hist[idx1] - actual_yaw_hist[idx0]))
          : actual_yaw_hist[idx0];
      const double e_rad = tools::limit_rad(pred_yaw_hist[k] - y_true);
      const double r2_rad = -e_rad;  // y_true - pred
      const double e_deg = e_rad * (180.0 / M_PI);
      errs.push_back(e_deg);
      abs_errs.push_back(std::abs(e_deg));
      r2_vec.push_back(r2_rad);
      e0_vec.push_back(e0_hist[k]);
      ev0_vec.push_back(ev0_hist[k]);
      D_vec.push_back((a_tau - g_tau) * e0_hist[k] + b_tau * ev0_hist[k]);
    }
    if (errs.empty()) continue;
    double sum = 0.0, sum_abs = 0.0, sum_sq = 0.0;
    for (double e : errs) {
      sum += e;
      sum_abs += std::abs(e);
      sum_sq += e * e;
    }
    const double n = static_cast<double>(errs.size());
    std::sort(abs_errs.begin(), abs_errs.end());
    const double p95 = abs_errs[static_cast<size_t>(0.95 * (abs_errs.size() - 1))];
    const double p99 = abs_errs[static_cast<size_t>(0.99 * (abs_errs.size() - 1))];
    const double rmse_deg = std::sqrt(sum_sq / n);
    std::printf(
      "  tau=%4.0fms (N=%4zu) | Bias=%+6.3f° | MAE=%6.3f° | RMSE=%6.3f° | P95=%6.3f° | P99=%6.3f°\n",
      tau_ms, errs.size(), sum / n, sum_abs / n, rmse_deg, p95, p99);

    if (mode == 2 && tau_ms > 0.0) {
      auto pearson = [](const std::vector<double> & x, const std::vector<double> & y) {
        double mx = 0.0, my = 0.0;
        for (size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
        mx /= static_cast<double>(x.size());
        my /= static_cast<double>(y.size());
        double sxy = 0.0, sxx = 0.0, syy = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
          const double dx = x[i] - mx, dy = y[i] - my;
          sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
        }
        return (sxx > 1e-18 && syy > 1e-18) ? (sxy / std::sqrt(sxx * syy)) : 0.0;
      };
      // 残差投影：r_2 ≈ lambda * D, D = (a-g)*e0 + b*ev0
      double erD = 0.0, eDD = 0.0, err2 = 0.0;
      double ee0 = 0.0, eev = 0.0, e0ev = 0.0;
      for (size_t i = 0; i < r2_vec.size(); ++i) {
        erD += r2_vec[i] * D_vec[i];
        eDD += D_vec[i] * D_vec[i];
        err2 += r2_vec[i] * r2_vec[i];
        ee0 += e0_vec[i] * e0_vec[i];
        eev += ev0_vec[i] * ev0_vec[i];
        e0ev += e0_vec[i] * ev0_vec[i];
      }
      const double rho_re0 = pearson(r2_vec, e0_vec);
      const double rho_rev = pearson(r2_vec, ev0_vec);
      const double rho_e0ev = pearson(e0_vec, ev0_vec);
      const double denom = std::sqrt(std::max(1e-12, (1.0 - rho_re0 * rho_re0) * (1.0 - rho_e0ev * rho_e0ev)));
      const double partial_rev = (rho_rev - rho_re0 * rho_e0ev) / denom;
      const double rho_u = (eDD > 1e-18 && err2 > 1e-18) ? (erD / std::sqrt(err2 * eDD)) : 0.0;
      const double lambda_star = (eDD > 1e-18) ? (erD / eDD) : 0.0;
      const double rmse_min_deg = rmse_deg * std::sqrt(std::max(0.0, 1.0 - rho_u * rho_u));
      const double rms_e0_deg = std::sqrt(ee0 / n) * (180.0 / M_PI);
      const double rms_ev_dps = std::sqrt(eev / n) * (180.0 / M_PI);
      std::printf(
        "     [Astra投影] rms(e0)=%.3f° rms(ev0)=%.1f°/s | Corr(r2,e0)=%+.3f Corr(r2,ev0|e0)=%+.3f | Corr_u(r2,D)=%+.3f lambda*=%+.3f -> RMSE_min=%.3f°\n",
        rms_e0_deg, rms_ev_dps, rho_re0, partial_rev, rho_u, lambda_star, rmse_min_deg);
    }
  }
  return 0;
}

int run_rollout_audit(const std::string & cfg)
{
  // Astra P0/P2 同快照诊断：
  // 1) 在同一份仿真状态快照上对比 M2 / M4 / 闭环前向 Rollout(shadow SimGimbalModel)
  // 2) 直接量化未来重规划误差（y_true(t+tau) - y_rollout(t+tau)）
  // 3) 对 w=6 与 w=8 分别报告 26/60/80 ms 的 RMSE / P95 / Bias
  const double bullet_speed = 23.0;
  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
  const double dt = 0.01;
  const int steps = 2000;
  const std::vector<double> omegas = {6.0, 8.0};
  const std::vector<double> taus_ms = {26.0, 60.0, 80.0};

  for (double w : omegas) {
    std::printf("\n================ 同快照 Rollout 误差分解 (w=%.0f rad/s, N≈1955) ================\n", w);
    auto_aim::Planner planner(cfg);
    planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
    planner.set_fire_delay_jitter(0.005);
    planner.set_fire_latency(0.026);
    auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);
    gimbal_model.reset(0.0, 0.0, 0ULL);

    auto_aim::Target gt_target(3.0, w, 0.23, 0.03);
    gt_target.name = auto_aim::ArmorName::three;
    gt_target.armor_type = auto_aim::ArmorType::small;

    std::vector<double> actual_yaw(steps, 0.0);
    std::vector<double> r2_26(steps, 0.0), r2_60(steps, 0.0), r2_80(steps, 0.0);
    std::vector<double> r4_26(steps, 0.0), r4_60(steps, 0.0), r4_80(steps, 0.0);
    std::vector<double> rr_26(steps, 0.0), rr_60(steps, 0.0), rr_80(steps, 0.0);
    std::vector<double> d_26(steps, 0.0), d_60(steps, 0.0), d_80(steps, 0.0);
    std::vector<double> cmd_y(steps, 0.0), cmd_v(steps, 0.0), cmd_a(steps, 0.0);
    std::vector<double> q_cur(steps, 0.0), v_cur(steps, 0.0);
    std::vector<io::SimGimbalModel> snap_gm(steps);
    std::vector<bool> valid(steps, false);

    // 用 planner 默认 MODE=4 跑一次闭环记录轨迹与命令
    for (int k = 0; k < steps; ++k) {
      const double t_sec = k * dt;
      const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
      if (k > 0) gt_target.predict(dt, Eigen::Vector3d::Zero());
      auto_aim::Target est_target = gt_target;
      auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est_target.ekf());
      ekf.P.setZero();
      ekf.P(0, 0) = 0.020 * 0.020;
      ekf.P(2, 2) = 0.020 * 0.020;
      ekf.P(4, 4) = 0.010 * 0.010;
      ekf.P(6, 6) = 0.05 * 0.05;
      ekf.P(7, 7) = 0.04;
      ekf.P(8, 8) = 0.008 * 0.008;

      const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
      const Eigen::Vector2d cur_vyp = gimbal_model.state_vel_yp();
      actual_yaw[k] = cur_yp[0];
      q_cur[k] = cur_yp[0];
      v_cur[k] = cur_vyp[0];
      snap_gm[k] = gimbal_model;

      auto_aim::SelfMotion sm;
      sm.muzzle_in_gimbal = muzzle_in_gimbal;
      auto plan = planner.plan(
        est_target, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
      cmd_y[k] = plan.yaw;
      cmd_v[k] = plan.yaw_vel;
      cmd_a[k] = plan.yaw_acc;
      valid[k] = (t_sec >= 0.4) && plan.control;
      gimbal_model.step(
        plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
    }

    // 用真实 500 Hz shadow SimGimbalModel 对当前指令做前向 Rollout，对比 M2/M4 解析公式（同一快照！）
    constexpr double wn = 40.5;
    constexpr double zeta = 0.81;
    constexpr double alpha = zeta * wn;
    const double wd = wn * std::sqrt(1.0 - zeta * zeta);
    auto stats_line = [&](const char * label, const std::vector<double> & errs_rad) {
      if (errs_rad.empty()) return;
      double sum = 0.0, sum_sq = 0.0;
      std::vector<double> ae;
      ae.reserve(errs_rad.size());
      for (double e : errs_rad) {
        const double d = e * (180.0 / M_PI);
        sum += d;
        sum_sq += d * d;
        ae.push_back(std::abs(d));
      }
      std::sort(ae.begin(), ae.end());
      const double n = static_cast<double>(errs_rad.size());
      const double p95 = ae[static_cast<size_t>(0.95 * (ae.size() - 1))];
      std::printf(
        "    %-22s Bias=%+6.3f° | RMSE=%6.3f° | P95=%6.3f°\n",
        label, sum / n, std::sqrt(sum_sq / n), p95);
    };

    for (double tau_ms : taus_ms) {
      const double tau_s = tau_ms * 1e-3;
      const double r = tau_s / dt;
      const int k0 = static_cast<int>(std::floor(r));
      const double frac = r - static_cast<double>(k0);
      const double g_tau = std::exp(-tau_s / 0.030);
      const double env_tau = std::exp(-alpha * tau_s);
      const double s_tau = std::sin(wd * tau_s) / wd;
      const double a_tau = env_tau * (std::cos(wd * tau_s) + alpha * s_tau);
      const double b_tau = env_tau * s_tau;

      std::vector<double> e_roll, e_m2_qcmd, e_m4_qcmd, d_list, r2_list;
      for (int k = 0; k < steps; ++k) {
        if (!valid[k]) continue;
        const int idx0 = k + k0;
        const int idx1 = idx0 + (frac > 1e-9 ? 1 : 0);
        if (idx1 >= steps) continue;
        const double y_true =
          (frac > 1e-9)
            ? tools::limit_rad(
                actual_yaw[idx0] + frac * tools::limit_rad(actual_yaw[idx1] - actual_yaw[idx0]))
            : actual_yaw[idx0];

        // R2: 从真实内部状态出发，按当前单拍常加速度指令前向推演（完全不含未来重规划）
        io::SimGimbalModel sh = snap_gm[k];
        const int sub_steps = static_cast<int>(std::lround(tau_s / 0.002));
        for (int s = 1; s <= sub_steps; ++s) {
          const double ds = s * 0.002;
          const uint64_t t_ns = static_cast<uint64_t>((k * dt + ds) * 1e9);
          const double y_ref = tools::limit_rad(cmd_y[k] + cmd_v[k] * ds + 0.5 * cmd_a[k] * ds * ds);
          const double v_ref = std::clamp(cmd_v[k] + cmd_a[k] * ds, -16.5, 16.5);
          sh.step(y_ref, v_ref, cmd_a[k], 0.0, 0.0, 0.0, t_ns);
        }
        const double y_roll = sh.state_yp()[0];
        e_roll.push_back(tools::limit_rad(y_true - y_roll));

        // 同一快照上比较 M2 / M4（以常加速度外推参考 cmd_y + cmd_v*tau + 0.5*cmd_a*tau^2 为 q_H）
        const double q_h0 = cmd_y[k];
        const double q_ht = tools::limit_rad(cmd_y[k] + cmd_v[k] * tau_s + 0.5 * cmd_a[k] * tau_s * tau_s);
        const double e0 = tools::limit_rad(q_cur[k] - q_h0);
        const double ev0 = v_cur[k] - cmd_v[k];
        const double q2 = tools::limit_rad(q_ht + g_tau * e0);
        const double D = (a_tau - g_tau) * e0 + b_tau * ev0;
        const double q4 = tools::limit_rad(q2 + 0.77 * D);
        const double r2 = tools::limit_rad(y_true - q2);
        const double r4 = tools::limit_rad(y_true - q4);
        e_m2_qcmd.push_back(r2);
        e_m4_qcmd.push_back(r4);
        d_list.push_back(D);
        r2_list.push_back(r2);
      }

      double erD = 0.0, eDD = 0.0, err2 = 0.0, err4 = 0.0;
      for (size_t i = 0; i < r2_list.size(); ++i) {
        erD += r2_list[i] * d_list[i];
        eDD += d_list[i] * d_list[i];
        err2 += r2_list[i] * r2_list[i];
        err4 += e_m4_qcmd[i] * e_m4_qcmd[i];
      }
      const double n = static_cast<double>(r2_list.size());
      const double mse2 = err2 / n;
      const double mse4 = err4 / n;
      const double mse4_check = mse2 - 2.0 * 0.77 * (erD / n) + 0.77 * 0.77 * (eDD / n);
      const double lam_opt = (eDD > 1e-18) ? (erD / eDD) : 0.0;
      const double rmse_min_deg =
        std::sqrt(std::max(0.0, mse2 - (erD * erD) / (n * std::max(1e-18, eDD)))) * (180.0 / M_PI);

      std::printf("  tau=%3.0fms (N=%zu) | 恒等校验 |MSE4-check|=%.2e | lam*=%+.3f RMSE_min=%.3f°\n",
        tau_ms, r2_list.size(), std::abs(mse4 - mse4_check), lam_opt, rmse_min_deg);
      stats_line("R2(真实内部状态+常加)", e_roll);
      stats_line("M2(一阶衰减,同快照)", e_m2_qcmd);
      stats_line("M4(A+0.77,同快照)", e_m4_qcmd);
    }
  }
  return 0;
}

int run_dp_warm_bench(const std::string & cfg)
{
  // 诊断冷热混合拨盘 (warm=26ms, cold=79ms, idle=120ms, jitter=10ms, 3m, w=6 rad/s) 下
  // O(K) 滚动 DP 的保温/滞回参数（switch_off_cost / survival / cooldown / cold_latency_sup）
  const double bullet_speed = 23.0;
  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
  const double dt = 0.01;
  const int steps = 2000;

  auto eval_cfg = [&](int dp_steps, double shadow_p, double cd_s, double gamma, double c_off,
                      bool enable_sup) -> EvalStats {
    auto_aim::Planner planner(cfg);
    planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
    planner.set_fire_latency(0.026);
    planner.set_fire_delay_jitter(0.010);
    if (enable_sup) {
      planner.set_fire_cold_latency(0.079, 0.120, 0.020);
    }
    planner.set_fire_dp_config(dp_steps, shadow_p, cd_s, gamma, 0.0, c_off);

    auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);
    gimbal_model.reset(0.0, 0.0, 0ULL);

    io::SimDelayModelConfig dcfg{};
    dcfg.enabled = true;
    dcfg.fire_delay_ms = 26.0;
    dcfg.fire_cold_delay_ms = 79.0;
    dcfg.fire_cold_idle_ms = 120.0;
    dcfg.fire_jitter_ms = 10.0;
    dcfg.seed = 202705;
    io::SimDelayModel delay_model(dcfg);

    tools::SimMetrics gt_metrics(10.0, planner.air_k());
    auto_aim::Target gt_target(3.0, 6.0, 0.23, 0.03);
    gt_target.name = auto_aim::ArmorName::three;
    gt_target.armor_type = auto_aim::ArmorType::small;

    EvalStats st;
    for (int k = 0; k < steps; ++k) {
      const double t_sec = k * dt;
      const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
      if (k > 0) gt_target.predict(dt, Eigen::Vector3d::Zero());
      auto_aim::Target est_target = gt_target;
      auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est_target.ekf());
      ekf.P.setZero();
      ekf.P(0, 0) = 0.020 * 0.020;
      ekf.P(2, 2) = 0.020 * 0.020;
      ekf.P(4, 4) = 0.010 * 0.010;
      ekf.P(6, 6) = 0.05 * 0.05;
      ekf.P(7, 7) = 0.04;
      ekf.P(8, 8) = 0.008 * 0.008;
      const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
      auto_aim::SelfMotion sm;
      sm.muzzle_in_gimbal = muzzle_in_gimbal;
      auto plan = planner.plan(
        est_target, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
      gimbal_model.step(
        plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
      const bool active = (t_sec >= 0.4) && plan.control;
      const bool raw_fire = active && plan.fire;
      const bool delayed_fire = delay_model.step_fire(ts_ns, raw_fire);
      if (active) {
        st.ctrl_frames++;
        if (raw_fire) st.fire_frames++;
      }
      std::vector<tools::SimArmorPlate> gt_plates;
      for (const auto & a : gt_target.armor_xyzayp_list()) {
        tools::SimArmorPlate p;
        p.center = a.head<3>();
        p.yaw = a[3];
        p.ring_roll = a[4];
        p.ring_pitch = a[5];
        p.mount_pitch = 15.0 * M_PI / 180.0;
        p.width = 0.135;
        p.height = 0.125;
        gt_plates.push_back(p);
      }
      const Eigen::Matrix3d R_g2w =
        (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()))
          .toRotationMatrix();
      auto snap = gt_metrics.update(
        t_sec, Eigen::Vector3d(cur_yp[0], cur_yp[1], 0.0), active, plan.ref_yaw, plan.ref_pitch,
        delayed_fire, bullet_speed, gt_plates, R_g2w * muzzle_in_gimbal, Eigen::Vector3d::Zero());
      st.shots = snap.shots;
      st.hits = snap.hits;
      st.resolved = snap.resolved;
    }
    return st;
  };

  struct Row
  {
    const char * name;
    int dp;
    double sp;
    double cd;
    double gamma;
    double c_off;
    bool sup;
  };
  const std::vector<Row> rows = {
    {"DP=0 (无三态锁存基线)        ", 0, -1.0, -1.0, 1.0, 0.0, false},
    {"DP=0 + 三态锁存(79/120ms)    ", 0, -1.0, -1.0, 1.0, 0.0, true},
    {"DP=20 默认(c_off=0)          ", 20, -1.0, -1.0, 1.0, 0.0, false},
    {"DP=20 c_off=0.05             ", 20, -1.0, -1.0, 1.0, 0.05, false},
    {"DP=20 c_off=0.15             ", 20, -1.0, -1.0, 1.0, 0.15, false},
    {"DP=20 c_off=0.30             ", 20, -1.0, -1.0, 1.0, 0.30, false},
    {"DP=20 c_off=0.50             ", 20, -1.0, -1.0, 1.0, 0.50, false},
    {"DP=20 c_off=0.30 + 三态锁存  ", 20, -1.0, -1.0, 1.0, 0.30, true},
    {"DP=20 cd=0.06s + c_off=0.15  ", 20, -1.0, 0.06, 1.0, 0.15, false},
    {"DP=20 cd=0.06s + 三态锁存    ", 20, -1.0, 0.06, 1.0, 0.15, true},
    {"DP=20 gamma=0.92 + c_off=0.15", 20, -1.0, -1.0, 0.92, 0.15, false},
    {"DP=20 sp=0.45 + c_off=0.15   ", 20, 0.45, -1.0, 1.0, 0.15, false},
  };
  std::printf("================ 冷热双态拨盘 (26/79ms, idle=120ms, w=6) DP 保温扫参 ================\n");
  for (const auto & r : rows) {
    const auto st = eval_cfg(r.dp, r.sp, r.cd, r.gamma, r.c_off, r.sup);
    std::printf(
      "  %s : hit=%5.1f%% (%3u/%3u) duty=%5.1f%% h/s=%.2f\n",
      r.name, st.hit_rate() * 100.0, st.hits, st.resolved, st.fire_duty() * 100.0, st.hits / 19.6);
  }
  return 0;
}

int run_scenarios_bench(const std::string & cfg)
{
  // 全工况综合测试（当前最优代码：MODE=4 C^1 lambda(tau) + sim_now_us + 真实 SimGimbalModel + SimDelayModel）
  struct ScSpec
  {
    const char * name;
    double dist_m;
    double target_w;
    double self_vy;      // m/s 横移往复峰值（周期 4s）
    double roll_deg;     // deg 车身滚转
    double gun_sig_deg;  // deg 枪口散布 1σ
    double warm_ms;
    double cold_ms;
    double jitter_ms;
    double uniform_ms;
  };
  const std::vector<ScSpec> specs = {
    {"1.静止低速旋转(3m,w=4)        ", 3.0, 4.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
    {"2.静止中速旋转(3m,w=6)        ", 3.0, 6.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
    {"3.静止高速旋转(3m,w=8)        ", 3.0, 8.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
    {"4.横移跑打+旋转(3.2m,2m/s,w=6)", 3.2, 6.0, 2.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
    {"5.跑打+滚转+高速(3.2m,15°,w=7)", 3.2, 7.0, 2.0, 15.0, 0.20, 26.0, -1.0, 5.0, 0.0},
    {"6.远距大散+旋转(5m,0.45°,w=6) ", 5.0, 6.0, 0.0, 0.0, 0.45, 26.0, -1.0, 5.0, 0.0},
    {"7.四号高延迟(3m,80±15ms,w=6)  ", 3.0, 6.0, 0.0, 0.0, 0.20, 80.0, -1.0, 15.0, 0.0},
    {"8.冷热双态(3m,26/79±10ms,w=6) ", 3.0, 6.0, 0.0, 0.0, 0.20, 26.0, 79.0, 10.0, 0.0},
  };

  auto eval_sc = [&](const ScSpec & sc, int mode, uint32_t seed, int & floor_violations) -> EvalStats {
    auto_aim::Planner planner(cfg);
    planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
    planner.set_gun_sigma_deg(sc.gun_sig_deg, sc.gun_sig_deg);
    const double mean_s = (sc.warm_ms + 0.5 * sc.uniform_ms) * 1e-3;
    planner.set_fire_latency(mean_s);
    planner.set_fire_delay_jitter(sc.jitter_ms * 1e-3);
    planner.set_fire_delay_uniform(sc.uniform_ms * 1e-3);
    if (sc.cold_ms >= 0.0) {
      planner.set_fire_cold_latency(sc.cold_ms * 1e-3, 0.120, 0.020);
    }
    double expected_floor = 0.0;
    if (mode == 1) {
      planner.set_fire_objective(auto_aim::FireObjective::Dps);
      expected_floor = 0.55;
    } else if (mode == 2) {
      planner.set_fire_objective(auto_aim::FireObjective::Accuracy);
      expected_floor = 0.65;
    }

    auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);
    gimbal_model.reset(0.0, 0.0, 0ULL);

    io::SimDelayModelConfig dcfg{};
    dcfg.enabled = true;
    dcfg.fire_delay_ms = sc.warm_ms;
    dcfg.fire_cold_delay_ms = sc.cold_ms;
    dcfg.fire_cold_idle_ms = 120.0;
    dcfg.fire_jitter_ms = sc.jitter_ms;
    dcfg.fire_uniform_ms = sc.uniform_ms;
    dcfg.seed = seed;
    io::SimDelayModel delay_model(dcfg);

    std::mt19937 rng(seed + 100);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u_phase(-M_PI, M_PI);
    const double dir = (seed % 2 == 0) ? 1.0 : -1.0;
    const double D2R = M_PI / 180.0;
    const double bullet_speed = 23.0;
    const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
    tools::SimMetrics gt_metrics(10.0, planner.air_k());
    auto_aim::Target gt_target(sc.dist_m, dir * sc.target_w, 0.23, 0.03);
    gt_target.name = auto_aim::ArmorName::three;
    gt_target.armor_type = auto_aim::ArmorType::small;
    // 随机化初始相位，消除固定采样相位特化
    const_cast<tools::ExtendedKalmanFilter &>(gt_target.ekf()).x[6] = u_phase(rng);

    // 真实相关 AR(1) 视觉估计误差（与声明给规划器的 ekf.P 严格匹配，拒绝 Oracle 真值直灌）
    constexpr double kPosSig = 0.015;
    constexpr double kZSig = 0.008;
    constexpr double kPhiSig = 0.035;
    constexpr double kWSig = 0.25;
    const double dt = 0.01;
    const double ar_a = std::exp(-dt / 0.15);
    const double ar_b = std::sqrt(1.0 - ar_a * ar_a);
    double err_x = kPosSig * n01(rng);
    double err_y = kPosSig * n01(rng);
    double err_z = kZSig * n01(rng);
    double err_phi = kPhiSig * n01(rng);
    double err_w = kWSig * n01(rng);

    const int steps = 1200;  // 12 s/轮
    EvalStats st;
    for (int k = 0; k < steps; ++k) {
      const double t_sec = k * dt;
      const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
      const double strafe_cos = std::cos(2.0 * M_PI * t_sec / 4.0);
      const double strafe_sin = std::sin(2.0 * M_PI * t_sec / 4.0);
      const Eigen::Vector3d cur_v_self(0.0, sc.self_vy * strafe_cos, 0.0);
      const Eigen::Vector3d cur_a_self(0.0, -sc.self_vy * (2.0 * M_PI / 4.0) * strafe_sin, 0.0);
      if (k > 0) {
        gt_target.predict(dt, cur_v_self);
        err_x = ar_a * err_x + ar_b * kPosSig * n01(rng);
        err_y = ar_a * err_y + ar_b * kPosSig * n01(rng);
        err_z = ar_a * err_z + ar_b * kZSig * n01(rng);
        err_phi = ar_a * err_phi + ar_b * kPhiSig * n01(rng);
        err_w = ar_a * err_w + ar_b * kWSig * n01(rng);
      }

      auto_aim::Target est_target = gt_target;
      auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est_target.ekf());
      ekf.x[0] += err_x;
      ekf.x[2] += err_y;
      ekf.x[4] += err_z;
      ekf.x[6] = tools::limit_rad(ekf.x[6] + err_phi);
      ekf.x[7] += err_w;
      ekf.P.setZero();
      ekf.P(0, 0) = kPosSig * kPosSig;
      ekf.P(2, 2) = kPosSig * kPosSig;
      ekf.P(4, 4) = kZSig * kZSig;
      ekf.P(6, 6) = kPhiSig * kPhiSig;
      ekf.P(7, 7) = kWSig * kWSig;
      ekf.P(8, 8) = 0.008 * 0.008;

      const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
      auto_aim::SelfMotion sm;
      sm.vel = cur_v_self;
      sm.acc = cur_a_self;
      sm.roll = sc.roll_deg * D2R;
      sm.muzzle_in_gimbal = muzzle_in_gimbal;
      auto plan = planner.plan(
        est_target, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
      gimbal_model.step(
        plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
      const bool active = (t_sec >= 0.4) && plan.control;
      const bool raw_fire = active && plan.fire;
      if (raw_fire && mode > 0 && plan.diag.p_hit < expected_floor - 1e-9) {
        floor_violations++;
      }
      const bool delayed_fire = delay_model.step_fire(ts_ns, raw_fire);
      if (active) {
        st.ctrl_frames++;
        if (raw_fire) st.fire_frames++;
      }
      // 注入枪口 1σ 角散布（只作用于真值弹道评估）
      const double shot_yaw = cur_yp[0] + sc.gun_sig_deg * D2R * n01(rng);
      const double shot_pitch = cur_yp[1] + sc.gun_sig_deg * D2R * n01(rng);
      std::vector<tools::SimArmorPlate> gt_plates;
      for (const auto & a : gt_target.armor_xyzayp_list()) {
        tools::SimArmorPlate p;
        p.center = a.head<3>();
        p.yaw = a[3];
        p.ring_roll = a[4];
        p.ring_pitch = a[5];
        p.mount_pitch = 15.0 * D2R;
        p.width = 0.135;
        p.height = 0.125;
        gt_plates.push_back(p);
      }
      const Eigen::Matrix3d R_g2w =
        (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(sm.roll, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
      auto snap = gt_metrics.update(
        t_sec, Eigen::Vector3d(shot_yaw, shot_pitch, sm.roll), active, plan.ref_yaw, plan.ref_pitch,
        delayed_fire, bullet_speed, gt_plates, R_g2w * muzzle_in_gimbal, cur_v_self);
      st.shots = snap.shots;
      st.hits = snap.hits;
      st.resolved = snap.resolved;
    }
    return st;
  };

  // Astra P0/P1: 硬概率下界 p_floor 单元测试 + 暴力枚举对拍
  {
    auto_aim::fire_dp::ScheduleConfig cfg_hard{};
    cfg_hard.shadow_price = 0.0;
    cfg_hard.p_floor = 0.60;
    cfg_hard.cooldown_steps = 2;
    cfg_hard.switch_off_cost = 0.50;
    cfg_hard.currently_active = true;
    const std::array<double, 4> p_low = {0.59, 0.90, 0.90, 0.90};
    const auto r_low = auto_aim::fire_dp::solve_rolling_dp(p_low.data(), p_low.size(), cfg_hard);
    const std::array<double, 4> p_nan = {std::numeric_limits<double>::quiet_NaN(), 0.90, 0.90, 0.90};
    const auto r_nan = auto_aim::fire_dp::solve_rolling_dp(p_nan.data(), p_nan.size(), cfg_hard);
    if (r_low.fire_now || r_nan.fire_now) {
      std::printf("[FAIL] p_floor hard gate violated (low=%d nan=%d)\n", r_low.fire_now, r_nan.fire_now);
      return 1;
    }

    const std::array<double, 12> p_syn = {0.2, 0.7, 0.9, 0.4, 0.1, 0.85, 0.6, 0.95, 0.3, 0.0, 0.8, 0.5};
    const int K = 12;
    const int D = 3;
    const double lam = 0.55;
    const double gamma = 0.96;
    const double p_floor = 0.60;
    auto_aim::fire_dp::ScheduleConfig dcfg{};
    dcfg.shadow_price = lam;
    dcfg.p_floor = p_floor;
    dcfg.cooldown_steps = D;
    dcfg.survival_per_step = gamma;
    const auto dp_res = auto_aim::fire_dp::solve_rolling_dp(p_syn.data(), K, dcfg);
    double best_enum = -1e18;
    for (int mask = 0; mask < (1 << K); ++mask) {
      bool ok = true;
      int last = -100;
      double val = 0.0;
      for (int j = 0; j < K; ++j) {
        if ((mask >> j) & 1) {
          if (p_syn[j] < p_floor || j - last < D) { ok = false; break; }
          val += std::pow(gamma, j) * (p_syn[j] - lam);
          last = j;
        }
      }
      if (ok && val > best_enum) best_enum = val;
    }
    const double diff = std::abs(dp_res.total_value - best_enum);
    std::printf("[Astra DP+p_floor 校验] hard_gate=PASS | V_DP=%.12f V_enum=%.12f | |diff|=%.2e (%s)\n\n",
      dp_res.total_value, best_enum, diff, (diff < 1e-12) ? "PASS" : "FAIL");
    if (diff >= 1e-12) return 1;
  }

  constexpr int kSeeds = 6;
  constexpr double kEvalDur = 11.6;  // 剔除 0.4s 预热后的有效统计时长 (s)
  int total_violations = 0;
  std::printf(
    "================ 去特化 8 工况测试 (AR1误差+随机初相/方向, %d seeds x %.1fs, MODE=4) ================\n",
    kSeeds, kEvalDur);
  std::printf(
    "%-28s | %-18s | %-18s | %-18s | %s\n",
    "工况", "DP=0 (hit% / h/s)", "Dps (floor=0.55)", "Acc (floor=0.65)", "Dps违规");
  std::printf("------------------------------------------------------------------------------------------------------------\n");
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto & sc = specs[i];
    double h0 = 0, s0 = 0, h1 = 0, s1 = 0, h2 = 0, s2 = 0;
    int v1 = 0, v2 = 0;
    for (int s = 0; s < kSeeds; ++s) {
      const uint32_t seed = 302700 + static_cast<uint32_t>(i * 100 + s);
      const auto a0 = eval_sc(sc, 0, seed, v1);
      const auto a1 = eval_sc(sc, 1, seed, v1);
      const auto a2 = eval_sc(sc, 2, seed, v2);
      h0 += a0.hits; s0 += a0.resolved;
      h1 += a1.hits; s1 += a1.resolved;
      h2 += a2.hits; s2 += a2.resolved;
    }
    total_violations += (v1 + v2);
    const double r0 = s0 > 0 ? 100.0 * h0 / s0 : 0.0;
    const double r1 = s1 > 0 ? 100.0 * h1 / s1 : 0.0;
    const double r2 = s2 > 0 ? 100.0 * h2 / s2 : 0.0;
    std::printf(
      "%s | %5.1f%% / %4.2f/s   | %5.1f%% / %4.2f/s   | %5.1f%% / %4.2f/s   | %d\n",
      sc.name,
      r0, h0 / (kSeeds * kEvalDur),
      r1, h1 / (kSeeds * kEvalDur),
      r2, h2 / (kSeeds * kEvalDur),
      v1 + v2);
  }
  std::printf("\n[硬约束检查] N_violation = %d (%s)\n", total_violations, total_violations == 0 ? "PASS" : "FAIL");
  return (total_violations == 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv)
{
  const std::string cfg = "configs/sim.yaml";
  if (argc > 1 && std::strcmp(argv[1], "--eval-roi") == 0) {
    return run_roi_eval(cfg);
  }
  if (argc > 1 && std::strcmp(argv[1], "--bench-delay") == 0) {
    return run_delay_bench(cfg);
  }
  if (argc > 1 && std::strcmp(argv[1], "--audit-pred") == 0) {
    return run_pred_audit(cfg);
  }
  if (argc > 1 && std::strcmp(argv[1], "--audit-rollout") == 0) {
    return run_rollout_audit(cfg);
  }
  if (argc > 1 && std::strcmp(argv[1], "--bench-dp-warm") == 0) {
    return run_dp_warm_bench(cfg);
  }
  if (argc > 1 && std::strcmp(argv[1], "--bench-scenarios") == 0) {
    return run_scenarios_bench(cfg);
  }
  if (argc > 1 && std::strcmp(argv[1], "--audit-renewal") == 0) {
    struct ScSpec
    {
      const char * name;
      double dist_m, target_w, self_vy, roll_deg, gun_sig_deg;
      double warm_ms, cold_ms, jitter_ms, uniform_ms;
    };
    const std::vector<ScSpec> specs = {
      {"1.静止低速(3m,w=4)   ", 3.0, 4.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
      {"2.静止中速(3m,w=6)   ", 3.0, 6.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
      {"3.静止高速(3m,w=8)   ", 3.0, 8.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
      {"4.横移跑打(3.2m,2m/s)", 3.2, 6.0, 2.0, 0.0, 0.20, 26.0, -1.0, 5.0, 0.0},
      {"5.跑打滚转(3.2m,15°) ", 3.2, 7.0, 2.0, 15.0, 0.20, 26.0, -1.0, 5.0, 0.0},
      {"6.远距大散(5m,0.45°) ", 5.0, 6.0, 0.0, 0.0, 0.45, 26.0, -1.0, 5.0, 0.0},
      {"7.高延迟(3m,80±15ms) ", 3.0, 6.0, 0.0, 0.0, 0.20, 80.0, -1.0, 15.0, 0.0},
      {"8.冷热双态(26/79ms)  ", 3.0, 6.0, 0.0, 0.0, 0.20, 26.0, 79.0, 10.0, 0.0},
    };
    struct RunRes
    {
      int hits = 0, resolved = 0;
      double sum_p_fire = 0.0;
      int n_fire = 0;
      double last_pred_rmse_deg = 0.0;
      double last_pred_bias_deg = 0.0;
    };
    auto eval_one = [&](const ScSpec & sc, bool use_dp, bool use_ren, bool use_pvar, uint32_t seed) -> RunRes {
      auto_aim::Planner planner(cfg);
      planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
      planner.set_gun_sigma_deg(sc.gun_sig_deg, sc.gun_sig_deg);
      const double mean_s = (sc.warm_ms + 0.5 * sc.uniform_ms) * 1e-3;
      planner.set_fire_latency(mean_s);
      planner.set_fire_delay_jitter(sc.jitter_ms * 1e-3);
      planner.set_fire_delay_uniform(sc.uniform_ms * 1e-3);
      if (sc.cold_ms >= 0.0) {
        planner.set_fire_cold_latency(sc.cold_ms * 1e-3, 0.120, 0.020);
      }
      if (use_dp) {
        planner.set_fire_objective(auto_aim::FireObjective::Dps);
        planner.set_fire_dp_use_renewal(use_ren);
      }
      planner.set_use_gimbal_pred_var(use_pvar);
      auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);
      gimbal_model.reset(0.0, 0.0, 0ULL);
      io::SimDelayModelConfig dcfg{};
      dcfg.enabled = true;
      dcfg.fire_delay_ms = sc.warm_ms;
      dcfg.fire_cold_delay_ms = sc.cold_ms;
      dcfg.fire_cold_idle_ms = 120.0;
      dcfg.fire_jitter_ms = sc.jitter_ms;
      dcfg.fire_uniform_ms = sc.uniform_ms;
      dcfg.seed = seed;
      io::SimDelayModel delay_model(dcfg);
      std::mt19937 rng(seed + 100);
      std::normal_distribution<double> n01(0.0, 1.0);
      std::uniform_real_distribution<double> u_phase(-M_PI, M_PI);
      const double dir = (seed % 2 == 0) ? 1.0 : -1.0;
      const double D2R = M_PI / 180.0;
      const double bullet_speed = 23.0;
      const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
      tools::SimMetrics gt_metrics(10.0, planner.air_k());
      auto_aim::Target gt_target(sc.dist_m, dir * sc.target_w, 0.23, 0.03);
      gt_target.name = auto_aim::ArmorName::three;
      gt_target.armor_type = auto_aim::ArmorType::small;
      const_cast<tools::ExtendedKalmanFilter &>(gt_target.ekf()).x[6] = u_phase(rng);
      constexpr double kPosSig = 0.015, kZSig = 0.008, kPhiSig = 0.035, kWSig = 0.25;
      const double dt = 0.01;
      const double ar_a = std::exp(-dt / 0.15);
      const double ar_b = std::sqrt(1.0 - ar_a * ar_a);
      double ex = kPosSig * n01(rng), ey = kPosSig * n01(rng), ez = kZSig * n01(rng);
      double ep = kPhiSig * n01(rng), ew = kWSig * n01(rng);
      RunRes rr;
      for (int k = 0; k < 1200; ++k) {
        const double t_sec = k * dt;
        const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
        const Eigen::Vector3d cur_v(0.0, sc.self_vy * std::cos(2.0 * M_PI * t_sec / 4.0), 0.0);
        const Eigen::Vector3d cur_a(
          0.0, -sc.self_vy * (2.0 * M_PI / 4.0) * std::sin(2.0 * M_PI * t_sec / 4.0), 0.0);
        if (k > 0) {
          gt_target.predict(dt, cur_v);
          ex = ar_a * ex + ar_b * kPosSig * n01(rng);
          ey = ar_a * ey + ar_b * kPosSig * n01(rng);
          ez = ar_a * ez + ar_b * kZSig * n01(rng);
          ep = ar_a * ep + ar_b * kPhiSig * n01(rng);
          ew = ar_a * ew + ar_b * kWSig * n01(rng);
        }
        auto_aim::Target est = gt_target;
        auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est.ekf());
        ekf.x[0] += ex; ekf.x[2] += ey; ekf.x[4] += ez;
        ekf.x[6] = tools::limit_rad(ekf.x[6] + ep); ekf.x[7] += ew;
        ekf.P.setZero();
        ekf.P(0, 0) = kPosSig * kPosSig; ekf.P(2, 2) = kPosSig * kPosSig;
        ekf.P(4, 4) = kZSig * kZSig; ekf.P(6, 6) = kPhiSig * kPhiSig;
        ekf.P(7, 7) = kWSig * kWSig; ekf.P(8, 8) = 0.008 * 0.008;
        const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
        auto_aim::SelfMotion sm;
        sm.vel = cur_v; sm.acc = cur_a; sm.roll = sc.roll_deg * D2R;
        sm.muzzle_in_gimbal = muzzle_in_gimbal;
        auto plan = planner.plan(est, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
        gimbal_model.step(plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
        const bool active = (t_sec >= 0.4) && plan.control;
        const bool raw_fire = active && plan.fire;
        if (raw_fire && std::isfinite(plan.diag.p_hit)) {
          rr.sum_p_fire += plan.diag.p_hit;
          rr.n_fire++;
        }
        const bool delayed_fire = delay_model.step_fire(ts_ns, raw_fire);
        const double sy = cur_yp[0] + sc.gun_sig_deg * D2R * n01(rng);
        const double sp = cur_yp[1] + sc.gun_sig_deg * D2R * n01(rng);
        std::vector<tools::SimArmorPlate> plates;
        for (const auto & a : gt_target.armor_xyzayp_list()) {
          tools::SimArmorPlate p;
          p.center = a.head<3>(); p.yaw = a[3]; p.ring_roll = a[4]; p.ring_pitch = a[5];
          p.mount_pitch = 15.0 * D2R; p.width = 0.135; p.height = 0.125;
          plates.push_back(p);
        }
        const Eigen::Matrix3d R_g2w =
          (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()) *
           Eigen::AngleAxisd(sm.roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
        auto snap = gt_metrics.update(
          t_sec, Eigen::Vector3d(sy, sp, sm.roll), active, plan.ref_yaw, plan.ref_pitch,
          delayed_fire, bullet_speed, plates, R_g2w * muzzle_in_gimbal, cur_v);
        rr.hits = snap.hits; rr.resolved = snap.resolved;
      }
      rr.last_pred_rmse_deg = planner.gimbal_pred_rmse_yaw_deg();
      rr.last_pred_bias_deg = planner.gimbal_pred_bias_yaw_deg();
      return rr;
    };
    constexpr int kSeeds = 12;
    constexpr double kDur = 11.6;
    constexpr double kT95 = 2.201;  // t_{0.975, df=11}
    std::printf("================ 配对种子审计 (kSeeds=%d x %.1fs, Dps: Ren+PredVar vs Ren vs rho=0) ================\n", kSeeds, kDur);
    std::printf(
      "%-20s | %-13s | %-13s | %-13s | %-17s | %-17s | %-11s | %s\n",
      "工况", "rho=0", "Ren", "Ren+PredVar", "Δhps(PV-Ren)", "Δhit%(PV-Ren)", "Bias R/PV", "predRMSE/Bias");
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto & sc = specs[i];
      std::vector<double> d_hps, d_hr;
      double h0 = 0, n0 = 0, h1 = 0, n1 = 0, p1 = 0, nf1 = 0;
      double h2 = 0, n2 = 0, p2 = 0, nf2 = 0, rmse_s = 0, bias_s = 0;
      int pos_hps = 0, pos_hr = 0;
      for (int s = 0; s < kSeeds; ++s) {
        const uint32_t seed = 402700 + static_cast<uint32_t>(i * 100 + s);
        const auto a0 = eval_one(sc, true, false, false, seed);
        const auto a1 = eval_one(sc, true, true, false, seed);
        const auto a2 = eval_one(sc, true, true, true, seed);
        const double hps1 = a1.hits / kDur, hps2 = a2.hits / kDur;
        const double hr1 = a1.resolved > 0 ? 100.0 * a1.hits / a1.resolved : 0.0;
        const double hr2 = a2.resolved > 0 ? 100.0 * a2.hits / a2.resolved : 0.0;
        d_hps.push_back(hps2 - hps1);
        d_hr.push_back(hr2 - hr1);
        if (hps2 > hps1) ++pos_hps;
        if (hr2 > hr1) ++pos_hr;
        h0 += a0.hits; n0 += a0.resolved;
        h1 += a1.hits; n1 += a1.resolved; p1 += a1.sum_p_fire; nf1 += a1.n_fire;
        h2 += a2.hits; n2 += a2.resolved; p2 += a2.sum_p_fire; nf2 += a2.n_fire;
        rmse_s += a2.last_pred_rmse_deg; bias_s += a2.last_pred_bias_deg;
      }
      auto stats = [&](const std::vector<double> & v) {
        double m = 0.0; for (double x : v) m += x; m /= v.size();
        double s2 = 0.0; for (double x : v) s2 += (x - m) * (x - m);
        const double se = std::sqrt(s2 / ((v.size() - 1) * v.size()));
        return std::pair<double, double>{m, kT95 * se};
      };
      const auto sh = stats(d_hps);
      const auto sr = stats(d_hr);
      const double rate0 = n0 > 0 ? h0 / n0 : 0.0;
      const double rate1 = n1 > 0 ? h1 / n1 : 0.0;
      const double rate2 = n2 > 0 ? h2 / n2 : 0.0;
      const double b1 = (nf1 > 0 ? p1 / nf1 : 0.0) - rate1;
      const double b2 = (nf2 > 0 ? p2 / nf2 : 0.0) - rate2;
      std::printf(
        "%s | %5.1f%%/%4.2f | %5.1f%%/%4.2f | %5.1f%%/%4.2f | %+5.2f±%4.2f(%2d) | %+5.1f±%4.1f(%2d) | %+5.2f/%+5.2f | %4.2f°/%+4.2f°\n",
        sc.name, 100.0 * rate0, h0 / (kSeeds * kDur), 100.0 * rate1, h1 / (kSeeds * kDur),
        100.0 * rate2, h2 / (kSeeds * kDur), sh.first, sh.second, pos_hps,
        sr.first, sr.second, pos_hr, b1, b2, rmse_s / kSeeds, bias_s / kSeeds);
    }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "--audit-info") == 0) {
    struct ScSpec
    {
      const char * name;
      double dist_m, target_w, self_vy, roll_deg, gun_sig_deg;
      double warm_ms, cold_ms, jitter_ms;
    };
    const std::vector<ScSpec> specs = {
      {"1.低速(3m,w=4)   ", 3.0, 4.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0},
      {"2.中速(3m,w=6)   ", 3.0, 6.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0},
      {"3.高速(3m,w=8)   ", 3.0, 8.0, 0.0, 0.0, 0.20, 26.0, -1.0, 5.0},
      {"4.横移(3.2m,2m/s)", 3.2, 6.0, 2.0, 0.0, 0.20, 26.0, -1.0, 5.0},
      {"5.滚转(3.2m,15°) ", 3.2, 7.0, 2.0, 15.0, 0.20, 26.0, -1.0, 5.0},
      {"6.远距(5m,0.45°) ", 5.0, 6.0, 0.0, 0.0, 0.45, 26.0, -1.0, 5.0},
      {"7.高延迟(80±15ms)", 3.0, 6.0, 0.0, 0.0, 0.20, 80.0, -1.0, 15.0},
      {"8.冷热(26/79ms)  ", 3.0, 6.0, 0.0, 0.0, 0.20, 26.0, 79.0, 10.0},
    };
    struct PredStats
    {
      std::vector<double> errs, vys;
    };
    struct LadderRes
    {
      int hits = 0, resolved = 0;
      double sum_e = 0.0, sum_e2 = 0.0;
      int n_e = 0;
      double sum_vy = 0.0, sum_vy2 = 0.0, sum_evy = 0.0;
      std::vector<double> abs_e;
    };
    auto eval_ladder = [&](const ScSpec & sc, bool oracle_ekf, bool oracle_pred, uint32_t seed) -> LadderRes {
      auto_aim::Planner planner(cfg);
      planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
      planner.set_gun_sigma_deg(sc.gun_sig_deg, sc.gun_sig_deg);
      const double mean_s = oracle_pred ? 0.0 : (sc.warm_ms * 1e-3);
      planner.set_fire_latency(mean_s);
      planner.set_fire_delay_jitter(oracle_pred ? 0.0 : (sc.jitter_ms * 1e-3));
      if (!oracle_pred && sc.cold_ms >= 0.0) {
        planner.set_fire_cold_latency(sc.cold_ms * 1e-3, 0.120, 0.020);
      }
      auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);
      gimbal_model.reset(0.0, 0.0, 0ULL);
      io::SimDelayModelConfig dcfg{};
      dcfg.enabled = !oracle_pred;
      dcfg.fire_delay_ms = oracle_pred ? 0.0 : sc.warm_ms;
      dcfg.fire_cold_delay_ms = oracle_pred ? -1.0 : sc.cold_ms;
      dcfg.fire_cold_idle_ms = 120.0;
      dcfg.fire_jitter_ms = oracle_pred ? 0.0 : sc.jitter_ms;
      dcfg.seed = seed;
      io::SimDelayModel delay_model(dcfg);
      std::mt19937 rng(seed + 100);
      std::normal_distribution<double> n01(0.0, 1.0);
      std::uniform_real_distribution<double> u_phase(-M_PI, M_PI);
      const double dir = (seed % 2 == 0) ? 1.0 : -1.0;
      const double D2R = M_PI / 180.0;
      const double bullet_speed = 23.0;
      const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
      tools::SimMetrics gt_metrics(10.0, planner.air_k());
      auto_aim::Target gt_target(sc.dist_m, dir * sc.target_w, 0.23, 0.03);
      gt_target.name = auto_aim::ArmorName::three;
      gt_target.armor_type = auto_aim::ArmorType::small;
      const_cast<tools::ExtendedKalmanFilter &>(gt_target.ekf()).x[6] = u_phase(rng);
      constexpr double kPosSig = 0.015, kZSig = 0.008, kPhiSig = 0.035, kWSig = 0.25;
      const double dt = 0.01;
      const double ar_a = std::exp(-dt / 0.15);
      const double ar_b = std::sqrt(1.0 - ar_a * ar_a);
      double ex = kPosSig * n01(rng), ey = kPosSig * n01(rng), ez = kZSig * n01(rng);
      double ep = kPhiSig * n01(rng), ew = kWSig * n01(rng);
      // Record delayed prediction residual over full 3 strafe periods (12.0s)
      struct Entry { double t, pred_y, vy; };
      std::vector<Entry> q;
      std::size_t qhead = 0;
      LadderRes lr;
      const int steps = 1240;  // 0.4s warmup + 12.0s (exact 3 strafe periods)
      for (int k = 0; k < steps; ++k) {
        const double t_sec = k * dt;
        const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
        const Eigen::Vector3d cur_v(0.0, sc.self_vy * std::cos(2.0 * M_PI * t_sec / 4.0), 0.0);
        const Eigen::Vector3d cur_a(
          0.0, -sc.self_vy * (2.0 * M_PI / 4.0) * std::sin(2.0 * M_PI * t_sec / 4.0), 0.0);
        if (k > 0) {
          gt_target.predict(dt, cur_v);
          ex = ar_a * ex + ar_b * kPosSig * n01(rng);
          ey = ar_a * ey + ar_b * kPosSig * n01(rng);
          ez = ar_a * ez + ar_b * kZSig * n01(rng);
          ep = ar_a * ep + ar_b * kPhiSig * n01(rng);
          ew = ar_a * ew + ar_b * kWSig * n01(rng);
        }
        auto_aim::Target est = gt_target;
        auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est.ekf());
        if (!oracle_ekf) {
          ekf.x[0] += ex; ekf.x[2] += ey; ekf.x[4] += ez;
          ekf.x[6] = tools::limit_rad(ekf.x[6] + ep); ekf.x[7] += ew;
        }
        ekf.P.setZero();
        ekf.P(0, 0) = oracle_ekf ? 1e-8 : (kPosSig * kPosSig);
        ekf.P(2, 2) = oracle_ekf ? 1e-8 : (kPosSig * kPosSig);
        ekf.P(4, 4) = oracle_ekf ? 1e-8 : (kZSig * kZSig);
        ekf.P(6, 6) = oracle_ekf ? 1e-8 : (kPhiSig * kPhiSig);
        ekf.P(7, 7) = oracle_ekf ? 1e-8 : (kWSig * kWSig);
        ekf.P(8, 8) = oracle_ekf ? 1e-8 : (0.008 * 0.008);
        const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
        auto_aim::SelfMotion sm;
        sm.vel = cur_v; sm.acc = cur_a; sm.roll = sc.roll_deg * D2R;
        sm.muzzle_in_gimbal = muzzle_in_gimbal;
        auto plan = planner.plan(est, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
        bool use_fire = plan.fire;
        if (oracle_pred) {
          // L3 对比：用真值无延迟（仅衡量 L0->L1->L2 观测与目标误差上限）
          use_fire = plan.fire;
        }
        gimbal_model.step(plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
        const bool active = (t_sec >= 0.4) && plan.control;
        if (active && std::isfinite(plan.diag.pred_fire_yaw_world)) {
          while (qhead < q.size() && q[qhead].t <= t_sec + 1e-6) {
            const double edeg = tools::limit_rad(cur_yp[0] - q[qhead].pred_y) * 180.0 / M_PI;
            lr.sum_e += edeg; lr.sum_e2 += edeg * edeg; lr.n_e++;
            lr.sum_vy += q[qhead].vy; lr.sum_vy2 += q[qhead].vy * q[qhead].vy;
            lr.sum_evy += edeg * q[qhead].vy;
            lr.abs_e.push_back(std::abs(edeg));
            ++qhead;
          }
          q.push_back({t_sec + mean_s, plan.diag.pred_fire_yaw_world, cur_v.y()});
        }
        const bool raw_fire = active && use_fire;
        const bool delayed_fire = delay_model.step_fire(ts_ns, raw_fire);
        const double sy = cur_yp[0] + sc.gun_sig_deg * D2R * n01(rng);
        const double sp = cur_yp[1] + sc.gun_sig_deg * D2R * n01(rng);
        std::vector<tools::SimArmorPlate> plates;
        for (const auto & a : gt_target.armor_xyzayp_list()) {
          tools::SimArmorPlate p;
          p.center = a.head<3>(); p.yaw = a[3]; p.ring_roll = a[4]; p.ring_pitch = a[5];
          p.mount_pitch = 15.0 * D2R; p.width = 0.135; p.height = 0.125;
          plates.push_back(p);
        }
        const Eigen::Matrix3d R_g2w =
          (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY()) *
           Eigen::AngleAxisd(sm.roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
        auto snap = gt_metrics.update(
          t_sec, Eigen::Vector3d(sy, sp, sm.roll), active, plan.ref_yaw, plan.ref_pitch,
          delayed_fire, bullet_speed, plates, R_g2w * muzzle_in_gimbal, cur_v);
        lr.hits = snap.hits; lr.resolved = snap.resolved;
      }
      return lr;
    };
    constexpr int kSeeds = 4;
    constexpr double kDur = 12.0;
    std::printf("================ 信息论残差与 Oracle 阶梯审计 (%d seeds x %.1fs, exact 3 strafe cycles) ================\n", kSeeds, kDur);
    std::printf(
      "%-18s | %-28s | %-13s | %-13s | %-13s\n",
      "工况", "Full-Period Bias/RMSE/P95/corrVy", "L0(Curr)", "L1(OracEKF)", "L3(FullOrac)");
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto & sc = specs[i];
      double h0=0,n0=0,h1=0,n1=0,h3=0,n3=0;
      double se=0,se2=0,svy=0,svy2=0,sevy=0; int ne=0;
      std::vector<double> ae;
      for (int s = 0; s < kSeeds; ++s) {
        const uint32_t seed = 502700 + static_cast<uint32_t>(i * 100 + s);
        const auto a0 = eval_ladder(sc, false, false, seed);
        const auto a1 = eval_ladder(sc, true, false, seed);
        const auto a3 = eval_ladder(sc, true, true, seed);
        h0+=a0.hits; n0+=a0.resolved; h1+=a1.hits; n1+=a1.resolved; h3+=a3.hits; n3+=a3.resolved;
        se+=a0.sum_e; se2+=a0.sum_e2; ne+=a0.n_e;
        svy+=a0.sum_vy; svy2+=a0.sum_vy2; sevy+=a0.sum_evy;
        ae.insert(ae.end(), a0.abs_e.begin(), a0.abs_e.end());
      }
      const double mean_e = ne>0 ? se/ne : 0.0;
      const double rmse = ne>0 ? std::sqrt(se2/ne) : 0.0;
      const double std_e = ne>0 ? std::sqrt(std::max(0.0, se2/ne - mean_e*mean_e)) : 0.0;
      const double mv = ne>0 ? svy/ne : 0.0;
      const double var_v = ne>0 ? std::max(0.0, svy2/ne - mv*mv) : 0.0;
      const double cov = ne>0 ? (sevy/ne - mean_e*mv) : 0.0;
      const double corr = (std_e > 1e-6 && var_v > 1e-8) ? cov / (std_e * std::sqrt(var_v)) : 0.0;
      std::sort(ae.begin(), ae.end());
      const double p95 = ae.empty() ? 0.0 : ae[static_cast<std::size_t>(0.95 * (ae.size() - 1))];
      std::printf(
        "%s | %+5.2f°/%4.2f°/%4.2f°/r=%+4.2f | %5.1f%%/%4.2f | %5.1f%%/%4.2f | %5.1f%%/%4.2f\n",
        sc.name, mean_e, rmse, p95, corr,
        n0>0?100*h0/n0:0, h0/(kSeeds*kDur),
        n1>0?100*h1/n1:0, h1/(kSeeds*kDur),
        n3>0?100*h3/n3:0, h3/(kSeeds*kDur));
    }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "--bench-varspin") == 0) {
    struct VsSpec
    {
      const char * name;
      double dist_m, w0, amp, freq_hz, warm_ms, jitter_ms;
      bool step_rev;  // true = 周期方波反转 ±w0
    };
    const std::vector<VsSpec> specs = {
      {"1.低频正弦(0.4Hz,w=4±2.5,26ms)", 3.0, 4.0, 2.5, 0.40, 26.0, 5.0, false},
      {"2.强队正弦(0.9Hz,w=3±3.8,26ms)", 3.0, 3.0, 3.8, 0.90, 26.0, 5.0, false},
      {"3.高频正弦(1.5Hz,w=4.5±2.5,26)", 3.0, 4.5, 2.5, 1.50, 26.0, 5.0, false},
      {"4.阶跃反转(±6rad/s,T=2.0s,26)",  3.0, 6.0, 0.0, 0.50, 26.0, 5.0, true},
      {"5.远距变速(5m,0.6Hz,w=4±2.5)",   5.0, 4.0, 2.5, 0.60, 26.0, 5.0, false},
      {"6.高延迟变速(0.6Hz,80±15ms)",    3.0, 4.0, 2.5, 0.60, 80.0, 15.0, false},
    };
    auto eval_vs = [&](const VsSpec & sc, int mode, uint32_t seed) {
      // mode: 0=DP0, 1=Dps(rho=0), 2=Dps(Ren), 3=Dps(Ren+PredVar)
      auto_aim::Planner planner(cfg);
      planner.set_fire_prob_schedule(0.55, 0.58, 4.2, 5.8);
      planner.set_gun_sigma_deg(0.20, 0.20);
      planner.set_fire_latency(sc.warm_ms * 1e-3);
      planner.set_fire_delay_jitter(sc.jitter_ms * 1e-3);
      if (mode >= 1) {
        planner.set_fire_objective(auto_aim::FireObjective::Dps);
        planner.set_fire_dp_use_renewal(mode >= 2);
      }
      planner.set_use_gimbal_pred_var(mode == 3);
      auto gimbal_model = io::SimGimbalModel::from_yaml(cfg);
      gimbal_model.reset(0.0, 0.0, 0ULL);
      io::SimDelayModelConfig dcfg{};
      dcfg.enabled = true;
      dcfg.fire_delay_ms = sc.warm_ms;
      dcfg.fire_cold_delay_ms = -1.0;
      dcfg.fire_jitter_ms = sc.jitter_ms;
      dcfg.seed = seed;
      io::SimDelayModel delay_model(dcfg);
      std::mt19937 rng(seed + 100);
      std::normal_distribution<double> n01(0.0, 1.0);
      std::uniform_real_distribution<double> u_phase(-M_PI, M_PI);
      const double D2R = M_PI / 180.0;
      const double bullet_speed = 23.0;
      const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, 0.097);
      tools::SimMetrics gt_metrics(10.0, planner.air_k());
      auto_aim::Target gt_target(sc.dist_m, sc.w0, 0.23, 0.03);
      gt_target.name = auto_aim::ArmorName::three;
      gt_target.armor_type = auto_aim::ArmorType::small;
      const_cast<tools::ExtendedKalmanFilter &>(gt_target.ekf()).x[6] = u_phase(rng);
      constexpr double kPosSig = 0.015, kZSig = 0.008, kPhiSig = 0.035, kWSig = 0.25;
      const double dt = 0.01;
      const double ar_a = std::exp(-dt / 0.15);
      const double ar_b = std::sqrt(1.0 - ar_a * ar_a);
      double ex = kPosSig * n01(rng), ey = kPosSig * n01(rng), ez = kZSig * n01(rng);
      double ep = kPhiSig * n01(rng), ew = kWSig * n01(rng);
      std::pair<int, int> out{0, 0};
      for (int k = 0; k < 1200; ++k) {
        const double t_sec = k * dt;
        const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);
        const double w_gt = sc.step_rev
          ? ((std::fmod(t_sec, 1.0 / sc.freq_hz) < 0.5 / sc.freq_hz) ? sc.w0 : -sc.w0)
          : (sc.w0 + sc.amp * std::sin(2.0 * M_PI * sc.freq_hz * t_sec));
        if (k > 0) {
          const_cast<tools::ExtendedKalmanFilter &>(gt_target.ekf()).x[7] = w_gt;
          gt_target.predict(dt, Eigen::Vector3d::Zero());
          ex = ar_a * ex + ar_b * kPosSig * n01(rng);
          ey = ar_a * ey + ar_b * kPosSig * n01(rng);
          ez = ar_a * ez + ar_b * kZSig * n01(rng);
          ep = ar_a * ep + ar_b * kPhiSig * n01(rng);
          ew = ar_a * ew + ar_b * kWSig * n01(rng);
        }
        auto_aim::Target est = gt_target;
        auto & ekf = const_cast<tools::ExtendedKalmanFilter &>(est.ekf());
        ekf.x[0] += ex; ekf.x[2] += ey; ekf.x[4] += ez;
        ekf.x[6] = tools::limit_rad(ekf.x[6] + ep); ekf.x[7] += ew;
        ekf.P.setZero();
        ekf.P(0, 0) = kPosSig * kPosSig; ekf.P(2, 2) = kPosSig * kPosSig;
        ekf.P(4, 4) = kZSig * kZSig; ekf.P(6, 6) = kPhiSig * kPhiSig;
        ekf.P(7, 7) = kWSig * kWSig; ekf.P(8, 8) = 0.008 * 0.008;
        const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
        auto_aim::SelfMotion sm;
        sm.muzzle_in_gimbal = muzzle_in_gimbal;
        auto plan = planner.plan(est, bullet_speed, cur_yp, sm, static_cast<std::int64_t>(ts_ns / 1000ULL));
        gimbal_model.step(plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
        const bool active = (t_sec >= 0.4) && plan.control;
        const bool delayed_fire = delay_model.step_fire(ts_ns, active && plan.fire);
        const double sy = cur_yp[0] + 0.20 * D2R * n01(rng);
        const double sp = cur_yp[1] + 0.20 * D2R * n01(rng);
        std::vector<tools::SimArmorPlate> plates;
        for (const auto & a : gt_target.armor_xyzayp_list()) {
          tools::SimArmorPlate p;
          p.center = a.head<3>(); p.yaw = a[3]; p.ring_roll = a[4]; p.ring_pitch = a[5];
          p.mount_pitch = 15.0 * D2R; p.width = 0.135; p.height = 0.125;
          plates.push_back(p);
        }
        const Eigen::Matrix3d R_g2w =
          (Eigen::AngleAxisd(cur_yp[0], Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY())).toRotationMatrix();
        auto snap = gt_metrics.update(
          t_sec, Eigen::Vector3d(sy, sp, 0.0), active, plan.ref_yaw, plan.ref_pitch,
          delayed_fire, bullet_speed, plates, R_g2w * muzzle_in_gimbal, Eigen::Vector3d::Zero());
        out = {snap.hits, snap.resolved};
      }
      return out;
    };
    constexpr int kSeeds = 8;
    constexpr double kDur = 11.6;
    std::printf("================ 变速/反转小陀螺回归测试 (%d seeds x %.1fs) ================\n", kSeeds, kDur);
    std::printf("%-30s | %-13s | %-13s | %-13s | %-13s\n", "工况", "DP=0", "Dps(rho=0)", "Dps(Ren)", "Dps(Ren+PV)");
    for (size_t i = 0; i < specs.size(); ++i) {
      double h[4]{}, n[4]{};
      for (int s = 0; s < kSeeds; ++s) {
        const uint32_t seed = 602700 + static_cast<uint32_t>(i * 100 + s);
        for (int m = 0; m < 4; ++m) {
          const auto r = eval_vs(specs[i], m, seed);
          h[m] += r.first; n[m] += r.second;
        }
      }
      std::printf(
        "%s | %5.1f%%/%4.2f | %5.1f%%/%4.2f | %5.1f%%/%4.2f | %5.1f%%/%4.2f\n",
        specs[i].name,
        n[0]>0?100*h[0]/n[0]:0, h[0]/(kSeeds*kDur),
        n[1]>0?100*h[1]/n[1]:0, h[1]/(kSeeds*kDur),
        n[2]>0?100*h[2]/n[2]:0, h[2]/(kSeeds*kDur),
        n[3]>0?100*h[3]/n[3]:0, h[3]/(kSeeds*kDur));
    }
    return 0;
  }

  const std::vector<Scenario> scenarios = {
    {"近距稳态(1.8m, sig=0.15°)", 1.8, 6.0, Eigen::Vector3d::Zero(), 0.0, false, 0.15, 0.015, 0.04, 0.004},
    {"中距跑打(3.2m, sig=0.35°)", 3.2, 7.0, Eigen::Vector3d(0.0, 1.5, 0.0), 0.15, false, 0.35, 0.025, 0.06, 0.005},
    {"远距大散(4.5m, sig=0.60°)", 4.5, 6.0, Eigen::Vector3d::Zero(), 0.0, false, 0.60, 0.035, 0.08, 0.006},
  };

  std::printf("================ 固定 margin vs 纯物理不确定度 P_phys ================\n");
  std::printf("[Baseline: 固定 fire_margin]\n");
  for (double m : {0.50, 0.65, 0.75, 0.85, 0.95}) {
    std::vector<EvalStats> res;
    for (size_t i = 0; i < scenarios.size(); ++i) {
      res.push_back(eval_scenario(cfg, scenarios[i], m, 0.0, scenarios[i].gun_sigma_deg, 100 + i));
    }
    auto tot = sum_stats(res);
    std::printf(
      "  margin=%.2f -> total: hit=%5.1f%% (%3u/%3u) duty=%5.1f%% | 近=%5.1f%%(d=%4.1f%%) 中=%5.1f%%(d=%4.1f%%) 远=%5.1f%%(d=%4.1f%%)\n",
      m, tot.hit_rate() * 100.0, tot.hits, tot.resolved, tot.fire_duty() * 100.0,
      res[0].hit_rate() * 100.0, res[0].fire_duty() * 100.0,
      res[1].hit_rate() * 100.0, res[1].fire_duty() * 100.0,
      res[2].hit_rate() * 100.0, res[2].fire_duty() * 100.0);
  }

  std::printf("\n[Layer 2: 纯物理不确定度 P_phys]\n");
  for (double pth : {0.50, 0.60, 0.70, 0.80, 0.88}) {
    std::vector<EvalStats> res;
    for (size_t i = 0; i < scenarios.size(); ++i) {
      res.push_back(eval_scenario(cfg, scenarios[i], 0.85, pth, scenarios[i].gun_sigma_deg, 100 + i));
    }
    auto tot = sum_stats(res);
    std::printf(
      "  p_th  =%.2f -> total: hit=%5.1f%% (%3u/%3u) duty=%5.1f%% (mean_p=%.1f%%) | 近=%5.1f%%(d=%4.1f%%) 中=%5.1f%%(d=%4.1f%%) 远=%5.1f%%(d=%4.1f%%)\n",
      pth, tot.hit_rate() * 100.0, tot.hits, tot.resolved, tot.fire_duty() * 100.0,
      tot.mean_p() * 100.0,
      res[0].hit_rate() * 100.0, res[0].fire_duty() * 100.0,
      res[1].hit_rate() * 100.0, res[1].fire_duty() * 100.0,
      res[2].hit_rate() * 100.0, res[2].fire_duty() * 100.0);
  }

  // 验证 RuntimeParams 在线散布注入（模拟实车散布恶化）
  std::printf("\n[Real-Recon 模拟：中远距真实散布 0.70°，对比无散布感知 vs AimCorrector 在线注入]\n");
  Scenario bad_gun{"中远距恶化(3.0m, true_sig=0.70°)", 3.0, 6.0, Eigen::Vector3d::Zero(), 0.0, false, 0.70, 0.020, 0.05, 0.005};
  auto st_blind = eval_scenario(cfg, bad_gun, 0.85, 0.72, 0.15, 777, 25.0);
  auto st_adapt = eval_scenario(cfg, bad_gun, 0.85, 0.72, 0.70, 777, 25.0);
  std::printf(
    "  未感知散布(先验 0.15°): hit=%5.1f%% (%3u/%3u) duty=%5.1f%%\n",
    st_blind.hit_rate() * 100.0, st_blind.hits, st_blind.resolved, st_blind.fire_duty() * 100.0);
  std::printf(
    "  注入实测散布(  0.70°): hit=%5.1f%% (%3u/%3u) duty=%5.1f%%\n",
    st_adapt.hit_rate() * 100.0, st_adapt.hits, st_adapt.resolved, st_adapt.fire_duty() * 100.0);

  auto_aim::Planner bench_planner(cfg);
  auto & rp = tools::RuntimeParams::instance();
  rp.set("planner.gun_sigma_yaw", 0.55);
  rp.set("planner.gun_sigma_pitch", 0.45);
  rp.set("planner.fire_prob_thresh", 0.70);
  rp.set("planner.fire_prob_thresh_far", 0.82);

  // 验证 2027 规则动态阈值公式 τ = clamp(τ_base(d) + Δτ_level + Δτ_mode + Δτ_armor, 0.45, 0.90)
  rp.set("planner.level_phase", 0.0);
  rp.set("planner.fire_mode", 0.0);
  rp.set("planner.armor_zone", 0.0);
  const double tau_near = bench_planner.effective_fire_thresh(2.0);  // 0.70
  const double tau_far = bench_planner.effective_fire_thresh(5.0);   // sim.yaml: 4.2->5.8, d=5.0 => alpha=0.5 => 0.76
  rp.set("planner.level_phase", 1.0);  // Leveling: -0.08
  const double tau_lvl = bench_planner.effective_fire_thresh(2.0);   // 0.62
  rp.set("planner.fire_mode", 1.0);    // Burst: -0.20
  const double tau_burst = bench_planner.effective_fire_thresh(2.0); // 0.42
  rp.set("planner.level_phase", 2.0);  // Capped: +0.05
  rp.set("planner.fire_mode", 2.0);    // Eco: +0.08
  rp.set("planner.armor_zone", 2.0);   // Reinforced: +0.12
  const double tau_cap = bench_planner.effective_fire_thresh(5.0);   // clamp(1.01) -> 0.90

  // 验证高热量软抬升阈值与单板防吞弹射频建议
  rp.set("planner.level_phase", 0.0);
  rp.set("planner.fire_mode", 0.0);
  rp.set("planner.armor_zone", 0.0);
  rp.set("planner.heat_ratio", 0.85);  // +0.04
  const double tau_heat = bench_planner.effective_fire_thresh(2.0);  // 0.74
  const float rate_edge = bench_planner.recommend_fire_rate_hz(0.74, 0.74, false);
  const float rate_switch = bench_planner.recommend_fire_rate_hz(0.74, 0.74, true);
  rp.set("planner.fire_mode", 1.0);    // ForceBurst: 忽略高热量降频与阈值抬升
  const double tau_burst_heat = bench_planner.effective_fire_thresh(2.0);  // 0.50
  const float rate_burst = bench_planner.recommend_fire_rate_hz(0.60, 0.50, false);

  // 验证前哨站最大 DPS 策略：远距不走 Peek 抬升，热量充裕时满射频，高热量时平滑抬升保有效 DPS
  rp.set("planner.fire_mode", 0.0);
  rp.set("planner.heat_ratio", 0.0);
  rp.set("planner.outpost_fire_prob_thresh", 0.45);
  const double tau_outpost_far = bench_planner.effective_fire_thresh(6.5, true);    // 0.45
  const float rate_outpost_cool = bench_planner.recommend_fire_rate_hz(0.50, 0.45, false, true);  // 10.0 Hz
  rp.set("planner.heat_ratio", 0.85);  // +0.075 -> 0.525
  const double tau_outpost_heat = bench_planner.effective_fire_thresh(6.5, true);   // 0.525
  const float rate_outpost_heat = bench_planner.recommend_fire_rate_hz(0.60, 0.525, false, true); // 8.0 Hz
  rp.set("planner.heat_ratio", 0.0);

  const double sigma_yaw_read = rp.get("planner.gun_sigma_yaw").value_or(0.0);
  const double sigma_pitch_read = rp.get("planner.gun_sigma_pitch").value_or(0.0);

  // 验证静止/慢速目标自适应放宽入射角门控与非有限值防护（构造新 Planner 会覆盖全局 RuntimeParams 回调，故先读取上面的值）
  auto_aim::Planner std4_planner("configs/standard4.yaml");
  const double ang_stat = std4_planner.effective_max_fire_angle(0.0) * 57.3;        // 75°
  const double ang_wlo = std4_planner.effective_max_fire_angle(0.5) * 57.3;         // 75°
  const double ang_mid = std4_planner.effective_max_fire_angle(1.0) * 57.3;         // 52.5°
  const double ang_spin = std4_planner.effective_max_fire_angle(-3.0) * 57.3;       // 30°
  const double ang_outpost = std4_planner.effective_max_fire_angle(2.51, true) * 57.3;  // 70°
  const double ang_nan = std4_planner.effective_max_fire_angle(
    std::numeric_limits<double>::quiet_NaN()) * 57.3;  // 保守回退至 spin_angle = 30°
  std4_planner.set_bullet_radius(0.021);
  std4_planner.set_bullet_radius(std::numeric_limits<double>::quiet_NaN());
  std4_planner.set_default_bullet_speed(15.0);
  std4_planner.set_default_bullet_speed(std::numeric_limits<double>::quiet_NaN());
  const bool finite_guard_ok =
    std::abs(ang_nan - 30.0) < 1e-3 &&
    std::abs(std4_planner.bullet_radius() - 0.021) < 1e-6 &&
    std::abs(std4_planner.default_bullet_speed() - 15.0) < 1e-6;
  const bool ang_ok =
    finite_guard_ok &&
    std::abs(ang_stat - 75.0) < 1e-3 && std::abs(ang_wlo - 75.0) < 1e-3 &&
    std::abs(ang_mid - 52.5) < 1e-3 && std::abs(ang_spin - 30.0) < 1e-3 &&
    std::abs(ang_outpost - 70.0) < 1e-3;

  const bool rp_ok =
    ang_ok &&
    std::abs(sigma_yaw_read - 0.55) < 1e-4 &&
    std::abs(sigma_pitch_read - 0.45) < 1e-4 &&
    std::abs(bench_planner.fire_prob_thresh() - 0.70) < 1e-4 &&
    std::abs(tau_near - 0.70) < 1e-4 && std::abs(tau_far - 0.76) < 1e-4 &&
    std::abs(tau_lvl - 0.62) < 1e-4 && std::abs(tau_burst - 0.42) < 1e-4 &&
    std::abs(tau_cap - 0.90) < 1e-4 && std::abs(tau_heat - 0.74) < 1e-4 &&
    std::abs(tau_burst_heat - 0.50) < 1e-4 && std::abs(rate_edge - 6.0f) < 1e-3f &&
    std::abs(rate_switch - 10.0f) < 1e-3f && std::abs(rate_burst - 10.0f) < 1e-3f &&
    std::abs(tau_outpost_far - 0.45) < 1e-4 && std::abs(tau_outpost_heat - 0.525) < 1e-4 &&
    std::abs(rate_outpost_cool - 10.0f) < 1e-3f && std::abs(rate_outpost_heat - 8.0f) < 1e-3f;

  std::printf(
    "\n[接口与边界检查] tau(near=%.2f far=%.2f lvl=%.2f burst=%.2f heat=%.2f cap=%.2f), "
    "rate(edge=%.1f switch=%.1f burst=%.1f Hz), finite_guard=%s, RuntimeParams=%s\n",
    tau_near, tau_far, tau_lvl, tau_burst, tau_heat, tau_cap, rate_edge, rate_switch, rate_burst,
    finite_guard_ok ? "OK" : "FAIL", rp_ok ? "OK" : "FAIL");

  if (!rp_ok) {
    std::cerr << "[FAIL] RuntimeParams / boundary check failed!\n";
    return 1;
  }
  std::printf("ALL FIRE_PROB LAYER 2 TESTS PASSED!\n");
  return 0;
}
