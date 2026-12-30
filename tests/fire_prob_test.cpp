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

}  // namespace

int main(int argc, char ** argv)
{
  const std::string cfg = "configs/sim.yaml";
  if (argc > 1 && std::strcmp(argv[1], "--eval-roi") == 0) {
    return run_roi_eval(cfg);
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
