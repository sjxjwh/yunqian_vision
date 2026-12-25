#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tools/math_tools.hpp"

using namespace auto_aim;

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kChi2_2_95 = 5.991464547107979;
constexpr double kChi2_3_95 = 7.814727903251179;

struct Scenario
{
  std::string name;
  Eigen::Vector3d enemy_p0;
  double yaw0 = 0.25;
  double r1 = 0.25;
  double r2 = 0.28;
  double h = 0.06;
  double noise_px = 1.2;
  int total_frames = 400;
  int warmup_frames = 100;
  double dt = 0.01;
  std::function<double(double)> omega_fn;
  std::function<Eigen::Vector3d(double)> enemy_vel_fn;
  std::function<Eigen::Vector3d(double)> self_vel_fn;
};

struct FrameTruth
{
  double t_sec = 0.0;
  std::chrono::steady_clock::time_point tp;
  Eigen::Vector3d p_enemy_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_self_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_self_world = Eigen::Vector3d::Zero();
  double phi_gt = 0.0;
  double w_gt = 0.0;
  std::vector<Armor> armors;
};

struct FilterConfig
{
  int adaptive_spin_mode = 1;
  double iae_gain = 1.8;
  double iae_tau_down_xy = 0.16;
  double iae_tau_down_w = 0.16;
  double q_xy_max = 160.0;
  double q_w_max = 320.0;
  double ou_lambda = 2.0;
  double spin_alpha_lookahead_gain = 0.75;
  bool has_yaml_uvl_noise = false;
  UvlNoiseConfig yaml_uvl_noise{};
};

struct AuditStats
{
  int total_eval_frames = 0;
  int updated_frames = 0;
  int non_pd_S = 0;
  int reg_S = 0;
  int non_pd_P = 0;
  int diverged_cnt = 0;
  int plate_slip_cnt = 0;
  int nis_fail_cnt = 0;
  int bad_converge_cnt = 0;
  int cnt_m8 = 0, cnt_m9 = 0, cnt_m16 = 0, cnt_mother = 0;

  std::vector<double> nis_per_m;
  std::vector<double> nees_pos_per_3;
  std::vector<double> nees_phiw_per_2;
  int pos_in_95 = 0;
  int phiw_in_95 = 0;
  int nis_in_95 = 0;

  double sum_pos_sq = 0.0;
  double sum_phi_sq = 0.0;
  double sum_w_sq = 0.0;
  double sum_diff_innov_sq = 0.0;
  int cnt_diff_innov = 0;

  // IAE 自适应过程噪声与创新卡方触发统计
  std::vector<double> q_xy_vals;
  std::vector<double> q_w_vals;
  int lam_xy_hit = 0;
  int lam_w_hit = 0;
  int lam_cnt = 0;

  // 白化创新自相关 (严格同 plate id、同维度、连续帧)
  double ac_num_same[2] = {0.0, 0.0};
  double ac_den_same[2] = {0.0, 0.0};
  int ac_pairs_same[2] = {0, 0};

  // 全维度匹配帧自相关（参考）
  double ac_num_all[2] = {0.0, 0.0};
  double ac_den_all[2] = {0.0, 0.0};
  int ac_pairs_all[2] = {0, 0};
};

double chi2_95_wh(int dof)
{
  if (dof == 8) return 15.507313;
  if (dof == 9) return 16.918978;
  if (dof == 16) return 26.296228;
  if (dof == 17) return 27.587112;
  const double k = static_cast<double>(dof);
  const double t = 1.0 - 2.0 / (9.0 * k) + 1.6448536 * std::sqrt(2.0 / (9.0 * k));
  return k * t * t * t;
}

double quantile(std::vector<double> v, double q)
{
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double pos = std::clamp(q, 0.0, 1.0) * (v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(v.size() - 1, lo + 1);
  const double w = pos - lo;
  return v[lo] * (1.0 - w) + v[hi] * w;
}

std::vector<FrameTruth> generate_sequence(
  const Scenario & sc, const Solver & solver, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::normal_distribution<float> pix_noise(0.0f, static_cast<float>(sc.noise_px));
  const auto t0 = std::chrono::steady_clock::now();

  std::vector<FrameTruth> seq;
  seq.reserve(sc.total_frames);

  Eigen::Vector3d p_enemy = sc.enemy_p0;
  Eigen::Vector3d p_self = Eigen::Vector3d::Zero();
  double phi = sc.yaw0;

  constexpr int kSub = 20;
  const double h_sub = sc.dt / kSub;

  for (int f = 0; f < sc.total_frames; ++f) {
    const double t_sec = f * sc.dt;
    if (f > 0) {
      double ts = (f - 1) * sc.dt;
      for (int s = 0; s < kSub; ++s) {
        const double tm = ts + 0.5 * h_sub;
        p_enemy += sc.enemy_vel_fn(tm) * h_sub;
        p_self += sc.self_vel_fn(tm) * h_sub;
        phi = tools::limit_rad(phi + sc.omega_fn(tm) * h_sub);
        ts += h_sub;
      }
    }

    FrameTruth ft;
    ft.t_sec = t_sec;
    ft.tp = t0 + std::chrono::microseconds(static_cast<int64_t>(std::llround(t_sec * 1e6)));
    ft.p_enemy_world = p_enemy;
    ft.p_self_world = p_self;
    ft.v_self_world = sc.self_vel_fn(t_sec);
    ft.phi_gt = phi;
    ft.w_gt = sc.omega_fn(t_sec);

    const Eigen::Vector3d rel_center = p_enemy - p_self;
    for (int i = 0; i < 4; ++i) {
      const double yaw = tools::limit_rad(phi + i * kPi / 2.0);
      const bool odd = (i == 1 || i == 3);
      const double r = odd ? sc.r2 : sc.r1;
      const double z_off = odd ? sc.h : 0.0;
      const Eigen::Vector3d xyz = rel_center + Eigen::Vector3d(-r * std::cos(yaw), -r * std::sin(yaw), z_off);

      std::array<Eigen::Vector3d, 4> pts_cam;
      bool front = false;
      if (!solver.armor_corners_in_camera(
            xyz, yaw, ArmorType::small, ArmorName::four, 0.0, 0.0, pts_cam, &front)) {
        continue;
      }
      if (!front) continue;
      const Eigen::Vector3d n_world(-std::cos(yaw), -std::sin(yaw), 0.0);
      const Eigen::Vector3d to_cam = (-xyz).normalized();
      if (n_world.dot(to_cam) < std::cos(62.0 * kPi / 180.0)) continue;

      auto px = solver.reproject_armor(xyz, yaw, ArmorType::small, ArmorName::four, 0.0, 0.0);
      if (px.size() != 4) continue;

      std::vector<cv::Point2f> noisy_pts(4);
      cv::Point2f center(0.f, 0.f);
      for (int k = 0; k < 4; ++k) {
        noisy_pts[k] = cv::Point2f(px[k].x + pix_noise(rng), px[k].y + pix_noise(rng));
        center += noisy_pts[k];
      }
      Armor a(0, 4, 0.95f, cv::boundingRect(noisy_pts), noisy_pts);
      a.color = Color::blue;
      a.name = ArmorName::four;
      a.type = ArmorType::small;
      a.priority = ArmorPriority::forth;
      a.center = center * 0.25f;
      ft.armors.push_back(a);
    }

    seq.push_back(std::move(ft));
  }

  return seq;
}

FilterConfig load_filter_config(const std::string & cfg_path)
{
  FilterConfig fc;
  auto yaml = YAML::LoadFile(cfg_path);
  const bool use_adap = yaml["use_adaptive_spin_q"] ? yaml["use_adaptive_spin_q"].as<bool>() : true;
  fc.adaptive_spin_mode =
    yaml["adaptive_spin_mode"] ? yaml["adaptive_spin_mode"].as<int>() : (use_adap ? 1 : 0);
  if (yaml["iae_gain"]) fc.iae_gain = yaml["iae_gain"].as<double>();
  if (yaml["iae_tau_down_xy"]) fc.iae_tau_down_xy = yaml["iae_tau_down_xy"].as<double>();
  if (yaml["iae_tau_down_w"]) fc.iae_tau_down_w = yaml["iae_tau_down_w"].as<double>();
  if (yaml["q_xy_max"]) fc.q_xy_max = yaml["q_xy_max"].as<double>();
  if (yaml["q_w_max"]) fc.q_w_max = yaml["q_w_max"].as<double>();
  if (yaml["ou_lambda"]) fc.ou_lambda = yaml["ou_lambda"].as<double>();
  if (yaml["spin_alpha_lookahead_gain"]) {
    fc.spin_alpha_lookahead_gain = yaml["spin_alpha_lookahead_gain"].as<double>();
  }
  if (auto mn = yaml["ekf_measurement_noise"]; mn && mn.IsMap()) {
    fc.has_yaml_uvl_noise = true;
    auto & c = fc.yaml_uvl_noise;
    if (mn["enabled"]) c.enabled = mn["enabled"].as<bool>();
    if (mn["variance_scale"]) c.variance_scale = mn["variance_scale"].as<double>();
    if (mn["uv_floor_px"]) c.uv_floor_px = mn["uv_floor_px"].as<double>();
    if (mn["uv_scale"]) c.uv_scale = mn["uv_scale"].as<double>();
    if (mn["length_floor_px"]) c.length_floor_px = mn["length_floor_px"].as<double>();
    if (mn["length_scale"]) c.length_scale = mn["length_scale"].as<double>();
    if (mn["angle_floor_rad"]) c.angle_floor_rad = mn["angle_floor_rad"].as<double>();
    if (mn["angle_endpoint_sigma_px"])
      c.angle_endpoint_sigma_px = mn["angle_endpoint_sigma_px"].as<double>();
    if (mn["angle_min_rad"]) c.angle_min_rad = mn["angle_min_rad"].as<double>();
    if (mn["angle_max_rad"]) c.angle_max_rad = mn["angle_max_rad"].as<double>();
    if (mn["angle_min_length_px"]) c.angle_min_length_px = mn["angle_min_length_px"].as<double>();
    if (mn["diff_sigma_m"]) c.diff_sigma_m = mn["diff_sigma_m"].as<double>();
  }
  return fc;
}

struct WhitenedRecord
{
  int frame = -1;
  int id = -1;
  Eigen::VectorXd w;
};

void run_single_seed(
  const Scenario & sc, const std::vector<FrameTruth> & seq, Solver & solver,
  const FilterConfig & fcfg, const UvlNoiseConfig & uvl_cfg, bool use_diff, AuditStats & stats)
{
  if (seq.empty()) return;

  // 找到首帧有观测的时刻初始化（与 Tracker::set_target 完全同构）
  int start_f = -1;
  for (int f = 0; f < static_cast<int>(seq.size()); ++f) {
    if (!seq[f].armors.empty()) {
      start_f = f;
      break;
    }
  }
  if (start_f < 0) return;

  Armor init_armor = seq[start_f].armors.front();
  solver.solve(init_armor);
  Eigen::VectorXd P0_dig{{1, 4, 1, 4, 1, 4, 0.4, 25, 0.0009, 0.01, 0.005, 0.04, 0.04}};
  Target tgt(init_armor, seq[start_f].tp, 0.2, 4, P0_dig);
  tgt.set_adaptive_spin_mode(fcfg.adaptive_spin_mode);
  tgt.set_alpha_lookahead_gain(fcfg.spin_alpha_lookahead_gain);
  tgt.set_adaptive_q_params(fcfg.iae_gain, fcfg.q_xy_max, fcfg.q_w_max, fcfg.ou_lambda);
  tgt.set_iae_tau_down(fcfg.iae_tau_down_xy, fcfg.iae_tau_down_w);
  tgt.set_use_uvl_diff_measure(use_diff);
  tgt.set_uvl_noise_config(uvl_cfg);

  bool ref_locked = false;
  int k_ref = 0;
  std::vector<WhitenedRecord> w_hist;
  w_hist.reserve(sc.total_frames);

  for (int f = start_f + 1; f < static_cast<int>(seq.size()); ++f) {
    const auto & ft = seq[f];
    tgt.predict(ft.tp, ft.v_self_world);

    std::vector<Armor> frame_armors = ft.armors;
    std::vector<Armor *> ptrs;
    ptrs.reserve(frame_armors.size());
    for (auto & a : frame_armors) ptrs.push_back(&a);

    const bool updated = tgt.update_uvl(ptrs, solver);
    if (f < sc.warmup_frames) continue;

    stats.total_eval_frames++;
    if (tgt.diverged()) stats.diverged_cnt++;
    if (!updated) continue;
    stats.updated_frames++;
    stats.q_xy_vals.push_back(tgt.q_xy_adap());
    stats.q_w_vals.push_back(tgt.q_w_adap());
    stats.lam_cnt++;
    if (tgt.last_lambda_xy() > 5.991) stats.lam_xy_hit++;
    if (tgt.last_lambda_w() > 3.841) stats.lam_w_hit++;

    const auto & ekf = tgt.ekf();
    const Eigen::VectorXd & nu = ekf.last_innovation;
    const Eigen::MatrixXd & S = ekf.last_S;
    const int m = static_cast<int>(nu.size());
    if (m == 8)
      stats.cnt_m8++;
    else if (m == 9)
      stats.cnt_m9++;
    else if (m == 16)
      stats.cnt_m16++;
    else
      stats.cnt_mother++;

    if (ekf.last_S_regularized) stats.reg_S++;
    if (!ekf.recent_nis_failures.empty() && ekf.recent_nis_failures.back() != 0) {
      stats.nis_fail_cnt++;
    }
    const int recent_fail_sum = std::accumulate(
      ekf.recent_nis_failures.begin(), ekf.recent_nis_failures.end(), 0);
    if (recent_fail_sum >= static_cast<int>(0.4 * ekf.window_size)) {
      stats.bad_converge_cnt++;
    }

    // 先验 S = H P^- H^T + R 严格 LLT 正定性检验
    Eigen::LLT<Eigen::MatrixXd> llt_S(S);
    if (S.rows() == m && S.cols() == m && llt_S.info() == Eigen::Success) {
      const Eigen::VectorXd w = llt_S.matrixL().solve(nu);
      const double nis = w.squaredNorm();
      stats.nis_per_m.push_back(nis / static_cast<double>(m));
      if (nis <= chi2_95_wh(m)) stats.nis_in_95++;

      if (m == 9) {
        stats.sum_diff_innov_sq += nu[8] * nu[8];
        stats.cnt_diff_innov++;
      }

      // 白化创新 lag-1 / lag-2 自相关
      for (int lag = 1; lag <= 2; ++lag) {
        for (int hi = static_cast<int>(w_hist.size()) - 1; hi >= 0; --hi) {
          const auto & prev = w_hist[hi];
          if (f - prev.frame > lag) break;
          if (f - prev.frame != lag) continue;
          if (prev.w.size() != m) continue;
          const double cross = w.dot(prev.w) / static_cast<double>(m);
          const double energy = 0.5 * (w.squaredNorm() + prev.w.squaredNorm()) / static_cast<double>(m);
          stats.ac_num_all[lag - 1] += cross;
          stats.ac_den_all[lag - 1] += energy;
          stats.ac_pairs_all[lag - 1]++;
          if (prev.id == tgt.last_id) {
            stats.ac_num_same[lag - 1] += cross;
            stats.ac_den_same[lag - 1] += energy;
            stats.ac_pairs_same[lag - 1]++;
          }
          break;
        }
      }
      w_hist.push_back({f, tgt.last_id, w});
    } else {
      stats.non_pd_S++;
    }

    // 锁定参考板编号 offset k_ref ∈ {0,1,2,3}（预热结束后只锁定一次，不掩盖整板跳变）
    const Eigen::VectorXd & x = tgt.ekf_x();
    if (!ref_locked) {
      double best_abs = 1e9;
      for (int k = 0; k < 4; ++k) {
        const double d = std::abs(tools::limit_rad(x[6] + k * kPi / 2.0 - ft.phi_gt));
        if (d < best_abs) {
          best_abs = d;
          k_ref = k;
        }
      }
      ref_locked = true;
    }

    const Eigen::Vector3d p_gt_rel = ft.p_enemy_world - ft.p_self_world;
    const Eigen::Vector3d e_pos(x[0] - p_gt_rel.x(), x[2] - p_gt_rel.y(), x[4] - p_gt_rel.z());
    const double e_phi = tools::limit_rad(x[6] + k_ref * kPi / 2.0 - ft.phi_gt);
    const double e_w = x[7] - ft.w_gt;
    if (std::abs(e_phi) > kPi / 4.0) stats.plate_slip_cnt++;

    stats.sum_pos_sq += e_pos.squaredNorm();
    stats.sum_phi_sq += e_phi * e_phi;
    stats.sum_w_sq += e_w * e_w;

    const Eigen::MatrixXd & P = ekf.P;
    Eigen::Matrix3d P_pos;
    const std::array<int, 3> pidx{0, 2, 4};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) P_pos(r, c) = P(pidx[r], pidx[c]);
    }
    Eigen::Matrix2d P_phiw;
    P_phiw << P(6, 6), P(6, 7), P(7, 6), P(7, 7);

    Eigen::LLT<Eigen::Matrix3d> llt_pos(P_pos);
    Eigen::LLT<Eigen::Matrix2d> llt_phiw(P_phiw);
    if (llt_pos.info() == Eigen::Success && llt_phiw.info() == Eigen::Success) {
      const double nees_pos = e_pos.dot(llt_pos.solve(e_pos));
      const Eigen::Vector2d e_phiw(e_phi, e_w);
      const double nees_phiw = e_phiw.dot(llt_phiw.solve(e_phiw));
      stats.nees_pos_per_3.push_back(nees_pos / 3.0);
      stats.nees_phiw_per_2.push_back(nees_phiw / 2.0);
      if (nees_pos <= kChi2_3_95) stats.pos_in_95++;
      if (nees_phiw <= kChi2_2_95) stats.phiw_in_95++;
    } else {
      stats.non_pd_P++;
    }
  }
}

void print_stats_row(
  const std::string & sc_name, const std::string & mode, const AuditStats & s)
{
  auto mean_vec = [](const std::vector<double> & v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  };
  const double n_upd = std::max(1, s.updated_frames);
  const double nis_mean = mean_vec(s.nis_per_m);
  const double nis_med = quantile(s.nis_per_m, 0.50);
  const double nis_p95 = quantile(s.nis_per_m, 0.95);
  const double nees_p_mean = mean_vec(s.nees_pos_per_3);
  const double cov_p = s.nees_pos_per_3.empty() ? 0.0 : 100.0 * s.pos_in_95 / s.nees_pos_per_3.size();
  const double nees_pw_mean = mean_vec(s.nees_phiw_per_2);
  const double cov_pw =
    s.nees_phiw_per_2.empty() ? 0.0 : 100.0 * s.phiw_in_95 / s.nees_phiw_per_2.size();
  const double nis_cov = s.nis_per_m.empty() ? 0.0 : 100.0 * s.nis_in_95 / s.nis_per_m.size();
  const double gate_rej_pct = 100.0 * s.nis_fail_cnt / n_upd;

  const double rmse_pos = std::sqrt(s.sum_pos_sq / n_upd);
  const double rmse_phi_deg = std::sqrt(s.sum_phi_sq / n_upd) * 180.0 / kPi;
  const double rmse_w = std::sqrt(s.sum_w_sq / n_upd);
  const double rho1 = s.ac_den_same[0] > 1e-12 ? s.ac_num_same[0] / s.ac_den_same[0] : 0.0;
  const double rho2 = s.ac_den_same[1] > 1e-12 ? s.ac_num_same[1] / s.ac_den_same[1] : 0.0;
  const double rho1_all = s.ac_den_all[0] > 1e-12 ? s.ac_num_all[0] / s.ac_den_all[0] : 0.0;
  const double rho2_all = s.ac_den_all[1] > 1e-12 ? s.ac_num_all[1] / s.ac_den_all[1] : 0.0;
  const double diff_rms =
    s.cnt_diff_innov > 0 ? std::sqrt(s.sum_diff_innov_sq / s.cnt_diff_innov) : 0.0;
  const double qxy_mean = mean_vec(s.q_xy_vals);
  const double qxy_p95 = quantile(s.q_xy_vals, 0.95);
  const double qw_mean = mean_vec(s.q_w_vals);
  const double qw_p95 = quantile(s.q_w_vals, 0.95);
  const double lxy_pct = s.lam_cnt > 0 ? 100.0 * s.lam_xy_hit / s.lam_cnt : 0.0;
  const double lw_pct = s.lam_cnt > 0 ? 100.0 * s.lam_w_hit / s.lam_cnt : 0.0;

  fmt::print(
    "| {:<22} | {:<7} | {:>5.3f} | {:>6.1f}% | {:>6.2f} | {:>5.1f}% | "
    "{:>6.2f} | {:>5.1f}% | {:>6.4f} | {:>5.2f} | {:>5.3f} | {:>+5.2f}/{:>+5.2f} | {:>2d}/{:>2d}/{:<3d} | "
    "{:>5.1f} | {:>5.1f} |\n",
    sc_name, mode, nis_mean, gate_rej_pct, nees_p_mean, cov_p, nees_pw_mean, cov_pw,
    rmse_pos, rmse_phi_deg, rmse_w, rho1, rho2,
    s.diverged_cnt, s.non_pd_S + s.reg_S, s.plate_slip_cnt, qxy_mean, qw_mean);
  fmt::print(
    "    detail: upd={}/{} med/p95/cov95={:.3f}/{:.3f}/{:.1f}% badCnv={} m8/m9/m16={}/{}/{} "
    "nonPD_P={} ac_same_pairs=({}/{}) ac_all=({:+.2f}/{:+.2f}) diff_innov_rms={:.4f}m "
    "q_xy={:.1f}/{:.1f} q_w={:.1f}/{:.1f} lam_xy={:.1f}% lam_w={:.1f}%\n",
    s.updated_frames, s.total_eval_frames, nis_med, nis_p95, nis_cov, s.bad_converge_cnt,
    s.cnt_m8, s.cnt_m9, s.cnt_m16, s.non_pd_P, s.ac_pairs_same[0], s.ac_pairs_same[1],
    rho1_all, rho2_all, diff_rms, qxy_mean, qxy_p95, qw_mean, qw_p95, lxy_pct, lw_pct);
}

void print_layer2_budget_check()
{
  fmt::print("\n================ Layer 2 P_phys 方差预算与同源叠加审计 ================\n");
  fmt::print("精确源码位置 (tasks/auto_aim/planner/planner.cpp & tasks/auto_aim/aim_corrector.cpp):\n");
  fmt::print("  - ekf_var (完整 13D 斜投影): planner.cpp:629-639 -> Sigma_loc += J_x * P(0..12) * J_x^T\n");
  fmt::print("  - delay_jitter_var:          planner.cpp:641-649 -> Sigma_loc += tau_j^2 * (j_tau * j_tau^T)\n");
  fmt::print("  - gun_sigma_var + v0_var:    planner.cpp:651-656 -> (d*gun_sy/cos)^2 + SIGMA_MIN^2, (d*gun_sp)^2 + sig_z_v0^2 + SIGMA_MIN^2\n");
  fmt::print("  - base_motion_var (OU/CV):   planner.cpp:658-718 -> A_loc * (J*cov_va*J^T + q_var*I) * A_loc^T\n");
  fmt::print("  - AimCorrector EMA 散布注入: aim_corrector.cpp:638-641,685,702-703,726-743\n");
  fmt::print("    注意: AimCorrector::estimate() 用的是「实测弹丸落点相对预测弹道(含云台+EKF+底盘误差)的角度残差」\n");
  fmt::print("          ey/ep 的 robust_sigma (1.4826*MAD)，EMA (alpha=0.30) 直接写入 planner.gun_sigma_yaw/pitch。\n");
  fmt::print("    -> 当仅做静态台架校准时，gun_sigma 近似纯机械/弹速散布；\n");
  fmt::print("    -> 但若在动态小陀螺/双动跑打中开启 sync_sigma，gun_sigma 会吸收部分 EKF 预测残差与底盘位移误差，\n");
  fmt::print("       导致与 ekf_var / base_motion_var 产生「同源误差二次叠加」(double counting)！\n");
  fmt::print("    -> 另外 planner.cpp:655-656 在 SIGMA_MIN^2=(0.005)^2 之外最后 720-721 行还做 max(SIGMA_MIN^2, Sigma_loc)，\n");
  fmt::print("       静态小方差时多加了 25 mm^2/轴 的微小常数偏置。\n");

  // 典型距离下各分项方差对比（示例：cos_inc=1, v0=23 m/s, jitter=5ms, w*r=1.3 m/s）
  fmt::print("\n典型距离下各分项标准差 σ_y (mm) 与方差占比参考 (v0=25 m/s, gun_sigma=0.20° 先验 vs 0.50° EMA 污染):\n");
  fmt::print("| 距离(m) | t_fly(s) | gun(0.20°) | gun(0.50°) | delay_j(5ms) | SIGMA_MIN | EKF示例(30mm) | Base示例(25mm) | 0.50°时gun占比 |\n");
  const double v0 = 25.0;
  const double j_s = 0.005;
  const double v_tan = 1.3;
  const double ekf_mm = 30.0;
  const double base_mm = 25.0;
  for (double d : {2.5, 3.5, 5.5}) {
    const double tf = d / v0;
    const double g02 = d * (0.20 * kPi / 180.0) * 1000.0;
    const double g05 = d * (0.50 * kPi / 180.0) * 1000.0;
    const double dj = j_s * v_tan * 1000.0;
    const double tot_var = g05 * g05 + 25.0 + dj * dj + ekf_mm * ekf_mm + base_mm * base_mm;
    const double gun_pct = 100.0 * g05 * g05 / tot_var;
    fmt::print(
      "| {:>7.1f} | {:>8.3f} | {:>10.1f} | {:>10.1f} | {:>12.1f} | {:>9.1f} | {:>13.1f} | {:>14.1f} | {:>13.1f}% |\n",
      d, tf, g02, g05, dj, 5.0, ekf_mm, base_mm, gun_pct);
  }
}

}  // namespace

int main(int argc, char ** argv)
{
  const std::string cfg_path = (argc > 1) ? argv[1] : "configs/sim.yaml";
  Solver solver(cfg_path);
  Eigen::Quaterniond q_gimbal = Eigen::Quaterniond::Identity();
  {
    auto yaml = YAML::LoadFile(cfg_path);
    if (yaml["pose_correction"] && yaml["pose_correction"].size() == 4) {
      // configs/sim.yaml 中 R_camera2gimbal 含 Rx(+25°) 与 pose_correction=Ry(+25°) 配对；
      // 取 q_corr 使相机光轴水平指向 +X（可在首行打印目标中心投影核对）。
      const auto pc = yaml["pose_correction"].as<std::vector<double>>();
      const Eigen::Quaterniond q_corr(pc[0], pc[1], pc[2], pc[3]);
      q_gimbal = q_corr;
    }
  }
  solver.set_R_gimbal2world(q_gimbal);
  const FilterConfig fcfg = load_filter_config(cfg_path);

  fmt::print(
    "================ EKF 一致性与 UVL+DiffMeasure 对照审计 ================\n"
    "config={} | adaptive_spin_mode={} | iae_gain={:.2f} | iae_tau_down=({:.2f},{:.2f}) | "
    "q_xy_max={:.1f} | q_w_max={:.1f} | ou_lambda={:.2f} | alpha_lookahead={:.2f} | "
    "yaml_uvl(present={}, enabled={}, var_scale={:.2f})\n",
    cfg_path, fcfg.adaptive_spin_mode, fcfg.iae_gain, fcfg.iae_tau_down_xy, fcfg.iae_tau_down_w,
    fcfg.q_xy_max, fcfg.q_w_max, fcfg.ou_lambda, fcfg.spin_alpha_lookahead_gain,
    fcfg.has_yaml_uvl_noise, fcfg.yaml_uvl_noise.enabled,
    fcfg.yaml_uvl_noise.enabled ? fcfg.yaml_uvl_noise.variance_scale : 0.5);
  {
    cv::Point2f cpx;
    const bool ok = solver.world2pixel({3.5, 0.0, 0.0}, cpx);
    fmt::print("FOV check: (3.5, 0, 0) -> ({:.1f}, {:.1f}) ok={}\n", cpx.x, cpx.y, ok);
  }

  std::vector<Scenario> scenarios;
  {
    Scenario s1;
    s1.name = "S1_2.5m_ConstSpin";
    s1.enemy_p0 = {2.5, 0.15, -0.05};
    s1.noise_px = 1.2;
    s1.omega_fn = [](double) { return 5.0; };
    s1.enemy_vel_fn = [](double) { return Eigen::Vector3d::Zero(); };
    s1.self_vel_fn = [](double) { return Eigen::Vector3d::Zero(); };
    scenarios.push_back(s1);

    Scenario s2;
    s2.name = "S2_3.5m_VarSpin";
    s2.enemy_p0 = {3.5, 0.20, -0.10};
    s2.noise_px = 1.2;
    s2.omega_fn = [](double t) { return 5.5 + 3.0 * std::sin(2.0 * kPi * 0.45 * t); };
    s2.enemy_vel_fn = [](double) { return Eigen::Vector3d::Zero(); };
    s2.self_vel_fn = [](double) { return Eigen::Vector3d::Zero(); };
    scenarios.push_back(s2);

    Scenario s3;
    s3.name = "S3_5.5m_2Move_VarSpin";
    s3.enemy_p0 = {5.5, 0.0, -0.10};
    s3.noise_px = 1.2;
    s3.omega_fn = [](double t) { return 5.0 + 3.5 * std::sin(2.0 * kPi * 0.50 * t); };
    s3.enemy_vel_fn = [](double t) {
      return Eigen::Vector3d(0.4 * std::sin(1.2 * t), 1.5 * std::cos(0.7 * t), 0.0);
    };
    s3.self_vel_fn = [](double t) {
      return Eigen::Vector3d(-0.3 * std::cos(0.9 * t), -1.6 * std::sin(0.6 * t), 0.0);
    };
    scenarios.push_back(s3);
  }

  const std::vector<uint32_t> seeds{101, 202, 303, 404, 505};
  fmt::print("每个场景 {} 组随机种子 × {} 稳态帧 (预热 {} 帧, 像素噪声 1.2 px @ 100 Hz)\n\n",
             seeds.size(), scenarios[0].total_frames - scenarios[0].warmup_frames,
             scenarios[0].warmup_frames);

  fmt::print(
    "| {:<22} | {:<7} | {:>5} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>5} | "
    "{:>11} | {:>9} | {:>5} | {:>5} |\n",
    "Scenario", "Profile", "NIS/m", "GateRej", "NEES_p", "Cov_p", "NEES_w", "Cov_w",
    "RMSE_p", "R_phi", "R_w", "AC1/AC2", "d/nPD/slp", "q_xy", "q_w");
  fmt::print(
    "|------------------------|---------|-------|---------|--------|--------|--------|--------|--------|"
    "-------|-------|-------------|-----------|-------|-------|\n");

  const std::vector<std::tuple<std::string, std::string, double>> profiles{
    {"base", "base", 0.5},
    {"B_old", "B", 0.5},
    {"B_fix", "B", 1.0},
    {"C_old", "C", 0.5},
    {"C_fix", "C", 1.0},
  };
  for (const auto & sc : scenarios) {
    // 预生成本场景全部种子的观测序列，确保各组 profile 严格配对同源噪声
    std::vector<std::vector<FrameTruth>> seqs;
    seqs.reserve(seeds.size());
    for (uint32_t seed : seeds) {
      seqs.push_back(generate_sequence(sc, solver, seed));
    }
    for (const auto & [label, pname, vscale] : profiles) {
      UvlNoiseConfig uvl_cfg;
      apply_uvl_noise_profile(pname, uvl_cfg);
      uvl_cfg.variance_scale = vscale;
      AuditStats st;
      for (const auto & seq : seqs) {
        run_single_seed(sc, seq, solver, fcfg, uvl_cfg, true, st);
      }
      print_stats_row(sc.name, label, st);
    }
    if (fcfg.has_yaml_uvl_noise) {
      AuditStats st_yaml;
      for (const auto & seq : seqs) {
        run_single_seed(sc, seq, solver, fcfg, fcfg.yaml_uvl_noise, true, st_yaml);
      }
      print_stats_row(sc.name, "yaml", st_yaml);
    }
    // 附一行 Base Pure_UVL 作为深度差消融参考
    {
      UvlNoiseConfig base_cfg;
      apply_uvl_noise_profile("base", base_cfg);
      AuditStats st_pure;
      for (const auto & seq : seqs) {
        run_single_seed(sc, seq, solver, fcfg, base_cfg, false, st_pure);
      }
      print_stats_row(sc.name, "base_p", st_pure);
    }
    fmt::print(
      "|------------------------|---------|-------|---------|--------|--------|--------|--------|--------|"
      "-------|-------|-------------|-----------|-------|-------|\n");
  }

  fmt::print("\n注:\n");
  fmt::print("  - NIS/m 理想均值 ≈ 1.0 (一致); GateRej = 单帧 χ²(m) 95% 门控拒绝率 (recent_nis_failures.back()==1, 理想 ≈ 5%); badCnv = 触发 Tracker 40/100 失锁复位帧数\n");
  fmt::print("  - NEES_p=NEES(x,y,z)/3, NEES_w=NEES(phi,w)/2 (理想均值 ≈ 1.0, Cov ≈ 95%)\n");
  fmt::print("  - RMSE_p 单位 m, R_phi 单位 deg (锁定 k_ref 后 wrap_pi), R_w 单位 rad/s\n");
  fmt::print("  - AC1/AC2 为严格同板号、同观测维度、连续帧白化创新 w_k=L^-1*nu_k 的 lag-1 / lag-2 相关系数 (理想 ≈ 0)\n");
  fmt::print("  - d/nPD/slp = diverged 帧数 / 先验 S 非正定或触发正则化次数 / |e_phi|>45° 整板滑移帧数\n");
  fmt::print("  - base_p 为 Base + Pure_UVL（关闭单板深度差观测）对照行\n");

  print_layer2_budget_check();
  return 0;
}
