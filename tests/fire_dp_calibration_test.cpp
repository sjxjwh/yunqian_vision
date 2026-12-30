#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "tasks/auto_aim/planner/delay_rect_prob.hpp"
#include "tasks/auto_aim/planner/fire_dp_scheduler.hpp"

namespace dp = auto_aim::delay_prob;
namespace fdp = auto_aim::fire_dp;

static double mc_rect_prob(
  const dp::RectProblem & rp, std::size_t samples, uint64_t seed, bool uniform_phase)
{
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> n01(0.0, 1.0);
  std::uniform_real_distribution<double> u11(-1.0, 1.0);

  const double rho = std::clamp(rp.rho, -1.0, 1.0);
  const double root = std::sqrt(std::max(0.0, 1.0 - rho * rho));
  std::size_t hits = 0;
  for (std::size_t i = 0; i < samples; ++i) {
    const double z1 = n01(rng);
    const double z2 = rho * z1 + root * n01(rng);
    double y = rp.mu_y + rp.sigma_y * z1;
    double z = rp.mu_z + rp.sigma_z * z2;
    if (uniform_phase) {
      const double u = u11(rng);
      y += rp.d_y * u;
      z += rp.d_z * u;
    }
    if (std::abs(y) <= rp.h_y && std::abs(z) <= rp.h_z) ++hits;
  }
  return static_cast<double>(hits) / static_cast<double>(samples);
}

static double ind_gauss_prob(const dp::RectProblem & rp)
{
  return dp::uniform_gaussian_interval(-rp.h_y, rp.h_y, rp.mu_y, rp.sigma_y, 0.0) *
         dp::uniform_gaussian_interval(-rp.h_z, rp.h_z, rp.mu_z, rp.sigma_z, 0.0);
}

int main()
{
  bool all_ok = true;

  std::printf("=== Step 1: 相关二维高斯 & 退化 |rho|->1 校准对比 (vs 200k MC) ===\n");
  fdp::CalibrationStats cal_ind, cal_corr;
  const std::vector<double> rhos = {0.0, 0.5, 0.85, 0.99, -0.99, 1.0, -1.0};
  for (double rho : rhos) {
    dp::RectProblem rp{0.0, 0.0, 0.0675, 0.0625, rho, 0.0, 0.0, 0.0675, 0.0625};
    const double p_mc = mc_rect_prob(rp, 200000, 12345 + static_cast<uint64_t>((rho + 2.0) * 100), false);
    const double p_ind = ind_gauss_prob(rp);
    const double p_corr = dp::probability_shear(rp);
    const double err_ind = std::abs(p_ind - p_mc);
    const double err_corr = std::abs(p_corr - p_mc);
    std::printf(
      "  rho=%5.2f | MC=%.4f | ind=%.4f (|err|=%.4f) | corr=%.4f (|err|=%.4f)\n",
      rho, p_mc, p_ind, err_ind, p_corr, err_corr);
    if (err_corr > 0.005) all_ok = false;
  }

  // 随机场景集合 Brier / NLL 对比（含偏移与强相关）
  {
    std::mt19937_64 rng(20261228);
    std::uniform_real_distribution<double> u_mu(-0.04, 0.04);
    std::uniform_real_distribution<double> u_sig(0.02, 0.09);
    std::uniform_real_distribution<double> u_rho(-0.98, 0.98);
    std::normal_distribution<double> n01(0.0, 1.0);
    for (int i = 0; i < 4000; ++i) {
      const double rho = (i % 2 == 0) ? (0.85 + 0.14 * ((i % 10) / 9.0)) : u_rho(rng);
      dp::RectProblem rp{
        u_mu(rng), u_mu(rng), u_sig(rng), u_sig(rng), rho, 0.0, 0.0, 0.0675, 0.0625};
      const double z1 = n01(rng);
      const double z2 = rho * z1 + std::sqrt(std::max(0.0, 1.0 - rho * rho)) * n01(rng);
      const double y = rp.mu_y + rp.sigma_y * z1;
      const double z = rp.mu_z + rp.sigma_z * z2;
      const double label = (std::abs(y) <= rp.h_y && std::abs(z) <= rp.h_z) ? 1.0 : 0.0;
      cal_ind.add(ind_gauss_prob(rp), label);
      cal_corr.add(dp::probability_shear(rp), label);
    }
    std::printf(
      "  [校准统计 N=%zu] 独立高斯: Brier=%.5f NLL=%.5f bias=%+.4f | 相关高斯: Brier=%.5f NLL=%.5f bias=%+.4f\n",
      cal_ind.count, cal_ind.brier(), cal_ind.nll(), cal_ind.bias(),
      cal_corr.brier(), cal_corr.nll(), cal_corr.bias());
    if (!(cal_corr.brier() < cal_ind.brier() && cal_corr.nll() < cal_ind.nll())) {
      std::cerr << "[FAIL] Correlated Gaussian should beat independent Gaussian in Brier & NLL!\n";
      all_ok = false;
    }
  }

  std::printf("\n=== Step 1b: 均匀相位 U(-T_u/2, T_u/2) vs 等方差高斯 (sweep ratio r) ===\n");
  const double hy = 0.0675;
  for (double r : {0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0}) {
    const double d_y = r * hy;
    dp::RectProblem rp_u{0.0, 0.0, 1e-4, 1e-4, 0.0, d_y, 0.0, hy, 0.0625};
    const double p_u = dp::probability_shear(rp_u);
    const double sig_eq = d_y / std::sqrt(3.0);
    dp::RectProblem rp_g{0.0, 0.0, sig_eq, 1e-4, 0.0, 0.0, 0.0, hy, 0.0625};
    const double p_g = dp::probability_shear(rp_g);
    const double p_u_exact = std::min(1.0, 1.0 / r);
    std::printf(
      "  r=%3.1f | exact_U=%.4f | shear_U=%.4f | eqvar_G=%.4f | G_bias=%+.4f\n",
      r, p_u_exact, p_u, p_g, p_g - p_u_exact);
    if (std::abs(p_u - p_u_exact) > 1e-3) all_ok = false;
  }

  std::printf("\n=== Step 2 & 3: O(K) 有限时域滚动 DP 场景验证 ===\n");
  // 场景 A：窄窗高单峰（资源受限/单次命中优先），DP 应等待峰值而非在首次过阈值时触发
  {
    std::array<double, 15> p_narrow{
      0.56, 0.65, 0.78, 0.90, 0.95, 0.88, 0.74, 0.58, 0.40, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0};
    fdp::ScheduleConfig cfg{};
    cfg.shadow_price = 0.50;
    cfg.cooldown_steps = 10;
    const auto res = fdp::solve_rolling_dp(p_narrow.data(), p_narrow.size(), cfg);
    std::printf(
      "  [窄窗单峰] fire_now=%d first_step=%d (期望 4) adv=%+.4f V0=%.4f\n",
      res.fire_now ? 1 : 0, res.first_fire_step, res.advantage, res.total_value);
    if (res.fire_now || res.first_fire_step != 4) all_ok = false;
  }

  // 场景 B：宽窗（T_FWHM > T_c），DP 应选择双发对称卡窗，总净收益优于只打单峰
  {
    std::array<double, 20> p_wide{};
    for (int k = 0; k < 20; ++k) {
      const double dt = (k - 9.0) * 0.01;
      p_wide[k] = 0.95 * std::exp(-(dt * dt) / (2.0 * 0.07 * 0.07));
    }
    fdp::ScheduleConfig cfg{};
    cfg.shadow_price = 0.30;
    cfg.cooldown_steps = 10;
    const auto res = fdp::solve_rolling_dp(p_wide.data(), p_wide.size(), cfg);
    const double peak_only = 0.95 - cfg.shadow_price;
    std::printf(
      "  [宽窗双发] fire_now=%d first_step=%d V0_dp=%.4f vs peak_only=%.4f (gain=%+.4f)\n",
      res.fire_now ? 1 : 0, res.first_fire_step, res.total_value, peak_only,
      res.total_value - peak_only);
    if (!(res.total_value > peak_only + 0.20)) all_ok = false;
  }

  // 场景 C：存在机会丢失风险 gamma < 1 时，若继续等待期望低于立即触发，DP 应果断立即触发
  {
    std::array<double, 10> p_risk{0.82, 0.84, 0.86, 0.88, 0.90, 0.0, 0.0, 0.0, 0.0, 0.0};
    fdp::ScheduleConfig cfg_safe{};
    cfg_safe.shadow_price = 0.0;
    cfg_safe.cooldown_steps = 10;
    cfg_safe.survival_per_step = 1.0;
    const auto res_safe = fdp::solve_rolling_dp(p_risk.data(), p_risk.size(), cfg_safe);

    fdp::ScheduleConfig cfg_risk = cfg_safe;
    cfg_risk.survival_per_step = 0.96;  // 每拍 4% 跟丢风险
    const auto res_risk = fdp::solve_rolling_dp(p_risk.data(), p_risk.size(), cfg_risk);
    std::printf(
      "  [跟丢风险] safe(gamma=1.0): fire_now=%d first=%d | risk(gamma=0.96): fire_now=%d first=%d\n",
      res_safe.fire_now ? 1 : 0, res_safe.first_fire_step,
      res_risk.fire_now ? 1 : 0, res_risk.first_fire_step);
    if (res_safe.fire_now || !res_risk.fire_now) all_ok = false;
  }

  // 场景 D：价值空间滞回切换成本（C_on / C_off）
  {
    std::array<double, 5> p_flat{0.62, 0.62, 0.62, 0.62, 0.62};
    fdp::ScheduleConfig cfg_off{};
    cfg_off.shadow_price = 0.60;  // 净收益 +0.02
    cfg_off.cooldown_steps = 10;
    cfg_off.switch_on_cost = 0.04;
    cfg_off.switch_off_cost = 0.03;
    cfg_off.currently_active = false;
    const auto r_off = fdp::solve_rolling_dp(p_flat.data(), p_flat.size(), cfg_off);

    fdp::ScheduleConfig cfg_on = cfg_off;
    cfg_on.currently_active = true;
    const auto r_on = fdp::solve_rolling_dp(p_flat.data(), p_flat.size(), cfg_on);
    std::printf(
      "  [价值滞回] currently_off->fire=%d | currently_on->fire=%d (adv=%+.4f)\n",
      r_off.fire_now ? 1 : 0, r_on.fire_now ? 1 : 0, r_on.advantage);
    if (r_off.fire_now || !r_on.fire_now) all_ok = false;
  }

  // P1 数值加固边界测试：近奇异 |rho| 连续性、精确零方差、NaN/Inf/负方差、端点 NLL
  {
    std::printf("\n=== P1 数值加固边界测试 ===\n");
    const double q_nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // 1. 近奇异 |rho| = 1 - 1e-9 分支切换连续性
    double p_prev = -1.0;
    double max_jump = 0.0;
    for (double eps : {1e-5, 1e-6, 1e-7, 1e-8, 2e-9, 5e-10, 0.0}) {
      dp::RectProblem rp{0.01, -0.01, 0.0675, 0.0625, 1.0 - eps, 0.0, 0.0, 0.0675, 0.0625};
      const double pv = dp::probability_shear(rp);
      if (p_prev >= 0.0) max_jump = std::max(max_jump, std::abs(pv - p_prev));
      p_prev = pv;
    }
    double n_prev = -1.0;
    for (double eps : {1e-5, 1e-6, 1e-7, 1e-8, 2e-9, 5e-10, 0.0}) {
      dp::RectProblem rp{0.01, -0.01, 0.0675, 0.0625, -(1.0 - eps), 0.0, 0.0, 0.0675, 0.0625};
      const double pv = dp::probability_shear(rp);
      if (n_prev >= 0.0) max_jump = std::max(max_jump, std::abs(pv - n_prev));
      n_prev = pv;
    }
    std::printf("  [近奇异 |rho|->1 连续性] max_jump=%.3e\n", max_jump);
    if (!(max_jump < 1e-3)) all_ok = false;

    // 2. 精确零方差（双轴零 / 单轴零 / 边界）
    const double zv_in =
      dp::probability_shear({0.02, -0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0675, 0.0625});
    const double zv_edge =
      dp::probability_shear({0.0675, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0675, 0.0625});
    const double zv_out =
      dp::probability_shear({0.068, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0675, 0.0625});
    const double zv_single_in =
      dp::probability_shear({0.0, 0.0, 0.0, 0.0625, 0.0, 0.0, 0.0, 0.0675, 0.0625});
    const double zv_single_out =
      dp::probability_shear({0.09, 0.0, 0.0, 0.0625, 0.0, 0.0, 0.0, 0.0675, 0.0625});
    const bool zv_ok =
      (zv_in == 1.0) && (zv_edge == 1.0) && (zv_out == 0.0) &&
      (std::abs(zv_single_in - 0.68268949) < 1e-5) && (zv_single_out == 0.0);
    std::printf("  [精确零方差] %s (in=%.1f edge=%.1f out=%.1f single_in=%.4f single_out=%.1f)\n",
      zv_ok ? "OK" : "FAIL", zv_in, zv_edge, zv_out, zv_single_in, zv_single_out);
    if (!zv_ok) all_ok = false;

    // 3. NaN / Inf / 负标准差防护
    const bool nan_prob_ok =
      (dp::probability_shear({q_nan, 0.0, 0.05, 0.05, 0.0, 0.0, 0.0, 0.06, 0.06}) == 0.0) &&
      (dp::probability_shear({0.0, 0.0, inf, 0.05, 0.0, 0.0, 0.0, 0.06, 0.06}) == 0.0) &&
      (dp::probability_shear({0.0, 0.0, -0.01, 0.05, 0.0, 0.0, 0.0, 0.06, 0.06}) == 0.0) &&
      std::isfinite(dp::probability_shear_with_spike(
        {0.0, 0.0, 0.05, 0.05, 0.5, 0.0, 0.0, 0.06, 0.06}, q_nan, inf, q_nan));
    std::array<double, 5> p_bad{q_nan, inf, -0.2, 0.8, 1.5};
    fdp::ScheduleConfig cfg_bad{};
    cfg_bad.shadow_price = q_nan;
    cfg_bad.survival_per_step = inf;
    cfg_bad.terminal_value = q_nan;
    cfg_bad.switch_on_cost = inf;
    cfg_bad.switch_off_cost = q_nan;
    const auto dp_bad = fdp::solve_rolling_dp(p_bad.data(), p_bad.size(), cfg_bad);
    const bool nan_dp_ok =
      !dp_bad.fire_now && std::isfinite(dp_bad.q_wait) && std::isfinite(dp_bad.total_value);

    fdp::CalibrationStats cal_edge;
    cal_edge.add(0.0, 1.0);
    cal_edge.add(1.0, 0.0);
    cal_edge.add(q_nan, 1.0);
    cal_edge.add(0.5, inf);
    const bool cal_ok =
      (cal_edge.count == 2) && (cal_edge.skipped_non_finite == 2) &&
      std::isfinite(cal_edge.brier()) && std::isfinite(cal_edge.nll());
    std::printf("  [NaN/Inf/负方差/端点 NLL] prob=%s dp=%s cal=%s\n",
      nan_prob_ok ? "OK" : "FAIL", nan_dp_ok ? "OK" : "FAIL", cal_ok ? "OK" : "FAIL");
    if (!(nan_prob_ok && nan_dp_ok && cal_ok)) all_ok = false;
  }

  // Step 4: Astra 折扣更新奖励续值 5 条不变量 + 周期 11 反例
  std::printf("\n=== Step 4: Astra Renewal-DP 终端冷却续值不变量 ===\n");
  {
    std::mt19937 rng(20261230);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    bool inv1_zero_ok = true;
    bool inv2_geom_ok = true;
    bool inv3_shift_ok = true;
    bool inv4_const_ok = true;
    bool inv5_2d_ok = true;

    // 1. 恒定收益解析解: V_j = v_term + (K - j) * r / D, Q_act - Q_wait = r / D
    {
      const double p_c = 0.85, lam = 0.25, r = p_c - lam;
      for (int K : {1, 5, 10, 15, 20}) {
        for (int D : {1, 3, 10, 15}) {
          std::vector<double> seq(static_cast<std::size_t>(K), p_c);
          fdp::ScheduleConfig cfg{};
          cfg.shadow_price = lam;
          cfg.p_floor = 0.0;
          cfg.cooldown_steps = D;
          cfg.survival_per_step = 1.0;
          cfg.terminal_value = 1.25;
          cfg.rho_per_step = r / static_cast<double>(D);
          const auto res = fdp::solve_rolling_dp(seq.data(), seq.size(), cfg);
          const double expected_v = cfg.terminal_value + static_cast<double>(K) * cfg.rho_per_step;
          const double expected_adv = cfg.rho_per_step;
          if (
            std::abs(res.total_value - expected_v) > 1e-11 ||
            std::abs(res.advantage - expected_adv) > 1e-11 || !res.fire_now)
          {
            inv4_const_ok = false;
          }
        }
      }
    }

    // 2. 非零终值平移不变性 + 几何损失边界 + rho=0 退化 + 显式二维冷却状态 DP 等价性
    for (int trial = 0; trial < 40; ++trial) {
      const int K = 1 + (trial % 20);
      const int D = 1 + ((trial * 3) % 14);
      const double gammas[] = {1.0, 0.9999, 0.97, 0.85};
      const double gamma = gammas[trial % 4];
      const double lam = 0.4 * u01(rng);
      const double p_floor = 0.3 * u01(rng);
      const double rho = ((1.0 - lam) / D) * u01(rng);
      const double v_term = 2.0 * u01(rng) - 1.0;
      const double shift_c = 5.0 * u01(rng) - 2.5;
      std::vector<double> seq(static_cast<std::size_t>(K));
      for (int i = 0; i < K; ++i) seq[static_cast<std::size_t>(i)] = u01(rng);

      // 显式二维参考 DP: V_j(c)
      auto solve_2d = [&](double rho_in, double vt_in) {
        std::vector<std::vector<double>> V2(
          static_cast<std::size_t>(K + 1), std::vector<double>(static_cast<std::size_t>(D), 0.0));
        for (int c = 0; c < D; ++c) {
          V2[static_cast<std::size_t>(K)][static_cast<std::size_t>(c)] =
            vt_in - rho_in * fdp::geometric_sum(gamma, static_cast<std::size_t>(c));
        }
        double q_act0 = -1e300, q_wait0 = 0.0;
        for (int j = K - 1; j >= 0; --j) {
          for (int c = 1; c < D; ++c) {
            V2[static_cast<std::size_t>(j)][static_cast<std::size_t>(c)] =
              gamma * V2[static_cast<std::size_t>(j + 1)][static_cast<std::size_t>(c - 1)];
          }
          const double vw = gamma * V2[static_cast<std::size_t>(j + 1)][0];
          const bool feas = fdp::eligible_prob(seq[static_cast<std::size_t>(j)], p_floor);
          const double va = feas
            ? ((seq[static_cast<std::size_t>(j)] - lam) +
               gamma * V2[static_cast<std::size_t>(j + 1)][static_cast<std::size_t>(D - 1)])
            : -std::numeric_limits<double>::infinity();
          V2[static_cast<std::size_t>(j)][0] = (feas && va >= vw) ? va : vw;
          if (j == 0) {
            q_act0 = va;
            q_wait0 = vw;
          }
        }
        return std::pair<double, double>{V2[0][0], q_act0 - q_wait0};
      };

      fdp::ScheduleConfig cfg{};
      cfg.shadow_price = lam;
      cfg.p_floor = p_floor;
      cfg.cooldown_steps = D;
      cfg.survival_per_step = gamma;
      cfg.terminal_value = v_term;
      cfg.rho_per_step = rho;
      const auto r1 = fdp::solve_rolling_dp(seq.data(), seq.size(), cfg);
      const auto ref = solve_2d(rho, v_term);
      if (
        !std::isfinite(r1.total_value) || std::abs(r1.total_value - ref.first) > 1e-10 ||
        (std::isfinite(r1.advantage) && std::abs(r1.advantage - ref.second) > 1e-10))
      {
        inv5_2d_ok = false;
      }

      // rho=0 退化检查
      cfg.rho_per_step = 0.0;
      const auto r0 = fdp::solve_rolling_dp(seq.data(), seq.size(), cfg);
      const auto ref0 = solve_2d(0.0, v_term);
      if (std::abs(r0.total_value - ref0.first) > 1e-10) inv1_zero_ok = false;

      // 终值平移不变性
      cfg.rho_per_step = rho;
      cfg.terminal_value = v_term + shift_c;
      const auto r_shift = fdp::solve_rolling_dp(seq.data(), seq.size(), cfg);
      const double expected_delta = std::pow(gamma, static_cast<double>(K)) * shift_c;
      if (
        std::abs((r_shift.total_value - r1.total_value) - expected_delta) > 1e-10 ||
        (std::isfinite(r1.advantage) && std::abs(r_shift.advantage - r1.advantage) > 1e-10) ||
        r_shift.fire_now != r1.fire_now)
      {
        inv3_shift_ok = false;
      }
    }

    // 几何级数直接求和核对
    for (double g : {1.0, 0.9999, 0.97, 0.85}) {
      for (std::size_t h : {0u, 1u, 5u, 10u}) {
        double direct = 0.0;
        for (std::size_t i = 0; i < h; ++i) direct += std::pow(g, static_cast<double>(i));
        if (std::abs(fdp::geometric_sum(g, h) - direct) > 1e-12) inv2_geom_ok = false;
      }
    }

    // 周期 11 反例 (D=10, K=20, lam=0, p_floor=0)
    auto run_p11 = [](double rho_in) {
      int cd = 0, shots = 0;
      double hits = 0.0;
      constexpr int T = 2000;
      for (int t = 0; t < T; ++t) {
        if (cd > 0) {
          --cd;
          continue;
        }
        std::array<double, 20> p_seq{};
        for (int k = 0; k < 20; ++k) p_seq[k] = (((t + k) % 11) == 0) ? 1.0 : 0.95;
        fdp::ScheduleConfig cfg{};
        cfg.shadow_price = 0.0;
        cfg.p_floor = 0.0;
        cfg.cooldown_steps = 10;
        cfg.survival_per_step = 1.0;
        cfg.rho_per_step = rho_in;
        if (fdp::solve_rolling_dp(p_seq.data(), p_seq.size(), cfg).fire_now) {
          ++shots;
          hits += p_seq[0];
          cd = 9;
        }
      }
      return hits / (T * 0.01);
    };
    const double hps_old = run_p11(0.0);
    const double hps_new = run_p11(0.09545);
    const bool p11_ok = (hps_new > hps_old + 0.35);

    std::printf(
      "  [不变量] zero=%s geom=%s shift=%s const=%s equiv2d=%s | 周期11: old=%.3f/s new=%.3f/s (%s)\n",
      inv1_zero_ok ? "OK" : "FAIL", inv2_geom_ok ? "OK" : "FAIL", inv3_shift_ok ? "OK" : "FAIL",
      inv4_const_ok ? "OK" : "FAIL", inv5_2d_ok ? "OK" : "FAIL", hps_old, hps_new,
      p11_ok ? "OK" : "FAIL");
    if (!(inv1_zero_ok && inv2_geom_ok && inv3_shift_ok && inv4_const_ok && inv5_2d_ok && p11_ok)) {
      all_ok = false;
    }
  }

  // 性能基准
  {
    std::array<double, 20> p_bench{};
    for (int i = 0; i < 20; ++i) p_bench[i] = 0.4 + 0.025 * i;
    fdp::ScheduleConfig cfg{};
    cfg.shadow_price = 0.55;
    cfg.cooldown_steps = 10;
    volatile double sink = 0.0;
    constexpr int kIters = 100000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
      sink = sink + fdp::solve_rolling_dp(p_bench.data(), p_bench.size(), cfg).total_value;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
    std::printf("\n[性能] solve_rolling_dp(K=20) 单次耗时 = %.1f ns (%.4f us)\n", ns, ns / 1000.0);
    (void)sink;
  }

  if (!all_ok) {
    std::cerr << "FAIL: Some checks failed!\n";
    return 1;
  }
  std::printf("ALL FIRE DP & CALIBRATION CHECKS PASSED!\n");
  return 0;
}
