#include "tasks/auto_aim/translation_predictor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace
{

constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kDt = 0.01;

bool test_static_noise()
{
  std::mt19937 rng(42);
  std::normal_distribution<double> n_p(0.0, 0.03);
  std::normal_distribution<double> n_v(0.0, 0.05);

  auto_aim::TransPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::TranslationPredictor pred(cfg);

  const int steps = 800;  // 8 s
  int active_cnt = 0;
  int singer_cnt = 0;
  int harm_cnt = 0;
  bool inactive_zero = true;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const Eigen::Vector2d p(n_p(rng), n_p(rng));
    const Eigen::Vector2d v(n_v(rng), n_v(rng));
    pred.update(t, p, v, 0.0, 0.0, Eigen::Matrix2d::Identity());
    const auto out = pred.predict(0.22, p, v);
    if (out.active) {
      active_cnt++;
      if (out.mode == 1) singer_cnt++;
      if (out.mode == 2) harm_cnt++;
    } else {
      if (out.dp.norm() > 0.0) inactive_zero = false;
    }
  }

  const double active_rate = 100.0 * active_cnt / steps;
  const bool pass = (active_cnt == 0) && inactive_zero;
  std::cout << "[Test 1] Static + 3cm noise: " << (pass ? "PASS" : "FAIL")
            << " | active=" << std::fixed << std::setprecision(2) << active_rate << "%"
            << " (singer=" << singer_cnt << ", harm=" << harm_cnt << ")\n";
  return pass;
}

bool test_constant_velocity_noise()
{
  std::mt19937 rng(123);
  std::normal_distribution<double> n_p(0.0, 0.03);
  std::normal_distribution<double> n_v(0.0, 0.08);

  auto_aim::TransPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::TranslationPredictor pred(cfg);

  const Eigen::Vector2d dir(0.8, 0.6);
  const Eigen::Vector2d v_true = 3.0 * dir;

  const int steps = 800;  // 8 s
  int active_cnt = 0;
  int singer_cnt = 0;
  int harm_cnt = 0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const Eigen::Vector2d p = v_true * t + Eigen::Vector2d(n_p(rng), n_p(rng));
    const Eigen::Vector2d v = v_true + Eigen::Vector2d(n_v(rng), n_v(rng));
    pred.update(t, p, v, 0.0, 0.0, Eigen::Matrix2d::Identity());
    const auto out = pred.predict(0.22, p, v);
    if (out.active) {
      active_cnt++;
      if (out.mode == 1) singer_cnt++;
      if (out.mode == 2) harm_cnt++;
    }
  }

  const double active_rate = 100.0 * active_cnt / steps;
  const bool pass = (active_cnt == 0);
  std::cout << "[Test 2] Constant velocity 3 m/s + 3cm noise: " << (pass ? "PASS" : "FAIL")
            << " | active=" << std::fixed << std::setprecision(2) << active_rate << "%"
            << " (singer=" << singer_cnt << ", harm=" << harm_cnt << ")\n";
  return pass;
}

bool test_spin_eccentric_protection()
{
  std::mt19937 rng(555);
  std::normal_distribution<double> n_p(0.0, 0.03);

  auto_aim::TransPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::TranslationPredictor pred(cfg);

  const double omega = 12.0;  // rad/s
  const double r = 0.04;      // m eccentric amplitude
  const Eigen::Vector2d center(2.0, -1.0);

  const int steps = 800;  // 8 s
  int active_cnt = 0;
  int singer_cnt = 0;
  int harm_cnt = 0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const double theta = omega * t;
    const Eigen::Vector2d p =
      center + Eigen::Vector2d(r * std::cos(theta), r * std::sin(theta)) +
      Eigen::Vector2d(n_p(rng), n_p(rng));
    const Eigen::Vector2d v = Eigen::Vector2d::Zero();
    pred.update(t, p, v, theta, omega, Eigen::Matrix2d::Identity());
    const auto out = pred.predict(0.22, p, v);
    if (out.active) {
      active_cnt++;
      if (out.mode == 1) singer_cnt++;
      if (out.mode == 2) harm_cnt++;
    }
  }

  const double active_rate = 100.0 * active_cnt / steps;
  const bool pass = (active_cnt == 0);
  std::cout << "[Test 3] Spin eccentric 4cm @ 12rad/s: " << (pass ? "PASS" : "FAIL")
            << " | active=" << std::fixed << std::setprecision(2) << active_rate << "%"
            << " (singer=" << singer_cnt << ", harm=" << harm_cnt << ")\n";
  return pass;
}

bool test_harmonic_tracking(double horizon, double noise_p)
{
  std::mt19937 rng(2026);
  std::normal_distribution<double> n_p(0.0, noise_p);
  std::normal_distribution<double> n_v(0.0, 0.06);

  auto_aim::TransPredictorConfig cfg;
  cfg.enabled = true;
  cfg.pos_lag_s = 0.0;  // 合成观测无 EKF 群延迟
  auto_aim::TranslationPredictor pred(cfg);

  const double f = 0.45;
  const double A = 2.0;
  const double w = kTwoPi * f;
  const Eigen::Vector2d dir = Eigen::Vector2d(0.8, 0.6).normalized();

  auto pos_true = [&](double t) { return dir * (A * std::sin(w * t)); };
  auto vel_true = [&](double t) { return dir * (A * w * std::cos(w * t)); };

  const int steps = 1200;  // 12 s
  double sse_cv = 0.0;
  double sse_pred = 0.0;
  int eval_cnt = 0;
  int harm_cnt = 0;
  double lock_t = -1.0;
  double freq_sum = 0.0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const Eigen::Vector2d p = pos_true(t) + Eigen::Vector2d(n_p(rng), n_p(rng));
    const Eigen::Vector2d v = vel_true(t) + Eigen::Vector2d(n_v(rng), n_v(rng));
    pred.update(t, p, v, 0.0, 0.0, Eigen::Matrix2d::Identity());

    const auto out = pred.predict(horizon, p, v);
    const Eigen::Vector2d d_true = pos_true(t + horizon) - pos_true(t);
    const Eigen::Vector2d d_cv = v * horizon;

    if (out.active && out.mode == 2) {
      if (lock_t < 0.0) lock_t = t;
      harm_cnt++;
      sse_cv += (d_true - d_cv).squaredNorm();
      sse_pred += (d_true - out.dp).squaredNorm();
      eval_cnt++;
      freq_sum += pred.fitted_freq_hz();
    }
  }

  const double rmse_cv = (eval_cnt > 0) ? std::sqrt(sse_cv / eval_cnt) : 1e9;
  const double rmse_pred = (eval_cnt > 0) ? std::sqrt(sse_pred / eval_cnt) : 1e9;
  const double reduction = (rmse_cv > 1e-9) ? (1.0 - rmse_pred / rmse_cv) * 100.0 : 0.0;
  const double mean_f = (eval_cnt > 0) ? (freq_sum / eval_cnt) : 0.0;

  const bool pass = (eval_cnt > 300) && (reduction > 70.0) && (std::abs(mean_f - f) < 0.03);
  std::cout << "[Test 4] Harmonic tracking f=0.45Hz A=2m D=" << std::fixed << std::setprecision(2)
            << horizon << "s: " << (pass ? "PASS" : "FAIL")
            << " | lock_t=" << std::setprecision(2) << lock_t << "s"
            << " | eval=" << eval_cnt
            << " | f_hat=" << std::setprecision(4) << mean_f
            << " | RMSE cv=" << std::setprecision(3) << rmse_cv
            << " -> harm=" << rmse_pred << " (-" << std::setprecision(1) << reduction << "%)\n";
  return pass;
}

bool test_aperiodic_singer()
{
  std::mt19937 rng(314);
  std::normal_distribution<double> n_p(0.0, 0.01);
  std::normal_distribution<double> n_v(0.0, 0.05);

  auto_aim::TransPredictorConfig cfg;
  cfg.enabled = true;
  cfg.pos_lag_s = 0.0;
  cfg.pos_meas_std = 0.01;  // 与仿真观测噪声匹配
  cfg.enable_harmonic = false;  // 隔离 Singer 通道
  auto_aim::TranslationPredictor pred(cfg);

  // 分段非周期加速度剖面：静止 -> 阶跃加速 -> 14 m/s^2 四足爆发 -> 匀速 -> 减速 -> 匀速 -> 急停 -> 静止
  auto accel_true = [](double t) -> double {
    if (t < 0.8) return 0.0;
    if (t < 1.0) return 8.0;
    if (t < 1.5) return 14.0;     // 四足爆发段
    if (t < 2.4) return 0.0;
    if (t < 2.7) return -6.0;
    if (t < 3.1) return 0.0;
    if (t < 3.6) return -13.6;    // 急停段（3.6 s 起速度归零）
    return 0.0;
  };

  const int steps = 800;  // 8 s
  const int horizon_steps = 22;  // D = 0.22 s
  const double D = horizon_steps * kDt;
  std::vector<double> p_true(steps + 100, 0.0);
  std::vector<double> v_true(steps + 100, 0.0);
  for (int i = 1; i < static_cast<int>(p_true.size()); ++i) {
    const double t_mid = (i - 0.5) * kDt;
    const double a = accel_true(t_mid);
    v_true[i] = v_true[i - 1] + a * kDt;
    p_true[i] = p_true[i - 1] + v_true[i - 1] * kDt + 0.5 * a * kDt * kDt;
  }

  int singer_cnt = 0;
  double sse_base_active = 0.0;
  double sse_pred_active = 0.0;
  double sse_base_accel = 0.0;
  double sse_pred_accel = 0.0;
  int accel_cnt = 0;
  int post_stop_active = 0;
  double last_active_t = -1.0;
  const double t_stop = 3.6;
  const double v_lag_tau = 0.12;  // 模拟主 EKF 恒速模型速度估计滞后
  const double alpha_lag = 1.0 - std::exp(-kDt / v_lag_tau);
  double v_filt = 0.0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    v_filt += alpha_lag * (v_true[i] - v_filt);
    const Eigen::Vector2d p(p_true[i] + n_p(rng), 0.0);
    const Eigen::Vector2d v(v_filt + n_v(rng), 0.0);
    pred.update(t, p, v, 0.0, 0.0, Eigen::Matrix2d::Identity());

    const auto out = pred.predict(D, p, v);
    const Eigen::Vector2d d_true(p_true[i + horizon_steps] - p_true[i], 0.0);
    const Eigen::Vector2d d_cv = v * D;
    const Eigen::Vector2d d_pred = out.active ? out.dp : d_cv;

    const bool in_accel =
      (t >= 0.8 && t < 1.5) || (t >= 2.4 && t < 2.7) || (t >= 3.1 && t < 3.6);
    if (out.active && out.mode == 1) {
      singer_cnt++;
      last_active_t = t;
      sse_base_active += (d_true - d_cv).squaredNorm();
      sse_pred_active += (d_true - d_pred).squaredNorm();
      if (t > t_stop + 1.5) post_stop_active++;
    }
    if (in_accel) {
      sse_base_accel += (d_true - d_cv).squaredNorm();
      sse_pred_accel += (d_true - d_pred).squaredNorm();
      accel_cnt++;
    }
  }

  const double rmse_ba = (singer_cnt > 0) ? std::sqrt(sse_base_active / singer_cnt) : 0.0;
  const double rmse_pa = (singer_cnt > 0) ? std::sqrt(sse_pred_active / singer_cnt) : 0.0;
  const double rmse_bacc = (accel_cnt > 0) ? std::sqrt(sse_base_accel / accel_cnt) : 0.0;
  const double rmse_pacc = (accel_cnt > 0) ? std::sqrt(sse_pred_accel / accel_cnt) : 0.0;
  const double exit_delay = (last_active_t >= t_stop) ? (last_active_t - t_stop) : 0.0;

  const bool pass = (singer_cnt > 20) && (rmse_pa < rmse_ba) && (rmse_pacc < rmse_bacc) &&
                    (exit_delay < 1.5) && (post_stop_active == 0);
  std::cout << "[Test 5] Aperiodic step + 14 m/s^2 burst + stop: " << (pass ? "PASS" : "FAIL")
            << " | singer_frames=" << singer_cnt
            << " | exit_delay=" << std::fixed << std::setprecision(2) << exit_delay << "s"
            << " | active RMSE cv=" << std::setprecision(3) << rmse_ba << " -> singer=" << rmse_pa
            << " | accel RMSE cv=" << rmse_bacc << " -> pred=" << rmse_pacc
            << " | post_stop_active=" << post_stop_active << "\n";
  return pass;
}

bool test_cpu_benchmark()
{
  std::mt19937 rng(99);
  std::normal_distribution<double> n_p(0.0, 0.02);
  std::normal_distribution<double> n_v(0.0, 0.06);

  auto_aim::TransPredictorConfig cfg;
  cfg.enabled = true;
  cfg.pos_lag_s = 0.0;
  auto_aim::TranslationPredictor pred(cfg);

  const double f = 0.45;
  const double A = 2.0;
  const double w = kTwoPi * f;
  const Eigen::Vector2d dir = Eigen::Vector2d(0.8, 0.6).normalized();
  auto pos_true = [&](double t) { return dir * (A * std::sin(w * t)); };
  auto vel_true = [&](double t) { return dir * (A * w * std::cos(w * t)); };

  const int warmup = 350;
  const int bench = 1000;
  for (int i = 0; i < warmup; ++i) {
    const double t = i * kDt;
    const Eigen::Vector2d p = pos_true(t) + Eigen::Vector2d(n_p(rng), n_p(rng));
    const Eigen::Vector2d v = vel_true(t) + Eigen::Vector2d(n_v(rng), n_v(rng));
    pred.update(t, p, v, 0.0, 0.0, Eigen::Matrix2d::Identity());
    (void)pred.predict(0.22, p, v);
  }

  std::vector<double> ms_samples;
  ms_samples.reserve(bench);
  volatile double sink = 0.0;
  for (int i = 0; i < bench; ++i) {
    const double t = (warmup + i) * kDt;
    const Eigen::Vector2d p = pos_true(t) + Eigen::Vector2d(n_p(rng), n_p(rng));
    const Eigen::Vector2d v = vel_true(t) + Eigen::Vector2d(n_v(rng), n_v(rng));
    const auto t0 = std::chrono::steady_clock::now();
    pred.update(t, p, v, 0.0, 0.0, Eigen::Matrix2d::Identity());
    const auto out = pred.predict(0.22, p, v);
    const auto t1 = std::chrono::steady_clock::now();
    sink += out.dp.x();
    ms_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  (void)sink;

  std::sort(ms_samples.begin(), ms_samples.end());
  const double p50 = ms_samples[bench * 50 / 100];
  const double p99 = ms_samples[bench * 99 / 100];
  const double mx = ms_samples.back();
  const bool pass = (p99 < 0.10);

  std::cout << "[Test 6] CPU Benchmark (1000 frames w/ search): " << (pass ? "PASS" : "FAIL")
            << " | P50=" << std::fixed << std::setprecision(4) << p50 << " ms"
            << " | P99=" << p99 << " ms | Max=" << mx << " ms\n";
  return pass;
}

bool test_harmonic_tracking_both()
{
  const bool ok_022 = test_harmonic_tracking(0.22, 0.02);
  const bool ok_032 = test_harmonic_tracking(0.32, 0.02);
  return ok_022 && ok_032;
}

}  // namespace

int main()
{
  int passed = 0;
  passed += test_static_noise() ? 1 : 0;
  passed += test_constant_velocity_noise() ? 1 : 0;
  passed += test_spin_eccentric_protection() ? 1 : 0;
  passed += test_harmonic_tracking_both() ? 1 : 0;
  passed += test_aperiodic_singer() ? 1 : 0;
  passed += test_cpu_benchmark() ? 1 : 0;

  std::cout << "Summary: " << passed << "/6 tests passed.\n";
  return (passed == 6) ? 0 : 1;
}
