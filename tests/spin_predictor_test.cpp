#include "tasks/auto_aim/spin_predictor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "tools/math_tools.hpp"

namespace
{

constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kDt = 0.01;        // 100 Hz
constexpr double kHorizon = 0.25;   // 0.25 s lookahead
constexpr double kRadiusM = 0.21;   // typical infantry radius for cm conversion

struct SimResult
{
  double harm_active_rate = 0.0;
  double singer_active_rate = 0.0;
  double any_active_rate = 0.0;
  double rmse_base = 0.0;
  double rmse_pred = 0.0;
  double freq_hat = 0.0;
  double max_r2 = 0.0;
  double max_r2_nuis = 0.0;
};

// Exact harmonic angular velocity & integrated phase for w(t) = w0 + a2*cos(2*2pi*f0*t) + b2*sin(2*2pi*f0*t)
double wave_omega(double t, double w0, double f0, double a2, double b2)
{
  const double w2 = 2.0 * kTwoPi * f0;
  return w0 + a2 * std::cos(w2 * t) + b2 * std::sin(w2 * t);
}

double wave_phi(double t, double w0, double f0, double a2, double b2)
{
  const double w2 = 2.0 * kTwoPi * f0;
  return w0 * t + (a2 * std::sin(w2 * t) - b2 * (std::cos(w2 * t) - 1.0)) / w2;
}

bool test_constant_speed()
{
  std::mt19937 rng(42);
  std::normal_distribution<double> n_w(0.0, 0.15);
  std::normal_distribution<double> n_phi(0.0, 0.005);

  auto_aim::SpinPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::SpinPredictor sp(cfg);

  const int steps = 600;  // 6.0 s
  int active_cnt = 0;
  int harm_cnt = 0;
  int singer_cnt = 0;
  bool bitwise_ok = true;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const double phi_true = 5.0 * t;
    const double w_obs = 5.0 + n_w(rng);
    const double phi_obs = tools::limit_rad(phi_true + n_phi(rng));

    sp.update(t, phi_obs, w_obs, 0.0, 0.0, 0.0, kDt);

    const double base_dphi = w_obs * kHorizon;
    const double base_w = w_obs;
    const auto p = sp.predict(kHorizon, base_dphi, base_w);
    if (p.active) {
      active_cnt++;
      if (p.mode == 2) harm_cnt++;
      if (p.mode == 1) singer_cnt++;
    } else {
      const double out_dphi = p.active ? p.dphi : base_dphi;
      const double out_w = p.active ? p.w_pred : base_w;
      if (out_dphi != base_dphi || out_w != base_w) bitwise_ok = false;
    }
  }

  const double active_rate = 100.0 * active_cnt / steps;
  const bool pass = (active_rate < 1.0) && bitwise_ok;
  std::cout << "[Test 1] Constant Speed (w=5.0, sigma=0.15, 6s): "
            << (pass ? "PASS" : "FAIL")
            << " | active=" << std::fixed << std::setprecision(2) << active_rate << "%"
            << " (harm=" << harm_cnt << ", singer=" << singer_cnt << ")"
            << " | bitwise_baseline=" << (bitwise_ok ? "OK" : "FAIL") << "\n";
  return pass;
}

bool test_translation_leakage()
{
  std::mt19937 rng(123);
  std::normal_distribution<double> n_w(0.0, 0.05);
  std::normal_distribution<double> n_phi(0.0, 0.004);

  auto_aim::SpinPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::SpinPredictor sp(cfg);

  const int steps = 800;  // 8.0 s
  int harm_cnt = 0;
  int active_cnt = 0;
  double max_r2 = 0.0;
  double max_r2_nuis = 0.0;
  double phi_acc = 0.0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const double s = std::sin(kTwoPi * 0.45 * t);
    const double w_true = 5.0 + 0.6 * s;
    const double vy = 2.0 * s;
    const double vx = 0.0;
    const double los_rate = vy / 3.5;
    if (i > 0) phi_acc += w_true * kDt;

    const double w_obs = w_true + n_w(rng);
    const double phi_obs = tools::limit_rad(phi_acc + n_phi(rng));
    sp.update(t, phi_obs, w_obs, vx, vy, los_rate, kDt);
    max_r2 = std::max(max_r2, sp.harmonic_r2());
    max_r2_nuis = std::max(max_r2_nuis, sp.nuisance_r2());

    const auto p = sp.predict(kHorizon, w_obs * kHorizon, w_obs);
    if (p.active) active_cnt++;
    if (p.active && p.mode == 2) harm_cnt++;
  }

  const double harm_rate = 100.0 * harm_cnt / steps;
  const double active_rate = 100.0 * active_cnt / steps;
  const bool pass = (harm_rate < 2.0);
  std::cout << "[Test 2] Translation Leakage (0.45Hz coupled vy): "
            << (pass ? "PASS" : "FAIL")
            << " | harm_active=" << std::fixed << std::setprecision(2) << harm_rate << "%"
            << " | any_active=" << active_rate << "%"
            << " | max_R2=" << std::setprecision(3) << max_r2
            << " | max_R2_nuis=" << max_r2_nuis << "\n";
  return pass;
}

bool test_harmonic_tracking()
{
  std::mt19937 rng(2026);
  std::normal_distribution<double> n_w(0.0, 0.12);
  std::normal_distribution<double> n_phi(0.0, 0.005);

  auto_aim::SpinPredictorConfig cfg;
  cfg.enabled = true;
  cfg.omega_lag_s = 0.025;
  auto_aim::SpinPredictor sp(cfg);

  // Simulation-matching 2nd harmonic parameters: w0=4.92, f0=0.57, a2=1.91, b2=-0.85
  // Equivalent pure fundamental frequency is 2 * 0.57 = 1.14 Hz
  const double w0 = 4.92, f0 = 0.57, a2 = 1.91, b2 = -0.85;
  const double f_equiv = 2.0 * f0;
  const double tau_lag = 0.025;
  const double alpha_lag = 1.0 - std::exp(-kDt / tau_lag);

  const int steps = 800;  // 8.0 s
  double w_filt = wave_omega(0.0, w0, f0, a2, b2);

  double sse_base = 0.0;
  double sse_harm = 0.0;
  int eval_cnt = 0;
  int harm_cnt = 0;
  double lock_time = -1.0;
  double freq_sum = 0.0;
  double freq_err_max = 0.0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const double w_true = wave_omega(t, w0, f0, a2, b2);
    const double phi_true = wave_phi(t, w0, f0, a2, b2);
    w_filt += alpha_lag * (w_true - w_filt);

    const double w_obs = w_filt + n_w(rng);
    const double phi_obs = tools::limit_rad(phi_true + n_phi(rng));
    sp.update(t, phi_obs, w_obs, 0.0, 0.0, 0.0, kDt);

    const double base_dphi = w_obs * kHorizon;
    const auto p = sp.predict(kHorizon, base_dphi, w_obs);

    if (p.active && p.mode == 2) {
      if (lock_time < 0.0) lock_time = t;
      harm_cnt++;
      const double phi_future_true = wave_phi(t + kHorizon, w0, f0, a2, b2);
      const double dphi_true = phi_future_true - phi_true;
      const double e_base = dphi_true - base_dphi;
      const double e_harm = dphi_true - p.dphi;
      sse_base += e_base * e_base;
      sse_harm += e_harm * e_harm;
      eval_cnt++;
      freq_sum += sp.fitted_freq_hz();
      freq_err_max = std::max(freq_err_max, std::abs(sp.fitted_freq_hz() - f_equiv));
    }
  }

  const double rmse_base = (eval_cnt > 0) ? std::sqrt(sse_base / eval_cnt) : 1e9;
  const double rmse_harm = (eval_cnt > 0) ? std::sqrt(sse_harm / eval_cnt) : 1e9;
  const double reduction = (rmse_base > 1e-9) ? (1.0 - rmse_harm / rmse_base) * 100.0 : 0.0;
  const double mean_f = (eval_cnt > 0) ? (freq_sum / eval_cnt) : 0.0;
  const double freq_err = std::abs(mean_f - f_equiv);
  const double rmse_cm = rmse_harm * kRadiusM * 100.0;

  const bool pass = (eval_cnt > 100) && (reduction > 60.0) && (rmse_harm < 0.06) &&
                    (freq_err < 0.03);
  std::cout << "[Test 3] Harmonic Tracking (w0=4.92,f_eq=1.14Hz, 25ms lag): "
            << (pass ? "PASS" : "FAIL")
            << " | lock_t=" << std::fixed << std::setprecision(2) << lock_time << "s"
            << " | eval=" << eval_cnt
            << " | f_hat=" << std::setprecision(4) << mean_f << "Hz (err=" << freq_err
            << ", max=" << freq_err_max << ")"
            << " | RMSE base=" << rmse_base << " -> harm=" << rmse_harm << " rad ("
            << std::setprecision(2) << rmse_cm << " cm, -" << std::setprecision(1) << reduction
            << "%)\n";
  return pass;
}

bool test_sudden_stop()
{
  std::mt19937 rng(777);
  std::normal_distribution<double> n_w(0.0, 0.10);
  std::normal_distribution<double> n_phi(0.0, 0.004);

  auto_aim::SpinPredictorConfig cfg;
  cfg.enabled = true;
  cfg.omega_lag_s = 0.025;
  auto_aim::SpinPredictor sp(cfg);

  const double w0 = 4.92, f0 = 0.57, a2 = 1.91, b2 = -0.85;
  const double tau_lag = 0.025;
  const double alpha_lag = 1.0 - std::exp(-kDt / tau_lag);
  double w_filt = wave_omega(0.0, w0, f0, a2, b2);
  double phi_acc = 0.0;

  bool was_locked_before_stop = false;
  double last_harm_active_after_stop = -1.0;
  int post_6s_harm_cnt = 0;
  int post_6s_total = 0;

  for (int i = 0; i < 800; ++i) {
    const double t = i * kDt;
    const double w_true = (t < 5.0) ? wave_omega(t, w0, f0, a2, b2) : 5.0;
    if (i > 0) phi_acc += w_true * kDt;
    w_filt += alpha_lag * (w_true - w_filt);

    const double w_obs = w_filt + n_w(rng);
    const double phi_obs = tools::limit_rad(phi_acc + n_phi(rng));
    sp.update(t, phi_obs, w_obs, 0.0, 0.0, 0.0, kDt);
    const auto p = sp.predict(kHorizon, w_obs * kHorizon, w_obs);

    if (t < 5.0 && p.active && p.mode == 2) was_locked_before_stop = true;
    if (t >= 5.0 && p.active && p.mode == 2) last_harm_active_after_stop = t;
    if (t >= 6.0) {
      post_6s_total++;
      if (p.active && p.mode == 2) post_6s_harm_cnt++;
    }
  }

  const double exit_time_s =
    (last_harm_active_after_stop >= 5.0) ? (last_harm_active_after_stop - 5.0) : 0.0;
  const bool pass = was_locked_before_stop && (exit_time_s < 1.0) && (post_6s_harm_cnt == 0);
  std::cout << "[Test 4] Sudden Stop (harmonic -> const 5.0 at t=5s): "
            << (pass ? "PASS" : "FAIL")
            << " | locked_before=" << (was_locked_before_stop ? "YES" : "NO")
            << " | exit_delay=" << std::fixed << std::setprecision(3) << exit_time_s << "s"
            << " | post_6s_harm=" << post_6s_harm_cnt << "/" << post_6s_total << "\n";
  return pass;
}

bool test_aperiodic_singer()
{
  std::mt19937 rng(314);
  std::normal_distribution<double> n_w(0.0, 0.08);
  std::normal_distribution<double> n_phi(0.0, 0.004);

  auto_aim::SpinPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::SpinPredictor sp(cfg);

  // Piecewise aperiodic ramp/step acceleration profile over 8 s
  auto profile_w = [](double t) -> double {
    if (t < 1.5) return 4.0;
    if (t < 2.7) return 4.0 + 7.0 * (t - 1.5);         // +7 rad/s^2 ramp up to 12.4
    if (t < 4.2) return 12.4;                           // cruise
    if (t < 5.2) return 12.4 - 9.0 * (t - 4.2);        // -9 rad/s^2 ramp down to 3.4
    if (t < 6.4) return 3.4;                            // low cruise
    if (t < 7.4) return 3.4 + 8.0 * (t - 6.4);         // +8 rad/s^2 ramp up to 11.4
    return 11.4;
  };

  // Precompute true unwrapped phase
  const int steps = 800;
  std::vector<double> phi_true(steps + 50, 0.0);
  for (int i = 1; i < static_cast<int>(phi_true.size()); ++i) {
    const double t_mid = (i - 0.5) * kDt;
    phi_true[i] = phi_true[i - 1] + profile_w(t_mid) * kDt;
  }

  int harm_cnt = 0;
  int singer_cnt = 0;
  double sse_base_singer = 0.0;
  double sse_pred_singer = 0.0;
  double sse_base_ramp = 0.0;
  double sse_pred_ramp = 0.0;
  int ramp_cnt = 0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * kDt;
    const double w_true = profile_w(t);
    const double w_obs = w_true + n_w(rng);
    const double phi_obs = tools::limit_rad(phi_true[i] + n_phi(rng));
    sp.update(t, phi_obs, w_obs, 0.0, 0.0, 0.0, kDt);

    const double base_dphi = w_obs * kHorizon;
    const auto p = sp.predict(kHorizon, base_dphi, w_obs);
    const double dphi_true = phi_true[i + 25] - phi_true[i];
    const double pred_dphi = p.active ? p.dphi : base_dphi;

    if (p.active && p.mode == 2) harm_cnt++;
    if (p.active && p.mode == 1) {
      singer_cnt++;
      const double eb = dphi_true - base_dphi;
      const double ep = dphi_true - pred_dphi;
      sse_base_singer += eb * eb;
      sse_pred_singer += ep * ep;
    }

    const bool in_ramp = (t >= 1.5 && t < 2.7) || (t >= 4.2 && t < 5.2) || (t >= 6.4 && t < 7.4);
    if (in_ramp) {
      const double eb = dphi_true - base_dphi;
      const double ep = dphi_true - pred_dphi;
      sse_base_ramp += eb * eb;
      sse_pred_ramp += ep * ep;
      ramp_cnt++;
    }
  }

  const double rmse_bs = (singer_cnt > 0) ? std::sqrt(sse_base_singer / singer_cnt) : 0.0;
  const double rmse_ps = (singer_cnt > 0) ? std::sqrt(sse_pred_singer / singer_cnt) : 0.0;
  const double rmse_br = (ramp_cnt > 0) ? std::sqrt(sse_base_ramp / ramp_cnt) : 0.0;
  const double rmse_pr = (ramp_cnt > 0) ? std::sqrt(sse_pred_ramp / ramp_cnt) : 0.0;
  const double harm_rate = 100.0 * harm_cnt / steps;

  const bool pass = (harm_rate < 2.0) && (singer_cnt > 10) && (rmse_pr < rmse_br) &&
                    (rmse_ps < rmse_bs);
  std::cout << "[Test 5] Aperiodic Ramps/Steps (Singer bypass): "
            << (pass ? "PASS" : "FAIL")
            << " | harm_active=" << std::fixed << std::setprecision(2) << harm_rate << "%"
            << " | singer_frames=" << singer_cnt
            << " | ramp RMSE base=" << std::setprecision(4) << rmse_br << " -> pred=" << rmse_pr
            << " | singer-active RMSE base=" << rmse_bs << " -> pred=" << rmse_ps << "\n";
  return pass;
}

bool test_cpu_benchmark()
{
  std::mt19937 rng(99);
  std::normal_distribution<double> n_w(0.0, 0.12);

  auto_aim::SpinPredictorConfig cfg;
  cfg.enabled = true;
  auto_aim::SpinPredictor sp(cfg);

  const int warmup = 200;
  const int bench = 1000;
  const double w0 = 4.92, f0 = 0.57, a2 = 1.91, b2 = -0.85;

  for (int i = 0; i < warmup; ++i) {
    const double t = i * kDt;
    const double w = wave_omega(t, w0, f0, a2, b2) + n_w(rng);
    const double phi = tools::limit_rad(wave_phi(t, w0, f0, a2, b2));
    sp.update(t, phi, w, 0.2, -0.3, -0.05, kDt);
    (void)sp.predict(kHorizon, w * kHorizon, w);
  }

  std::vector<double> us_samples;
  us_samples.reserve(bench);
  volatile double sink = 0.0;

  for (int i = 0; i < bench; ++i) {
    const double t = (warmup + i) * kDt;
    const double w = wave_omega(t, w0, f0, a2, b2) + n_w(rng);
    const double phi = tools::limit_rad(wave_phi(t, w0, f0, a2, b2));
    const auto t0 = std::chrono::steady_clock::now();
    sp.update(t, phi, w, 0.2, -0.3, -0.05, kDt);
    const auto p = sp.predict(kHorizon, w * kHorizon, w);
    const auto t1 = std::chrono::steady_clock::now();
    sink += p.dphi;
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    us_samples.push_back(ms);
  }
  (void)sink;

  std::sort(us_samples.begin(), us_samples.end());
  const double p50 = us_samples[bench * 50 / 100];
  const double p99 = us_samples[bench * 99 / 100];
  const double mx = us_samples.back();
  const bool pass = (p99 < 0.10);

  std::cout << "[Test 6] CPU Benchmark (1000 frames w/ periodic search): "
            << (pass ? "PASS" : "FAIL")
            << " | P50=" << std::fixed << std::setprecision(4) << p50 << " ms"
            << " | P99=" << p99 << " ms"
            << " | Max=" << mx << " ms\n";
  return pass;
}

}  // namespace

int main()
{
  int passed = 0;
  passed += test_constant_speed() ? 1 : 0;
  passed += test_translation_leakage() ? 1 : 0;
  passed += test_harmonic_tracking() ? 1 : 0;
  passed += test_sudden_stop() ? 1 : 0;
  passed += test_aperiodic_singer() ? 1 : 0;
  passed += test_cpu_benchmark() ? 1 : 0;

  std::cout << "Summary: " << passed << "/6 tests passed.\n";
  return (passed == 6) ? 0 : 1;
}
