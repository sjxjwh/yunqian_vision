#include "spin_predictor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "tools/math_tools.hpp"

namespace auto_aim
{

namespace
{
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kMaxWindowS = 6.0;
constexpr double kMinSampleIntervalS = 0.038;  // ~25 Hz
constexpr double kMinSpanForSearchS = 1.8;
constexpr double kWeightTauS = 3.0;
constexpr double kLambda0 = 1e-6;
constexpr double kLambda1 = 1e-3;
constexpr double kLambda2 = 1e-2;
constexpr double kSingerR = 0.15;      // 吸收主 EKF 后验时间相关性
constexpr double kValEmaTauS = 0.7;    // Gate 5 误差 EMA 时间常数
constexpr double kMaxHarmWeight = 0.90;
constexpr double kMaxSingerWeight = 0.60;
constexpr double kResetDtS = 0.15;
constexpr double kActiveWeightThresh = 0.05;
constexpr double kMinPredictDtS = 0.03;
constexpr double kValPushIntervalS = 0.02;
}  // namespace

SpinPredictor::SpinPredictor(const SpinPredictorConfig & cfg) : cfg_(cfg) { reset(); }

void SpinPredictor::set_config(const SpinPredictorConfig & cfg)
{
  const bool was_enabled = cfg_.enabled;
  cfg_ = cfg;
  if (!cfg_.enabled || !was_enabled) {
    reset();
  }
}

void SpinPredictor::reset()
{
  has_last_ = false;
  last_t_ = 0.0;
  last_phi_ = 0.0;
  phi_unwrapped_ = 0.0;
  last_w_ = 0.0;

  s_.setZero();
  P_s_.setZero();
  P_s_(0, 0) = 1.0;
  P_s_(1, 1) = cfg_.singer_sigma_a * cfg_.singer_sigma_a;
  singer_sign_ = 0;
  singer_persist_count_ = 0;
  singer_persist_s_ = 0.0;
  singer_engaged_ = false;

  samples_.clear();

  val_queue_.clear();
  last_val_push_t_ = -1e9;
  last_val_base_t_ = -1e9;
  last_val_harm_t_ = -1e9;
  last_val_singer_t_ = -1e9;
  mse_base_ = 0.0;
  mse_harm_ = 0.0;
  mse_singer_ = 0.0;
  val_base_count_ = 0;
  val_harm_count_ = 0;
  val_singer_count_ = 0;

  last_search_t_ = -1e9;
  last_full_search_t_ = -1e9;
  fit_t_ = 0.0;
  fit_f_ = 0.5 * (cfg_.f_min + cfg_.f_max);
  prev_f_hat_ = 0.0;
  has_prev_f_ = false;
  freq_stab_count_ = 0;
  fit_beta_.fill(0.0);
  fit_r2_ = 0.0;
  fit_r2_nuis_ = 0.0;
  harm_locked_ = false;
  harm_gates_passed_ = false;

  harm_weight_ = 0.0;
  singer_weight_ = 0.0;
}

void SpinPredictor::update(
  double t_s, double phi, double omega, double vx, double vy, double los_rate, double dt_step)
{
  if (!cfg_.enabled) return;
  if (
    !std::isfinite(t_s) || !std::isfinite(phi) || !std::isfinite(omega) || !std::isfinite(vx) ||
    !std::isfinite(vy) || !std::isfinite(los_rate) || !std::isfinite(dt_step)) {
    return;
  }

  // Gate 1: 丢帧/时间回退重置
  if (has_last_ && (dt_step > kResetDtS || t_s < last_t_ - 1e-6)) {
    reset();
  }

  if (!has_last_) {
    has_last_ = true;
    last_t_ = t_s;
    last_phi_ = phi;
    phi_unwrapped_ = phi;
    last_w_ = omega;
    s_ << omega, 0.0;
    P_s_.setZero();
    P_s_(0, 0) = 1.0;
    P_s_(1, 1) = cfg_.singer_sigma_a * cfg_.singer_sigma_a;
    samples_.push_back(Sample{t_s, omega, vx, vy, los_rate});
    last_search_t_ = t_s - cfg_.search_interval_s;
    return;
  }

  const double prev_t = last_t_;
  const double prev_phi_unwrapped = phi_unwrapped_;
  double dt = (dt_step > 0.0) ? dt_step : (t_s - prev_t);
  if (dt <= 1e-6) return;
  if (dt > kResetDtS) {
    reset();
    return;
  }

  phi_unwrapped_ += tools::limit_rad(phi - last_phi_);
  last_phi_ = phi;
  last_w_ = omega;
  last_t_ = t_s;

  // 1. 2D Singer 状态更新（Joseph 形式 + 小 x 泰勒展开防相消）
  update_singer(omega, dt);

  // 2. 因果历史前瞻验证队列结算（Gate 5，绝无未来泄漏）
  update_validation_queue(t_s, prev_t, prev_phi_unwrapped);

  // 3. 滑窗样本降频入队（~25 Hz，最多保留最近 6.0 s）
  if (samples_.empty() || (t_s - samples_.back().t) >= kMinSampleIntervalS) {
    samples_.push_back(Sample{t_s, omega, vx, vy, los_rate});
  }
  while (!samples_.empty() && (t_s - samples_.front().t) > kMaxWindowS) {
    samples_.pop_front();
  }

  // 4. 慢速层基频搜索与 1~2 阶谐波回归（含 Gate 2/3/4/6）
  const double span =
    (samples_.size() >= 2) ? (samples_.back().t - samples_.front().t) : 0.0;
  if (
    samples_.size() >= 25 && span >= kMinSpanForSearchS &&
    (t_s - last_search_t_) >= cfg_.search_interval_s) {
    run_harmonic_search(t_s);
  }

  // 5. 入队新的因果验证条目（使用更新后的谐波与 Singer 模型预测 t_s + H）
  push_validation_entry(t_s, omega);

  // 6. 平滑置信权重更新
  const bool gate5_harm =
    harm_gates_passed_ && (val_harm_count_ >= 3) && (val_base_count_ >= 3) &&
    (mse_harm_ < cfg_.val_mse_ratio * mse_base_) &&
    (std::sqrt(std::max(0.0, mse_base_)) - std::sqrt(std::max(0.0, mse_harm_)) >
     cfg_.val_min_gain_rad);

  if (gate5_harm) {
    const double alpha_up = 1.0 - std::exp(-dt / 0.05);
    harm_weight_ = std::min(kMaxHarmWeight, harm_weight_ + alpha_up * (kMaxHarmWeight - harm_weight_));
  } else {
    harm_weight_ = 0.0;
  }

  const bool gate5_singer =
    (val_singer_count_ >= 3) && (val_base_count_ >= 3) &&
    (mse_singer_ < 0.85 * mse_base_) &&
    (std::sqrt(std::max(0.0, mse_base_)) - std::sqrt(std::max(0.0, mse_singer_)) > 0.012);

  if (!(harm_weight_ > kActiveWeightThresh) && singer_engaged_ && gate5_singer) {
    const double alpha_up = 1.0 - std::exp(-dt / 0.06);
    singer_weight_ =
      std::min(kMaxSingerWeight, singer_weight_ + alpha_up * (kMaxSingerWeight - singer_weight_));
  } else {
    singer_weight_ = 0.0;
  }
}

void SpinPredictor::update_singer(double omega, double dt)
{
  const double tau_a = std::max(1e-3, cfg_.singer_tau_a);
  const double lambda = 1.0 / tau_a;
  const double sigma_a2 = cfg_.singer_sigma_a * cfg_.singer_sigma_a;
  const double x = lambda * dt;

  double f01 = 0.0;
  double f11 = 0.0;
  double q00 = 0.0;
  double q01 = 0.0;
  double q11 = 0.0;

  if (x < 1e-3) {
    const double x2 = x * x;
    const double x3 = x2 * x;
    const double x4 = x3 * x;
    const double x5 = x4 * x;
    f11 = 1.0 - x + 0.5 * x2 - x3 / 6.0;
    f01 = dt * (1.0 - 0.5 * x + x2 / 6.0 - x3 / 24.0);

    const double inv_l = tau_a;
    const double inv_l2 = tau_a * tau_a;
    q11 = sigma_a2 * (2.0 * x - 2.0 * x2 + (4.0 / 3.0) * x3 - (2.0 / 3.0) * x4);
    q01 = sigma_a2 * inv_l * (x2 - x3 + (7.0 / 12.0) * x4 - 0.25 * x5);
    q00 = sigma_a2 * inv_l2 * ((2.0 / 3.0) * x3 - 0.5 * x4 + (7.0 / 30.0) * x5);
  } else {
    const double e = std::exp(-x);
    const double e2 = e * e;
    f11 = e;
    f01 = (1.0 - e) * tau_a;

    const double inv_l = tau_a;
    const double inv_l2 = tau_a * tau_a;
    q11 = sigma_a2 * (1.0 - e2);
    q01 = sigma_a2 * inv_l * (1.0 - e) * (1.0 - e);
    q00 = sigma_a2 * inv_l2 * (2.0 * x - 3.0 + 4.0 * e - e2);
  }

  Eigen::Matrix2d F;
  F << 1.0, f01, 0.0, f11;
  Eigen::Matrix2d Q;
  Q << std::max(0.0, q00), q01, q01, std::max(0.0, q11);

  // 预测步
  s_ = F * s_;
  s_[1] = std::clamp(s_[1], -cfg_.singer_max_a, cfg_.singer_max_a);
  P_s_ = F * P_s_ * F.transpose() + Q;

  // Joseph 形式测量更新：z = omega, H = [1, 0]
  const double S = std::max(1e-9, P_s_(0, 0) + kSingerR);
  const Eigen::Vector2d K = P_s_.col(0) / S;
  const double innov = omega - s_[0];
  s_ += K * innov;
  s_[1] = std::clamp(s_[1], -cfg_.singer_max_a, cfg_.singer_max_a);

  Eigen::Matrix2d I_KH = Eigen::Matrix2d::Identity();
  I_KH(0, 0) -= K[0];
  I_KH(1, 0) -= K[1];
  P_s_ = I_KH * P_s_ * I_KH.transpose() + (K * K.transpose()) * kSingerR;
  P_s_ = 0.5 * (P_s_ + P_s_.transpose());

  // 连续同号角加速度滞回门控
  const double a = s_[1];
  const double abs_a = std::abs(a);
  const int sign_a = (a > 0.0) ? 1 : ((a < 0.0) ? -1 : 0);

  if (abs_a < cfg_.singer_exit_a || (singer_sign_ != 0 && sign_a != singer_sign_)) {
    singer_persist_s_ = 0.0;
    singer_persist_count_ = 0;
    singer_engaged_ = false;
    singer_sign_ = (abs_a >= cfg_.singer_exit_a) ? sign_a : 0;
  } else {
    if (singer_sign_ == 0) singer_sign_ = sign_a;
    singer_persist_s_ += dt;
    singer_persist_count_++;
    if (singer_persist_s_ >= 0.06 && abs_a > cfg_.singer_enter_a) {
      singer_engaged_ = true;
    }
  }
}

void SpinPredictor::update_validation_queue(double t_s, double prev_t, double prev_phi_unwrapped)
{
  const double dt_seg = t_s - prev_t;
  while (!val_queue_.empty() && val_queue_.front().t_target <= t_s) {
    const ValEntry entry = val_queue_.front();
    val_queue_.pop_front();

    // 在 [prev_t, t_s] 内因果线性插值真实展开相位，消除离散帧采样量化误差
    double alpha_interp = 1.0;
    if (dt_seg > 1e-6) {
      alpha_interp = std::clamp((entry.t_target - prev_t) / dt_seg, 0.0, 1.0);
    }
    const double phi_true = prev_phi_unwrapped + alpha_interp * (phi_unwrapped_ - prev_phi_unwrapped);

    const double e_base = phi_true - entry.phi_base;
    const double se_base = e_base * e_base;
    if (val_base_count_ == 0) {
      mse_base_ = se_base;
    } else {
      const double dt_v = std::clamp(entry.t_target - last_val_base_t_, 0.001, 0.25);
      const double a = 1.0 - std::exp(-dt_v / kValEmaTauS);
      mse_base_ += a * (se_base - mse_base_);
    }
    last_val_base_t_ = entry.t_target;
    val_base_count_++;

    if (entry.harm_ready) {
      const double e_harm = phi_true - entry.phi_harm;
      const double se_harm = e_harm * e_harm;
      if (val_harm_count_ == 0) {
        mse_harm_ = se_harm;
      } else {
        const double dt_v = std::clamp(entry.t_target - last_val_harm_t_, 0.001, 0.25);
        const double a = 1.0 - std::exp(-dt_v / kValEmaTauS);
        mse_harm_ += a * (se_harm - mse_harm_);
      }
      last_val_harm_t_ = entry.t_target;
      val_harm_count_++;
    }

    if (entry.singer_ready) {
      const double e_singer = phi_true - entry.phi_singer;
      const double se_singer = e_singer * e_singer;
      if (val_singer_count_ == 0) {
        mse_singer_ = se_singer;
      } else {
        const double dt_v = std::clamp(entry.t_target - last_val_singer_t_, 0.001, 0.25);
        const double a = 1.0 - std::exp(-dt_v / kValEmaTauS);
        mse_singer_ += a * (se_singer - mse_singer_);
      }
      last_val_singer_t_ = entry.t_target;
      val_singer_count_++;
    }
  }
}

void SpinPredictor::push_validation_entry(double t_s, double omega)
{
  if ((t_s - last_val_push_t_) < kValPushIntervalS) return;
  last_val_push_t_ = t_s;

  const double H = cfg_.val_horizon_s;
  ValEntry entry;
  entry.t_target = t_s + H;
  entry.phi_base = phi_unwrapped_ + omega * H;

  if (harm_gates_passed_) {
    const double t_start = (t_s - fit_t_) + cfg_.omega_lag_s;
    const double dphi_harm = eval_harmonic_integral(t_start + H) - eval_harmonic_integral(t_start);
    entry.phi_harm = phi_unwrapped_ + dphi_harm;
    entry.harm_ready = std::isfinite(entry.phi_harm);
  }

  entry.phi_singer = phi_unwrapped_ + eval_singer_dphi(H, omega);
  entry.singer_ready = std::isfinite(entry.phi_singer);

  val_queue_.push_back(entry);
  while (val_queue_.size() > 64) {
    val_queue_.pop_front();
  }
}

SpinPredictor::FitResult SpinPredictor::fit_at_freq(
  double f_hz, const std::vector<double> & tau, const std::vector<double> & y,
  const std::vector<double> & wt) const
{
  FitResult res;
  const size_t n = tau.size();
  if (n < 10) return res;

  const double wf = kTwoPi * f_hz;
  Eigen::Matrix<double, 5, 5> A = Eigen::Matrix<double, 5, 5>::Zero();
  Eigen::Matrix<double, 5, 1> rhs = Eigen::Matrix<double, 5, 1>::Zero();

  double w_sum = 0.0;
  double wy_sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double ang = wf * tau[i];
    const double c1 = std::cos(ang);
    const double s1 = std::sin(ang);
    const double c2 = c1 * c1 - s1 * s1;
    const double s2 = 2.0 * s1 * c1;
    const double wi = wt[i];
    const double yi = y[i];

    Eigen::Matrix<double, 5, 1> phi;
    phi << 1.0, c1, s1, c2, s2;

    // 仅累加下三角并对称拷贝，减少一半乘加
    for (int r = 0; r < 5; ++r) {
      const double wpr = wi * phi[r];
      rhs[r] += wpr * yi;
      for (int c = r; c < 5; ++c) {
        A(r, c) += wpr * phi[c];
      }
    }
    w_sum += wi;
    wy_sum += wi * yi;
  }

  for (int r = 0; r < 5; ++r) {
    for (int c = 0; c < r; ++c) {
      A(r, c) = A(c, r);
    }
  }

  A(0, 0) += kLambda0;
  A(1, 1) += kLambda1;
  A(2, 2) += kLambda1;
  A(3, 3) += kLambda2;
  A(4, 4) += kLambda2;

  Eigen::LDLT<Eigen::Matrix<double, 5, 5>> ldlt(A);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) return res;

  const Eigen::Matrix<double, 5, 1> beta = ldlt.solve(rhs);
  if (!beta.allFinite()) return res;

  const double y_mean = (w_sum > 1e-12) ? (wy_sum / w_sum) : 0.0;
  double rss_w = 0.0;
  double tss_w = 0.0;
  double rss_unw = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double ang = wf * tau[i];
    const double c1 = std::cos(ang);
    const double s1 = std::sin(ang);
    const double c2 = c1 * c1 - s1 * s1;
    const double s2 = 2.0 * s1 * c1;
    const double pred = beta[0] + beta[1] * c1 + beta[2] * s1 + beta[3] * c2 + beta[4] * s2;
    const double err = y[i] - pred;
    const double e2 = err * err;
    rss_w += wt[i] * e2;
    rss_unw += e2;
    const double dy = y[i] - y_mean;
    tss_w += wt[i] * dy * dy;
  }

  const double reg_pen =
    kLambda1 * (beta[1] * beta[1] + beta[2] * beta[2]) +
    kLambda2 * (beta[3] * beta[3] + beta[4] * beta[4]);

  res.valid = std::isfinite(rss_w) && std::isfinite(tss_w);
  res.f_hz = f_hz;
  res.score = rss_w + reg_pen;
  res.rss_w = rss_w;
  res.tss_w = tss_w;
  res.rss_unw = rss_unw;
  for (int i = 0; i < 5; ++i) res.beta[i] = beta[i];
  return res;
}

void SpinPredictor::run_harmonic_search(double t_now)
{
  last_search_t_ = t_now;

  // 动态窗口长度
  const double W = harm_locked_ ? std::clamp(1.8 / std::max(0.1, fit_f_), 2.5, kMaxWindowS) : 3.0;
  const double t0 = samples_.back().t;
  const double t_cut = t0 - W;

  std::vector<double> tau;
  std::vector<double> y;
  std::vector<double> wt;
  std::vector<const Sample *> win_samples;
  tau.reserve(samples_.size());
  y.reserve(samples_.size());
  wt.reserve(samples_.size());
  win_samples.reserve(samples_.size());

  for (const auto & s : samples_) {
    if (s.t < t_cut) continue;
    const double dt_s = s.t - t0;  // <= 0
    tau.push_back(dt_s);
    y.push_back(s.omega);
    wt.push_back(std::exp(dt_s / kWeightTauS));
    win_samples.push_back(&s);
  }

  const size_t n = tau.size();
  if (n < 20) return;
  const double span_used = tau.back() - tau.front();
  if (span_used < kMinSpanForSearchS) return;

  const double f_min = cfg_.f_min;
  const double f_max = cfg_.f_max;
  const double coarse_step = std::max(0.005, cfg_.coarse_step_hz);
  const double fine_step = 0.01;

  auto parabolic_refine = [&](double f0_c, double f_lo, double f_hi) -> FitResult {
    const double fm = std::max(f_lo, f0_c - fine_step);
    const double fp = std::min(f_hi, f0_c + fine_step);
    const FitResult rm = fit_at_freq(fm, tau, y, wt);
    const FitResult r0 = fit_at_freq(f0_c, tau, y, wt);
    const FitResult rp = fit_at_freq(fp, tau, y, wt);
    if (!r0.valid) return r0;
    if (rm.valid && rp.valid && std::abs(fp - f0_c - (f0_c - fm)) < 1e-6 && (fp - f0_c) > 1e-6) {
      const double denom = rm.score - 2.0 * r0.score + rp.score;
      if (denom > 1e-12) {
        const double step = fp - f0_c;
        const double shift = std::clamp(0.5 * (rm.score - rp.score) / denom * step, -step, step);
        const double f_ref = std::clamp(f0_c + shift, f_lo, f_hi);
        const FitResult rref = fit_at_freq(f_ref, tau, y, wt);
        if (rref.valid && rref.score <= r0.score) return rref;
      }
    }
    return r0;
  };

  FitResult best;
  const bool do_full = !harm_locked_ || (t0 - last_full_search_t_) >= 1.0;

  if (do_full) {
    last_full_search_t_ = t0;
    // 粗搜索
    double best_f = f_min;
    double best_score = std::numeric_limits<double>::infinity();
    for (double f = f_min; f <= f_max + 1e-9; f += coarse_step) {
      const double fc = std::min(f, f_max);
      const FitResult r = fit_at_freq(fc, tau, y, wt);
      if (r.valid && r.score < best_score) {
        best_score = r.score;
        best_f = fc;
      }
    }
    // 精搜索 ±0.05 Hz, 步长 0.01 Hz
    const double lo = std::max(f_min, best_f - 0.05);
    const double hi = std::min(f_max, best_f + 0.05);
    best_score = std::numeric_limits<double>::infinity();
    for (double f = lo; f <= hi + 1e-9; f += fine_step) {
      const double fc = std::min(f, hi);
      const FitResult r = fit_at_freq(fc, tau, y, wt);
      if (r.valid && r.score < best_score) {
        best_score = r.score;
        best_f = fc;
      }
    }
    best = parabolic_refine(best_f, f_min, f_max);
  } else {
    // 锁定后局部细搜 ±0.06 Hz
    const double lo = std::max(f_min, fit_f_ - 0.06);
    const double hi = std::min(f_max, fit_f_ + 0.06);
    double best_f = std::clamp(fit_f_, lo, hi);
    double best_score = std::numeric_limits<double>::infinity();
    for (double f = lo; f <= hi + 1e-9; f += fine_step) {
      const double fc = std::min(f, hi);
      const FitResult r = fit_at_freq(fc, tau, y, wt);
      if (r.valid && r.score < best_score) {
        best_score = r.score;
        best_f = fc;
      }
    }
    best = parabolic_refine(best_f, lo, hi);
  }

  if (!best.valid) {
    harm_gates_passed_ = false;
    harm_locked_ = false;
    val_harm_count_ = 0;
    return;
  }

  // Gate 2: 幅值门槛（防倍频跳变与恒速噪声误拟合）
  const double A1 = std::hypot(best.beta[1], best.beta[2]);
  const double A2 = std::hypot(best.beta[3], best.beta[4]);
  const double A_rms = std::sqrt(0.5 * (A1 * A1 + A2 * A2));
  const bool gate2 = (A_rms >= cfg_.min_amp_rms) && (A1 >= cfg_.min_amp_fund);

  // Gate 3: 拟合质量（无正则 R^2 与相对残差）
  const double r2 = (best.tss_w > 1e-6) ? (1.0 - best.rss_w / best.tss_w) : 0.0;
  const double rmse_fit = std::sqrt(best.rss_unw / static_cast<double>(n));
  const bool gate3 =
    (r2 >= cfg_.min_r2) && (A_rms > 1e-6) && ((rmse_fit / A_rms) < 0.48);

  // Gate 4: 周期覆盖与相邻搜索频率稳定性
  if (gate2 && gate3) {
    if (has_prev_f_ && std::abs(best.f_hz - prev_f_hat_) < cfg_.freq_stab_hz) {
      freq_stab_count_++;
    } else {
      freq_stab_count_ = 1;
    }
    prev_f_hat_ = best.f_hz;
    has_prev_f_ = true;
  } else {
    freq_stab_count_ = 0;
    has_prev_f_ = false;
  }
  const bool gate4 = (span_used * best.f_hz >= cfg_.min_cycles) && (freq_stab_count_ >= 2);

  // Gate 6: 平动泄漏排除（D_nuis = [1, vx, vy, los_rate]）
  double r2_nuis = 0.0;
  bool gate6 = true;
  if (gate2 && gate3) {
    Eigen::Matrix4d An = Eigen::Matrix4d::Zero();
    Eigen::Vector4d bn = Eigen::Vector4d::Zero();
    for (size_t i = 0; i < n; ++i) {
      const Sample * sp = win_samples[i];
      const double wi = wt[i];
      Eigen::Vector4d d;
      d << 1.0, sp->vx, sp->vy, sp->los_rate;
      An.noalias() += wi * (d * d.transpose());
      bn.noalias() += wi * sp->omega * d;
    }
    An.diagonal().array() += 1e-6;
    Eigen::LDLT<Eigen::Matrix4d> ldlt_n(An);
    if (ldlt_n.info() == Eigen::Success && ldlt_n.isPositive()) {
      const Eigen::Vector4d gn = ldlt_n.solve(bn);
      if (gn.allFinite()) {
        double rss_nuis = 0.0;
        for (size_t i = 0; i < n; ++i) {
          const Sample * sp = win_samples[i];
          const double pred = gn[0] + gn[1] * sp->vx + gn[2] * sp->vy + gn[3] * sp->los_rate;
          const double e = sp->omega - pred;
          rss_nuis += wt[i] * e * e;
        }
        r2_nuis = (best.tss_w > 1e-6) ? std::max(0.0, 1.0 - rss_nuis / best.tss_w) : 0.0;
        if (r2_nuis > 0.75 * r2 && best.rss_w > 0.65 * rss_nuis) {
          gate6 = false;
        }
      }
    }
  }

  fit_r2_ = r2;
  fit_r2_nuis_ = r2_nuis;

  if (gate2 && gate3 && gate6) {
    fit_t_ = t0;
    fit_f_ = best.f_hz;
    fit_beta_ = best.beta;
    const bool was_passed = harm_gates_passed_;
    harm_locked_ = gate4;
    harm_gates_passed_ = gate4;
    if (harm_gates_passed_ && !was_passed) {
      // 新锁定时重置谐波验证计数，等待因果样本累积
      val_harm_count_ = 0;
      mse_harm_ = 0.0;
    }
  } else {
    harm_locked_ = false;
    harm_gates_passed_ = false;
    harm_weight_ = 0.0;
    val_harm_count_ = 0;
  }
}

double SpinPredictor::eval_harmonic_omega(double tau) const
{
  const double wf = kTwoPi * fit_f_;
  const double ang = wf * tau;
  const double c1 = std::cos(ang);
  const double s1 = std::sin(ang);
  const double c2 = c1 * c1 - s1 * s1;
  const double s2 = 2.0 * s1 * c1;
  return fit_beta_[0] + fit_beta_[1] * c1 + fit_beta_[2] * s1 + fit_beta_[3] * c2 +
         fit_beta_[4] * s2;
}

double SpinPredictor::eval_harmonic_integral(double tau) const
{
  const double wf = kTwoPi * fit_f_;
  const double ang = wf * tau;
  const double c1 = std::cos(ang);
  const double s1 = std::sin(ang);
  const double c2 = c1 * c1 - s1 * s1;
  const double s2 = 2.0 * s1 * c1;
  return fit_beta_[0] * tau + (fit_beta_[1] * s1 - fit_beta_[2] * c1) / wf +
         (fit_beta_[3] * s2 - fit_beta_[4] * c2) / (2.0 * wf);
}

double SpinPredictor::eval_singer_dphi(double dt_ahead, double w_now) const
{
  const double tau_a = std::max(1e-3, cfg_.singer_tau_a);
  const double e = std::exp(-dt_ahead / tau_a);
  const double g = tau_a * dt_ahead - tau_a * tau_a * (1.0 - e);
  const double a_clamped = std::clamp(s_[1], -cfg_.singer_max_a, cfg_.singer_max_a);
  return w_now * dt_ahead + g * a_clamped;
}

double SpinPredictor::eval_singer_omega(double dt_ahead, double w_now) const
{
  const double tau_a = std::max(1e-3, cfg_.singer_tau_a);
  const double e = std::exp(-dt_ahead / tau_a);
  const double a_clamped = std::clamp(s_[1], -cfg_.singer_max_a, cfg_.singer_max_a);
  return w_now + tau_a * (1.0 - e) * a_clamped;
}

SpinPrediction SpinPredictor::predict(double dt_ahead, double base_dphi, double base_w) const
{
  SpinPrediction out;
  if (!cfg_.enabled || !has_last_ || std::abs(dt_ahead) <= 1e-4) return out;
  if (!std::isfinite(dt_ahead) || !std::isfinite(base_dphi) || !std::isfinite(base_w)) return out;

  if (harm_weight_ > kActiveWeightThresh && harm_gates_passed_) {
    const double t_start = (last_t_ - fit_t_) + cfg_.omega_lag_s;
    const double t_end = t_start + dt_ahead;
    const double dphi_cand = eval_harmonic_integral(t_end) - eval_harmonic_integral(t_start);
    const double w_cand = eval_harmonic_omega(t_end);
    if (!std::isfinite(dphi_cand) || !std::isfinite(w_cand)) return out;

    const double w = std::clamp(harm_weight_, 0.0, 1.0);
    const double delta =
      std::clamp(dphi_cand - base_dphi, -cfg_.max_phase_corr_rad, cfg_.max_phase_corr_rad);
    const double dw = w_cand - base_w;

    out.active = true;
    out.mode = 2;
    out.weight = w;
    out.dphi = base_dphi + w * delta;
    out.w_pred = base_w + w * dw;
    out.var_dphi_extra = w * (1.0 - w) * delta * delta;
    out.var_w_extra = w * (1.0 - w) * dw * dw;
    return out;
  }

  if (dt_ahead > kMinPredictDtS && singer_weight_ > kActiveWeightThresh && singer_engaged_) {
    const double dphi_cand = eval_singer_dphi(dt_ahead, last_w_);
    const double w_cand = eval_singer_omega(dt_ahead, last_w_);
    if (!std::isfinite(dphi_cand) || !std::isfinite(w_cand)) return out;

    const double w = std::clamp(singer_weight_, 0.0, 1.0);
    const double delta =
      std::clamp(dphi_cand - base_dphi, -cfg_.max_phase_corr_rad, cfg_.max_phase_corr_rad);
    const double dw = w_cand - base_w;

    out.active = true;
    out.mode = 1;
    out.weight = w;
    out.dphi = base_dphi + w * delta;
    out.w_pred = base_w + w * dw;
    out.var_dphi_extra = w * (1.0 - w) * delta * delta;
    out.var_w_extra = w * (1.0 - w) * dw * dw;
    return out;
  }

  return out;
}

}  // namespace auto_aim
