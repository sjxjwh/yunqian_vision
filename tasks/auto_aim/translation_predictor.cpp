#include "translation_predictor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace auto_aim
{

namespace
{
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kGravity = 9.81;
constexpr double kMaxHarmWindowS = 4.5;
constexpr double kMinSpanForSearchS = 2.2;
constexpr double kMinSampleIntervalS = 0.04;  // ~25 Hz
constexpr double kMinDetrendedRmsM = 0.18;
constexpr double kMaxRotWindowS = 0.5;
constexpr double kSearchIntervalS = 0.25;
constexpr double kRidge = 1e-4;
constexpr double kValHorizonS = 0.20;
constexpr double kValPushIntervalS = 0.02;
constexpr double kValEmaTauS = 0.6;
constexpr double kMaxValQueue = 48;
constexpr double kHarmR2Lock = 0.85;
constexpr double kActiveWeightThresh = 0.05;
constexpr double kProbeSingerCap = 0.35;
constexpr int kMinValSamplesSinger = 5;
constexpr int kMinValSamplesHarm = 10;
constexpr double kFMinHz = 0.20;
constexpr double kFMaxHz = 1.20;
constexpr double kCoarseStepHz = 0.025;
}  // namespace

TranslationPredictor::TranslationPredictor(const TransPredictorConfig & cfg) : cfg_(cfg)
{
  reset();
}

void TranslationPredictor::set_config(const TransPredictorConfig & cfg)
{
  const bool was_enabled = cfg_.enabled;
  cfg_ = cfg;
  if (!cfg_.enabled || !was_enabled) {
    reset();
  }
}

void TranslationPredictor::reset()
{
  has_last_ = false;
  last_t_ = 0.0;
  last_meas_p_.setZero();
  last_meas_v_.setZero();
  last_rot_phase_ = 0.0;
  last_omega_ = 0.0;
  warmup_t0_ = 0.0;
  valid_updates_ = 0;
  last_cov_p_.setIdentity();

  s_.setZero();
  P_.setIdentity();
  P_ *= 0.01;

  accel_gate_on_ = false;
  mahal_gate_ = false;
  last_mahal_ = 0.0;
  accel_hist_.clear();
  gate3_ok_ = true;

  samples_.clear();
  rot_samples_.clear();

  val_queue_.clear();
  last_val_push_t_ = -1e9;
  last_val_cv_t_ = -1e9;
  last_val_singer_t_ = -1e9;
  last_val_harm_t_ = -1e9;
  mse_cv_ = 0.0;
  mse_singer_ = 0.0;
  mse_harm_ = 0.0;
  val_cv_count_ = 0;
  val_singer_count_ = 0;
  val_harm_count_ = 0;

  last_search_t_ = -1e9;
  fit_t_ = 0.0;
  fit_f_ = 0.5 * (kFMinHz + kFMaxHz);
  fit_beta_.setZero();
  fit_r2_ = 0.0;
  harm_locked_ = false;

  harm_weight_ = 0.0;
  singer_weight_ = 0.0;
  singer_engaged_ = false;
}

double TranslationPredictor::singer_c(double dt, double tau_a)
{
  const double x = dt / tau_a;
  if (std::abs(x) < 1e-3) {
    const double x2 = x * x;
    const double x3 = x2 * x;
    return dt * dt * (0.5 - x / 6.0 + x2 / 24.0 - x3 / 120.0);
  }
  return tau_a * dt - tau_a * tau_a * (1.0 - std::exp(-x));
}

double TranslationPredictor::singer_d(double dt, double tau_a)
{
  const double x = dt / tau_a;
  if (std::abs(x) < 1e-3) {
    const double x2 = x * x;
    const double x3 = x2 * x;
    const double x4 = x3 * x;
    return dt * (1.0 - x / 2.0 + x2 / 6.0 - x3 / 24.0 + x4 / 120.0);
  }
  return tau_a * (1.0 - std::exp(-x));
}

void TranslationPredictor::build_motion(
  double dt, double tau_a, double sigma_a, Eigen::Matrix<double, 6, 6> & Phi,
  Eigen::Matrix<double, 6, 6> & Q)
{
  const double tau = std::max(1e-3, tau_a);
  const double e = std::exp(-dt / tau);
  const double D = singer_d(dt, tau);
  const double C = singer_c(dt, tau);

  Eigen::Matrix3d F;
  F << 1.0, dt, C, 0.0, 1.0, D, 0.0, 0.0, e;

  const double qc = 2.0 * (1.0 / tau) * sigma_a * sigma_a;
  const double nodes[3] = {
    -std::sqrt(3.0 / 5.0), 0.0, std::sqrt(3.0 / 5.0)};
  const double weights[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

  Eigen::Matrix3d Qax = Eigen::Matrix3d::Zero();
  for (int k = 0; k < 3; ++k) {
    const double tk = 0.5 * dt * (1.0 + nodes[k]);
    const double wk = 0.5 * dt * weights[k];
    const double ek = std::exp(-tk / tau);
    const double Dk = singer_d(tk, tau);
    const double Ck = singer_c(tk, tau);
    Eigen::Vector3d v(Ck, Dk, ek);
    Qax.noalias() += (wk * qc) * (v * v.transpose());
  }
  Qax = 0.5 * (Qax + Qax.transpose());

  Phi.setZero();
  Q.setZero();
  const int ix[3] = {0, 2, 4};
  const int iy[3] = {1, 3, 5};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      Phi(ix[r], ix[c]) = F(r, c);
      Phi(iy[r], iy[c]) = F(r, c);
      Q(ix[r], ix[c]) = Qax(r, c);
      Q(iy[r], iy[c]) = Qax(r, c);
    }
  }
}

void TranslationPredictor::init_filter(const Eigen::Vector2d & p, const Eigen::Vector2d & v)
{
  const double sigma_a = (cfg_.mu_ground * kGravity) / std::sqrt(3.0);
  s_.setZero();
  s_[0] = p.x();
  s_[1] = p.y();
  s_[2] = v.x();
  s_[3] = v.y();
  P_.setZero();
  const double var_p = cfg_.pos_meas_std * cfg_.pos_meas_std;
  P_(0, 0) = var_p;
  P_(1, 1) = var_p;
  P_(2, 2) = 1.0;
  P_(3, 3) = 1.0;
  P_(4, 4) = sigma_a * sigma_a;
  P_(5, 5) = sigma_a * sigma_a;
}

void TranslationPredictor::update_singer_step(const Eigen::Vector2d & p, double dt)
{
  const double sigma_a = (cfg_.mu_ground * kGravity) / std::sqrt(3.0);
  const double a_hard_max = cfg_.burst_factor * cfg_.mu_ground * kGravity;
  const double tau = std::max(1e-3, cfg_.tau_a);

  Eigen::Matrix<double, 6, 6> Phi;
  Eigen::Matrix<double, 6, 6> Q;
  build_motion(dt, tau, sigma_a, Phi, Q);

  s_ = Phi * s_;
  P_ = Phi * P_ * Phi.transpose() + Q;
  P_ = 0.5 * (P_ + P_.transpose());

  // 位置观测更新：H = [I_2, 0, 0]
  const Eigen::Vector2d z = p;
  Eigen::Matrix2d S = P_.block<2, 2>(0, 0);
  const double r = cfg_.pos_meas_std * cfg_.pos_meas_std;
  S(0, 0) += r;
  S(1, 1) += r;
  S = 0.5 * (S + S.transpose());

  Eigen::LLT<Eigen::Matrix2d> llt(S);
  Eigen::Matrix<double, 6, 2> K = Eigen::Matrix<double, 6, 2>::Zero();
  if (llt.info() == Eigen::Success) {
    const Eigen::Matrix<double, 2, 6> PHt_T = P_.leftCols<2>().transpose();
    K = llt.solve(PHt_T).transpose();
  } else {
    K = P_.leftCols<2>() * S.inverse();
  }
  if (!K.allFinite()) {
    reset();
    return;
  }

  const Eigen::Vector2d innov = z - s_.head<2>();
  s_ += K * innov;

  Eigen::Matrix<double, 6, 6> I_KH = Eigen::Matrix<double, 6, 6>::Identity();
  I_KH.block<6, 2>(0, 0) -= K;

  Eigen::Matrix2d R = Eigen::Matrix2d::Zero();
  R(0, 0) = r;
  R(1, 1) = r;
  P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();
  P_ = 0.5 * (P_ + P_.transpose());

  // 球面硬限幅加速度
  Eigen::Vector2d a = s_.tail<2>();
  const double an = a.norm();
  if (!std::isfinite(an)) {
    reset();
    return;
  }
  if (an > a_hard_max && an > 1e-9) {
    s_.tail<2>() = a * (a_hard_max / an);
  }
  if (!s_.allFinite() || !P_.allFinite()) {
    reset();
  }
}

bool TranslationPredictor::evaluate_rotation_gate(double omega) const
{
  if (std::abs(omega) <= 2.0) return true;
  const int n = static_cast<int>(rot_samples_.size());
  if (n < 5) {
    // 旋转同步保护样本尚不足时保守压制
    return false;
  }

  const double t_ref = rot_samples_.back().t;
  Eigen::Matrix<double, 7, 7> A7 = Eigen::Matrix<double, 7, 7>::Zero();
  Eigen::Matrix<double, 7, 2> rhs7 = Eigen::Matrix<double, 7, 2>::Zero();

  // B = [1, tau, cos(theta), sin(theta), cos(4 theta), sin(4 theta), 0.5 tau^2]
  // 同时保存每个样本的基向量，便于残差评估。
  std::vector<Eigen::Matrix<double, 7, 1>> rows(n);
  std::vector<Eigen::Vector2d> ps(n);
  for (int i = 0; i < n; ++i) {
    const auto & rs = rot_samples_[i];
    const double tau = rs.t - t_ref;
    const double th = rs.rot_phase;
    const double c1 = std::cos(th);
    const double s1 = std::sin(th);
    const double c4 = std::cos(4.0 * th);
    const double s4 = std::sin(4.0 * th);
    Eigen::Matrix<double, 7, 1> phi;
    phi << 1.0, tau, c1, s1, c4, s4, 0.5 * tau * tau;
    rows[i] = phi;
    ps[i] = rs.p;
    A7.noalias() += phi * phi.transpose();
    rhs7.noalias() += phi * rs.p.transpose();
  }

  A7.diagonal().array() += 1e-9;

  Eigen::LDLT<Eigen::Matrix<double, 7, 7>> ldlt(A7);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) return false;
  const Eigen::Matrix<double, 7, 2> beta7 = ldlt.solve(rhs7);
  if (!beta7.allFinite()) return false;

  Eigen::Matrix<double, 6, 6> A6 = A7.topLeftCorner<6, 6>();
  Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt6(A6);
  if (ldlt6.info() != Eigen::Success || !ldlt6.isPositive()) return false;
  const Eigen::Matrix<double, 6, 2> beta6 = ldlt6.solve(rhs7.topRows<6>());
  if (!beta6.allFinite()) return false;

  double sse_full = 0.0;
  double sse_rot = 0.0;
  for (int i = 0; i < n; ++i) {
    const Eigen::Vector2d pred7 = (rows[i].transpose() * beta7).transpose();
    const Eigen::Vector2d pred6 = (rows[i].head<6>().transpose() * beta6).transpose();
    sse_full += (ps[i] - pred7).squaredNorm();
    sse_rot += (ps[i] - pred6).squaredNorm();
  }

  if (!std::isfinite(sse_full) || !std::isfinite(sse_rot)) return false;
  if (sse_rot <= 1e-9) return false;

  const double eta_obs = (sse_rot - sse_full) / sse_rot;
  const Eigen::Vector2d a_perp = beta7.row(6).transpose();

  const bool suppress = (eta_obs < 0.15) || (a_perp.norm() < 2.2);
  return !suppress;
}

void TranslationPredictor::update(
  double t_s, const Eigen::Vector2d & p, const Eigen::Vector2d & v, double rot_phase,
  double omega, const Eigen::Matrix2d & cov_p)
{
  if (!cfg_.enabled) return;

  // 异常检测：仅重置旁路，不影响主 EKF
  if (
    !std::isfinite(t_s) || !p.allFinite() || !v.allFinite() || !std::isfinite(rot_phase) ||
    !std::isfinite(omega) || !cov_p.allFinite()) {
    reset();
    return;
  }

  if (has_last_) {
    const double dt = t_s - last_t_;
    if (dt <= 0.0 || dt > 0.5) {
      reset();
    }
  }

  if (!has_last_) {
    has_last_ = true;
    last_t_ = t_s;
    last_meas_p_ = p;
    last_meas_v_ = v;
    last_rot_phase_ = rot_phase;
    last_omega_ = omega;
    last_cov_p_ = cov_p;
    warmup_t0_ = t_s;
    valid_updates_ = 0;
    accel_hist_.clear();
    init_filter(p, v);

    samples_.push_back(Sample{t_s, p});
    rot_samples_.push_back(RotSample{t_s, p, rot_phase});
    gate3_ok_ = evaluate_rotation_gate(omega);
    last_search_t_ = t_s;
    return;
  }

  const double dt = t_s - last_t_;
  const double prev_t = last_t_;
  const Eigen::Vector2d prev_p = last_meas_p_;
  const double prev_rot_phase = last_rot_phase_;

  last_t_ = t_s;
  last_meas_p_ = p;
  last_meas_v_ = v;
  last_rot_phase_ = rot_phase;
  last_omega_ = omega;
  last_cov_p_ = cov_p;
  valid_updates_++;

  // 1. Singer 预测 + 观测更新
  update_singer_step(p, dt);
  if (!has_last_) return;  // 更新中检测到异常，旁路已重置

  // 2. 滑窗样本降频入队（~25 Hz）
  bool rot_pushed = false;
  if (samples_.empty() || (t_s - samples_.back().t) >= kMinSampleIntervalS) {
    samples_.push_back(Sample{t_s, p});
    rot_samples_.push_back(RotSample{t_s, p, rot_phase});
    rot_pushed = true;
  }
  while (!samples_.empty() && (t_s - samples_.front().t) > kMaxHarmWindowS) {
    samples_.pop_front();
  }
  while (!rot_samples_.empty() && (t_s - rot_samples_.front().t) > kMaxRotWindowS) {
    rot_samples_.pop_front();
  }
  const bool prev_gate3_ok = gate3_ok_;
  if (std::abs(omega) <= 2.0) {
    gate3_ok_ = true;
  } else if (rot_pushed || rot_samples_.size() < 5) {
    gate3_ok_ = evaluate_rotation_gate(omega);
  } else {
    gate3_ok_ = prev_gate3_ok;
  }
  (void)prev_rot_phase;

  // 3. 门控：Gate 0 ~ Gate 3
  const bool gate0 = ((t_s - warmup_t0_) >= 0.25) && (valid_updates_ >= 20);

  const Eigen::Vector2d a_est = s_.tail<2>();
  const double a_mag = a_est.norm();
  if (a_mag > cfg_.accel_on_mps2) {
    accel_gate_on_ = true;
  } else if (a_mag < cfg_.accel_off_mps2) {
    accel_gate_on_ = false;
  }

  const Eigen::Matrix2d P_aa = P_.block<2, 2>(4, 4);
  Eigen::Matrix2d P_aa_reg = P_aa;
  P_aa_reg.diagonal().array() += 1e-12;
  double mahal = 0.0;
  Eigen::LLT<Eigen::Matrix2d> llt_aa(P_aa_reg);
  if (llt_aa.info() == Eigen::Success) {
    const Eigen::Vector2d sol = llt_aa.solve(a_est);
    mahal = a_est.dot(sol);
  }
  if (std::isfinite(mahal)) {
    last_mahal_ = mahal;
    mahal_gate_ = mahal > 12.0;
  } else {
    mahal_gate_ = false;
  }

  accel_hist_.push_back(a_est);
  while (accel_hist_.size() > 8) accel_hist_.pop_front();
  bool gate2 = false;
  if (accel_hist_.size() >= 8) {
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    double norm_sum = 0.0;
    for (const auto & aj : accel_hist_) {
      sum += aj;
      norm_sum += aj.norm();
    }
    const double rho = sum.norm() / (norm_sum + 1e-6);
    gate2 = rho > 0.78;
  }

  const bool gate1 = accel_gate_on_ && mahal_gate_;
  const bool gate3 = gate3_ok_;
  const bool singer_gate = gate0 && gate1 && gate2 && gate3;
  singer_engaged_ = singer_gate;

  // 4. 因果历史前瞻验证队列结算
  update_validation_queue(t_s, prev_t, prev_p, p);

  // 5. 2D 低频谐波搜索
  if (cfg_.enable_harmonic) {
    const double span =
      (samples_.size() >= 2) ? (samples_.back().t - samples_.front().t) : 0.0;
    if (
      samples_.size() >= 16 && span >= kMinSpanForSearchS &&
      (t_s - last_search_t_) >= kSearchIntervalS) {
      run_harmonic_search(t_s);
    }
  } else {
    harm_locked_ = false;
    harm_weight_ = 0.0;
  }

  // 6. 入队新的因果验证条目
  push_validation_entry(t_s, p, v);

  // 7. 平滑置信权重更新
  if (singer_gate) {
    if (val_singer_count_ >= kMinValSamplesSinger && val_cv_count_ >= kMinValSamplesSinger) {
      if (mse_singer_ < 0.85 * mse_cv_) {
        const double alpha_up = 1.0 - std::exp(-dt / 0.08);
        singer_weight_ += alpha_up * (1.0 - singer_weight_);
      } else if (mse_singer_ >= 0.95 * mse_cv_) {
        singer_weight_ *= std::exp(-dt / 0.05);
      }
    } else {
      const double alpha_up = 1.0 - std::exp(-dt / 0.08);
      singer_weight_ = std::min(kProbeSingerCap, singer_weight_ + alpha_up * (kProbeSingerCap - singer_weight_));
    }
  } else {
    singer_weight_ *= std::exp(-dt / 0.04);
  }
  if (singer_weight_ < 1e-4) singer_weight_ = 0.0;

  const bool harm_ok =
    harm_locked_ && (val_harm_count_ >= kMinValSamplesHarm) &&
    (val_cv_count_ >= kMinValSamplesHarm) && (mse_harm_ < 0.70 * mse_cv_);
  if (harm_ok) {
    const double alpha_up = 1.0 - std::exp(-dt / 0.08);
    harm_weight_ += alpha_up * (1.0 - harm_weight_);
  } else {
    harm_weight_ *= std::exp(-dt / 0.05);
  }
  if (harm_weight_ < 1e-4) harm_weight_ = 0.0;
}

void TranslationPredictor::update_validation_queue(
  double t_s, double prev_t, const Eigen::Vector2d & prev_p, const Eigen::Vector2d & cur_p)
{
  const double dt_seg = t_s - prev_t;
  while (!val_queue_.empty() && val_queue_.front().t_target <= t_s) {
    const ValEntry e = val_queue_.front();
    val_queue_.pop_front();

    double alpha_interp = 1.0;
    if (dt_seg > 1e-6) {
      alpha_interp = std::clamp((e.t_target - prev_t) / dt_seg, 0.0, 1.0);
    }
    const Eigen::Vector2d p_true = prev_p + alpha_interp * (cur_p - prev_p);

    {
      const double se = (p_true - e.p_cv).squaredNorm();
      if (val_cv_count_ == 0) {
        mse_cv_ = se;
      } else {
        const double dt_v = std::clamp(e.t_target - last_val_cv_t_, 0.001, 0.25);
        const double a = 1.0 - std::exp(-dt_v / kValEmaTauS);
        mse_cv_ += a * (se - mse_cv_);
      }
      last_val_cv_t_ = e.t_target;
      val_cv_count_++;
    }

    if (e.singer_ready) {
      const double se = (p_true - e.p_singer).squaredNorm();
      if (val_singer_count_ == 0) {
        mse_singer_ = se;
      } else {
        const double dt_v = std::clamp(e.t_target - last_val_singer_t_, 0.001, 0.25);
        const double a = 1.0 - std::exp(-dt_v / kValEmaTauS);
        mse_singer_ += a * (se - mse_singer_);
      }
      last_val_singer_t_ = e.t_target;
      val_singer_count_++;
    }

    if (e.harm_ready) {
      const double se = (p_true - e.p_harm).squaredNorm();
      if (val_harm_count_ == 0) {
        mse_harm_ = se;
      } else {
        const double dt_v = std::clamp(e.t_target - last_val_harm_t_, 0.001, 0.25);
        const double a = 1.0 - std::exp(-dt_v / kValEmaTauS);
        mse_harm_ += a * (se - mse_harm_);
      }
      last_val_harm_t_ = e.t_target;
      val_harm_count_++;
    }
  }
}

void TranslationPredictor::push_validation_entry(
  double t_s, const Eigen::Vector2d & p, const Eigen::Vector2d & v)
{
  if ((t_s - last_val_push_t_) < kValPushIntervalS) return;
  last_val_push_t_ = t_s;

  ValEntry e;
  e.t_target = t_s + kValHorizonS;
  e.p_cv = p + v * kValHorizonS;

  const double tau = std::max(1e-3, cfg_.tau_a);
  const double C = singer_c(kValHorizonS, tau);
  e.p_singer = s_.head<2>() + kValHorizonS * s_.segment<2>(2) + C * s_.tail<2>();
  e.singer_ready = e.p_singer.allFinite();

  if (harm_locked_) {
    // 因果验证队列对比的是同一观测通道在 [t_s, t_s + kValHorizonS] 的增量，不叠加 pos_lag_s
    const double t_start = t_s - fit_t_;
    const Eigen::Vector2d dp_h =
      eval_harmonic_pos(t_start + kValHorizonS) - eval_harmonic_pos(t_start);
    e.p_harm = p + dp_h;
    e.harm_ready = e.p_harm.allFinite();
  }

  val_queue_.push_back(e);
  while (val_queue_.size() > static_cast<size_t>(kMaxValQueue)) {
    val_queue_.pop_front();
  }
}

TranslationPredictor::FitResult TranslationPredictor::fit_harmonic_at_freq(
  double f_hz, const std::vector<double> & tau,
  const std::vector<Eigen::Vector2d> & ps) const
{
  FitResult res;
  const size_t n = tau.size();
  if (n < 8) return res;

  const double wf = kTwoPi * f_hz;
  Eigen::Matrix4d A0 = Eigen::Matrix4d::Zero();
  Eigen::Matrix<double, 4, 2> rhs = Eigen::Matrix<double, 4, 2>::Zero();
  double sum_p2 = 0.0;

  for (size_t i = 0; i < n; ++i) {
    const double ang = wf * tau[i];
    const double c = std::cos(ang);
    const double s = std::sin(ang);
    Eigen::Vector<double, 4> phi;
    phi << 1.0, tau[i], c, s;
    A0.noalias() += phi * phi.transpose();
    rhs.noalias() += phi * ps[i].transpose();
    sum_p2 += ps[i].squaredNorm();
  }

  Eigen::Matrix4d A = A0;
  A.diagonal().array() += kRidge;

  Eigen::LDLT<Eigen::Matrix4d> ldlt(A);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) return res;
  const Eigen::Matrix<double, 4, 2> beta = ldlt.solve(rhs);
  if (!beta.allFinite()) return res;

  const double quad = (beta.transpose() * A0 * beta).trace();
  const double linear = 2.0 * (beta.array() * rhs.array()).sum();
  const double rss = std::max(0.0, sum_p2 - linear + quad);
  if (!std::isfinite(rss)) return res;

  res.valid = true;
  res.f_hz = f_hz;
  res.rss = rss;
  res.beta = beta;
  return res;
}

void TranslationPredictor::run_harmonic_search(double t_now)
{
  (void)t_now;
  last_search_t_ = t_now;

  const double t0 = samples_.back().t;
  std::vector<double> tau;
  std::vector<Eigen::Vector2d> ps;
  tau.reserve(samples_.size());
  ps.reserve(samples_.size());

  for (const auto & s : samples_) {
    if (s.t < t0 - kMaxHarmWindowS) continue;
    tau.push_back(s.t - t0);  // <= 0
    ps.push_back(s.p);
  }
  const size_t n = tau.size();
  if (n < 16) return;
  const double span_used = tau.back() - tau.front();
  if (span_used < kMinSpanForSearchS) return;

  // 线性基线 [1, tau] 的最小二乘残差
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  Eigen::Vector2d sp = Eigen::Vector2d::Zero();
  Eigen::Vector2d stp = Eigen::Vector2d::Zero();
  for (size_t i = 0; i < n; ++i) {
    s0 += 1.0;
    s1 += tau[i];
    s2 += tau[i] * tau[i];
    sp += ps[i];
    stp += tau[i] * ps[i];
  }
  Eigen::Matrix2d M;
  M << s0, s1, s1, s2;
  M.diagonal().array() += 1e-9;
  Eigen::Matrix<double, 2, 2> rhs_lin;
  rhs_lin.row(0) = sp.transpose();
  rhs_lin.row(1) = stp.transpose();
  Eigen::LDLT<Eigen::Matrix2d> ldlt_lin(M);
  if (ldlt_lin.info() != Eigen::Success || !ldlt_lin.isPositive()) return;
  const Eigen::Matrix<double, 2, 2> beta_lin = ldlt_lin.solve(rhs_lin);
  if (!beta_lin.allFinite()) return;

  double rss_lin = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector2d pred = beta_lin.row(0).transpose() + tau[i] * beta_lin.row(1).transpose();
    rss_lin += (ps[i] - pred).squaredNorm();
  }
  if (!std::isfinite(rss_lin)) return;

  const double rms_detrended = std::sqrt(std::max(0.0, rss_lin) / static_cast<double>(n));
  if (rms_detrended <= kMinDetrendedRmsM) {
    harm_locked_ = false;
    val_harm_count_ = 0;
    mse_harm_ = 0.0;
    return;
  }

  // 粗扫 [0.20, 1.20] Hz，步长 0.025 Hz（逐样本旋转递推，避免重复三角调用）
  const int n_grid = static_cast<int>(std::floor((kFMaxHz - kFMinHz) / kCoarseStepHz + 0.5)) + 1;
  std::vector<Eigen::Matrix4d> A_grid(n_grid, Eigen::Matrix4d::Zero());
  std::vector<Eigen::Matrix<double, 4, 2>> rhs_grid(
    n_grid, Eigen::Matrix<double, 4, 2>::Zero());
  double sum_p2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double tau_i = tau[i];
    sum_p2 += ps[i].squaredNorm();
    const double ang0 = kTwoPi * kFMinHz * tau_i;
    const double dang = kTwoPi * kCoarseStepHz * tau_i;
    double c = std::cos(ang0);
    double s = std::sin(ang0);
    const double cd = std::cos(dang);
    const double sd = std::sin(dang);
    for (int k = 0; k < n_grid; ++k) {
      Eigen::Vector<double, 4> phi;
      phi << 1.0, tau_i, c, s;
      A_grid[k].noalias() += phi * phi.transpose();
      rhs_grid[k].noalias() += phi * ps[i].transpose();
      const double cn = c * cd - s * sd;
      const double sn = s * cd + c * sd;
      c = cn;
      s = sn;
    }
  }

  FitResult best;
  best.rss = std::numeric_limits<double>::infinity();
  double best_f = kFMinHz;
  for (int k = 0; k < n_grid; ++k) {
    const double fc = kFMinHz + k * kCoarseStepHz;
    const Eigen::Matrix4d & A0 = A_grid[k];
    Eigen::Matrix4d A = A0;
    A.diagonal().array() += kRidge;
    Eigen::LDLT<Eigen::Matrix4d> ldlt(A);
    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) continue;
    const Eigen::Matrix<double, 4, 2> beta = ldlt.solve(rhs_grid[k]);
    if (!beta.allFinite()) continue;
    const double quad = (beta.transpose() * A0 * beta).trace();
    const double linear = 2.0 * (beta.array() * rhs_grid[k].array()).sum();
    const double rss = std::max(0.0, sum_p2 - linear + quad);
    if (std::isfinite(rss) && rss < best.rss) {
      best.valid = true;
      best.f_hz = fc;
      best.rss = rss;
      best.beta = beta;
      best_f = fc;
    }
  }
  if (!best.valid) {
    harm_locked_ = false;
    val_harm_count_ = 0;
    mse_harm_ = 0.0;
    return;
  }

  // 局部黄金分割精化
  const double gr = 0.6180339887498949;
  double lo = std::max(kFMinHz, best_f - kCoarseStepHz);
  double hi = std::min(kFMaxHz, best_f + kCoarseStepHz);
  double c = hi - gr * (hi - lo);
  double d = lo + gr * (hi - lo);
  FitResult fc_r = fit_harmonic_at_freq(c, tau, ps);
  FitResult fd_r = fit_harmonic_at_freq(d, tau, ps);
  FitResult refined = best;
  for (int it = 0; it < 8; ++it) {
    if (fc_r.valid && (!fd_r.valid || fc_r.rss < fd_r.rss)) {
      hi = d;
      d = c;
      fd_r = fc_r;
      c = hi - gr * (hi - lo);
      fc_r = fit_harmonic_at_freq(c, tau, ps);
      if (fc_r.valid && fc_r.rss < refined.rss) refined = fc_r;
    } else {
      lo = c;
      c = d;
      fc_r = fd_r;
      d = lo + gr * (hi - lo);
      fd_r = fit_harmonic_at_freq(d, tau, ps);
      if (fd_r.valid && fd_r.rss < refined.rss) refined = fd_r;
    }
  }
  if (refined.valid && refined.rss <= best.rss) best = refined;

  const double r2 = (rss_lin > 1e-9) ? (1.0 - best.rss / rss_lin) : 0.0;
  fit_r2_ = r2;

  if (r2 > kHarmR2Lock) {
    const bool was_locked = harm_locked_;
    fit_t_ = t0;
    fit_f_ = best.f_hz;
    fit_beta_ = best.beta;
    harm_locked_ = true;
    if (!was_locked) {
      val_harm_count_ = 0;
      mse_harm_ = 0.0;
    }
  } else {
    harm_locked_ = false;
    val_harm_count_ = 0;
    mse_harm_ = 0.0;
  }
}

Eigen::Vector2d TranslationPredictor::eval_harmonic_pos(double tau) const
{
  const double wf = kTwoPi * fit_f_;
  const double ang = wf * tau;
  const double c = std::cos(ang);
  const double s = std::sin(ang);
  return fit_beta_.row(0).transpose() + tau * fit_beta_.row(1).transpose() +
         c * fit_beta_.row(2).transpose() + s * fit_beta_.row(3).transpose();
}

Eigen::Vector2d TranslationPredictor::eval_harmonic_vel(double tau) const
{
  const double wf = kTwoPi * fit_f_;
  const double ang = wf * tau;
  const double c = std::cos(ang);
  const double s = std::sin(ang);
  return fit_beta_.row(1).transpose() - wf * s * fit_beta_.row(2).transpose() +
         wf * c * fit_beta_.row(3).transpose();
}

TransPrediction TranslationPredictor::predict(
  double dt_ahead, const Eigen::Vector2d & p_now, const Eigen::Vector2d & v_now) const
{
  TransPrediction out;
  if (!cfg_.enabled || !has_last_ || !std::isfinite(dt_ahead)) return out;
  if (!p_now.allFinite() || !v_now.allFinite()) return out;

  if (harm_weight_ > kActiveWeightThresh && harm_locked_ && std::abs(dt_ahead) > 1e-4) {
    // 起点严格对齐当前观测锚点 last_t_，可选 pos_lag_s 仅叠加到目标时刻 t_end，避免首尾同移造成相位错位
    const double t_start = last_t_ - fit_t_;
    const double t_end = t_start + dt_ahead + cfg_.pos_lag_s;
    const Eigen::Vector2d dp_cand = eval_harmonic_pos(t_end) - eval_harmonic_pos(t_start);
    const Eigen::Vector2d v_cand = eval_harmonic_vel(t_end);
    if (!dp_cand.allFinite() || !v_cand.allFinite()) return out;

    Eigen::Vector2d diff = dp_cand - v_now * dt_ahead;
    const double dn = diff.norm();
    if (dn > cfg_.max_pos_corr_m && dn > 1e-9) {
      diff *= cfg_.max_pos_corr_m / dn;
    }
    const double w = std::clamp(harm_weight_, 0.0, 1.0);

    out.active = true;
    out.mode = 2;
    out.weight = w;
    out.dp = v_now * dt_ahead + w * diff;
    out.v_pred = v_now + w * (v_cand - v_now);
    out.cov_extra = w * (1.0 - w) * (diff * diff.transpose());
    return out;
  }

  if (dt_ahead > 0.03 && singer_weight_ > kActiveWeightThresh) {
    const double tau = std::max(1e-3, cfg_.tau_a);
    const Eigen::Vector2d p_s = s_.head<2>();
    const Eigen::Vector2d v_s = s_.segment<2>(2);
    const Eigen::Vector2d a_s = s_.tail<2>();
    const Eigen::Vector2d dp_cand =
      (p_s - p_now) + dt_ahead * (v_s - v_now) + singer_c(dt_ahead, tau) * a_s +
      v_now * dt_ahead;
    const Eigen::Vector2d v_s_pred = v_s + singer_d(dt_ahead, tau) * a_s;
    if (!dp_cand.allFinite() || !v_s_pred.allFinite()) return out;

    const double t_sm = std::clamp((dt_ahead - 0.03) / (0.10 - 0.03), 0.0, 1.0);
    const double smooth = t_sm * t_sm * (3.0 - 2.0 * t_sm);
    const double w = std::clamp(smooth * singer_weight_, 0.0, 1.0);

    Eigen::Vector2d diff = dp_cand - v_now * dt_ahead;
    const double dn = diff.norm();
    if (dn > cfg_.max_pos_corr_m && dn > 1e-9) {
      diff *= cfg_.max_pos_corr_m / dn;
    }

    out.active = true;
    out.mode = 1;
    out.weight = w;
    out.dp = v_now * dt_ahead + w * diff;
    out.v_pred = v_now + w * (v_s_pred - v_now);
    out.cov_extra = w * (1.0 - w) * (diff * diff.transpose());
    return out;
  }

  return out;
}

}  // namespace auto_aim
