#include "tools/base_motion_estimator.hpp"

#include <algorithm>
#include <cmath>

namespace tools
{

BaseMotionEstimator::BaseMotionEstimator(const BaseMotionConfig & cfg) : cfg_(cfg) { reset(); }

void BaseMotionEstimator::reset()
{
  last_ts_ns_ = 0;
  x_.setZero();
  P_.setZero();
  P_.block<3, 3>(0, 0) = 1.0 * Eigen::Matrix3d::Identity();
  P_.block<3, 3>(3, 3) = 25.0 * Eigen::Matrix3d::Identity();
  q_WB_ = Eigen::Quaterniond::Identity();
  omega_B_.setZero();
  initialized_ = false;
  vel_valid_ = false;
  acc_valid_ = false;
  slip_detected_ = false;
  degraded_ = false;
}

void BaseMotionEstimator::set_config(const BaseMotionConfig & cfg) { cfg_ = cfg; }

void BaseMotionEstimator::clamp_acc_norm()
{
  if (cfg_.max_acc_norm <= 0.0) return;
  const double an = x_.tail<3>().norm();
  if (!std::isfinite(an)) {
    x_.tail<3>().setZero();
    return;
  }
  if (an > cfg_.max_acc_norm && an > 1e-9) {
    x_.tail<3>() *= (cfg_.max_acc_norm / an);
  }
}

void BaseMotionEstimator::propagate_step(double dt)
{
  const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  const double h = dt;
  const double x = (cfg_.acc_tau_s > 0.0) ? (h / cfg_.acc_tau_s) : 0.0;

  double d = 1.0;
  double A = 1.0;
  double B = 0.5;
  double C = 1.0;
  double D = 1.0 / 3.0;
  if (x > 0.0) {
    d = std::exp(-x);
    A = -std::expm1(-x) / x;
    B = 0.5 * A * A;
    C = -std::expm1(-2.0 * x) / (2.0 * x);
    double S = 0.0;
    if (x < 0.1) {
      // Schur 补 S = D - B^2 / C 的 8 阶偶次 Horner 展开，避免小 x 浮点消减
      const double x2 = x * x;
      S = 691.0 / 79833600.0;
      S = -31.0 / 362880.0 + x2 * S;
      S = 17.0 / 20160.0 + x2 * S;
      S = -1.0 / 120.0 + x2 * S;
      S = 1.0 / 12.0 + x2 * S;
    } else {
      S = (1.0 - 2.0 * std::tanh(0.5 * x) / x) / (x * x);
    }
    D = B * B / C + S;
  }

  const double b = h * A;
  Matrix6d F = Matrix6d::Identity();
  F.block<3, 3>(0, 3) = b * I3;
  F.block<3, 3>(3, 3) = d * I3;

  const double h2 = h * h;
  const double h3 = h2 * h;
  const double q = std::max(0.0, cfg_.jerk_psd);

  const double qvv = q * h3 * D;
  const double qva = q * h2 * B;
  const double qaa = q * h * C;

  Matrix6d Q = Matrix6d::Zero();
  Q.block<3, 3>(0, 0) = qvv * I3;
  Q.block<3, 3>(0, 3) = qva * I3;
  Q.block<3, 3>(3, 0) = Q.block<3, 3>(0, 3);
  Q.block<3, 3>(3, 3) = qaa * I3;

  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;
  P_ = 0.5 * (P_ + P_.transpose()).eval();
  if (!x_.allFinite() || !P_.allFinite()) {
    reset();
    degraded_ = true;
  }
}

bool BaseMotionEstimator::propagate_to(int64_t ts_ns)
{
  if (!initialized_) return false;
  if (ts_ns < last_ts_ns_) return false;
  if (ts_ns == last_ts_ns_) return true;  // 允许同时间戳多传感器原子更新，不做重复预测

  const double dt = static_cast<double>(ts_ns - last_ts_ns_) * 1e-9;
  if (!std::isfinite(dt) || dt <= 0.0) return false;

  if (dt > cfg_.max_dt_s) {
    // 长断帧：重置加速度并同步清零交叉协方差 P_va / P_av，标记降级
    last_ts_ns_ = ts_ns;
    x_.tail<3>().setZero();
    P_.block<3, 3>(0, 0) += 0.5 * Eigen::Matrix3d::Identity();
    P_.block<3, 3>(0, 3).setZero();
    P_.block<3, 3>(3, 0).setZero();
    P_.block<3, 3>(3, 3) = 25.0 * Eigen::Matrix3d::Identity();
    P_ = 0.5 * (P_ + P_.transpose()).eval();
    acc_valid_ = false;
    degraded_ = true;
    return true;
  }

  propagate_step(dt);
  last_ts_ns_ = ts_ns;
  return true;
}

bool BaseMotionEstimator::apply_update_3d(
  const Eigen::Matrix<double, 3, 6> & H, const Eigen::Vector3d & z, const Eigen::Matrix3d & R)
{
  const Eigen::Vector3d y = z - H * x_;
  Eigen::Matrix3d S = H * P_ * H.transpose() + R;
  S = 0.5 * (S + S.transpose()).eval();

  Eigen::LDLT<Eigen::Matrix3d> ldlt(S);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
    degraded_ = true;
    return false;
  }

  // K = P H^T S^{-1}  <=>  S K^T = H P
  const Eigen::Matrix<double, 3, 6> HP = H * P_;
  const Eigen::Matrix<double, 6, 3> K = ldlt.solve(HP).transpose();
  if (!K.allFinite()) {
    degraded_ = true;
    return false;
  }

  x_ += K * y;
  // Joseph 形式保证对称半正定
  const Matrix6d I_KH = Matrix6d::Identity() - K * H;
  P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();
  P_ = 0.5 * (P_ + P_.transpose()).eval();

  if (!x_.allFinite() || !P_.allFinite()) {
    reset();
    degraded_ = true;
    return false;
  }
  return true;
}

bool BaseMotionEstimator::update_velocity(
  int64_t ts_ns, const Eigen::Vector3d & vel_W, const Eigen::Matrix3d & cov_v, bool slip_detected)
{
  if (!vel_W.allFinite() || !cov_v.allFinite()) return false;

  if (!initialized_) {
    last_ts_ns_ = ts_ns;
    x_.head<3>() = vel_W;
    x_.tail<3>().setZero();
    P_.setZero();
    P_.block<3, 3>(0, 0) =
      (cov_v.diagonal().minCoeff() > 0.0) ? cov_v
                                          : (cfg_.default_vel_var * Eigen::Matrix3d::Identity());
    P_.block<3, 3>(3, 3) = 25.0 * Eigen::Matrix3d::Identity();
    initialized_ = true;
    vel_valid_ = true;
    acc_valid_ = false;
    slip_detected_ = slip_detected;
    degraded_ = false;
    return true;
  }

  // 严格拒绝早于当前状态时刻的历史样本，允许同时间戳多传感器联合更新
  if (ts_ns < last_ts_ns_) return false;
  if (!propagate_to(ts_ns)) return false;

  Eigen::Matrix3d R =
    (cov_v.diagonal().minCoeff() > 0.0) ? cov_v
                                        : (cfg_.default_vel_var * Eigen::Matrix3d::Identity());
  if (slip_detected) {
    R *= std::max(1.0, cfg_.slip_vel_var_scale);
  }
  R = 0.5 * (R + R.transpose()).eval();

  Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
  H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
  if (!apply_update_3d(H, vel_W, R)) return false;

  vel_valid_ = true;
  slip_detected_ = slip_detected;
  degraded_ = slip_detected;
  return true;
}

bool BaseMotionEstimator::update_velocity_body_2d(
  int64_t ts_ns, const Eigen::Quaterniond & q_WB, const Eigen::Vector2d & vel_B_xy,
  const Eigen::Matrix2d & cov_v_B, bool slip_detected, double normal_vel_var)
{
  if (!q_WB.coeffs().allFinite() || q_WB.norm() < 1e-6) return false;
  if (!vel_B_xy.allFinite() || !cov_v_B.allFinite()) return false;

  const Eigen::Quaterniond qn = q_WB.normalized();
  const Eigen::Matrix3d R_WB = qn.toRotationMatrix();

  if (!initialized_) {
    last_ts_ns_ = ts_ns;
    x_.head<3>() = R_WB * Eigen::Vector3d(vel_B_xy.x(), vel_B_xy.y(), 0.0);
    x_.tail<3>().setZero();
    P_.setZero();
    const double v0_var =
      (cov_v_B.diagonal().minCoeff() > 0.0) ? cov_v_B.diagonal().maxCoeff() : cfg_.default_vel_var;
    P_.block<3, 3>(0, 0) = std::max(v0_var, 0.25) * Eigen::Matrix3d::Identity();
    P_.block<3, 3>(3, 3) = 25.0 * Eigen::Matrix3d::Identity();
    q_WB_ = qn;
    initialized_ = true;
    vel_valid_ = true;
    acc_valid_ = false;
    slip_detected_ = slip_detected;
    degraded_ = false;
    return true;
  }

  if (ts_ns < last_ts_ns_) return false;
  if (!propagate_to(ts_ns)) return false;

  Eigen::Matrix2d R_xy =
    (cov_v_B.diagonal().minCoeff() > 0.0) ? cov_v_B
                                          : (cfg_.default_vel_var * Eigen::Matrix2d::Identity());
  if (slip_detected) {
    R_xy *= std::max(1.0, cfg_.slip_vel_var_scale);
  }
  R_xy = 0.5 * (R_xy + R_xy.transpose()).eval();

  if (normal_vel_var > 0.0 && std::isfinite(normal_vel_var)) {
    // 车体法向软约束 v_{B,z} ≈ 0，避免纯 2D 轮速下 Z 轴速度方差保持初值污染板面 sigma_z；
    // 叠加姿态倾角误差速度泄漏项 v_xy^2 * sigma_tilt^2（取 1.0 deg ≈ 0.01745 rad），兼容高速斜坡。
    constexpr double kSigmaTiltRad = 0.017453292519943295;
    const double v_xy_sq = vel_B_xy.squaredNorm();
    const double n_var = normal_vel_var + v_xy_sq * kSigmaTiltRad * kSigmaTiltRad;
    Eigen::Matrix3d R_B = Eigen::Matrix3d::Zero();
    R_B.topLeftCorner<2, 2>() = R_xy;
    R_B(2, 2) = slip_detected ? (n_var * std::max(1.0, cfg_.slip_vel_var_scale)) : n_var;
    Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
    H.leftCols<3>() = R_WB.transpose();
    const Eigen::Vector3d z_B(vel_B_xy.x(), vel_B_xy.y(), 0.0);
    if (!apply_update_3d(H, z_B, R_B)) return false;
  } else {
    Eigen::Matrix<double, 2, 6> H = Eigen::Matrix<double, 2, 6>::Zero();
    H.leftCols<3>() = R_WB.transpose().topRows<2>();
    const Eigen::Vector2d y = vel_B_xy - H * x_;
    Eigen::Matrix2d S = H * P_ * H.transpose() + R_xy;
    S = 0.5 * (S + S.transpose()).eval();
    Eigen::LDLT<Eigen::Matrix2d> ldlt(S);
    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
      degraded_ = true;
      return false;
    }
    const Eigen::Matrix<double, 6, 2> K = ldlt.solve(H * P_).transpose();
    if (!K.allFinite()) {
      degraded_ = true;
      return false;
    }
    x_ += K * y;
    const Matrix6d I_KH = Matrix6d::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R_xy * K.transpose();
    P_ = 0.5 * (P_ + P_.transpose()).eval();
    if (!x_.allFinite() || !P_.allFinite()) {
      reset();
      degraded_ = true;
      return false;
    }
  }

  q_WB_ = qn;
  vel_valid_ = true;
  slip_detected_ = slip_detected;
  degraded_ = slip_detected;
  return true;
}

bool BaseMotionEstimator::update_acceleration(
  int64_t ts_ns, const Eigen::Vector3d & acc_W, const Eigen::Matrix3d & cov_a)
{
  if (!acc_W.allFinite() || !cov_a.allFinite()) return false;

  if (!initialized_) {
    last_ts_ns_ = ts_ns;
    x_.head<3>().setZero();
    x_.tail<3>() = acc_W;
    clamp_acc_norm();
    P_.setZero();
    P_.block<3, 3>(0, 0) = 4.0 * Eigen::Matrix3d::Identity();
    P_.block<3, 3>(3, 3) =
      (cov_a.diagonal().minCoeff() > 0.0) ? cov_a
                                          : (cfg_.default_acc_var * Eigen::Matrix3d::Identity());
    initialized_ = true;
    vel_valid_ = false;
    acc_valid_ = true;
    degraded_ = false;
    return true;
  }

  if (ts_ns < last_ts_ns_) return false;
  if (!propagate_to(ts_ns)) return false;

  Eigen::Matrix3d R =
    (cov_a.diagonal().minCoeff() > 0.0) ? cov_a
                                        : (cfg_.default_acc_var * Eigen::Matrix3d::Identity());
  R = 0.5 * (R + R.transpose()).eval();

  Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
  H.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
  if (!apply_update_3d(H, acc_W, R)) return false;

  acc_valid_ = true;
  degraded_ = false;
  return true;
}

bool BaseMotionEstimator::update_acceleration_body(
  int64_t ts_ns, const Eigen::Quaterniond & q_WB, const Eigen::Vector3d & specific_force_B,
  const Eigen::Vector3d & gravity_W, const Eigen::Matrix3d & cov_a_B)
{
  if (!q_WB.coeffs().allFinite() || q_WB.norm() < 1e-6) return false;
  if (!specific_force_B.allFinite() || !gravity_W.allFinite() || !cov_a_B.allFinite()) return false;

  const Eigen::Quaterniond qn = q_WB.normalized();
  const Eigen::Matrix3d R_WB = qn.toRotationMatrix();
  const Eigen::Vector3d acc_W = R_WB * specific_force_B - gravity_W;
  Eigen::Matrix3d cov_a_W = Eigen::Matrix3d::Zero();
  if (cov_a_B.diagonal().minCoeff() > 0.0) {
    cov_a_W = R_WB * cov_a_B * R_WB.transpose();
    cov_a_W = 0.5 * (cov_a_W + cov_a_W.transpose()).eval();
  }
  q_WB_ = qn;
  return update_acceleration(ts_ns, acc_W, cov_a_W);
}

void BaseMotionEstimator::set_attitude(
  const Eigen::Quaterniond & q_WB, const Eigen::Vector3d & omega_B)
{
  if (q_WB.coeffs().allFinite() && q_WB.norm() > 1e-6) {
    Eigen::Quaterniond qn = q_WB.normalized();
    // 保持四元数符号连续性
    if (q_WB_.dot(qn) < 0.0) qn.coeffs() = -qn.coeffs();
    q_WB_ = qn;
  }
  if (omega_B.allFinite()) {
    omega_B_ = omega_B;
  }
}

BaseMotionEstimate BaseMotionEstimator::estimate() const
{
  BaseMotionEstimate out;
  out.timestamp_ns = last_ts_ns_;
  out.velocity_W = x_.head<3>();
  // 加速度物理限幅置于输出端，避免破坏滤波器内部高斯后验均值与协方差一致性
  Eigen::Vector3d a_out = x_.tail<3>();
  if (cfg_.max_acc_norm > 0.0) {
    const double an = a_out.norm();
    if (!std::isfinite(an)) {
      a_out.setZero();
    } else if (an > cfg_.max_acc_norm && an > 1e-9) {
      a_out *= (cfg_.max_acc_norm / an);
    }
  }
  out.acceleration_W = a_out;
  out.orientation_WB = q_WB_;
  out.angular_velocity_B = omega_B_;
  out.normal_w = Eigen::Vector3d::UnitZ();
  out.normal_valid = false;
  if (q_WB_.coeffs().allFinite() && q_WB_.squaredNorm() >= 1e-12) {
    const Eigen::Quaterniond qn = q_WB_.normalized();
    const Eigen::Vector3d n = qn * Eigen::Vector3d::UnitZ();
    if (n.allFinite() && n.squaredNorm() >= 1e-12) {
      out.normal_w = n.normalized();
      out.normal_valid = true;
    }
  }
  out.covariance_pva.setZero();
  out.covariance_pva.block<6, 6>(3, 3) = P_;
  out.initialized = initialized_;
  out.velocity_valid = vel_valid_;
  out.acceleration_valid = acc_valid_;
  out.slip_detected = slip_detected_;
  out.degraded = degraded_;
  return out;
}

Eigen::Matrix3d BaseMotionEstimator::propagate_displacement_cov(
  const Matrix6d & cov_va, double dt, double jerk_psd, double acc_tau_s)
{
  const double adt = std::abs(dt);
  const double q = std::max(0.0, jerk_psd);
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();

  if (acc_tau_s > 1e-4) {
    const double lam = 1.0 / acc_tau_s;
    const double x = lam * adt;
    const double coeff_a =
      (x < 1e-3) ? (0.5 * adt * adt * (1.0 - x / 3.0 + x * x / 12.0))
                 : ((x + std::expm1(-x)) / (lam * lam));
    Eigen::Matrix<double, 3, 6> J = Eigen::Matrix<double, 3, 6>::Zero();
    J.block<3, 3>(0, 0) = dt * Eigen::Matrix3d::Identity();
    J.block<3, 3>(0, 3) = coeff_a * Eigen::Matrix3d::Identity();
    cov = J * cov_va * J.transpose();
    double q_var = 0.0;
    if (x < 0.1) {
      // f(x)/x^5 高阶 Horner 展开（消除小 x 截断跳变与浮点消减，x=0.1 时误差 ~1.4e-13）
      double s = -2024.0 / 479001600.0;
      s = 1002.0 / 39916800.0 + x * s;
      s = -492.0 / 3628800.0 + x * s;
      s = 238.0 / 362880.0 + x * s;
      s = -1.0 / 360.0 + x * s;
      s = 5.0 / 504.0 + x * s;
      s = -1.0 / 36.0 + x * s;
      s = 1.0 / 20.0 + x * s;
      const double t2 = adt * adt;
      q_var = q * t2 * t2 * adt * s;
    } else {
      const double ex = std::exp(-x);
      const double f = x * x * x / 3.0 - x * x + x - 2.0 * x * ex - 0.5 * std::expm1(-2.0 * x);
      q_var = q / std::pow(lam, 5) * std::max(0.0, f);
    }
    cov += q_var * Eigen::Matrix3d::Identity();
  } else {
    Eigen::Matrix<double, 3, 6> J = Eigen::Matrix<double, 3, 6>::Zero();
    J.block<3, 3>(0, 0) = dt * Eigen::Matrix3d::Identity();
    J.block<3, 3>(0, 3) = (0.5 * dt * dt) * Eigen::Matrix3d::Identity();
    const double adt5 = adt * adt * adt * adt * adt;
    cov = J * cov_va * J.transpose();
    cov += (q * adt5 / 20.0) * Eigen::Matrix3d::Identity();
  }

  cov = 0.5 * (cov + cov.transpose()).eval();
  return cov;
}

void BaseMotionEstimator::predict_displacement(
  double dt, Eigen::Vector3d & disp_out, Eigen::Matrix3d & cov_out) const
{
  if (cfg_.acc_tau_s > 1e-4 && dt >= 0.0) {
    const double lam = 1.0 / cfg_.acc_tau_s;
    const double x = lam * dt;
    const double coeff_a =
      (x < 1e-3) ? (0.5 * dt * dt * (1.0 - x / 3.0 + x * x / 12.0))
                 : ((x + std::expm1(-x)) / (lam * lam));
    disp_out = x_.head<3>() * dt + coeff_a * x_.tail<3>();
  } else {
    disp_out = x_.head<3>() * dt + 0.5 * x_.tail<3>() * dt * dt;
  }
  cov_out = propagate_displacement_cov(P_, dt, cfg_.jerk_psd, cfg_.acc_tau_s);
}

}  // namespace tools
