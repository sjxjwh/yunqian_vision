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
  Matrix6d F = Matrix6d::Identity();
  F.block<3, 3>(0, 3) = dt * I3;

  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;
  const double q = std::max(0.0, cfg_.jerk_psd);

  Matrix6d Q = Matrix6d::Zero();
  Q.block<3, 3>(0, 0) = (q * dt3 / 3.0) * I3;
  Q.block<3, 3>(0, 3) = (q * dt2 / 2.0) * I3;
  Q.block<3, 3>(3, 0) = Q.block<3, 3>(0, 3);
  Q.block<3, 3>(3, 3) = (q * dt) * I3;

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
  const Matrix6d & cov_va, double dt, double jerk_psd)
{
  Eigen::Matrix<double, 3, 6> J = Eigen::Matrix<double, 3, 6>::Zero();
  J.block<3, 3>(0, 0) = dt * Eigen::Matrix3d::Identity();
  J.block<3, 3>(0, 3) = (0.5 * dt * dt) * Eigen::Matrix3d::Identity();

  const double adt = std::abs(dt);
  const double adt5 = adt * adt * adt * adt * adt;
  Eigen::Matrix3d cov = J * cov_va * J.transpose();
  cov += (std::max(0.0, jerk_psd) * adt5 / 20.0) * Eigen::Matrix3d::Identity();
  cov = 0.5 * (cov + cov.transpose()).eval();
  return cov;
}

void BaseMotionEstimator::predict_displacement(
  double dt, Eigen::Vector3d & disp_out, Eigen::Matrix3d & cov_out) const
{
  disp_out = x_.head<3>() * dt + 0.5 * x_.tail<3>() * dt * dt;
  cov_out = propagate_displacement_cov(P_, dt, cfg_.jerk_psd);
}

}  // namespace tools
