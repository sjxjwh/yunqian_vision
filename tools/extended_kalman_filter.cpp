#include "extended_kalman_filter.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tools
{
ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  data["residual_yaw"] = 0.0;
  data["residual_pitch"] = 0.0;
  data["residual_distance"] = 0.0;
  data["residual_angle"] = 0.0;
  data["nis"] = 0.0;
  data["nees"] = 0.0;
  data["nis_fail"] = 0.0;
  data["nees_fail"] = 0.0;
  data["recent_nis_failures"] = 0.0;
}

Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  P = F * P * F.transpose() + Q;
  P = 0.5 * (P + P.transpose());
  x = f(x);
  return x;
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  return update(z, H, R, [&](const Eigen::VectorXd & x) { return H * x; }, z_subtract);
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract)
{
  Eigen::VectorXd x_prior = x;
  Eigen::VectorXd innovation = z_subtract(z, h(x_prior));
  Eigen::MatrixXd PHt = P * H.transpose();
  Eigen::MatrixXd S = H * PHt + R;
  S = 0.5 * (S + S.transpose());

  Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
  bool s_regularized = false;
  if (
    ldlt.info() != Eigen::Success || !ldlt.isPositive() ||
    ldlt.vectorD().minCoeff() <= 1e-12) {
    const double eps = 1e-9 * std::max(1.0, S.trace() / std::max<Eigen::Index>(1, z.size()));
    S.diagonal().array() += eps;
    ldlt.compute(S);
    s_regularized = true;
  }

  Eigen::VectorXd Sinv_nu = ldlt.solve(innovation);
  double nis = std::max(0.0, innovation.dot(Sinv_nu));
  Eigen::MatrixXd K = ldlt.solve(PHt.transpose()).transpose();
  Eigen::VectorXd dx = K * innovation;

  // Stable Computation of the Posterior Covariance (Joseph form)
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  Eigen::MatrixXd I_KH = I - K * H;
  P = I_KH * P * I_KH.transpose() + K * R * K.transpose();
  P = 0.5 * (P + P.transpose());
  x = x_add(x_prior, dx);

  last_dx = dx;
  last_innovation = innovation;
  last_K = K;
  last_S = S;
  last_nis = nis;
  last_S_regularized = s_regularized;

  Eigen::LDLT<Eigen::MatrixXd> p_ldlt(P);
  if (
    p_ldlt.info() != Eigen::Success || !p_ldlt.isPositive() ||
    p_ldlt.vectorD().minCoeff() <= 1e-12) {
    Eigen::MatrixXd P_reg = P;
    const double eps = 1e-9 * std::max(1.0, P.trace() / std::max<Eigen::Index>(1, x.size()));
    P_reg.diagonal().array() += eps;
    p_ldlt.compute(P_reg);
  }
  double nees = std::max(0.0, dx.dot(p_ldlt.solve(dx)));

  // NIS 卡方检验，抓残差大得不正常的更新。4 维保持原值 0.711；
  // 6 维及以上（含 8/9/16 维 UVL 多观测联合更新）按自由度 k 的 χ²(k) 95% 上分位（Wilson–Hilferty 近似）。
  double nis_threshold = 0.711;
  if (z.size() >= 6) {
    const double k = static_cast<double>(z.size());
    const double t = 1.0 - 2.0 / (9.0 * k) + 1.6448536 * std::sqrt(2.0 / (9.0 * k));
    nis_threshold = k * t * t * t;
  }
  last_nis_threshold = nis_threshold;
  const double nees_threshold = x.size() >= 13 ? 22.362 : 0.711;

  if (nis > nis_threshold) nis_count_++, data["nis_fail"] = 1;
  if (nees > nees_threshold) nees_count_++, data["nees_fail"] = 1;
  total_count_++;

  recent_nis_failures.push_back(nis > nis_threshold ? 1 : 0);

  if (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }

  int recent_failures = std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  double recent_rate = static_cast<double>(recent_failures) / recent_nis_failures.size();

  if (innovation.size() >= 4) {
    data["residual_yaw"] = innovation[0];
    data["residual_pitch"] = innovation[1];
    data["residual_distance"] = innovation[2];
    data["residual_angle"] = innovation[3];
  }
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;

  return x;
}

}  // namespace tools