#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

#include "tools/base_motion_estimator.hpp"

namespace
{
void require(bool cond, const char * msg, int line)
{
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << msg << std::endl;
    std::exit(1);
  }
}
}  // namespace

#define CHECK(expr) require((expr), #expr, __LINE__)

int main()
{
  // Test 1: 常加速度精确跟踪
  {
    tools::BaseMotionEstimator est;
    const Eigen::Vector3d a_true(2.0, -3.5, 0.0);
    for (int k = 0; k <= 100; ++k) {
      const double t = k * 0.01;
      const int64_t ts = static_cast<int64_t>(t * 1e9);
      const Eigen::Vector3d v_true = a_true * t;
      CHECK(est.update_velocity(ts, v_true));
      CHECK(est.update_acceleration(ts + 1000, a_true));
    }
    const auto s = est.estimate();
    CHECK(s.initialized && s.velocity_valid && s.acceleration_valid && !s.degraded);
    CHECK((s.velocity_W - a_true * 1.0).norm() < 0.05);
    CHECK((s.acceleration_W - a_true).norm() < 0.05);
    std::cout << "[PASS] Test 1: constant acceleration tracking" << std::endl;
  }

  // Test 2: 0.4 Hz 正弦横移，轮速+IMU 融合显著优于纯轮速差分/ZOH
  {
    tools::BaseMotionEstimator est_vel_only;
    tools::BaseMotionEstimator est_fused;
    std::mt19937 rng(42);
    std::normal_distribution<double> n_vel(0.0, 0.03);
    std::normal_distribution<double> n_acc(0.0, 0.15);

    const double V = 1.5;
    const double omega = 2.0 * M_PI * 0.4;
    const double T = 0.16;
    double sq_zoh = 0.0, sq_vel = 0.0, sq_fus = 0.0;
    int cnt = 0;

    for (int k = 0; k < 500; ++k) {
      const double t = k * 0.01;
      const int64_t ts = static_cast<int64_t>(t * 1e9);
      const Eigen::Vector3d v_true(0.0, V * std::sin(omega * t), 0.0);
      const Eigen::Vector3d a_true(0.0, V * omega * std::cos(omega * t), 0.0);
      const Eigen::Vector3d v_meas(0.0, v_true.y() + n_vel(rng), 0.0);
      const Eigen::Vector3d a_meas(0.0, a_true.y() + n_acc(rng), 0.0);

      CHECK(est_vel_only.update_velocity(ts, v_meas));
      CHECK(est_fused.update_velocity(ts, v_meas));
      CHECK(est_fused.update_acceleration(ts + 1000, a_meas));

      if (k >= 50) {
        const double d_true = (V / omega) * (std::cos(omega * t) - std::cos(omega * (t + T)));
        Eigen::Vector3d dp_v, dp_f;
        Eigen::Matrix3d cov_v, cov_f;
        est_vel_only.predict_displacement(T, dp_v, cov_v);
        est_fused.predict_displacement(T, dp_f, cov_f);

        sq_zoh += std::pow(d_true - v_meas.y() * T, 2);
        sq_vel += std::pow(d_true - dp_v.y(), 2);
        sq_fus += std::pow(d_true - dp_f.y(), 2);
        cnt++;

        // 协方差必须对称正定
        CHECK((cov_f - cov_f.transpose()).norm() < 1e-10);
        Eigen::LDLT<Eigen::Matrix3d> ldlt(cov_f);
        CHECK(ldlt.info() == Eigen::Success && ldlt.isPositive());
      }
    }
    const double rmse_zoh = std::sqrt(sq_zoh / cnt) * 1000.0;
    const double rmse_vel = std::sqrt(sq_vel / cnt) * 1000.0;
    const double rmse_fus = std::sqrt(sq_fus / cnt) * 1000.0;
    std::cout << "[INFO] 0.4Hz dp(0.16s) RMSE: ZOH=" << rmse_zoh << "mm, vel_only=" << rmse_vel
              << "mm, vel+IMU=" << rmse_fus << "mm" << std::endl;
    CHECK(rmse_fus < rmse_zoh * 0.35);
    CHECK(rmse_fus < rmse_vel * 0.70);
    std::cout << "[PASS] Test 2: 0.4 Hz sine fusion outperforms ZOH & vel-only" << std::endl;
  }

  // Test 3: 非单调时间戳拒绝 & 打滑方差膨胀
  {
    tools::BaseMotionEstimator est;
    CHECK(est.update_velocity(10000000, Eigen::Vector3d(1.0, 0.0, 0.0)));
    CHECK(est.update_velocity(10000000, Eigen::Vector3d(1.0, 0.0, 0.0)));   // same ts allowed
    CHECK(!est.update_velocity(9000000, Eigen::Vector3d(9.0, 0.0, 0.0)));   // older ts rejected
    CHECK((est.estimate().velocity_W - Eigen::Vector3d(1.0, 0.0, 0.0)).norm() < 1e-9);

    CHECK(est.update_velocity(
      20000000, Eigen::Vector3d(5.0, 0.0, 0.0), Eigen::Matrix3d::Zero(), true));
    const auto s_slip = est.estimate();
    CHECK(s_slip.slip_detected && s_slip.degraded);
    // 打滑时应大幅压低对轮速跳变的信任（速度不应被拉到 5 m/s）
    CHECK(s_slip.velocity_W.x() < 2.5);
    std::cout << "[PASS] Test 3: non-monotonic ts guard & slip robustness" << std::endl;
  }

  // Test 4: 2D 车体系轮速观测（斜坡 15° 兼容，不错误置零世界系 vz）
  {
    tools::BaseMotionEstimator est;
    const double pitch = 15.0 * M_PI / 180.0;
    const Eigen::Quaterniond q_WB(Eigen::AngleAxisd(-pitch, Eigen::Vector3d::UnitY()));
    const Eigen::Vector2d v_B_xy(2.0, 0.0);
    const Eigen::Vector3d v_W_expected = q_WB.toRotationMatrix() * Eigen::Vector3d(2.0, 0.0, 0.0);
    for (int k = 0; k < 20; ++k) {
      CHECK(est.update_velocity_body_2d(k * 10000000LL, q_WB, v_B_xy));
    }
    const auto s = est.estimate();
    CHECK((s.velocity_W - v_W_expected).norm() < 0.05);
    CHECK(std::abs(s.velocity_W.z()) > 0.4);  // 坡道爬升非零 vz 必须被正确保留
    std::cout << "[PASS] Test 4: 2D body-frame wheel vel on 15 deg slope" << std::endl;
  }

  // Test 5: Singer/OU 模型在短时逼近 T^5/20，长时显著抑制 T^5 爆炸
  {
    const tools::BaseMotionEstimator::Matrix6d P0 = tools::BaseMotionEstimator::Matrix6d::Zero();
    const double q = 75.0;
    const auto cov_j_short = tools::BaseMotionEstimator::propagate_displacement_cov(P0, 0.001, q, 0.0);
    const auto cov_ou_short = tools::BaseMotionEstimator::propagate_displacement_cov(P0, 0.001, q, 0.10);
    CHECK(std::abs(cov_ou_short(0, 0) - cov_j_short(0, 0)) < cov_j_short(0, 0) * 0.05);

    const auto cov_j_far = tools::BaseMotionEstimator::propagate_displacement_cov(P0, 0.25, q, 0.0);
    const auto cov_ou_far = tools::BaseMotionEstimator::propagate_displacement_cov(P0, 0.25, q, 0.10);
    CHECK(cov_ou_far(0, 0) < cov_j_far(0, 0) * 0.40);
    std::cout << "[PASS] Test 5: Singer/OU T^5 -> T^3 variance bound (0.25s: "
              << std::sqrt(cov_j_far(0, 0)) * 1000.0 << "mm -> "
              << std::sqrt(cov_ou_far(0, 0)) * 1000.0 << "mm)" << std::endl;
  }

  // Test 6: 安全法向提取（平地/斜坡 15°/纯 yaw 不变/四元数取反不变/非法姿态忽略）
  {
    tools::BaseMotionEstimator est;
    const auto s0 = est.estimate();
    CHECK(s0.normal_valid);
    CHECK((s0.normal_w - Eigen::Vector3d::UnitZ()).norm() < 1e-12);

    const double pitch = 15.0 * M_PI / 180.0;
    const Eigen::Quaterniond q_pitch(Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()));
    est.set_attitude(q_pitch, Eigen::Vector3d::Zero());
    const auto sp = est.estimate();
    CHECK(sp.normal_valid);
    const Eigen::Vector3d n_exp(std::sin(pitch), 0.0, std::cos(pitch));
    CHECK((sp.normal_w - n_exp).norm() < 1e-12);

    // 四元数取反 (-q) 表示同一姿态，法向不变
    Eigen::Quaterniond q_neg = q_pitch;
    q_neg.coeffs() = -q_neg.coeffs();
    est.set_attitude(q_neg, Eigen::Vector3d::Zero());
    CHECK((est.estimate().normal_w - n_exp).norm() < 1e-12);

    // 绕法向纯 yaw 不变
    const Eigen::Quaterniond q_yaw(Eigen::AngleAxisd(1.23, Eigen::Vector3d::UnitZ()));
    est.set_attitude(q_yaw, Eigen::Vector3d::Zero());
    CHECK((est.estimate().normal_w - Eigen::Vector3d::UnitZ()).norm() < 1e-12);

    // 零/NaN 四元数不得覆盖已有合法法向
    est.set_attitude(q_pitch, Eigen::Vector3d::Zero());
    est.set_attitude(Eigen::Quaterniond(0.0, 0.0, 0.0, 0.0), Eigen::Vector3d::Zero());
    CHECK(est.estimate().normal_valid);
    CHECK((est.estimate().normal_w - n_exp).norm() < 1e-12);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    est.set_attitude(Eigen::Quaterniond(nan, 0.0, 0.0, 0.0), Eigen::Vector3d::Zero());
    CHECK(est.estimate().normal_valid);
    CHECK((est.estimate().normal_w - n_exp).norm() < 1e-12);
    std::cout << "[PASS] Test 6: BaseMotionEstimate normal_w extraction & guards" << std::endl;
  }

  std::cout << "ALL BASE MOTION ESTIMATOR TESTS PASSED!" << std::endl;
  return 0;
}
