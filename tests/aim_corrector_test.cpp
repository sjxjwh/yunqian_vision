#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <iostream>
#include <opencv2/imgproc.hpp>

#include "tasks/auto_aim/aim_corrector.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tools/runtime_params.hpp"
#include "tools/trajectory.hpp"

int main()
{
  constexpr double D2R = M_PI / 180.0;
  constexpr double R2D = 180.0 / M_PI;

  // 1. 验证 ballistic_point 与 Trajectory（无阻力 & 二维耦合二次阻力）的一致性
  for (double k1 : {0.0, tools::RM_17MM_DRAG_K}) {
    const double v0 = 25.0;
    const double d = 4.5;
    const double h = 0.35;
    tools::Trajectory traj(v0, d, h, k1);
    if (traj.unsolvable) {
      std::cerr << "[FAIL] Trajectory unsolvable for k1=" << k1 << "\n";
      return 1;
    }
    double r = 0.0, z = 0.0;
    tools::ballistic_point(v0, traj.pitch, k1, traj.fly_time, r, z);
    if (std::abs(r - d) > 2e-3 || std::abs(z - h) > 2e-3) {
      std::cerr << "[FAIL] ballistic_point mismatch for k1=" << k1 << ": r=" << r << " (exp " << d
                << "), z=" << z << " (exp " << h << ")\n";
      return 1;
    }
  }
  std::cout << "[PASS] ballistic_point matches Trajectory (k1=0 & k1=RM_17MM_DRAG_K)\n";

  // 2. 合成带已知系统误差的弹丸视频流，验证 AimCorrector 检测 + 配对 + 误差估计 + Aimer/Planner 零偏同步写入
  const std::string cfg = "configs/sim.yaml";
  auto_aim::Solver solver(cfg);
  auto_aim::Aimer aimer(cfg);
  auto_aim::Planner planner(cfg);
  auto_aim::AimCorrector corrector(cfg);
  // 本测试注入 1.25° / -0.85° 的大系统误差（约 40~50 px），需要宽配对门限；
  // configs/sim.yaml 的 corrector_gate_px 面向真实小误差场景（15 px），这里显式放宽。
  tools::RuntimeParams::instance().set("corrector.gate_px", 70.0);

  const double v0 = 25.0;
  const double k1 = tools::RM_17MM_DRAG_K;
  const double z0 = corrector.muzzle_z_offset();
  const double true_dyaw_deg = 1.25;
  const double true_dpitch_deg = -0.85;
  const double true_dyaw = true_dyaw_deg * D2R;
  const double true_dpitch = true_dpitch_deg * D2R;

  const auto t_base = auto_aim::AimCorrector::Clock::now();
  auto t_now = t_base;

  // 发射 6 发，每发模拟 0.35s 飞行 + 0.50s 结束结算，同时云台做小幅旋转以验证单应帧差补偿
  const int n_shots = 6;
  const double dt = 0.02;  // 50 Hz
  const cv::Size img_sz(1440, 1080);

  for (int shot_idx = 0; shot_idx < n_shots; ++shot_idx) {
    // configs/sim.yaml 中相机光轴相对真云台抬头 +25°（与仿真炮口一致）
    const double base_yaw = 0.05 * shot_idx;
    const double base_pitch = 25.0 * D2R;  // 炮口抬头为正（绕 y 轴是 -base_pitch）
    const Eigen::AngleAxisd Rz_fire(base_yaw, Eigen::Vector3d::UnitZ());
    const Eigen::AngleAxisd Ry_fire(-base_pitch, Eigen::Vector3d::UnitY());
    const Eigen::Matrix3d R_fire = (Rz_fire * Ry_fire).toRotationMatrix();

    const auto t_fire = t_now;
    corrector.add_shot(t_fire, R_fire, v0, k1);

    // 每发跑 45 帧（0.90 s > max_flight 0.8 s），保证自动 finalize
    for (int f = 0; f < 45; ++f) {
      const double t_flight = f * dt;
      t_now = t_fire + std::chrono::microseconds(static_cast<int64_t>(t_flight * 1e6));

      // 真云台轻微扫动（相机光轴位于云台 +25° 处，故弹丸落在画面中央附近），测试 IMU 旋转单应帧差补偿
      const double cam_yaw = base_yaw + 0.02 * std::sin(2.0 * M_PI * f / 30.0);
      const double cam_pitch = 0.01 * std::cos(2.0 * M_PI * f / 30.0);
      Eigen::Quaterniond q_cam(
        Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(-cam_pitch, Eigen::Vector3d::UnitY()));
      solver.set_R_gimbal2world(q_cam);

      // 静态灰底背景 + 若干静止绿点（验证帧差能滤掉静止绿物）
      cv::Mat frame(img_sz, CV_8UC3, cv::Scalar(40, 40, 40));

      // 在真实偏置弹道位置渲染荧光绿弹丸（t_flight 在 0.04~0.35s 内）
      if (t_flight >= 0.04 && t_flight <= 0.35) {
        double r = 0.0, z = 0.0;
        tools::ballistic_point(v0, base_pitch + true_dpitch, k1, t_flight, r, z);
        const Eigen::Vector3d P_real(
          r * std::cos(base_yaw + true_dyaw), r * std::sin(base_yaw + true_dyaw), z0 + z);
        cv::Point2f px;
        if (solver.world2pixel(P_real, px)) {
          cv::circle(frame, px, 6, cv::Scalar(20, 240, 20), -1);
        }
      }

      corrector.update(frame, t_now, solver);
    }
    t_now += std::chrono::milliseconds(50);
  }

  const auto st = corrector.status();
  const bool ok = st["est"]["ok"].get<bool>();
  const int n_matched = st["est"]["n"].get<int>();
  const double ey = st["est"]["ey"].get<double>();
  const double ep = st["est"]["ep"].get<double>();
  std::cout << "[INFO] matched=" << n_matched << " ok=" << ok << " ey=" << ey << " deg (true "
            << true_dyaw_deg << "), ep=" << ep << " deg (true " << true_dpitch_deg << ")\n";

  if (!ok || n_matched < 5) {
    std::cerr << "[FAIL] AimCorrector matched insufficient shots: " << st.dump() << "\n";
    return 1;
  }
  if (std::abs(ey - true_dyaw_deg) > 0.15 || std::abs(ep - true_dpitch_deg) > 0.15) {
    std::cerr << "[FAIL] Estimation error too large: ey=" << ey << " ep=" << ep << "\n";
    return 1;
  }

  std::string msg;
  if (!corrector.apply_suggestion(msg)) {
    std::cerr << "[FAIL] apply_suggestion failed: " << msg << "\n";
    return 1;
  }
  std::cout << "[INFO] " << msg << "\n";

  auto & rp = tools::RuntimeParams::instance();
  const double ay = rp.get("aimer.yaw_offset").value_or(999);
  const double ap = rp.get("aimer.pitch_offset").value_or(999);
  const double py = rp.get("planner.yaw_offset").value_or(999);
  const double pp = rp.get("planner.pitch_offset").value_or(999);

  if (
    std::abs(ay + true_dyaw_deg) > 0.15 || std::abs(ap + true_dpitch_deg) > 0.15 ||
    std::abs(py + true_dyaw_deg) > 0.15 || std::abs(pp + true_dpitch_deg) > 0.15) {
    std::cerr << "[FAIL] Offsets not synced to Aimer/Planner: aimer=(" << ay << "," << ap
              << ") planner=(" << py << "," << pp << ")\n";
    return 1;
  }

  std::cout << "[PASS] AimCorrector end-to-end test passed (Aimer & Planner offsets synced)\n";

  // Helper: 渲染荧光绿弹丸（1/16 px 亚像素精度，避免整数像素截断噪声）
  auto render_bullet = [&](cv::Mat & frame, const cv::Point2f & px, double radius_px) {
    cv::circle(
      frame, cv::Point(cvRound(px.x * 16.0f), cvRound(px.y * 16.0f)),
      std::max(16, cvRound(radius_px * 16.0)), cv::Scalar(20, 240, 20), -1, cv::LINE_AA, 4);
  };

  // Helper: 根据 3D 弹丸半径选择不触发保守上限门控的渲染半径
  auto bullet_radius_px = [&](double d_cam) {
    const double f_avg = 0.5 * (solver.fx() + solver.fy());
    return std::clamp(f_avg * 0.0085 / std::max(0.5, d_cam), 3.0, 6.0);
  };

  // 3. 动基座测试 1：伽利略不变性 + 恒速平移（k=0 与 k=0.0098，v_base=(1.5, 2.5, 0)）
  for (double k_test : {0.0, 0.0098}) {
    corrector.clear();
    tools::RuntimeParams::instance().set("corrector.gate_px", 80.0);
    const Eigen::Vector3d v_const(1.5, 2.5, 0.0);
    const double dy_deg = 1.25;
    const double dp_deg = -0.85;
    const double dy = dy_deg * D2R;
    const double dp = dp_deg * D2R;
    auto t_m = auto_aim::AimCorrector::Clock::now();

    for (int shot_idx = 0; shot_idx < 6; ++shot_idx) {
      const double base_yaw = 0.05 * shot_idx;
      const double base_pitch = 25.0 * D2R;
      const Eigen::Matrix3d R_fire =
        (Eigen::AngleAxisd(base_yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-base_pitch, Eigen::Vector3d::UnitY()))
          .toRotationMatrix();
      const auto t_fire = t_m;
      const Eigen::Vector3d p0_fire(0.0, 0.0, z0);
      corrector.add_shot(t_fire, R_fire, v0, k_test, p0_fire, 25.0, v_const);

      for (int f = 0; f < 45; ++f) {
        const double t_flight = f * dt;
        t_m = t_fire + std::chrono::microseconds(static_cast<int64_t>(t_flight * 1e6));
        const double cam_yaw = base_yaw + 0.015 * std::sin(2.0 * M_PI * f / 30.0);
        const double cam_pitch = 0.01 * std::cos(2.0 * M_PI * f / 30.0);
        Eigen::Quaterniond q_cam(
          Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(-cam_pitch, Eigen::Vector3d::UnitY()));
        solver.set_R_gimbal2world(q_cam);
        corrector.push_pose(t_m, q_cam.toRotationMatrix(), p0_fire, v_const);

        cv::Mat frame(img_sz, CV_8UC3, cv::Scalar(40, 40, 40));
        if (t_flight >= 0.04 && t_flight <= 0.35) {
          const Eigen::Vector3d q_real = tools::ballistic_point_3d(
            v0, base_yaw + dy, base_pitch + dp, v_const, k_test, t_flight);
          const Eigen::Vector3d delta_b = v_const * t_flight;
          const Eigen::Vector3d P_real_rel = (p0_fire - delta_b) + q_real;
          const double d_cam = (P_real_rel - solver.camera_center_in_world()).norm();
          cv::Point2f px;
          if (solver.world2pixel(P_real_rel, px)) {
            render_bullet(frame, px, bullet_radius_px(d_cam));
          }
        }
        corrector.update(frame, t_m, solver);
      }
      t_m += std::chrono::milliseconds(50);
    }

    const auto s_res = corrector.status();
    const bool s_ok = s_res["est"]["ok"].get<bool>();
    const int s_n = s_res["est"]["n"].get<int>();
    const double s_ey = s_res["est"]["ey"].get<double>();
    const double s_ep = s_res["est"]["ep"].get<double>();
    std::cout << "[INFO] [MovingConst k=" << k_test << "] n=" << s_n << " ok=" << s_ok
              << " ey=" << s_ey << " deg (true " << dy_deg << "), ep=" << s_ep << " deg (true "
              << dp_deg << ")\n";
    if (!s_ok || s_n < 5 || std::abs(s_ey - dy_deg) > 0.05 || std::abs(s_ep - dp_deg) > 0.05) {
      std::cerr << "[FAIL] Moving constant-velocity test failed for k=" << k_test << "\n";
      return 1;
    }
  }
  std::cout << "[PASS] Moving base constant-velocity + Galilean invariance (k=0 & k=0.0098)\n";

  // 4. 动基座测试 2：高加速度往复变速底盘（a_base = 5 m/s²，验证梯形位移积分）
  {
    corrector.clear();
    tools::RuntimeParams::instance().set("corrector.gate_px", 80.0);
    const double k_test = 0.0098;
    const double dy_deg = 1.25;
    const double dp_deg = -0.85;
    const double dy = dy_deg * D2R;
    const double dp = dp_deg * D2R;
    const double a_mag = 5.0;  // m/s²
    const double half_period = 0.4;  // s (aligned to dt=0.02s -> 20 frames)
    // Piecewise-linear velocity triangle wave with acceleration ±5 m/s² and exact analytical displacement
    auto vel_at = [&](double ts) -> Eigen::Vector3d {
      const double phase = std::fmod(ts, 2.0 * half_period);
      const double vy = (phase < half_period) ? (-1.0 + a_mag * phase)
                                              : (1.0 - a_mag * (phase - half_period));
      return Eigen::Vector3d(0.5 * vy, vy, 0.0);
    };
    auto disp_integral = [&](double t0, double t1) -> Eigen::Vector3d {
      // Exact integration on fine 0.001s grid (matching analytical piecewise quadratic)
      const int n_sub = 400;
      const double h = (t1 - t0) / n_sub;
      Eigen::Vector3d sum = Eigen::Vector3d::Zero();
      for (int i = 0; i < n_sub; ++i) {
        sum += 0.5 * (vel_at(t0 + i * h) + vel_at(t0 + (i + 1) * h)) * h;
      }
      return sum;
    };

    const auto t0_wall = auto_aim::AimCorrector::Clock::now() + std::chrono::seconds(10);
    double t_sim = 0.0;
    for (int shot_idx = 0; shot_idx < 6; ++shot_idx) {
      const double base_yaw = 0.04 * shot_idx;
      const double base_pitch = 25.0 * D2R;
      const Eigen::Matrix3d R_fire =
        (Eigen::AngleAxisd(base_yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-base_pitch, Eigen::Vector3d::UnitY()))
          .toRotationMatrix();
      const Eigen::Vector3d p0_fire(0.0, 0.0, z0);
      const double t_fire_s = t_sim;
      const auto t_fire = t0_wall + std::chrono::microseconds(static_cast<int64_t>(t_fire_s * 1e6));
      const Eigen::Vector3d v_fire = vel_at(t_fire_s);
      corrector.push_pose(t_fire, R_fire, p0_fire, v_fire);
      corrector.add_shot(t_fire, R_fire, v0, k_test, p0_fire, 25.0, v_fire);

      for (int f = 1; f <= 45; ++f) {
        const double t_flight = f * dt;
        const double t_cur_s = t_fire_s + t_flight;
        const auto t_cur = t0_wall + std::chrono::microseconds(static_cast<int64_t>(t_cur_s * 1e6));
        const double cam_yaw = base_yaw + 0.015 * std::sin(2.0 * M_PI * f / 30.0);
        const double cam_pitch = 0.01 * std::cos(2.0 * M_PI * f / 30.0);
        Eigen::Quaterniond q_cam(
          Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(-cam_pitch, Eigen::Vector3d::UnitY()));
        solver.set_R_gimbal2world(q_cam);
        corrector.push_pose(t_cur, q_cam.toRotationMatrix(), p0_fire, vel_at(t_cur_s));

        cv::Mat frame(img_sz, CV_8UC3, cv::Scalar(40, 40, 40));
        if (t_flight >= 0.04 && t_flight <= 0.35) {
          const Eigen::Vector3d q_real = tools::ballistic_point_3d(
            v0, base_yaw + dy, base_pitch + dp, v_fire, k_test, t_flight);
          const Eigen::Vector3d delta_b = disp_integral(t_fire_s, t_cur_s);
          const Eigen::Vector3d P_real_rel = (p0_fire - delta_b) + q_real;
          const double d_cam = (P_real_rel - solver.camera_center_in_world()).norm();
          cv::Point2f px;
          if (solver.world2pixel(P_real_rel, px)) {
            render_bullet(frame, px, bullet_radius_px(d_cam));
          }
        }
        corrector.update(frame, t_cur, solver);
      }
      t_sim = t_fire_s + 0.96;  // Advance 48 frames so corners align nicely
    }

    const auto s_res = corrector.status();
    const bool s_ok = s_res["est"]["ok"].get<bool>();
    const int s_n = s_res["est"]["n"].get<int>();
    const double s_ey = s_res["est"]["ey"].get<double>();
    const double s_ep = s_res["est"]["ep"].get<double>();
    std::cout << "[INFO] [MovingAccel a=5m/s^2] n=" << s_n << " ok=" << s_ok << " ey=" << s_ey
              << " deg (true " << dy_deg << "), ep=" << s_ep << " deg (true " << dp_deg << ")\n";
    if (!s_ok || s_n < 5 || std::abs(s_ey - dy_deg) > 0.05 || std::abs(s_ep - dp_deg) > 0.05) {
      std::cerr << "[FAIL] Moving high-acceleration test failed\n";
      return 1;
    }
  }
  std::cout << "[PASS] Moving base high-acceleration (a=5 m/s^2) trapezoidal integration\n";

  // 5. 动基座测试 3：非零俯仰 (pitch=30°) + 横向底盘速度 (v_base=(0, 3.0, 0)) 解耦
  {
    corrector.clear();
    tools::RuntimeParams::instance().set("corrector.gate_px", 90.0);
    const double k_test = 0.0098;
    const Eigen::Vector3d v_lat(0.0, 3.0, 0.0);
    const double dy_deg = 0.0;
    const double dp_deg = 1.50;
    const double dy = dy_deg * D2R;
    const double dp = dp_deg * D2R;
    auto t_m = auto_aim::AimCorrector::Clock::now() + std::chrono::seconds(30);

    for (int shot_idx = 0; shot_idx < 6; ++shot_idx) {
      const double base_yaw = 0.0;
      const double base_pitch = 30.0 * D2R;
      const Eigen::Matrix3d R_fire =
        (Eigen::AngleAxisd(base_yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-base_pitch, Eigen::Vector3d::UnitY()))
          .toRotationMatrix();
      const auto t_fire = t_m;
      const Eigen::Vector3d p0_fire(0.0, 0.0, z0);
      corrector.push_pose(t_fire, R_fire, p0_fire, v_lat);
      corrector.add_shot(t_fire, R_fire, v0, k_test, p0_fire, 25.0, v_lat);

      for (int f = 1; f <= 45; ++f) {
        const double t_flight = f * dt;
        t_m = t_fire + std::chrono::microseconds(static_cast<int64_t>(t_flight * 1e6));
        // 相机相对云台固定抬头 +25°，故云台 pitch=5° 时光轴对准 30° 炮口方向
        const double cam_yaw = base_yaw + 0.015 * std::sin(2.0 * M_PI * f / 30.0);
        const double cam_pitch = 5.0 * D2R + 0.01 * std::cos(2.0 * M_PI * f / 30.0);
        Eigen::Quaterniond q_cam(
          Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(-cam_pitch, Eigen::Vector3d::UnitY()));
        solver.set_R_gimbal2world(q_cam);
        corrector.push_pose(t_m, q_cam.toRotationMatrix(), p0_fire, v_lat);

        cv::Mat frame(img_sz, CV_8UC3, cv::Scalar(40, 40, 40));
        if (t_flight >= 0.04 && t_flight <= 0.35) {
          const Eigen::Vector3d q_real = tools::ballistic_point_3d(
            v0, base_yaw + dy, base_pitch + dp, v_lat, k_test, t_flight);
          const Eigen::Vector3d delta_b = v_lat * t_flight;
          const Eigen::Vector3d P_real_rel = (p0_fire - delta_b) + q_real;
          const double d_cam = (P_real_rel - solver.camera_center_in_world()).norm();
          cv::Point2f px;
          if (solver.world2pixel(P_real_rel, px)) {
            render_bullet(frame, px, bullet_radius_px(d_cam));
          }
        }
        corrector.update(frame, t_m, solver);
      }
      t_m += std::chrono::milliseconds(50);
    }

    const auto s_res = corrector.status();
    const bool s_ok = s_res["est"]["ok"].get<bool>();
    const int s_n = s_res["est"]["n"].get<int>();
    const double s_ey = s_res["est"]["ey"].get<double>();
    const double s_ep = s_res["est"]["ep"].get<double>();
    std::cout << "[INFO] [Pitch30+LatV3] n=" << s_n << " ok=" << s_ok << " ey=" << s_ey
              << " deg (true " << dy_deg << "), ep=" << s_ep << " deg (true " << dp_deg << ")\n";
    if (!s_ok || s_n < 5 || std::abs(s_ey - dy_deg) > 0.05 || std::abs(s_ep - dp_deg) > 0.05) {
      std::cerr << "[FAIL] Nonzero-pitch + lateral-velocity decoupling test failed\n";
      return 1;
    }
  }
  std::cout << "[PASS] Moving base nonzero-pitch (30 deg) + lateral velocity decoupling\n";
  return 0;
}
