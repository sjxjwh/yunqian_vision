#include "aim_corrector.hpp"

#include <cstdlib>
#include <fmt/format.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc.hpp>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/runtime_params.hpp"
#include "tools/trajectory.hpp"

namespace auto_aim
{
namespace
{
constexpr double R2D = 180.0 / M_PI;

double median(std::vector<double> v)
{
  if (v.empty()) return 0;
  const size_t m = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + m, v.end());
  double hi = v[m];
  if (v.size() % 2) return hi;
  return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + m));
}

// 1.4826 * MAD ≈ 正态分布的 σ
double robust_sigma(const std::vector<double> & v, double med)
{
  if (v.size() < 2) return 0;
  std::vector<double> d;
  d.reserve(v.size());
  for (double x : v) d.push_back(std::abs(x - med));
  return 1.4826 * median(d);
}

double yaml_or(const YAML::Node & y, const char * k, double def)
{
  return y[k] ? y[k].as<double>() : def;
}

double seconds(AimCorrector::Clock::duration d) { return std::chrono::duration<double>(d).count(); }
}  // namespace

// ============================== BulletDetector ==============================

BulletDetector::BulletDetector()
{
  auto & rp = tools::RuntimeParams::instance();
  rp.add(
    "bullet.h_lo", "弹丸 H 下限 (OpenCV 0~180)", 0, 180, [this] { return h_lo; },
    [this](double v) { h_lo = v; }, "bullet_h_lo", 1);
  rp.add(
    "bullet.h_hi", "弹丸 H 上限", 0, 180, [this] { return h_hi; },
    [this](double v) { h_hi = v; }, "bullet_h_hi", 1);
  rp.add(
    "bullet.s_min", "弹丸 S 下限", 0, 255, [this] { return s_min; },
    [this](double v) { s_min = v; }, "bullet_s_min", 1);
  rp.add(
    "bullet.v_min", "弹丸 V 下限", 0, 255, [this] { return v_min; },
    [this](double v) { v_min = v; }, "bullet_v_min", 1);
  rp.add(
    "bullet.diff", "帧差阈值（越小越敏感）", 0, 255, [this] { return diff_thresh; },
    [this](double v) { diff_thresh = v; }, "bullet_diff", 1);
  rp.add(
    "bullet.min_area", "最小面积 (px)", 1, 500, [this] { return min_area; },
    [this](double v) { min_area = v; }, "bullet_min_area", 1);
  rp.add(
    "bullet.max_area", "最大面积 (px)", 10, 20000, [this] { return max_area; },
    [this](double v) { max_area = v; }, "bullet_max_area", 1);
  rp.add(
    "bullet.min_fill", "最小圆度（面积/外接圆）", 0, 1, [this] { return min_fill; },
    [this](double v) { min_fill = v; }, "bullet_min_fill");
}

std::vector<BulletBlob> BulletDetector::feed(
  const cv::Mat & bgr, const Eigen::Matrix3d & R_c2w, const cv::Mat & K,
  const std::vector<cv::Rect> & rois, const std::vector<BulletBlob> & keep)
{
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<BulletBlob> out;

  if (has_prev_ && !rois.empty() && prev_.size() == bgr.size()) {
    Eigen::Matrix3d Kd;
    cv::cv2eigen(K, Kd);
    // 上一帧像素 → 当前帧像素（纯旋转单应；相机平移相对背景距离可忽略）
    const Eigen::Matrix3d H = Kd * (R_c2w.transpose() * prev_R_) * Kd.inverse();
    const cv::Rect full(0, 0, bgr.cols, bgr.rows);
    const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3});

    for (const auto & roi0 : rois) {
      const cv::Rect roi = roi0 & full;
      if (roi.width < 4 || roi.height < 4) continue;

      Eigen::Matrix3d T;
      T << 1, 0, -roi.x, 0, 1, -roi.y, 0, 0, 1;
      // 只把上一帧里会被采样到的那一小块喂给 warpPerspective（外扩 3 px 保双线性邻域一致）
      const Eigen::Matrix3d M = T * H;  // 上一帧像素 → ROI 像素
      const Eigen::Matrix3d Mi = M.inverse();
      double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
      for (const auto & c : {Eigen::Vector3d(0, 0, 1), Eigen::Vector3d(roi.width, 0, 1),
                             Eigen::Vector3d(0, roi.height, 1),
                             Eigen::Vector3d(roi.width, roi.height, 1)}) {
        const Eigen::Vector3d q = Mi * c;
        x0 = std::min(x0, q.x() / q.z()), x1 = std::max(x1, q.x() / q.z());
        y0 = std::min(y0, q.y() / q.z()), y1 = std::max(y1, q.y() / q.z());
      }
      cv::Rect src_box(int(std::floor(x0)) - 3, int(std::floor(y0)) - 3, 0, 0);
      src_box.width = int(std::ceil(x1)) + 4 - src_box.x;
      src_box.height = int(std::ceil(y1)) + 4 - src_box.y;
      src_box &= full;
      Eigen::Matrix3d S;
      S << 1, 0, src_box.x, 0, 1, src_box.y, 0, 0, 1;
      cv::Mat Hcv;
      cv::Mat warped;
      if (src_box.width > 0 && src_box.height > 0) {
        cv::eigen2cv(Eigen::Matrix3d(M * S), Hcv);
        cv::warpPerspective(
          prev_(src_box), warped, Hcv, roi.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
      } else {
        cv::eigen2cv(M, Hcv);
        cv::warpPerspective(prev_, warped, Hcv, roi.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
      }

      const cv::Mat cur = bgr(roi);
      cv::Mat diff, ch[3], dmax;
      cv::absdiff(cur, warped, diff);
      cv::split(diff, ch);
      cv::max(ch[0], ch[1], dmax);
      cv::max(dmax, ch[2], dmax);
      cv::Mat mask = dmax > diff_thresh;
      for (const auto & b : keep) {
        const Eigen::Vector3d p = T * H * Eigen::Vector3d(b.center.x, b.center.y, 1);
        if (std::abs(p.z()) < 1e-9) continue;
        cv::circle(
          mask, cv::Point(int(p.x() / p.z()), int(p.y() / p.z())), int(b.radius + 3), 255, -1);
      }

      cv::Mat hsv, color;
      cv::cvtColor(cur, hsv, cv::COLOR_BGR2HSV);
      cv::inRange(hsv, cv::Scalar(h_lo, s_min, v_min), cv::Scalar(h_hi, 255, 255), color);
      mask &= color;
      cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

      std::vector<std::vector<cv::Point>> contours;
      cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
      for (const auto & c : contours) {
        const cv::Rect bb = cv::boundingRect(c);
        const cv::Mat sub = mask(bb);
        const double area = cv::countNonZero(sub);
        if (area < min_area || area > max_area) continue;
        cv::Point2f cc;
        float rr;
        cv::minEnclosingCircle(c, cc, rr);
        rr = std::max(rr, 0.5f);
        if (area / (M_PI * rr * rr) < min_fill) continue;
        const auto m = cv::moments(sub, true);
        if (m.m00 <= 0) continue;
        const cv::Point2f center(
          float(m.m10 / m.m00 + bb.x + roi.x), float(m.m01 / m.m00 + bb.y + roi.y));
        // ROI 有重叠时去重
        bool dup = false;
        for (const auto & o : out)
          if (cv::norm(o.center - center) < 3) dup = true;
        if (!dup) out.push_back({center, rr});
      }
    }
  }

  // 只留引用不拷贝；若驱动复用同一块缓冲区则自动退回拷贝模式
  if (!copy_mode_ && has_prev_ && bgr.data == prev_.data) {
    copy_mode_ = true;
    tools::logger()->warn(
      "[AimCorrector] 相机复用图像缓冲区，帧差改为拷贝模式（每帧多 ~0.5 ms）");
  }
  if (copy_mode_)
    bgr.copyTo(prev_);
  else
    prev_ = bgr;
  prev_R_ = R_c2w;
  has_prev_ = true;
  last_ms_ =
    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

// ============================== AimCorrector ==============================

AimCorrector::AimCorrector(const std::string & config_path)
{
  auto y = YAML::LoadFile(config_path);
  if (const char * crop_path = std::getenv("AIM_CORR_CROPS"); crop_path && *crop_path)
    crop_dir_ = crop_path;
  if (const char * dump_path = std::getenv("AIM_CORR_DUMP"); dump_path && *dump_path) {
    dump_.open(dump_path);
    dump_ << "id,t_flight,range,ey_deg,ep_deg,frame_seq,det_u,det_v,sim_u,sim_v,Px,Py,Pz\n";
  }
  fire_delay_ = yaml_or(y, "fire_delay", fire_delay_);
  fire_pose_offset_ = yaml_or(y, "fire_pose_offset", fire_pose_offset_);
  muzzle_z_offset_ = yaml_or(y, "muzzle_z_offset", muzzle_z_offset_);
  gate_px_ = yaml_or(y, "corrector_gate_px", gate_px_);
  min_range_ = yaml_or(y, "corrector_min_range", min_range_);
  max_flight_ = yaml_or(y, "corrector_max_flight", max_flight_);
  min_samples_ = yaml_or(y, "corrector_min_samples", min_samples_);
  window_ = yaml_or(y, "corrector_window", window_);
  max_step_ = yaml_or(y, "corrector_max_step", max_step_);
  min_shots_ = yaml_or(y, "corrector_min_shots", min_shots_);
  sync_sigma_ = yaml_or(y, "corrector_sync_sigma", sync_sigma_);
  pose_history_s_ = yaml_or(y, "corrector_pose_history_s", pose_history_s_);
  det_.h_lo = yaml_or(y, "bullet_h_lo", det_.h_lo);
  det_.h_hi = yaml_or(y, "bullet_h_hi", det_.h_hi);
  det_.s_min = yaml_or(y, "bullet_s_min", det_.s_min);
  det_.v_min = yaml_or(y, "bullet_v_min", det_.v_min);
  det_.diff_thresh = yaml_or(y, "bullet_diff", det_.diff_thresh);
  det_.min_area = yaml_or(y, "bullet_min_area", det_.min_area);
  det_.max_area = yaml_or(y, "bullet_max_area", det_.max_area);
  det_.min_fill = yaml_or(y, "bullet_min_fill", det_.min_fill);

  auto & rp = tools::RuntimeParams::instance();
  auto reg = [&](const char * k, const char * d, double lo, double hi, double & ref,
                 const char * yk, double step = 0) {
    rp.add(k, d, lo, hi, [&ref] { return ref; }, [&ref](double v) { ref = v; }, yk, step);
  };
  reg("corrector.fire_delay", "发射反馈→出膛延迟 (s，可为负)", -0.2, 0.3, fire_delay_, "fire_delay");
  reg("corrector.fire_pose_offset", "出膛姿态取样时刻相对 t_fire 的偏移 (s，可为负)", -0.05, 0.05, fire_pose_offset_,
      "fire_pose_offset");
  reg("corrector.gate_px", "配对门限 (px)", 10, 400, gate_px_, "corrector_gate_px", 1);
  reg("corrector.min_range", "最近采样距离 (m)", 0, 5, min_range_, "corrector_min_range");
  reg("corrector.max_flight", "虚拟弹丸最长飞行 (s)", 0.1, 2, max_flight_, "corrector_max_flight");
  reg("corrector.min_samples", "每发最少观测帧数", 1, 20, min_samples_, "corrector_min_samples", 1);
  reg("corrector.window", "估计窗口（最近几发）", 1, 50, window_, "corrector_window", 1);
  reg("corrector.min_shots", "给出建议的最少发数", 1, 30, min_shots_, "corrector_min_shots", 1);
  reg("corrector.auto_apply", "自动写入 offset (0/1)", 0, 1, auto_apply_, "", 1);
  reg("corrector.sync_sigma", "自动同步实测散布至 Planner (0/1)", 0, 1, sync_sigma_, "corrector_sync_sigma", 1);
  reg("corrector.max_step", "自动写入每发最大改动 (度)", 0, 2, max_step_, "corrector_max_step");
  reg("corrector.detect_all", "全图检测弹丸（调 HSV 用，较耗 CPU）(0/1)", 0, 1, detect_all_, "", 1);
}

void AimCorrector::push_pose(
  Clock::time_point t, const Eigen::Matrix3d & R_gimbal2world, const Eigen::Vector3d & origin,
  const Eigen::Vector3d & self_vel)
{
  std::lock_guard<std::mutex> lk(mtx_);
  // 丢弃乱序/过旧的样本（实机串口与仿真 SHM 都基本单调，偶发抖动直接丢弃保单调性）
  if (!poses_.empty() && t <= poses_.back().t) return;
  poses_.push_back({t, Eigen::Quaterniond(R_gimbal2world).normalized(), origin, self_vel});
  const auto t_min = t - std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(pose_history_s_));
  while (!poses_.empty() && poses_.front().t < t_min) poses_.pop_front();

  // 姿态历史已推进，补发此前因"发射帧姿态尚未入史"而挂起的发射请求
  for (auto it = pending_shots_.begin(); it != pending_shots_.end();) {
    const auto t_fire = it->t_feedback + std::chrono::microseconds(
                                            static_cast<int64_t>(fire_delay_ * 1e6));
    const auto t_pose = t_fire + std::chrono::microseconds(
                                   static_cast<int64_t>(fire_pose_offset_ * 1e6));
    // 挂起超过 0.5s（姿态历史断档远超一帧）直接丢弃，防止无限累积
    if (seconds(t - it->t_feedback) > 0.5) {
      it = pending_shots_.erase(it);
      continue;
    }
    // 等待历史真正覆盖 t_fire（需要至少一帧不早于 t_fire，才能做插值）
    if (poses_.back().t < t_pose) break;  // 历史仍不够新，保留剩余挂起
    Eigen::Matrix3d R;
    Eigen::Vector3d org;
    Eigen::Vector3d v_base;
    if (sample_pose(t_pose, R, org, v_base))
      add_shot_locked(t_fire, R, it->v0, it->k, org, it->stop_range, v_base);
    it = pending_shots_.erase(it);
  }
}

bool AimCorrector::sample_pose(
  Clock::time_point t_query, Eigen::Matrix3d & R_out, Eigen::Vector3d & origin_out,
  Eigen::Vector3d & self_vel_out) const
{
  // 调用方需已持有 mtx_
  if (poses_.size() < 2) return false;
  if (t_query <= poses_.front().t || t_query > poses_.back().t) return false;
  // 二分找第一个 t >= t_query 的位置
  size_t lo = 0, hi = poses_.size() - 1;
  while (lo + 1 < hi) {
    const size_t mid = (lo + hi) / 2;
    if (poses_[mid].t < t_query)
      lo = mid;
    else
      hi = mid;
  }
  const auto & a = poses_[lo];
  const auto & b = poses_[hi];
  const double tab = seconds(b.t - a.t);
  const double taq = seconds(t_query - a.t);
  const double k = (tab > 1e-9) ? std::clamp(taq / tab, 0.0, 1.0) : 0.0;
  R_out = a.q.slerp(k, b.q).normalized().toRotationMatrix();
  self_vel_out = a.self_vel + k * (b.self_vel - a.self_vel);
  const bool a_ok = !std::isnan(a.origin.z());
  const bool b_ok = !std::isnan(b.origin.z());
  if (a_ok && b_ok)
    origin_out = a.origin + k * (b.origin - a.origin);
  else if (a_ok)
    origin_out = a.origin;
  else if (b_ok)
    origin_out = b.origin;
  else
    origin_out = Eigen::Vector3d(0.0, 0.0, std::numeric_limits<double>::quiet_NaN());
  return true;
}

Eigen::Vector3d AimCorrector::integrate_displacement_locked(
  Clock::time_point t0, Clock::time_point t1) const
{
  if (t1 <= t0 || poses_.empty()) return Eigen::Vector3d::Zero();
  if (poses_.size() == 1) return poses_.front().self_vel * seconds(t1 - t0);

  auto interp_vel = [this](Clock::time_point tq) -> Eigen::Vector3d {
    if (tq <= poses_.front().t) return poses_.front().self_vel;
    if (tq >= poses_.back().t) return poses_.back().self_vel;
    size_t lo = 0, hi = poses_.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) / 2;
      if (poses_[mid].t < tq)
        lo = mid;
      else
        hi = mid;
    }
    const auto & a = poses_[lo];
    const auto & b = poses_[hi];
    const double tab = seconds(b.t - a.t);
    const double k = (tab > 1e-9) ? std::clamp(seconds(tq - a.t) / tab, 0.0, 1.0) : 0.0;
    return a.self_vel + k * (b.self_vel - a.self_vel);
  };

  Eigen::Vector3d disp = Eigen::Vector3d::Zero();
  Clock::time_point cur_t = t0;
  Eigen::Vector3d cur_v = interp_vel(t0);
  for (const auto & p : poses_) {
    if (p.t <= t0) continue;
    if (p.t >= t1) break;
    disp += 0.5 * (cur_v + p.self_vel) * seconds(p.t - cur_t);
    cur_t = p.t;
    cur_v = p.self_vel;
  }
  const Eigen::Vector3d v1 = interp_vel(t1);
  disp += 0.5 * (cur_v + v1) * seconds(t1 - cur_t);
  return disp;
}

void AimCorrector::add_shot(Clock::time_point t_feedback, double v0, double k, double stop_range)
{
  const auto t_fire = t_feedback + std::chrono::microseconds(
                                      static_cast<int64_t>(fire_delay_ * 1e6));
  std::lock_guard<std::mutex> lk(mtx_);
  // 发射帧姿态可能尚未进入历史（发射计数先到、对应帧姿态随后才 push_pose）：
  // t_fire 超出历史覆盖范围时挂起，等 push_pose 推进历史后补发，避免旋转时丢弹/错姿态。
  const auto t_pose = t_fire + std::chrono::microseconds(
                                 static_cast<int64_t>(fire_pose_offset_ * 1e6));
  if (poses_.empty() || t_pose > poses_.back().t) {
    pending_shots_.push_back({t_feedback, v0, k, stop_range});
    return;
  }
  Eigen::Matrix3d R;
  Eigen::Vector3d origin;
  Eigen::Vector3d v_base;
  if (sample_pose(t_pose, R, origin, v_base))
    add_shot_locked(t_fire, R, v0, k, origin, stop_range, v_base);
}

void AimCorrector::gimbal_rate(Clock::time_point t_query, double & wy, double & wp) const
{
  wy = wp = 0.0;
  if (poses_.size() < 2) return;
  size_t lo = 0, hi = poses_.size() - 1;
  while (lo + 1 < hi) {
    const size_t mid = (lo + hi) / 2;
    if (poses_[mid].t < t_query)
      lo = mid;
    else
      hi = mid;
  }
  const double dt = seconds(poses_[hi].t - poses_[lo].t);
  if (dt < 1e-4) return;
  auto yp = [](const Eigen::Quaterniond & q, double & y, double & p) {
    const Eigen::Vector3d d = q.toRotationMatrix().col(0);
    y = std::atan2(d.y(), d.x());
    p = std::atan2(d.z(), std::hypot(d.x(), d.y()));
  };
  double y0, p0, y1, p1;
  yp(poses_[lo].q, y0, p0);
  yp(poses_[hi].q, y1, p1);
  wy = tools::limit_rad(y1 - y0) / dt;
  wp = (p1 - p0) / dt;
}

AimCorrector::FlightEval AimCorrector::eval_flight(const Shot & s, double t)
{
  static const Eigen::Vector3d g(0.0, 0.0, -9.7833);
  const double cp = std::cos(s.pitch), sp = std::sin(s.pitch);
  const double cy = std::cos(s.yaw), sy = std::sin(s.yaw);
  const Eigen::Vector3d e_launch(cp * cy, cp * sy, sp);
  const Eigen::Vector3d v_init = s.v0 * e_launch + s.v_base;

  if (t <= 0.0) {
    return {Eigen::Vector3d::Zero(), v_init, Eigen::Matrix3d::Zero()};
  }
  if (s.k <= 0.0) {
    return {v_init * t + 0.5 * g * t * t, v_init + g * t, t * Eigen::Matrix3d::Identity()};
  }

  // 3D 耦合二次空气阻力 + 变分灵敏度 A(t) = dq/dv_init 联合固定步长 RK4 积分
  const int steps = std::max(2, static_cast<int>(std::ceil(t / 0.005)));
  const double dt = t / static_cast<double>(steps);
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();

  Eigen::Vector3d q = Eigen::Vector3d::Zero();
  Eigen::Vector3d v = v_init;
  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d B = I;

  auto deriv = [&](
                 const Eigen::Vector3d & vel, const Eigen::Matrix3d & Bmat, Eigen::Vector3d & dq,
                 Eigen::Vector3d & dv, Eigen::Matrix3d & dA, Eigen::Matrix3d & dB) {
    dq = vel;
    const double spd = vel.norm();
    dv = g - s.k * spd * vel;
    dA = Bmat;
    if (spd > 1e-9) {
      const Eigen::Matrix3d D = -s.k * (spd * I + (vel * vel.transpose()) / spd);
      dB = D * Bmat;
    } else {
      dB.setZero();
    }
  };

  for (int i = 0; i < steps; ++i) {
    Eigen::Vector3d dq1, dv1, dq2, dv2, dq3, dv3, dq4, dv4;
    Eigen::Matrix3d dA1, dB1, dA2, dB2, dA3, dB3, dA4, dB4;
    deriv(v, B, dq1, dv1, dA1, dB1);
    deriv(v + 0.5 * dt * dv1, B + 0.5 * dt * dB1, dq2, dv2, dA2, dB2);
    deriv(v + 0.5 * dt * dv2, B + 0.5 * dt * dB2, dq3, dv3, dA3, dB3);
    deriv(v + dt * dv3, B + dt * dB3, dq4, dv4, dA4, dB4);

    q += (dt / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4);
    v += (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4);
    A += (dt / 6.0) * (dA1 + 2.0 * dA2 + 2.0 * dA3 + dA4);
    B += (dt / 6.0) * (dB1 + 2.0 * dB2 + 2.0 * dB3 + dB4);
  }
  return {q, v, A};
}

void AimCorrector::add_shot(
  Clock::time_point t_fire, const Eigen::Matrix3d & R_gimbal2world, double v0, double k,
  const Eigen::Vector3d & origin, double stop_range, const Eigen::Vector3d & self_vel)
{
  std::lock_guard<std::mutex> lk(mtx_);
  add_shot_locked(t_fire, R_gimbal2world, v0, k, origin, stop_range, self_vel);
}

void AimCorrector::add_shot_locked(
  Clock::time_point t_fire, const Eigen::Matrix3d & R_gimbal2world, double v0, double k,
  const Eigen::Vector3d & origin, double stop_range, const Eigen::Vector3d & v_base)
{
  // 云台 x 轴在世界系中的方向 = 枪管方向（与 Aimer/Planner 模型一致）
  const Eigen::Vector3d dir = R_gimbal2world.col(0);
  Shot s;
  s.id = 0;
  s.t_fire = t_fire;
  s.yaw = std::atan2(dir.y(), dir.x());
  s.pitch = std::atan2(dir.z(), std::hypot(dir.x(), dir.y()));
  s.v0 = v0;
  s.k = k;
  s.p0 = std::isnan(origin.z()) ? Eigen::Vector3d(0.0, 0.0, muzzle_z_offset_) : origin;
  s.v_base = v_base;
  s.stop_range = std::clamp(stop_range, 0.5, 25.0);
  gimbal_rate(t_fire, s.wy, s.wp);
  // 出膛时一次性缓存可视化弹道（解析无阻力抛物线，零 RK4；draw 预览用，不追求与 sim_pos 精确一致，
  // 避免每发弹丸每次发射都做 ~2560 步 RK4 造成满射频下的周期性帧率突发）。
  constexpr double G = 9.7833;
  const int n_seg = 32;
  const double cp = std::cos(s.pitch), sp = std::sin(s.pitch);
  s.traj_cache.reserve(n_seg + 1);
  for (int i = 0; i <= n_seg; ++i) {
    const double t = max_flight_ * i / n_seg;
    const double r = s.v0 * cp * t;
    const double z = s.v0 * sp * t - 0.5 * G * t * t;
    s.traj_cache.emplace_back(t, Eigen::Vector2d(r, z));
  }
  s.id = next_id_++;
  ++shots_total_;
  shots_.push_back(std::move(s));
  while (shots_.size() > 20) shots_.pop_front();
}

bool AimCorrector::active() const
{
  std::lock_guard<std::mutex> lk(mtx_);
  return !shots_.empty() || detect_all_ > 0.5;
}

void AimCorrector::update(const cv::Mat & bgr, Clock::time_point t_img, const Solver & solver)
{
  std::lock_guard<std::mutex> lk(mtx_);
  img_size_ = bgr.size();

  if (shots_.empty() && detect_all_ < 0.5) {
    det_.reset();
    matched_prev_.clear();
    last_blobs_.clear();
    last_rois_.clear();
    return;
  }

  const cv::Rect full(0, 0, bgr.cols, bgr.rows);
  const Eigen::Vector3d cam_c = solver.camera_center_in_world();

  // ---- 1. 推进虚拟弹丸，生成 ROI（每发每帧只算一次 eval_flight，避免重复 RK4）----
  struct Live
  {
    Shot * s;
    FlightEval eval;
    Eigen::Vector3d P;  // 成像时刻瞬时参考系 {W_{t_img}} 中的预测位置
    double d_cam = 0.0;
    cv::Point2f px;
  };
  std::vector<Live> live;
  std::vector<cv::Rect> rois;
  for (auto it = shots_.begin(); it != shots_.end();) {
    Shot & s = *it;
    const double t = seconds(t_img - s.t_fire);
    const double t_pos = std::max(0.0, t);
    const FlightEval eval = eval_flight(s, t_pos);
    const Eigen::Vector3d delta_b =
      poses_.empty() ? Eigen::Vector3d(s.v_base * t_pos)
                     : integrate_displacement_locked(s.t_fire, t_img);
    const Eigen::Vector3d p0_rel = s.p0 - delta_b;
    const Eigen::Vector3d P_pred_rel = p0_rel + eval.q;
    const double flown = eval.q.head<2>().norm();
    if (t > max_flight_ || P_pred_rel.z() < -2.0 || flown > s.stop_range) {
      finalize(s);
      it = shots_.erase(it);
      continue;
    }
    s.has_match = false;
    const double d_cam = (P_pred_rel - cam_c).norm();
    cv::Point2f px;
    if (
      t >= 0 && eval.q.norm() >= min_range_ && d_cam >= 0.2 &&
      solver.world2pixel(P_pred_rel, px) && full.contains(px)) {
      live.push_back({&s, eval, P_pred_rel, d_cam, px});
      const int g = int(gate_px_);
      rois.emplace_back(int(px.x) - g, int(px.y) - g, 2 * g, 2 * g);
    }
    ++it;
  }
  if (detect_all_ > 0.5) rois = {full};
  last_rois_ = rois;

  // ---- 2. 检测 ----
  last_blobs_ =
    det_.feed(bgr, solver.R_camera2world(), solver.camera_matrix(), rois, matched_prev_);
  matched_prev_.clear();

  // ---- 3. 配对（每个检测只用一次，按距离贪心；保守视半径上限门控）----
  const double f_avg = 0.5 * (solver.fx() + solver.fy());
  std::vector<bool> used(last_blobs_.size(), false);
  for (auto & l : live) {
    const double r_geo = f_avg * 0.0085 / std::max(0.5, l.d_cam);
    const double r_max = std::max(6.0, 2.5 * r_geo + 4.0);
    int best = -1;
    double best_d = gate_px_;
    for (size_t i = 0; i < last_blobs_.size(); ++i) {
      if (used[i]) continue;
      if (last_blobs_[i].radius > r_max) continue;
      const double d = cv::norm(last_blobs_[i].center - l.px);
      if (d < best_d) best_d = d, best = int(i);
    }
    if (best < 0) continue;

    // 相机单位射线切平面残差 + 2×2 灵敏度矩阵解耦 (ey, ep) = (yaw_obs - yaw_pred, pitch_obs - pitch_pred)
    const Eigen::Vector3d cam_to_p = l.P - cam_c;
    const double d_cam = cam_to_p.norm();
    if (d_cam < 0.2) continue;
    const Eigen::Vector3d n_pred = cam_to_p / d_cam;
    const Eigen::Vector3d n_obs = solver.pixel2world_dir(last_blobs_[best].center).normalized();
    const double c_dot = std::clamp(n_pred.dot(n_obs), -1.0, 1.0);
    const double s_cross = n_pred.cross(n_obs).norm();
    // 拒绝反向半球 / 对跖点奇异射线，防止球面 Log 退化为零残差
    if (!std::isfinite(c_dot) || !std::isfinite(s_cross) || c_dot <= 0.0) continue;

    int min_idx = 0;
    n_pred.cwiseAbs().minCoeff(&min_idx);
    Eigen::Vector3d axis = Eigen::Vector3d::Zero();
    axis(min_idx) = 1.0;
    const Eigen::Vector3d u1 = (axis - axis.dot(n_pred) * n_pred).normalized();
    const Eigen::Vector3d u2 = n_pred.cross(u1);
    Eigen::Matrix<double, 3, 2> U_n;
    U_n.col(0) = u1;
    U_n.col(1) = u2;

    const double log_scale =
      (s_cross > 1e-8) ? (std::atan2(s_cross, c_dot) / s_cross) : (1.0 + s_cross * s_cross / 6.0);
    const Eigen::Vector2d y = log_scale * (U_n.transpose() * (n_obs - c_dot * n_pred));

    const double cp = std::cos(l.s->pitch), sp = std::sin(l.s->pitch);
    const double cy = std::cos(l.s->yaw), sy = std::sin(l.s->yaw);
    Eigen::Matrix<double, 3, 2> E;
    E.col(0) = Eigen::Vector3d(-cp * sy, cp * cy, 0.0);
    E.col(1) = Eigen::Vector3d(-sp * cy, -sp * sy, cp);

    const Eigen::Matrix2d H = (1.0 / d_cam) * U_n.transpose() * (l.eval.A * l.s->v0 * E);
    if (!H.allFinite()) continue;
    const double h_scale = H.cwiseAbs().maxCoeff();
    if (!(h_scale > 1e-9)) continue;
    // 归一化 2x2 奇异值门控：同时拦截病态条件数 (rcond < 0.05) 与极低绝对可观测度 (smin < 0.05)
    const Eigen::Matrix2d G = H / h_scale;
    const double a_norm = G.squaredNorm();
    const double b_det = std::abs(G.determinant());
    const double disc = std::max(0.0, a_norm * a_norm - 4.0 * b_det * b_det);
    const double smax = std::sqrt(0.5 * (a_norm + std::sqrt(disc)));
    const double smin = (smax > 1e-12) ? (b_det / smax) : 0.0;
    if (smin < 0.05 * smax || h_scale * smin < 0.05) continue;
    const double det = H.determinant();
    Eigen::Matrix2d H_inv;
    H_inv << H(1, 1), -H(0, 1), -H(1, 0), H(0, 0);
    H_inv /= det;
    const Eigen::Vector2d delta_beta = H_inv * y;
    if (!delta_beta.allFinite() || std::abs(delta_beta(0)) > 0.35 || std::abs(delta_beta(1)) > 0.35)
      continue;

    used[best] = true;
    matched_prev_.push_back(last_blobs_[best]);

    const double ey = delta_beta(0);
    const double ep = delta_beta(1);
    const double range = l.eval.q.norm();
    l.s->errs.emplace_back(ey, ep);
    if (!crop_dir_.empty() && crops_saved_ < 60 && range > 2.0) {
      constexpr int H_CROP = 24, Z = 12;
      const cv::Point c0(cvRound(last_blobs_[best].center.x), cvRound(last_blobs_[best].center.y));
      const cv::Rect r(c0.x - H_CROP, c0.y - H_CROP, 2 * H_CROP, 2 * H_CROP);
      if ((r & full) == r) {
        cv::Mat big;
        cv::resize(bgr(r), big, cv::Size(), Z, Z, cv::INTER_NEAREST);
        const cv::Point2f o = (last_blobs_[best].center - cv::Point2f(r.x, r.y)) * float(Z);
        const cv::Point2f m = (l.px - cv::Point2f(r.x, r.y)) * float(Z);
        cv::drawMarker(big, o, {255, 0, 255}, cv::MARKER_CROSS, 40, 2);
        cv::drawMarker(big, m, {0, 255, 255}, cv::MARKER_TILTED_CROSS, 40, 2);
        cv::imwrite(
          crop_dir_ + "/shot" + std::to_string(l.s->id) + "_t" + std::to_string(l.s->errs.size()) +
            ".png",
          big);
        tools::logger()->info(
          "CROP shot={} n={} obs=({:.1f},{:.1f}) sim=({:.1f},{:.1f}) d=({:+.1f},{:+.1f}) rad={:.1f} "
          "range={:.2f}",
          l.s->id, l.s->errs.size(), last_blobs_[best].center.x, last_blobs_[best].center.y, l.px.x,
          l.px.y, last_blobs_[best].center.x - l.px.x, last_blobs_[best].center.y - l.px.y,
          last_blobs_[best].radius, range);
        ++crops_saved_;
      }
    }
    if (dump_.is_open())
      dump_ << l.s->id << ',' << seconds(t_img - l.s->t_fire) << ',' << range << ',' << ey * R2D
            << ',' << ep * R2D << ',' << dbg_seq_ << ',' << last_blobs_[best].center.x << ','
            << last_blobs_[best].center.y << ',' << l.px.x << ',' << l.px.y << ','
            << l.P.x() + dbg_odom_.x() << ',' << l.P.y() + dbg_odom_.y() << ','
            << l.P.z() + dbg_odom_.z() << '\n';
    l.s->obs_px.push_back(last_blobs_[best].center);
    l.s->max_range = std::max(l.s->max_range, range);
    l.s->has_match = true;
    l.s->match_obs = last_blobs_[best].center;
    l.s->match_sim = l.px;
  }
}

void AimCorrector::finalize(const Shot & s)
{
  if ((int)s.errs.size() < std::max(1, int(min_samples_))) return;
  std::vector<double> ys, ps;
  for (const auto & e : s.errs) ys.push_back(e[0]), ps.push_back(e[1]);
  results_.push_back({s.id, median(ys) * R2D, median(ps) * R2D, int(s.errs.size()), s.max_range, s.wy, s.wp});
  while (results_.size() > 50) results_.pop_front();
  ++shots_matched_;
  maybe_auto_apply();
  maybe_sync_sigma();
}

bool AimCorrector::estimate(double & ey, double & ep, double & sy, double & sp, int & n) const
{
  const size_t w = std::max<size_t>(1, size_t(window_));
  std::vector<double> ys, ps;
  for (auto it = results_.rbegin(); it != results_.rend() && ys.size() < w; ++it)
    ys.push_back(it->ey), ps.push_back(it->ep);
  n = int(ys.size());
  if (ys.empty()) return false;
  ey = median(ys);
  ep = median(ps);
  sy = robust_sigma(ys, ey);
  sp = robust_sigma(ps, ep);
  return n >= int(min_shots_);
}

void AimCorrector::maybe_auto_apply()
{
  if (auto_apply_ < 0.5) return;
  double ey, ep, sy, sp;
  int n;
  if (!estimate(ey, ep, sy, sp, n)) return;
  auto & rp = tools::RuntimeParams::instance();
  auto step = [&](const char * key, double target) {
    const auto cur = rp.get(key);
    if (!cur) return;
    const double d = std::clamp(target - *cur, -max_step_, max_step_);
    rp.set(key, *cur + d);
  };
  step("aimer.yaw_offset", -ey);
  step("aimer.pitch_offset", -ep);
  step("planner.yaw_offset", -ey);
  step("planner.pitch_offset", -ep);
}

void AimCorrector::maybe_sync_sigma()
{
  if (sync_sigma_ < 0.5) return;
  double ey, ep, sy, sp;
  int n;
  if (!estimate(ey, ep, sy, sp, n)) return;
  auto & rp = tools::RuntimeParams::instance();
  auto ema_update = [&](const char * key, double meas_deg) {
    const auto cur = rp.get(key);
    if (!cur) return;
    const double clamped = std::clamp(meas_deg, 0.05, 3.0);
    // 一阶指数滑动平均，既能响应实车机械/弹速散布变化，又避免小样本单发跳变
    constexpr double ALPHA = 0.30;
    rp.set(key, (1.0 - ALPHA) * (*cur) + ALPHA * clamped);
  };
  ema_update("planner.gun_sigma_yaw", sy);
  ema_update("planner.gun_sigma_pitch", sp);
}

bool AimCorrector::apply_suggestion(std::string & msg)
{
  std::lock_guard<std::mutex> lk(mtx_);
  double ey, ep, sy, sp;
  int n;
  if (!estimate(ey, ep, sy, sp, n)) {
    msg = fmt::format("样本不够：{} / {} 发", n, int(min_shots_));
    return false;
  }
  auto & rp = tools::RuntimeParams::instance();
  const bool set_aimer = rp.set("aimer.yaw_offset", -ey) | rp.set("aimer.pitch_offset", -ep);
  const bool set_planner = rp.set("planner.yaw_offset", -ey) | rp.set("planner.pitch_offset", -ep);
  const double cur_y = rp.get("planner.yaw_offset")
                         .value_or(rp.get("aimer.yaw_offset").value_or(-ey));
  const double cur_p = rp.get("planner.pitch_offset")
                         .value_or(rp.get("aimer.pitch_offset").value_or(-ep));
  msg = fmt::format(
    "已写入 yaw_offset={:.2f}° pitch_offset={:.2f}°（{} 发，aimer={} planner={}）", cur_y, cur_p,
    n, set_aimer, set_planner);
  return true;
}

void AimCorrector::clear()
{
  std::lock_guard<std::mutex> lk(mtx_);
  shots_.clear();
  results_.clear();
  pending_shots_.clear();
  last_blobs_.clear();
  matched_prev_.clear();
  shots_total_ = shots_matched_ = 0;
  det_.reset();
}

nlohmann::json AimCorrector::status() const
{
  std::lock_guard<std::mutex> lk(mtx_);
  nlohmann::json res = nlohmann::json::array();
  for (const auto & r : results_)
    res.push_back(
      {{"id", r.id}, {"ey", r.ey}, {"ep", r.ep}, {"n", r.n}, {"range", r.range}, {"wy", r.wy},
       {"wp", r.wp}});
  double ey = 0, ep = 0, sy = 0, sp = 0;
  int n = 0;
  const bool ok = estimate(ey, ep, sy, sp, n);
  auto & rp = tools::RuntimeParams::instance();
  const double cur_y = rp.get("planner.yaw_offset")
                         .value_or(rp.get("aimer.yaw_offset").value_or(0.0));
  const double cur_p = rp.get("planner.pitch_offset")
                         .value_or(rp.get("aimer.pitch_offset").value_or(0.0));
  return {
    {"live", shots_.size()},
    {"shots", shots_total_},
    {"matched", shots_matched_},
    {"blobs", last_blobs_.size()},
    {"det_ms", det_.last_ms()},
    {"results", res},
    {"est", {{"ok", ok}, {"n", n}, {"ey", ey}, {"ep", ep}, {"sy", sy}, {"sp", sp}}},
    {"suggest", {{"yaw_offset", -ey}, {"pitch_offset", -ep}}},
    {"current", {{"yaw_offset", cur_y}, {"pitch_offset", cur_p}}},
    {"auto_apply", auto_apply_ > 0.5},
    {"min_shots", int(min_shots_)}};
}

void AimCorrector::draw_ballistic(
  cv::Mat & img, const Solver & solver, double yaw, double pitch, double v0, double k, double t_end,
  const cv::Scalar & color, int thickness, double muzzle_z_offset)
{
  std::vector<cv::Point> pts;
  const int n = 24;  // 纯可视化预览，24 段足够平滑；每段 ballistic_point 内部 ~160 步 RK4
  for (int i = 1; i <= n; ++i) {
    double r, z;
    tools::ballistic_point(v0, pitch, k, t_end * i / n, r, z);
    cv::Point2f px;
    if (r < 0.3) continue;  // 枪口附近在相机视野外 / 视差大
    if (solver.world2pixel(
          Eigen::Vector3d(r * std::cos(yaw), r * std::sin(yaw), muzzle_z_offset + z), px))
      pts.emplace_back(px);
  }
  if (pts.size() >= 2) cv::polylines(img, pts, false, color, thickness, cv::LINE_AA);
}

void AimCorrector::draw(cv::Mat & img, const Solver & solver, Clock::time_point t_img) const
{
  std::lock_guard<std::mutex> lk(mtx_);
  for (const auto & r : last_rois_) cv::rectangle(img, r, {90, 90, 90}, 1);
  for (const auto & s : shots_) {
    const double t = seconds(t_img - s.t_fire);
    const double t_pos = std::max(0.0, t);
    const Eigen::Vector3d delta_b =
      poses_.empty() ? Eigen::Vector3d(s.v_base * t_pos)
                     : integrate_displacement_locked(s.t_fire, t_img);
    const Eigen::Vector3d p0_rel = s.p0 - delta_b;
    // 用出膛时缓存的弹道点画折线（青），减去底盘位移 Δb 并叠加出膛携带速度 v_base * tt
    if (s.traj_cache.size() >= 2) {
      std::vector<cv::Point> pts;
      pts.reserve(s.traj_cache.size());
      for (const auto & [tt, rz] : s.traj_cache) {
        if (rz.x() < 0.3) continue;  // 枪口附近视野外/视差大（同 draw_ballistic）
        cv::Point2f pxc;
        const Eigen::Vector3d p_rel =
          p0_rel +
          Eigen::Vector3d(rz.x() * std::cos(s.yaw), rz.x() * std::sin(s.yaw), rz.y()) +
          s.v_base * tt;
        if (solver.world2pixel(p_rel, pxc)) pts.emplace_back(pxc);
      }
      if (pts.size() >= 2) cv::polylines(img, pts, false, {255, 255, 0}, 1, cv::LINE_AA);
    }
    cv::Point2f px;
    if (t >= 0 && solver.world2pixel(p0_rel + eval_flight(s, t).q, px)) {
      cv::circle(img, px, 5, {0, 255, 255}, 2, cv::LINE_AA);  // 黄：虚拟弹丸当前位置
      cv::putText(
        img, std::to_string(s.id), px + cv::Point2f(7, -7), cv::FONT_HERSHEY_SIMPLEX, 0.5,
        {0, 255, 255}, 1, cv::LINE_AA);
    }
    for (const auto & o : s.obs_px) cv::circle(img, o, 3, {255, 0, 255}, -1, cv::LINE_AA);
    if (s.has_match) cv::line(img, s.match_sim, s.match_obs, {255, 255, 255}, 1, cv::LINE_AA);
  }
  for (const auto & b : last_blobs_)
    cv::circle(img, b.center, std::max(4.0f, b.radius + 3), {255, 0, 255}, 1, cv::LINE_AA);
}

}  // namespace auto_aim
