#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "armor.hpp"
#include "spin_predictor.hpp"
#include "tools/extended_kalman_filter.hpp"
#include "translation_predictor.hpp"

namespace auto_aim
{
class Solver;
}

namespace auto_aim
{

struct UvlNoiseConfig
{
  bool enabled = false;  // 默认 false 保持原 max(1.5, 0.20*L) / max(2.5, 0.45*L) / sa=0.45 / sigma_diff=0.15
  double variance_scale = 1.0;  // 新模型观测方差缩放因子（enabled=false 时固定保持原 0.5 语义）
  double uv_floor_px = 1.50;
  double uv_scale = 0.015;
  double length_floor_px = 2.00;
  double length_scale = 0.030;
  double angle_floor_rad = 0.030;
  double angle_endpoint_sigma_px = 1.50;
  double angle_min_rad = 0.015;
  double angle_max_rad = 0.350;
  double angle_min_length_px = 8.0;
  double diff_sigma_m = 0.025;
};

// 解析预设名 ("base" / "A" / "B" / "C" / "D")；成功返回 true 并覆写 cfg，否则返回 false。
inline bool apply_uvl_noise_profile(const std::string & name, UvlNoiseConfig & cfg)
{
  if (name == "base" || name == "BASE" || name == "Base") {
    cfg.enabled = false;
    return true;
  }
  if (name == "A" || name == "a") {
    cfg.enabled = true;
    cfg.uv_floor_px = 3.5;
    cfg.uv_scale = 0.060;
    cfg.length_floor_px = 3.0;
    cfg.length_scale = 0.120;
    cfg.angle_floor_rad = 0.100;
    cfg.angle_endpoint_sigma_px = 3.0;
    cfg.angle_min_rad = 0.050;
    cfg.angle_max_rad = 0.450;
    cfg.angle_min_length_px = 8.0;
    cfg.diff_sigma_m = 0.060;
    return true;
  }
  if (name == "B" || name == "b") {
    cfg.enabled = true;
    cfg.uv_floor_px = 2.2;
    cfg.uv_scale = 0.030;
    cfg.length_floor_px = 2.5;
    cfg.length_scale = 0.070;
    cfg.angle_floor_rad = 0.060;
    cfg.angle_endpoint_sigma_px = 2.0;
    cfg.angle_min_rad = 0.020;
    cfg.angle_max_rad = 0.400;
    cfg.angle_min_length_px = 8.0;
    cfg.diff_sigma_m = 0.035;
    return true;
  }
  if (name == "C" || name == "c") {
    cfg.enabled = true;
    cfg.uv_floor_px = 1.5;
    cfg.uv_scale = 0.015;
    cfg.length_floor_px = 2.0;
    cfg.length_scale = 0.030;
    cfg.angle_floor_rad = 0.030;
    cfg.angle_endpoint_sigma_px = 1.5;
    cfg.angle_min_rad = 0.015;
    cfg.angle_max_rad = 0.350;
    cfg.angle_min_length_px = 8.0;
    cfg.diff_sigma_m = 0.025;
    return true;
  }
  if (name == "D" || name == "d") {
    cfg.enabled = true;
    cfg.uv_floor_px = 1.2;
    cfg.uv_scale = 0.000;
    cfg.length_floor_px = 1.7;
    cfg.length_scale = 0.000;
    cfg.angle_floor_rad = 0.010;
    cfg.angle_endpoint_sigma_px = 1.2;
    cfg.angle_min_rad = 0.010;
    cfg.angle_max_rad = 0.350;
    cfg.angle_min_length_px = 8.0;
    cfg.diff_sigma_m = 0.015;
    return true;
  }
  return false;
}

class Target
{
public:
  ArmorName name;
  ArmorType armor_type;
  ArmorPriority priority;
  bool jumped;
  int last_id;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig);
  Target(double x, double vyaw, double radius, double h);

  // 预测目标状态。self_vel 为我方云台在世界系下的瞬时线速度 (m/s)：
  // 传入非零 self_vel 时，位置相对自身扣除 self_vel * dt，使 EKF 状态 [vx,vy,vz] 始终保持敌方世界系真实速度，
  // 避免我方跑打加减速引发速度估计滞后或 NIS 失锁。
  void predict(
    std::chrono::steady_clock::time_point t,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  void predict(double dt, const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  void predict_mean_only(double dt, const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  void shift_position(const Eigen::Vector3d & delta)
  {
    ekf_.x[0] += delta.x();
    ekf_.x[2] += delta.y();
    ekf_.x[4] += delta.z();
  }
  void update(const Armor & armor);
  // 用当前状态的倾角和预测 yaw 消掉 solvePnP 的 yaw 双解，再做匹配和更新；被门限拒收时返回 false。
  bool update(Armor & armor, const Solver & solver);
  // 图像平面 UVL (+ 单板深度差) 多观测联合更新与图像空间四点匹配（参考 WUST-RM/awakening）。
  // 状态量(13维)不变；返回是否至少匹配并更新了 1 块装甲板。
  bool update_uvl(std::vector<Armor *> & armors, const Solver & solver);

  // 基于当前整车状态先验生成网络聚焦 ROI（丢失越久越接近全图）。
  cv::Rect focus_roi(
    const Solver & solver, const cv::Size & img_size, std::chrono::steady_clock::time_point now,
    double lost_timeout_s = 0.25, double target_wh_ratio = 1.0,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero()) const;

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::chrono::steady_clock::time_point timestamp() const { return t_; }
  std::vector<Eigen::Vector4d> armor_xyza_list() const;
  // 在 armor_xyza_list() 的 [x, y, z, yaw] 后追加环 roll/pitch。只给显示，EKF 接口不变。
  std::vector<Eigen::Vector<double, 6>> armor_xyzayp_list() const;

  bool diverged() const;

  bool convergened();

  bool isinit = false;

  bool checkinit();

  // 抗变速小陀螺自适应过程噪声（0=关闭，1=门控 Adaptive Q，2=残差投影分轴自适应 Q / IAE）
  void set_adaptive_spin_mode(int mode) { adaptive_spin_mode_ = mode; }
  int adaptive_spin_mode() const { return adaptive_spin_mode_; }
  // 可选开关：是否启用 UVL 单板深度差观测（默认开启；仅用于离线审计 A/B 对照）
  void set_use_uvl_diff_measure(bool enable) { use_uvl_diff_measure_ = enable; }
  bool use_uvl_diff_measure() const { return use_uvl_diff_measure_; }
  void set_uvl_noise_config(const UvlNoiseConfig & cfg) { uvl_noise_cfg_ = cfg; }
  const UvlNoiseConfig & uvl_noise_config() const { return uvl_noise_cfg_; }
  double q_xy_adap() const { return q_xy_adap_; }
  double q_w_adap() const { return q_w_adap_; }
  double last_lambda_xy() const { return last_lambda_xy_; }
  double last_lambda_w() const { return last_lambda_w_; }
  void set_alpha_lookahead_gain(double gain) { alpha_lookahead_gain_ = gain; }
  void set_adaptive_q_params(double iae_gain, double q_xy_max, double q_w_max, double ou_lambda)
  {
    iae_gain_ = std::clamp(iae_gain, 0.0, 5.0);
    q_xy_max_ = std::clamp(q_xy_max, 8.0, 600.0);
    q_w_max_ = std::clamp(q_w_max, 40.0, 800.0);
    ou_lambda_ = std::clamp(ou_lambda, 0.5, 15.0);
  }
  void set_iae_tau_down(double tau_down_xy, double tau_down_w)
  {
    iae_tau_down_xy_ = std::clamp(tau_down_xy, 0.02, 2.0);
    iae_tau_down_w_ = std::clamp(tau_down_w, 0.02, 2.0);
  }
  void set_harmonic_predictor(bool enable, double omega_lag_s = 0.025)
  {
    SpinPredictorConfig cfg = spin_predictor_.config();
    cfg.enabled = enable;
    cfg.omega_lag_s = omega_lag_s;
    spin_predictor_.set_config(cfg);
  }
  void set_trans_predictor_config(const TransPredictorConfig & cfg)
  {
    trans_predictor_.set_config(cfg);
  }
  const TranslationPredictor & trans_predictor() const { return trans_predictor_; }

private:
  int armor_num_ = 4;
  int switch_count_ = 0;
  int update_count_ = 0;

  bool is_switch_ = false, is_converged_ = false;
  bool use_uvl_diff_measure_ = true;
  UvlNoiseConfig uvl_noise_cfg_{};
  int adaptive_spin_mode_ = 0;
  double alpha_lookahead_gain_ = 0.0;
  double prev_w_ = 0.0;
  bool has_prev_w_ = false;
  double w_dot_ema_ = 0.0;
  double w_var_ema_ = 0.0;
  double w_mean_ema_ = 0.0;
  double nis_ratio_ema_ = 0.0;
  double nis_fast_ema_ = 0.0;
  double innov_w_ema_ = 0.0;
  double innov_v_ema_ = 0.0;
  double last_predict_dt_ = 0.01;
  double q_xy_adap_ = 8.0;
  double q_w_adap_ = 40.0;
  double last_lambda_xy_ = 0.0;
  double last_lambda_w_ = 0.0;
  int quiet_xy_count_ = 0;
  int quiet_w_count_ = 0;
  double iae_gain_ = 1.2;
  double iae_tau_down_xy_ = 0.16;
  double iae_tau_down_w_ = 0.16;
  double q_xy_max_ = 120.0;
  double q_w_max_ = 240.0;
  double ou_lambda_ = 3.5;

  tools::ExtendedKalmanFilter ekf_;
  SpinPredictor spin_predictor_;
  TranslationPredictor trans_predictor_;
  Eigen::Vector2d self_disp_ = Eigen::Vector2d::Zero();  // 累计自身世界系水平位移 (m)，用于还原目标惯性位置
  std::chrono::steady_clock::time_point t_;
  std::chrono::steady_clock::time_point last_update_t_;

  void update_ypda(const Armor & armor, int id);  // yaw pitch distance angle
  void update_with_id(const Armor & armor, int id);

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::Vector3d h_armor_ypr(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
  void predict_ekf(double dt, const Eigen::Vector3d & self_vel);

  // 装甲环平面：Rx(roll) * Ry(pitch)。roll/pitch 为 0 时退回原来的水平环。
  static Eigen::Matrix3d ring_rotation(double roll, double pitch);
  static Eigen::Vector3d armor_offset(const Eigen::VectorXd & x, int id, int armor_num);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP