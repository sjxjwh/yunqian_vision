#ifndef TOOLS__BASE_MOTION_ESTIMATOR_HPP
#define TOOLS__BASE_MOTION_ESTIMATOR_HPP

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>

namespace tools
{

// 独立于上层视觉规划的底盘运动状态输出契约（对齐 math-reasoner 接口规范）。
// 坐标系约束：
// - 右手系；位置/速度/加速度均表达在非旋转世界系 W（例如 ROS 世界系，Z 向上）；
// - acceleration_W 已去除重力分量；
// - timestamp_ns 为统一单调时钟下的状态有效时刻（采样时刻，而非发布时刻）；
// - covariance_pva 为后验联合误差协方差，误差顺序为 [dp_W, dv_W, da_W]。
struct BaseMotionEstimate
{
  int64_t timestamp_ns = 0;

  Eigen::Vector3d position_W = Eigen::Vector3d::Zero();      // m
  Eigen::Vector3d velocity_W = Eigen::Vector3d::Zero();      // m/s
  Eigen::Vector3d acceleration_W = Eigen::Vector3d::Zero();  // m/s^2 (gravity removed)

  Eigen::Quaterniond orientation_WB = Eigen::Quaterniond::Identity();
  Eigen::Vector3d angular_velocity_B = Eigen::Vector3d::Zero();  // rad/s
  Eigen::Vector3d normal_w = Eigen::Vector3d::UnitZ();           // chassis normal in world frame
  bool normal_valid = false;

  // Error ordering: [dp_W(0..2), dv_W(3..5), da_W(6..8)]
  Eigen::Matrix<double, 9, 9> covariance_pva = Eigen::Matrix<double, 9, 9>::Zero();

  bool initialized = false;
  bool velocity_valid = false;
  bool acceleration_valid = false;
  bool slip_detected = false;
  bool degraded = false;
};

struct BaseMotionConfig
{
  // 连续白噪声 jerk 功率谱密度 (m^2 / s^5)
  double jerk_psd = 120.0;
  // Singer/OU 加速度相关时间 τ_a (s)；<= 0 时退化为纯白噪声 jerk (T^5)，
  // > 0 时自然完成短时 T^5 -> 长时 T^3 过渡，抑制远距前瞻协方差爆炸。
  double acc_tau_s = 0.0;
  // 默认速度观测噪声方差 (m/s)^2
  double default_vel_var = 0.04 * 0.04;
  // 默认加速度观测噪声方差 (m/s^2)^2（例如 6 轴 IMU 去重力后的线性加速度）
  double default_acc_var = 0.35 * 0.35;
  // 检测到打滑时的速度观测方差放大倍比
  double slip_vel_var_scale = 25.0;
  // 最大允许预测时间间隔 (s)，超出则标记 degraded 并重置加速度
  double max_dt_s = 0.25;
  // 向量模长物理限幅 (m/s^2)
  double max_acc_norm = 15.0;
};

// 6D [v_W, a_W] 常加速度 + 连续白噪声 jerk 卡尔曼滤波器：
// - 支持异步/独立频率的轮速里程计速度观测与 6 轴 IMU 加速度观测融合；
// - 严守时间戳单调性（ts_ns <= last_ts_ns 不污染状态）；
// - Joseph 形式协方差更新 + 对称化 + LDLT 正定检查；
// - 输出带完整联合协方差 P_va 的位移/速度前瞻预测。
class BaseMotionEstimator
{
public:
  using Matrix6d = Eigen::Matrix<double, 6, 6>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;

  explicit BaseMotionEstimator(const BaseMotionConfig & cfg = BaseMotionConfig{});

  void reset();
  void set_config(const BaseMotionConfig & cfg);
  const BaseMotionConfig & config() const { return cfg_; }

  // 推进状态至指定单调时间戳（ns）。若 ts_ns <= last_ts_ns 则忽略并返回 false。
  bool propagate_to(int64_t ts_ns);

  // 融合世界系速度观测（如四舵轮正运动学里程计）。
  // 返回 true 表示观测被接受并完成更新。
  bool update_velocity(
    int64_t ts_ns, const Eigen::Vector3d & vel_W,
    const Eigen::Matrix3d & cov_v = Eigen::Matrix3d::Zero(), bool slip_detected = false);

  // 融合车体系 2D 平面速度观测 (vx_B, vy_B)，可选附加车体法向无滑移软约束 (v_{B,z} ≈ 0, var = normal_vel_var)。
  // 通过 R_WB 映射至世界系，兼容 RMUC 斜坡：不会错误假设世界系 v_{W,z} = 0。
  bool update_velocity_body_2d(
    int64_t ts_ns, const Eigen::Quaterniond & q_WB, const Eigen::Vector2d & vel_B_xy,
    const Eigen::Matrix2d & cov_v_B = Eigen::Matrix2d::Zero(), bool slip_detected = false,
    double normal_vel_var = 0.08 * 0.08);

  // 融合已去重力的世界系线加速度观测（如 6 轴 IMU 旋转并扣重力后）。
  bool update_acceleration(
    int64_t ts_ns, const Eigen::Vector3d & acc_W,
    const Eigen::Matrix3d & cov_a = Eigen::Matrix3d::Zero());

  // 融合车体系比力（IMU 原始加速度读数）：自动按 q_WB 旋转并扣除世界系重力 g_W。
  // 注：静止水平放置时，典型 MEMS 加速度计读数为 (0, 0, +9.81)，传入 g_W = (0, 0, 9.81)。
  bool update_acceleration_body(
    int64_t ts_ns, const Eigen::Quaterniond & q_WB, const Eigen::Vector3d & specific_force_B,
    const Eigen::Vector3d & gravity_W = Eigen::Vector3d(0.0, 0.0, 9.80665),
    const Eigen::Matrix3d & cov_a_B = Eigen::Matrix3d::Zero());

  void set_attitude(const Eigen::Quaterniond & q_WB, const Eigen::Vector3d & omega_B);

  BaseMotionEstimate estimate() const;

  // 在当前状态时刻向前外推 dt 秒（可为小负值做历史短窗回溯）：
  // - disp_out = v_W * dt + 0.5 * a_W * dt^2
  // - cov_out  = J * P_va * J^T + q_j * |dt|^5 / 20 * I
  void predict_displacement(
    double dt, Eigen::Vector3d & disp_out, Eigen::Matrix3d & cov_out) const;

  // 仅给出外部联合协方差时的严格线性传播工具（供 Planner 等无状态模块复用）。
  // acc_tau_s > 0 时使用 Singer/OU 过程噪声（短时 T^5 -> 长时 T^3）。
  static Eigen::Matrix3d propagate_displacement_cov(
    const Matrix6d & cov_va, double dt, double jerk_psd, double acc_tau_s = 0.0);

private:
  void propagate_step(double dt);
  bool apply_update_3d(
    const Eigen::Matrix<double, 3, 6> & H, const Eigen::Vector3d & z, const Eigen::Matrix3d & R);
  void clamp_acc_norm();

  BaseMotionConfig cfg_;
  int64_t last_ts_ns_ = 0;
  Vector6d x_ = Vector6d::Zero();  // [vx, vy, vz, ax, ay, az]
  Matrix6d P_ = Matrix6d::Identity();
  Eigen::Quaterniond q_WB_ = Eigen::Quaterniond::Identity();
  Eigen::Vector3d omega_B_ = Eigen::Vector3d::Zero();
  bool initialized_ = false;
  bool vel_valid_ = false;
  bool acc_valid_ = false;
  bool slip_detected_ = false;
  bool degraded_ = false;
};

}  // namespace tools

#endif  // TOOLS__BASE_MOTION_ESTIMATOR_HPP
