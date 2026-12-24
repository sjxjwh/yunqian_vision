#ifndef AUTO_AIM__TRANSLATION_PREDICTOR_HPP
#define AUTO_AIM__TRANSLATION_PREDICTOR_HPP

#include <Eigen/Dense>
#include <deque>
#include <vector>

namespace auto_aim
{

struct TransPredictorConfig
{
  bool enabled = false;
  double mu_ground = 0.90;          // 比赛场地摩擦系数 [0.6, 0.9]，推导常规先验 sigma_a = (mu*g)/sqrt(3)
  double burst_factor = 1.80;       // 四足/轮腿蹬地瞬时爆发硬上限倍数，a_hard_max = burst_factor * mu * g
  double tau_a = 0.40;              // Singer 加速度相关时间常数 (s)
  double pos_meas_std = 0.035;      // 默认位置观测标准差 (m)
  double pos_lag_s = 0.0;           // 主 EKF 位置群延迟额外相位补偿 (s，默认 0，由 Planner 统一记账延迟)
  double max_pos_corr_m = 0.85;     // 单次前瞻位置修正硬限幅 (m)
  double accel_on_mps2 = 3.5;       // 机动加速度开启门槛 (m/s^2)
  double accel_off_mps2 = 2.0;      // 机动加速度退出门槛 (m/s^2)
  bool enable_harmonic = true;      // 是否启用 2D 低频周期横移谐波候选
};

struct TransPrediction
{
  bool active = false;
  int mode = 0;  // 0=base CV, 1=Singer, 2=Harmonic
  double weight = 0.0;
  Eigen::Vector2d dp = Eigen::Vector2d::Zero();
  Eigen::Vector2d v_pred = Eigen::Vector2d::Zero();
  Eigen::Matrix2d cov_extra = Eigen::Matrix2d::Zero();
};

// 只读 2D 平移旁路预测器：
//   * 固定 6 维 Singer 机动滤波器（[px, py, vx, vy, ax, ay]）
//   * 分层零退化门控（Gate 0~4）
//   * 2D 低频周期横移谐波候选（4.5 s 窗，0.20~1.20 Hz）
// 完全旁路，不修改主 13 维 EKF 的状态、观测函数与雅可比。
class TranslationPredictor
{
public:
  explicit TranslationPredictor(const TransPredictorConfig & cfg = {});

  void set_config(const TransPredictorConfig & cfg);
  const TransPredictorConfig & config() const { return cfg_; }
  bool enabled() const { return cfg_.enabled; }

  void reset();

  // 只读喂入主 EKF 后验与平动观测量；内部绝不反写 EKF 状态。
  void update(
    double t_s, const Eigen::Vector2d & p, const Eigen::Vector2d & v, double rot_phase,
    double omega, const Eigen::Matrix2d & cov_p = Eigen::Matrix2d::Identity());

  // 查询未来 dt_ahead 秒的 2D 位移与速度；未通过门控时返回 {active = false}。
  TransPrediction predict(
    double dt_ahead, const Eigen::Vector2d & p_now, const Eigen::Vector2d & v_now) const;

  // 只读诊断接口
  bool singer_engaged() const { return singer_engaged_; }
  bool harmonic_locked() const { return harm_locked_; }
  double fitted_freq_hz() const { return fit_f_; }
  double harmonic_r2() const { return fit_r2_; }
  double harmonic_weight() const { return harm_weight_; }
  double singer_weight() const { return singer_weight_; }
  double mse_cv() const { return mse_cv_; }
  double mse_singer() const { return mse_singer_; }
  double mse_harm() const { return mse_harm_; }
  Eigen::Vector2d singer_pos() const { return s_.head<2>(); }
  Eigen::Vector2d singer_vel() const { return s_.segment<2>(2); }
  Eigen::Vector2d singer_accel() const { return s_.tail<2>(); }
  double last_mahalanobis() const { return last_mahal_; }
  bool rotation_gate_ok() const { return gate3_ok_; }

private:
  struct Sample
  {
    double t = 0.0;
    Eigen::Vector2d p = Eigen::Vector2d::Zero();
  };

  struct RotSample
  {
    double t = 0.0;
    Eigen::Vector2d p = Eigen::Vector2d::Zero();
    double rot_phase = 0.0;
  };

  struct ValEntry
  {
    double t_target = 0.0;
    Eigen::Vector2d p_cv = Eigen::Vector2d::Zero();
    Eigen::Vector2d p_singer = Eigen::Vector2d::Zero();
    Eigen::Vector2d p_harm = Eigen::Vector2d::Zero();
    bool singer_ready = false;
    bool harm_ready = false;
  };

  struct FitResult
  {
    bool valid = false;
    double f_hz = 0.0;
    double rss = 0.0;
    Eigen::Matrix<double, 4, 2> beta = Eigen::Matrix<double, 4, 2>::Zero();
  };

  void init_filter(const Eigen::Vector2d & p, const Eigen::Vector2d & v);
  void update_singer_step(const Eigen::Vector2d & p, double dt);
  void update_validation_queue(
    double t_s, double prev_t, const Eigen::Vector2d & prev_p, const Eigen::Vector2d & cur_p);
  void push_validation_entry(
    double t_s, const Eigen::Vector2d & p, const Eigen::Vector2d & v);
  void run_harmonic_search(double t_now);
  bool evaluate_rotation_gate(double omega) const;

  FitResult fit_harmonic_at_freq(
    double f_hz, const std::vector<double> & tau,
    const std::vector<Eigen::Vector2d> & ps) const;

  Eigen::Vector2d eval_harmonic_pos(double tau) const;
  Eigen::Vector2d eval_harmonic_vel(double tau) const;

  static void build_motion(
    double dt, double tau_a, double sigma_a, Eigen::Matrix<double, 6, 6> & Phi,
    Eigen::Matrix<double, 6, 6> & Q);
  static double singer_c(double dt, double tau_a);
  static double singer_d(double dt, double tau_a);

  TransPredictorConfig cfg_{};

  bool has_last_ = false;
  double last_t_ = 0.0;
  Eigen::Vector2d last_meas_p_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d last_meas_v_ = Eigen::Vector2d::Zero();
  double last_rot_phase_ = 0.0;
  double last_omega_ = 0.0;
  double warmup_t0_ = 0.0;
  int valid_updates_ = 0;
  Eigen::Matrix2d last_cov_p_ = Eigen::Matrix2d::Identity();

  // 6D Singer 状态 [px, py, vx, vy, ax, ay] 与协方差
  Eigen::Matrix<double, 6, 1> s_ = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 6> P_ = Eigen::Matrix<double, 6, 6>::Identity();

  // 门控状态
  bool accel_gate_on_ = false;
  bool mahal_gate_ = false;
  double last_mahal_ = 0.0;
  std::deque<Eigen::Vector2d> accel_hist_;
  bool gate3_ok_ = true;

  // 谐波滑窗样本（~25 Hz，最多 4.5 s）与旋转保护样本（~25 Hz，最多 0.5 s）
  std::deque<Sample> samples_;
  std::deque<RotSample> rot_samples_;

  // 因果历史前瞻验证队列（Gate 4）
  std::deque<ValEntry> val_queue_;
  double last_val_push_t_ = -1e9;
  double last_val_cv_t_ = -1e9;
  double last_val_singer_t_ = -1e9;
  double last_val_harm_t_ = -1e9;
  double mse_cv_ = 0.0;
  double mse_singer_ = 0.0;
  double mse_harm_ = 0.0;
  int val_cv_count_ = 0;
  int val_singer_count_ = 0;
  int val_harm_count_ = 0;

  // 谐波拟合状态
  double last_search_t_ = -1e9;
  double fit_t_ = 0.0;
  double fit_f_ = 0.7;
  Eigen::Matrix<double, 4, 2> fit_beta_ = Eigen::Matrix<double, 4, 2>::Zero();
  double fit_r2_ = 0.0;
  bool harm_locked_ = false;

  // 平滑混合权重
  double harm_weight_ = 0.0;
  double singer_weight_ = 0.0;
  bool singer_engaged_ = false;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TRANSLATION_PREDICTOR_HPP
