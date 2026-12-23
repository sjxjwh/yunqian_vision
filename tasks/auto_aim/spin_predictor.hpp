#ifndef AUTO_AIM__SPIN_PREDICTOR_HPP
#define AUTO_AIM__SPIN_PREDICTOR_HPP

#include <Eigen/Dense>
#include <array>
#include <deque>

namespace auto_aim
{

struct SpinPredictorConfig
{
  bool enabled = false;
  double f_min = 0.30;               // Hz
  double f_max = 1.20;               // Hz
  double coarse_step_hz = 0.05;      // 粗搜索步长
  double search_interval_s = 0.15;   // 慢速层基频搜索间隔 (~6.7 Hz)
  double omega_lag_s = 0.025;        // 主 EKF 角速度滤波相位滞后补偿 (s)
  double min_amp_rms = 0.38;         // Gate 2: 最小谐波 RMS (rad/s)
  double min_amp_fund = 0.40;        // Gate 2: 最小基频幅值 (rad/s)
  double min_r2 = 0.80;              // Gate 3: 最小拟合 R^2
  double min_cycles = 1.4;           // Gate 4: 最小周期覆盖
  double freq_stab_hz = 0.05;        // Gate 4: 相邻搜索频率稳定度 (Hz)
  double val_horizon_s = 0.25;       // Gate 5: 因果历史前瞻验证步长 (s)
  double val_mse_ratio = 0.72;       // Gate 5: E_harm < ratio * E_base
  double val_min_gain_rad = 0.015;   // Gate 5: 最小绝对 RMS 收益 (rad)
  double singer_tau_a = 0.18;        // 2D Singer 时间常数 (s)
  double singer_sigma_a = 6.0;       // 2D Singer 稳态角加速度 std (rad/s^2)
  double singer_max_a = 18.0;        // 角加速度限幅 (rad/s^2)
  double singer_enter_a = 3.2;       // 启用阈值 (rad/s^2)
  double singer_exit_a = 1.5;        // 退出阈值 (rad/s^2)
  double max_phase_corr_rad = 0.65;  // 单次相位修正绝对上限 (rad)
};

struct SpinPrediction
{
  bool active = false;           // false 时调用方逐位原样返回基线
  int mode = 0;                  // 0=baseline, 1=singer, 2=harmonic
  double dphi = 0.0;             // 从 t_now 到 t_now + dt 的相位增量
  double w_pred = 0.0;           // t_now + dt 时刻预测角速度
  double var_dphi_extra = 0.0;   // 需叠加到 P(6,6) 的额外预测方差（含模型分歧）
  double var_w_extra = 0.0;      // 需叠加到 P(7,7) 的额外方差
  double weight = 0.0;           // 混合权重 [0, 1]
};

// 只读旁路：滑窗 1~2 阶可分离谐波预测器 + 2D Singer 局部机动补充 + 六级恒速保护硬门控。
// 不依赖 OpenCV / ROS，仅依赖标准库、Eigen 与 tools::limit_rad。
class SpinPredictor
{
public:
  explicit SpinPredictor(const SpinPredictorConfig & cfg = {});

  void set_config(const SpinPredictorConfig & cfg);
  const SpinPredictorConfig & config() const { return cfg_; }
  bool enabled() const { return cfg_.enabled; }

  void reset();

  // 只读喂入主 EKF 后验与平动观测量；内部绝不反写 EKF 状态。
  void update(
    double t_s, double phi, double omega, double vx, double vy, double los_rate, double dt_step);

  // 查询未来 dt_ahead 秒的相位增量与角速度；未通过门控时返回 {active = false}。
  SpinPrediction predict(double dt_ahead, double base_dphi, double base_w) const;

  // 只读诊断接口
  bool harmonic_locked() const { return harm_locked_; }
  bool harmonic_gates_passed() const { return harm_gates_passed_; }
  bool singer_engaged() const { return singer_engaged_; }
  double fitted_freq_hz() const { return fit_f_; }
  double harmonic_weight() const { return harm_weight_; }
  double singer_weight() const { return singer_weight_; }
  double harmonic_r2() const { return fit_r2_; }
  double nuisance_r2() const { return fit_r2_nuis_; }
  double mse_base() const { return mse_base_; }
  double mse_harm() const { return mse_harm_; }
  double mse_singer() const { return mse_singer_; }
  double singer_omega() const { return s_[0]; }
  double singer_accel() const { return s_[1]; }
  std::array<double, 5> fitted_beta() const { return fit_beta_; }

private:
  struct Sample
  {
    double t = 0.0;
    double omega = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double los_rate = 0.0;
  };

  struct ValEntry
  {
    double t_target = 0.0;
    double phi_base = 0.0;
    double phi_harm = 0.0;
    double phi_singer = 0.0;
    bool harm_ready = false;
    bool singer_ready = false;
  };

  struct FitResult
  {
    bool valid = false;
    double f_hz = 0.0;
    double score = 0.0;       // 含正则项的加权残差目标，用于频率搜索
    double rss_w = 0.0;       // 无正则加权残差平方和
    double tss_w = 0.0;       // 加权总平方和
    double rss_unw = 0.0;     // 无正则等权残差平方和
    std::array<double, 5> beta{};
  };

  void update_singer(double omega, double dt);
  void update_validation_queue(double t_s, double prev_t, double prev_phi_unwrapped);
  void push_validation_entry(double t_s, double omega);
  void run_harmonic_search(double t_now);

  FitResult fit_at_freq(
    double f_hz, const std::vector<double> & tau, const std::vector<double> & y,
    const std::vector<double> & wt) const;

  double eval_harmonic_omega(double tau) const;
  double eval_harmonic_integral(double tau) const;
  double eval_singer_dphi(double dt_ahead, double w_now) const;
  double eval_singer_omega(double dt_ahead, double w_now) const;

  SpinPredictorConfig cfg_{};

  bool has_last_ = false;
  double last_t_ = 0.0;
  double last_phi_ = 0.0;
  double phi_unwrapped_ = 0.0;
  double last_w_ = 0.0;

  // 2D Singer 状态 [omega, a_w]^T 与协方差
  Eigen::Vector2d s_ = Eigen::Vector2d::Zero();
  Eigen::Matrix2d P_s_ = Eigen::Matrix2d::Identity();
  int singer_sign_ = 0;
  int singer_persist_count_ = 0;
  double singer_persist_s_ = 0.0;
  bool singer_engaged_ = false;

  // 滑窗样本（降频至 ~25 Hz，最多保留最近 6.0 s）
  std::deque<Sample> samples_;

  // 因果历史前瞻验证队列（Gate 5）
  std::deque<ValEntry> val_queue_;
  double last_val_push_t_ = -1e9;
  double last_val_base_t_ = -1e9;
  double last_val_harm_t_ = -1e9;
  double last_val_singer_t_ = -1e9;
  double mse_base_ = 0.0;
  double mse_harm_ = 0.0;
  double mse_singer_ = 0.0;
  int val_base_count_ = 0;
  int val_harm_count_ = 0;
  int val_singer_count_ = 0;

  // 慢速层谐波拟合状态
  double last_search_t_ = -1e9;
  double last_full_search_t_ = -1e9;
  double fit_t_ = 0.0;
  double fit_f_ = 0.5;
  double prev_f_hat_ = 0.0;
  bool has_prev_f_ = false;
  int freq_stab_count_ = 0;
  std::array<double, 5> fit_beta_{};
  double fit_r2_ = 0.0;
  double fit_r2_nuis_ = 0.0;
  bool harm_locked_ = false;
  bool harm_gates_passed_ = false;

  // 平滑混合权重
  double harm_weight_ = 0.0;
  double singer_weight_ = 0.0;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__SPIN_PREDICTOR_HPP
