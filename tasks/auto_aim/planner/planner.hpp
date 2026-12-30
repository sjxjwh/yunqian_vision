#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <atomic>
#include <list>
#include <optional>
#include <utility>

#include "tasks/auto_aim/planner/delay_rect_prob.hpp"
#include "tasks/auto_aim/planner/fire_dp_scheduler.hpp"
#include "tasks/auto_aim/planner/fire_latency_supervisor.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

struct FireDiagnostics
{
  bool valid = false;           // 3D 弹道在宽松边界内与正面装甲板求交成功且未被机身遮挡
  double hit_y_norm = 0.0;      // 带符号归一化横向落点：hit.y / (0.5 * armor_w)
  double hit_z_norm = 0.0;      // 带符号归一化纵向落点：hit.z / (0.5 * armor_h)
  double cos_inc = 0.0;         // 真实 3D 入射角余弦
  double dist = 0.0;            // 炮口到目标距离 (m)
  double fly_time = 0.0;        // 弹丸飞行时间 (s)
  bool is_big_armor = false;
  double target_w = 0.0;        // 目标转速 (rad/s)
  double target_v_tan = 0.0;    // 目标相对视线切向速度 (m/s)
  double self_speed = 0.0;      // 我方线速度模长 (m/s)
  double self_roll = 0.0;       // 我方云台滚转角 (rad)
  double ekf_sigma_phase = 0.0; // EKF 预测至命中时刻的相位标准差 (rad)
  double ekf_sigma_pos = 0.0;   // EKF 旋转中心位置标准差 (m)
  double ekf_sigma_r = 0.0;     // EKF 装甲半径标准差 (m)
  bool target_jumped = false;   // 是否处于换板跳变帧
  double yaw_err = 0.0;         // rad: limit_rad(muzzle_yaw - ref_yaw)
  double pitch_err = 0.0;       // rad: muzzle_pitch - ref_pitch
  double p_phys = 0.0;          // Layer 2 物理不确定度解析命中概率 ∈ [0, 1]
  double delta_logit = 0.0;     // 保留字段（兼容诊断日志，现恒为 0）
  double p_hit = 0.0;           // 最终命中概率（等于 p_phys）
  double eff_thresh = 0.0;      // 本帧实际生效的动态开火概率阈值 τ ∈ [0.45, 0.90]
  int hit_plate_id = -1;        // 命中的装甲板索引（用于区分同板防吞弹与换板瞬间接发）
  float fire_rate_hz = 0.0f;    // 建议射频 (Hz)，0 表示停火
  double sigma_y_m = 0.0;       // 投影至装甲板横向的总等效标准差 (m)
  double sigma_y_ekf_m = 0.0;   // 其中仅由 EKF 协方差 J_x*P*J_x^T 贡献的横向标准差 (m)
  double sigma_z_m = 0.0;       // 投影至装甲板纵向的总等效标准差 (m)
  double pred_fire_yaw_world = 0.0; // 计算 hit_y_norm 使用的世界系发射 yaw (rad)
  bool geo_ok = false;          // 三轴诊断：纯几何可达（不看协方差/概率门控）
  bool conf_ok = false;         // 三轴诊断：条件概率门控通过
  double rho_yz = 0.0;          // 投影平面局部误差相关系数 rho ∈ [-1, 1]
  double shadow_price = 0.0;    // 解耦后的资源影子价格 lambda
  double dp_advantage = 0.0;    // 滚动 DP 动作优势 A_0 = Q_act - Q_wait
};

// 2027 规则动态火控阈值偏置枚举（见 AGENTS.md §8.5）：
// τ = clamp(τ_base(d) + Δτ_level + Δτ_mode + Δτ_armor, 0.45, 0.90)
// 决策层双档开火目标枚举（硬概率下界 p_floor + 可解释盈亏平衡 lambda，不再依赖特化迟滞常数 c_off）：
//   Dps      : 吞吐优先 — 硬底线 p_floor=effective_fire_thresh (不放行低命中废弹)，lambda=0.0 (在合格窗内最大化期望命中数)
//   Accuracy : 命中优先 — 更严格硬底线 p_floor=0.65，lambda=0.72 (宁可弃窗等待，优先省弹与高命中率)
enum class FireObjective : int
{
  Dps = 0,
  Accuracy = 1,
};

enum class FireTacticalMode : int
{
  Normal = 0,  // 常规对枪（Δτ = 0）
  Burst = 1,   // 残血收割 / 越级击杀 / 团战强杀（Δτ = -0.15）
  Eco = 2,     // 远距拉扯 / 省弹控 η（Δτ = +0.08）
};

enum class LevelPhase : int
{
  Unknown = 0,   // 未接入裁判等级（Δτ = 0）
  Leveling = 1,  // 未满级发育期，加速吃 80~120 XP/发（Δτ = -0.08）
  Capped = 2,    // 已达等级上限（5 级封顶前 / 10 级满级），收紧省弹保 η（Δτ = +0.05）
};

enum class ArmorZone : int
{
  Default = 0,       // 默认/未知加固区（×1.0，Δτ = 0）
  Unreinforced = 1,  // §5.2 未加固区（×1.5，Δτ = -0.08）
  Reinforced = 2,    // §5.2 已加固区（×0.5，Δτ = +0.12）
};

struct Plan
{
  bool control;
  bool fire;
  float target_yaw;
  float target_pitch;
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  float ref_yaw = 0;    // 当前采样时刻的理想弹道 yaw（与同帧 muzzle_yaw 同相）
  float ref_pitch = 0;  // 当前采样时刻的理想弹道 pitch
  float fire_rate_hz = 0.0f;  // 建议射频 (Hz)：结合单板防吞弹上限、p_hit 与强制爆发模式动态规划
  int fire_plate_id = -1;     // 当前锁定击中的装甲板索引（换板时无需等待上块板检测死区）
  uint16_t time_to_fire_ms = 0xFFFF;  // 距下次开火窗口倒计时 (ms): 0=立即, 0xFFFF=无效
  FireDiagnostics diag{};
};

struct SelfMotion
{
  Eigen::Vector3d vel = Eigen::Vector3d::Zero();               // 我方云台/底盘世界系线速度 (m/s)
  double roll = 0.0;                                           // 我方云台/底盘滚转角 (rad，绕前向轴，右倾为正)
  double pitch = 0.0;                                          // 我方底盘俯仰角 (rad，可选)
  Eigen::Vector3d muzzle_in_gimbal = Eigen::Vector3d::Zero();  // 炮口相对云台原点平移 (m)，零则回退 (0,0,muzzle_z_offset)
  double chassis_wz = 0.0;                                     // 底盘世界系偏航自旋角速度 (rad/s)
  double voltage_ratio = 1.0;                                  // 有效母线电压比 V_bus / V_nom（默认 1.0）
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();               // 我方云台/底盘世界系线加速度 (m/s^2)
  double snapshot_age_s = 0.0;                                 // 底盘运动状态快照年龄 δ (s)
  bool has_cov_va = false;                                     // 是否携带来自 BaseMotionEstimator 的联合协方差 P_va
  Eigen::Matrix<double, 6, 6> cov_va = Eigen::Matrix<double, 6, 6>::Zero();  // 误差顺序 [dv_W, da_W]
  double jerk_psd = 120.0;                                     // 连续白噪声 jerk 功率谱密度 (m^2/s^5)
  double acc_tau_s = 0.0;                                      // Singer/OU 加速度相关时间 τ_a (s)，<=0 为纯 Jerk
  Eigen::Vector3d normal_w = Eigen::Vector3d::UnitZ();         // 底盘法向（世界系，单位向量）
  bool normal_valid = false;                                   // normal_w 是否有效
};

struct MotorTNConfig
{
  bool enabled = false;
  double inertia = 0.0146;       // kg*m^2
  double tau_peak = 6.0;         // N*m
  double omega_corner = 12.0;    // rad/s
  double omega_max = 22.0;       // rad/s
  double tau_c = 0.08;           // N*m
  double viscous_B = 0.01;       // N*m*s/rad
  double omega_eps = 0.2;        // rad/s
  double eta = 0.85;             // (0, 1]
  double tau_reserve = 0.30;     // N*m
  double omega_base_err = 0.5;   // rad/s（底盘测速不确定度）
};

class Planner
{
public:
  static std::pair<double, double> motor_torque_bounds(
    const MotorTNConfig & c, double omega_m, double voltage_ratio = 1.0);
  static double motor_friction_torque(const MotorTNConfig & c, double omega_m);
  static bool yaw_tn_accel_bounds(
    const MotorTNConfig & c, double alpha_max_cfg, double omega_m_lo, double omega_m_hi,
    double voltage_ratio, double & u_min_out, double & u_max_out);
  static bool make_disp_process_cov(
    double q_var, double alpha_z, const Eigen::Vector3d & normal_w, bool normal_valid,
    Eigen::Matrix3d & Q_disp);

  Eigen::Vector4d debug_xyza;
  Planner(const std::string & config_path);

  Plan plan(
    Target target, double bullet_speed,
    std::optional<Eigen::Vector2d> gimbal_yp = std::nullopt,
    const SelfMotion & self_motion = SelfMotion{},
    std::optional<std::int64_t> sim_now_us = std::nullopt);
  Plan plan(
    std::optional<Target> target, double bullet_speed,
    std::optional<Eigen::Vector2d> gimbal_yp = std::nullopt, double frame_age_s = 0.0,
    const SelfMotion & self_motion = SelfMotion{});

  double air_k() const { return air_k_; }
  double muzzle_z_offset() const { return muzzle_z_offset_; }

  void set_fire_margin(double margin) { fire_margin_ = margin; }
  void set_fire_prob_thresh(double thresh)
  {
    fire_prob_thresh_.store(std::clamp(thresh, 0.0, 0.999), std::memory_order_relaxed);
  }
  void set_fire_prob_schedule(double p_near, double p_far, double d_near = 2.0, double d_far = 4.5)
  {
    fire_prob_thresh_.store(std::clamp(p_near, 0.0, 0.999), std::memory_order_relaxed);
    fire_prob_thresh_far_.store(std::clamp(p_far, 0.0, 0.999), std::memory_order_relaxed);
    fire_prob_dist_near_ = std::max(0.1, d_near);
    fire_prob_dist_far_ = std::max(fire_prob_dist_near_ + 0.1, d_far);
  }
  double fire_prob_thresh() const { return fire_prob_thresh_.load(std::memory_order_relaxed); }
  void set_outpost_fire_prob_thresh(double thresh)
  {
    outpost_fire_prob_thresh_.store(std::clamp(thresh, 0.0, 0.95), std::memory_order_relaxed);
  }
  double outpost_fire_prob_thresh() const
  {
    return outpost_fire_prob_thresh_.load(std::memory_order_relaxed);
  }
  void set_gun_sigma_deg(double sy_deg, double sp_deg)
  {
    constexpr double D2R = M_PI / 180.0;
    gun_sigma_yaw_rad_.store(std::clamp(sy_deg, 0.0, 5.0) * D2R, std::memory_order_relaxed);
    gun_sigma_pitch_rad_.store(std::clamp(sp_deg, 0.0, 5.0) * D2R, std::memory_order_relaxed);
  }
  void set_fire_delay_jitter(double jitter_s)
  {
    if (std::isfinite(jitter_s)) fire_delay_jitter_s_ = std::max(0.0, jitter_s);
  }
  void set_fire_delay_uniform(double uniform_s)
  {
    if (std::isfinite(uniform_s)) fire_delay_uniform_s_ = std::max(0.0, uniform_s);
  }
  void set_fire_latency(double latency_s)
  {
    fire_latency_s_ = std::clamp(latency_s, 0.0, 0.1);
    auto cfg = latency_sup_.config();
    cfg.warm_delay_us = static_cast<std::int64_t>(std::llround(fire_latency_s_ * 1e6));
    latency_sup_.set_config(cfg);
  }
  void set_fire_cold_latency(
    double cold_latency_s, double idle_s = 0.12, double abort_lock_s = 0.02)
  {
    fire_cold_latency_s_ = (cold_latency_s >= 0.0) ? std::clamp(cold_latency_s, 0.0, 0.2) : -1.0;
    fire_cold_idle_s_ = std::max(0.0, idle_s);
    fire_cold_abort_lock_s_ = std::max(0.0, abort_lock_s);
    latency_sup_.set_config(
      {static_cast<std::int64_t>(std::llround(fire_latency_s_ * 1e6)),
       fire_cold_latency_s_ >= 0.0
         ? static_cast<std::int64_t>(std::llround(fire_cold_latency_s_ * 1e6))
         : -1,
       static_cast<std::int64_t>(std::llround(fire_cold_idle_s_ * 1e6)),
       static_cast<std::int64_t>(std::llround(fire_cold_abort_lock_s_ * 1e6))});
  }

  void set_fire_objective(FireObjective obj)
  {
    fire_objective_.store(static_cast<int>(obj), std::memory_order_relaxed);
    if (obj == FireObjective::Accuracy) {
      set_fire_dp_config(20, 0.72, -1.0, 1.0, 0.0, 0.0, 0.65);
    } else {
      set_fire_dp_config(20, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0);
    }
  }
  FireObjective fire_objective() const
  {
    return static_cast<FireObjective>(fire_objective_.load(std::memory_order_relaxed));
  }
  void set_fire_tactical_mode(FireTacticalMode mode)
  {
    fire_tactical_mode_.store(static_cast<int>(mode), std::memory_order_relaxed);
  }
  FireTacticalMode fire_tactical_mode() const
  {
    return static_cast<FireTacticalMode>(fire_tactical_mode_.load(std::memory_order_relaxed));
  }
  void set_level_phase(LevelPhase phase)
  {
    level_phase_.store(static_cast<int>(phase), std::memory_order_relaxed);
  }
  LevelPhase level_phase() const
  {
    return static_cast<LevelPhase>(level_phase_.load(std::memory_order_relaxed));
  }
  void set_armor_zone(ArmorZone zone)
  {
    armor_zone_.store(static_cast<int>(zone), std::memory_order_relaxed);
  }
  ArmorZone armor_zone() const
  {
    return static_cast<ArmorZone>(armor_zone_.load(std::memory_order_relaxed));
  }
  void set_heat_ratio(double ratio)
  {
    heat_ratio_.store(std::clamp(ratio, 0.0, 1.0), std::memory_order_relaxed);
  }
  double heat_ratio() const { return heat_ratio_.load(std::memory_order_relaxed); }
  void set_bullet_radius(double radius_m)
  {
    if (std::isfinite(radius_m)) bullet_radius_ = std::clamp(radius_m, 0.0, 0.05);
  }
  double bullet_radius() const { return bullet_radius_; }
  void set_default_bullet_speed(double speed_mps)
  {
    if (std::isfinite(speed_mps)) default_bullet_speed_ = std::clamp(speed_mps, 10.0, 30.0);
  }
  double default_bullet_speed() const { return default_bullet_speed_; }
  void set_fire_rate_bounds(double min_hz, double max_hz)
  {
    max_fire_rate_hz_.store(std::clamp(max_hz, 1.0, 25.0), std::memory_order_relaxed);
    min_fire_rate_hz_.store(
      std::clamp(min_hz, 1.0, max_fire_rate_hz_.load(std::memory_order_relaxed)),
      std::memory_order_relaxed);
  }
  void set_use_correlated_fire_prob(bool enable)
  {
    use_correlated_fire_prob_.store(enable, std::memory_order_relaxed);
  }
  bool use_correlated_fire_prob() const
  {
    return use_correlated_fire_prob_.load(std::memory_order_relaxed);
  }
  void set_fire_dp_config(
    int horizon_steps, double lambda = -1.0, double cooldown_s = -1.0,
    double survival_per_step = 1.0, double switch_on_cost = 0.0, double switch_off_cost = 0.0,
    double p_floor = -1.0)
  {
    fire_dp_horizon_steps_.store(
      std::clamp(horizon_steps, 0, static_cast<int>(fire_dp::kMaxHorizon)),
      std::memory_order_relaxed);
    fire_dp_lambda_.store(
      (lambda >= 0.0) ? std::clamp(lambda, 0.0, 1.0) : -1.0, std::memory_order_relaxed);
    fire_dp_cooldown_s_.store(
      (cooldown_s > 0.0) ? std::clamp(cooldown_s, DT, 1.0) : -1.0, std::memory_order_relaxed);
    fire_dp_survival_.store(
      std::clamp(survival_per_step, 0.5, 1.0), std::memory_order_relaxed);
    fire_dp_switch_on_cost_.store(std::max(0.0, switch_on_cost), std::memory_order_relaxed);
    fire_dp_switch_off_cost_.store(std::max(0.0, switch_off_cost), std::memory_order_relaxed);
    fire_dp_p_floor_.store(
      (std::isfinite(p_floor) && p_floor >= 0.0) ? std::clamp(p_floor, 0.0, 1.0) : -1.0,
      std::memory_order_relaxed);
  }
  void set_fire_dp_use_renewal(bool enable)
  {
    fire_dp_use_renewal_.store(enable, std::memory_order_relaxed);
  }
  void set_use_gimbal_pred_var(bool enable)
  {
    use_gimbal_pred_var_.store(enable, std::memory_order_relaxed);
  }
  double gimbal_pred_rmse_yaw_deg() const
  {
    return std::sqrt(std::max(0.0, gimbal_pred_mse_yaw_)) * 180.0 / M_PI;
  }
  double gimbal_pred_bias_yaw_deg() const
  {
    return gimbal_pred_bias_yaw_ * 180.0 / M_PI;
  }
  double fire_shadow_price(double dist_m, bool is_outpost = false) const;
  double effective_fire_thresh(double dist_m, bool is_outpost = false) const;
  double effective_max_fire_angle(double target_w, bool is_outpost = false) const;
  float recommend_fire_rate_hz(
    double p_hit, double eff_thresh, bool plate_switched, bool is_outpost = false) const;

private:
  std::atomic<double> yaw_offset_{0.0};
  std::atomic<double> pitch_offset_{0.0};
  // Layer 2 物理不确定度命中概率参数（可由 AimCorrector 实测散布在线更新）
  std::atomic<double> gun_sigma_yaw_rad_{0.25 * M_PI / 180.0};
  std::atomic<double> gun_sigma_pitch_rad_{0.25 * M_PI / 180.0};
  std::atomic<double> fire_prob_thresh_{0.0};          // 近距/固定概率开火阈值 (>0 启用，<=0 回退 fire_margin)
  std::atomic<double> fire_prob_thresh_far_{0.0};      // 远距 Peek 概率阈值 (<=0 表示固定不随距离插值)
  std::atomic<double> outpost_fire_prob_thresh_{0.45}; // 前哨站最大 DPS 概率开火阈值（不走远距 Peek 拉升）
  double fire_prob_dist_near_ = 2.0;                   // 近距爆发距离拐点 (m)
  double fire_prob_dist_far_ = 4.5;                    // 远距 Peek 距离拐点 (m)
  std::atomic<bool> use_correlated_fire_prob_{true}; // 默认启用相关系数 rho 精确矩形概率积分
  std::atomic<int> fire_dp_horizon_steps_{0};      // >0 启用 O(K) 有限时域滚动 DP 触发调度
  std::atomic<double> fire_dp_lambda_{-1.0};       // 显式资源影子价格 lambda（<0 回退 effective_fire_thresh）
  std::atomic<double> fire_dp_cooldown_s_{-1.0};   // DP 冷却周期 T_c（<0 回退 1/max_fire_rate_hz）
  std::atomic<double> fire_dp_survival_{1.0};      // DP 单步机会留存率 gamma ∈ (0.5, 1.0]
  std::atomic<double> fire_dp_switch_on_cost_{0.0};  // DP 价值滞回 OFF->ON 切换成本
  std::atomic<double> fire_dp_switch_off_cost_{0.0}; // DP 价值滞回 ON->OFF 切换成本
  std::atomic<double> fire_dp_p_floor_{-1.0};        // DP 逐事件硬成功率下界（<0 回退 effective_fire_thresh）
  std::atomic<bool> fire_dp_use_renewal_{true};      // 默认启用折扣更新奖励终端续值 rho_per_step（滑窗 D 拍均值 EMA）
  std::array<double, fire_dp::kMaxHorizon> fire_dp_reward_hist_{};
  std::size_t fire_dp_reward_head_ = 0;
  int fire_dp_cd_left_ = 0;
  double fire_dp_rho_ema_ = 0.0;
  std::atomic<bool> use_gimbal_pred_var_{false};     // 在线延迟回环自标定执行器预测残差二阶矩
  struct PredHistEntry
  {
    std::int64_t target_us = -1;
    double yaw = 0.0;
    double pitch = 0.0;
  };
  std::array<PredHistEntry, 32> gimbal_pred_hist_{};
  std::size_t gimbal_pred_head_ = 0;
  double gimbal_pred_bias_yaw_ = 0.0;
  double gimbal_pred_mse_yaw_ = 0.0;
  double gimbal_pred_mse_pitch_ = 0.0;
  std::atomic<int> fire_objective_{static_cast<int>(FireObjective::Dps)};
  std::atomic<int> fire_tactical_mode_{static_cast<int>(FireTacticalMode::Normal)};
  std::atomic<int> level_phase_{static_cast<int>(LevelPhase::Unknown)};
  std::atomic<int> armor_zone_{static_cast<int>(ArmorZone::Default)};
  std::atomic<double> heat_ratio_{0.0};            // 下位机上报枪口热量占比 [0, 1]
  std::atomic<double> min_fire_rate_hz_{6.0};      // 边缘窗口建议射频下限 (Hz)
  std::atomic<double> max_fire_rate_hz_{10.0};     // 单块装甲板防吞弹上限射频 (Hz，2027 17mm 理论上限 20Hz，工程保守 10~15Hz)
  int last_fire_plate_id_ = -1;
  double fire_delay_jitter_s_ = 0.005;         // 发弹延迟随机抖动标准差 (s)
  double fire_delay_uniform_s_ = 0.0;          // 发弹均匀相位宽度 T_u (s)；>0 时启用精确剪切降维 P_phys
  double fire_delay_spike_prob_ = 0.0;         // 重尾尖峰概率 [0, 1)
  double fire_delay_spike_s_ = 0.0;            // 重尾尖峰附加延迟 (s)
  double fire_latency_s_ = 0.0;                // 热态/默认开火延迟 (s)
  double fire_cold_latency_s_ = -1.0;          // 冷启动首弹延迟 (s)；<0 关闭三态锁存
  double fire_cold_idle_s_ = 0.12;             // 判定冷启动的停火阈值 (s)
  double fire_cold_abort_lock_s_ = 0.02;       // 启动中止后的最小关断驻留 (s)
  double fire_stop_horizon_s_ = -1.0;          // WARM/ON 出窗关火决策前瞻 (s)；<0 关闭解耦
  FireLatencySupervisor latency_sup_{};        // 三态 COLD/STARTING/WARM 锁存自动机
  double disp_q_normal_ratio_ = 1.0;           // 车体系法向位移过程噪声缩放比 alpha_z ∈ [1e-3, 1.0]
  double select_tb_max_ = 0.015;               // 选板方向偏置最大预见时间 (s)
  double select_hyst_rad_ = 0.06;              // 选板代价滞回角 (rad)
  bool analytic_zero_phase_switch_ = true;     // 双边零相位平滑器下高速段按 45° 解析切板（无重复提前偏置与滚动迟滞）
  double muzzle_z_offset_ = 0.0;
  double air_k_ = 0.0;
  double bullet_radius_ = 0.0085;          // 弹丸半径 (m)，默认 17mm (0.0085m)，42mm 填 0.021m
  double default_bullet_speed_ = 22.0;     // 异常弹速回退默认值 (m/s)，默认 17mm (22.0 m/s)
  double fire_thresh_;
  int shoot_offset_ = 2;
  double fire_margin_ = 0.85;
  double outpost_fire_margin_ = 0.95;
  double max_fire_angle_ = 60.0 / 57.3;
  double stationary_max_fire_angle_ = 75.0 / 57.3;  // 对齐 cos_safe=0.25 (75.52°)，静止/慢速不因等转正而死锁
  double stationary_angle_w_lo_ = 0.5;              // rad/s：<= 此转速使用 stationary_max_fire_angle_
  double stationary_angle_w_hi_ = 1.5;              // rad/s：>= 此转速完全收紧至 max_fire_angle_
  double outpost_max_fire_angle_ = 70.0 / 57.3;
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;
  double active_delay_time_ = 0.0;
  SelfMotion active_self_motion_{};
  double max_yaw_acc_ = 180.0;
  MotorTNConfig yaw_tn_cfg_{};
  bool use_yaw_plant_ = false;
  bool use_pitch_plant_ = false;
  bool has_prev_gimbal_ = false;
  mutable bool last_prob_fire_ = false;        // 概率火控轻量滞回状态（仅抑制窗内单帧毛刺）
  mutable int fire_hold_cnt_ = 0;              // 震动防抖桥接计数（最多维持 2 帧=20ms，防止摩擦轮抖动切碎开火窗）
  Eigen::Vector2d prev_gimbal_yp_ = Eigen::Vector2d::Zero();
  std::chrono::steady_clock::time_point prev_gimbal_t_{};
  Eigen::Vector2d gimbal_vel_filt_ = Eigen::Vector2d::Zero();

  // TinyMPC 跨拍 warm-start 与因果参考状态继承（P0-4.1）
  bool has_prev_solve_ = false;
  double prev_yaw0_ = 0.0;
  double prev_pitch0_ = 0.0;
  std::chrono::steady_clock::time_point prev_solve_t_{};
  bool has_prev_ref_ = false;
  double prev_ref_yaw_ = 0.0;
  double prev_ref_yaw_vel_ = 0.0;
  double prev_ref_yaw_acc_ = 0.0;
  double prev_ref_pitch_ = 0.0;
  double prev_ref_pitch_vel_ = 0.0;
  double prev_ref_pitch_acc_ = 0.0;
  std::chrono::steady_clock::time_point prev_ref_t_{};

  TinySolver * yaw_solver_;
  TinySolver * pitch_solver_;

  void setup_yaw_solver(const std::string & config_path);
  void setup_pitch_solver(const std::string & config_path);

  Plan plan_impl(
    Target target, double bullet_speed, std::optional<Eigen::Vector2d> gimbal_yp,
    const SelfMotion & self_motion, const std::optional<Target> & target_obs, double obs_to_now,
    std::optional<std::int64_t> sim_now_us = std::nullopt);

  Eigen::Vector3d muzzle_offset_in_world(double yaw, double pitch, double roll) const;
  bool check_ballistic_hit(
    const Target & hit_target, double bullet_speed, double fly_time, double muzzle_yaw,
    double muzzle_pitch, FireDiagnostics * out_diag = nullptr,
    double eff_latency_s = -1.0) const;
  Eigen::Matrix<double, 2, 1> aim(const Target & target, double bullet_speed);
  Eigen::Matrix<double, 2, 1> aim_with_hyst(
    const Target & target, double bullet_speed, int & plate_id_io);
  Trajectory get_trajectory(
    const Target & anchor, double base_offset, double fly_time, double yaw0, double bullet_speed,
    bool future_only = false);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP