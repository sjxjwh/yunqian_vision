#ifndef TOOLS__SPIN_BANDIT_HPP
#define TOOLS__SPIN_BANDIT_HPP

#include <array>
#include <cstdint>
#include <string>

namespace tools
{

// 2027 裁判系统 + 本车传感器上下文（用于在线小陀螺策略决策）
struct SpinContext
{
  double power_limit_w = 80.0;        // 0x0201 裁判系统底盘功率上限 (W，典型 45~100 W)
  double cap_energy_j = 1500.0;       // 超级电容当前剩余能量 (J，0~2000 J)
  double self_speed_mps = 0.0;        // 底盘当前平移线速度模长 (m/s)
  double enemy_dist_m = 3.0;          // 视觉测距到的敌方目标距离 (m)
  bool enemy_hitting_reinforced = false;  // 0x0206 + 0x020E：敌方近期主要命中我方已加固区 (×0.5)
};

// 每个决策窗口（建议 1.2 ~ 1.5 s）的闭环反馈（来自 0x0206 伤害事件 + 视觉 + 超电）
struct SpinFeedback
{
  double window_s = 1.5;          // 本次统计窗口时长 (s)
  int hits_taken = 0;             // 0x0206 窗口内受击次数
  double damage_taken_hp = 0.0;   // 0x0206 窗口内实际扣血量 (HP，自动含 ×0.5/×1.5 加固倍率)
  double my_fire_duty = 0.0;      // 我方自瞄窗口内有效开火占空比 [0, 1]
  double cap_net_used_j = 0.0;    // 窗口内超电净消耗 (J，正表示净放电，负表示净充电)
};

// 安全小陀螺波形原语：
//   w(t) = w0 + a1*sin(2*pi*f1*t) + a2*sin(2*pi*f2*t + phi2)
// 采用非整数倍双频 f1/f2 打破周期性。单向臂强制保证全程 w(t) >= w_min（防人手打一梭子）；
// 正反双波峰臂过零时必然 |w| < w_min，默认禁用，仅 allow_bipolar=true 且中远距时可选
struct SpinArmSpec
{
  const char * name = "";
  double w0_80w = 4.5;          // 80 W 原地工况下的标称基底转速 (rad/s)
  double a1 = 0.0;              // 主调制幅值 (rad/s)
  double f1_hz = 1.0;           // 主调制频率 (Hz)
  double a2 = 0.0;              // 次调制幅值 (rad/s，用于破周期)
  double f2_hz = 1.37;          // 次调制频率 (Hz，与 f1 非整数倍)
  double phi2_rad = 0.7;        // 次调制固定初相 (rad)
  bool is_bipolar = false;      // 是否为正反双波峰非对称正弦（高速过零，不走单向 w>=w_min 截断）
  bool is_burst = false;        // 是否属于超电爆发臂（低超电时自动禁用）
  double min_cap_req_j = 0.0;   // 启用所需最低超电能量 (J)
};

struct SpinBanditConfig
{
  double w_min_radps = 2.5;         // 最低自旋角速度下限 (rad/s，防波谷过慢被人手打一梭子)
  double w_min_close_radps = 2.8;   // 近距 (< 2.5 m) 额外抬高的防手打下限 (rad/s)
  double w_max_radps = 12.566;      // 最高转速上限 (2 rev/s = 120 rpm)
  double alpha_max_radps2 = 35.0;   // 角加速度安全上限 (rad/s^2)
  double blend_duration_s = 0.25;   // 切换波形时的余弦平滑过渡时间 (s，避免角加速度阶跃)
  double discount_gamma = 0.82;     // 非平稳对抗遗忘因子（快速适应对手切换策略/换人）
  double exp3_eta = 0.25;           // EXP3 学习率
  double min_explore_prob = 0.06;   // 最小探索概率
  int stop_loss_hits = 4;           // 快速止损阈值：单窗口受击 >= 4 发立即强切
  double stop_loss_damage_hp = 40.0;// 快速止损阈值：单窗口扣血 >= 40 HP 立即强切
  double low_cap_protect_j = 500.0; // 低于此超电能量时禁用爆发臂并加重能耗惩罚
  bool allow_bipolar = false;       // 是否允许过零的正反双波峰臂（过零段违反 w_min，需实车验证后再开）
  double bipolar_min_dist_m = 2.8;  // 允许双波峰臂时，敌方距离低于此值仍禁用（近距人手最容易抓过零）
  uint32_t seed = 2027;
};

struct SpinBanditStatus
{
  int active_arm = 0;
  int context_bucket = 0;
  double last_reward = 0.0;
  double current_w_min = 2.5;
  bool stop_loss_triggered = false;
  std::array<double, 5> arm_probs{};
};

// 离线安全原语 + 在线折扣 EXP3 上下文多臂老虎机（纯 C++17，无第三方依赖，上位机/MCU 均可运行）
class SpinBandit
{
public:
  static constexpr int kNumArms = 5;
  static constexpr int kNumBuckets = 4;  // (原地/平移) × (近距/中远距)

  explicit SpinBandit(const SpinBanditConfig & cfg = SpinBanditConfig{});

  // 重置在线权重（新开一局或手动重置）
  void reset();

  // 用当前窗口的 0x0206/视觉/超电反馈更新当前臂权重，并选择下一窗口的激活臂。
  // 返回新选中的臂索引 [0, kNumArms-1]。
  int update_and_select(double now_s, const SpinContext & ctx, const SpinFeedback & fb);

  // 100~500 Hz 实时查询当前时刻的目标底盘角速度与角加速度（自动按功率上限、平移状态缩放并硬保 w >= w_min）
  void eval_command(
    double now_s, const SpinContext & ctx, double & out_omega, double & out_alpha) const;

  const SpinArmSpec & arm_spec(int idx) const;
  SpinBanditStatus status() const { return status_; }
  int active_arm() const { return active_arm_; }

private:
  struct EffectiveWave
  {
    double w0 = 4.0;
    double a1 = 0.0;
    double f1 = 1.0;
    double a2 = 0.0;
    double f2 = 1.37;
    double phi2 = 0.7;
    double w_min_eff = 2.5;
    bool is_bipolar = false;
  };

  int bucket_index(const SpinContext & ctx) const;
  bool arm_allowed(int arm_idx, const SpinContext & ctx) const;
  EffectiveWave adapt_arm_to_context(int arm_idx, const SpinContext & ctx) const;
  void eval_wave(const EffectiveWave & w, double t_s, double & omega, double & alpha) const;
  std::array<double, kNumArms> compute_probs(
    int bucket, const SpinContext & ctx, int banned_arm) const;
  double compute_reward(int arm_idx, const SpinContext & ctx, const SpinFeedback & fb) const;
  int sample_arm(const std::array<double, kNumArms> & probs);

  SpinBanditConfig cfg_;
  std::array<SpinArmSpec, kNumArms> arms_;
  std::array<std::array<double, kNumArms>, kNumBuckets> log_weights_{};
  int active_arm_ = 1;      // 默认从单向 Minimax 变速起步（allow_bipolar 时为 Arm 2）
  int prev_arm_ = 1;
  double switch_time_s_ = -10.0;
  uint32_t rng_state_ = 2027;
  SpinBanditStatus status_{};
};

}  // namespace tools

#endif  // TOOLS__SPIN_BANDIT_HPP
