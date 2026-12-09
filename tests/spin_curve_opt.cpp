#include <pthread.h>
#include <sched.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "io/sim/sim_gimbal_model.hpp"
#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/sim_metrics.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

namespace
{

struct PowerConfig
{
  double p_limit_w = 80.0;       // 裁判系统底盘功率上限 (W)
  double cap_max_j = 2000.0;     // 超级电容总容值 (J)
  double cap_init_j = 2000.0;    // 初始超电能量 (J，仅在非可持续爆发模式使用)
  double cap_min_j = 200.0;      // 超电保护下限 (J)
  double p_cap_max_w = 350.0;    // 超电最大瞬时放电功率 (W)
  double chg_eff = 0.90;         // 超电充电效率
  double dis_eff = 0.92;         // 超电放电效率
  double p0_w = 20.0;            // 底盘静态/待机功耗 (W)
  double kf = 5.0;               // 摩擦/滑移线性功耗系数 (W / (rad/s))
  double kd = 0.85;              // 电机铜损/阻尼二次功耗系数 (W / (rad/s)^2)
  double ka = 0.018;             // 角加速度力矩对应的电机铜损系数 (W / (rad/s^2)^2，I^2*R ∝ alpha^2)
  double j_eff = 0.42;           // 步兵底盘等效转动惯量 (kg*m^2，典型 0.35~0.60)
  double regen_eff = 0.25;       // 制动回馈比例 [0, 1]
  double w_min = 1.0;            // 安全底线 (rad/s，防近停/反转)；防手打由人手操作手群体尾部计伤决定
  double w_max = 12.566;         // 规则/云台耦合上限: 2 rev/s (12.566 rad/s = 120 rpm)
  double alpha_max = 45.0;       // 机械结构友好型底盘角加速度上限 (rad/s^2)
  bool steady_power_cap = false; // 稳态功率 (alpha=0, a_trans=0) 每时刻 <= p_limit_w，对齐电控按稳态模型预测限幅
  double ec_budget_w = 0.0;      // 电控内部功率预算上限 (W)，--level 查表结果取二者较小，0 不启用
  bool spin_in_place = false;    // 只允许原地小陀螺（串腿差速底盘不边转边平移）
  double jerk_max = 180.0;       // 角加加速度 (Jerk) 上限 (rad/s^3)，防止高频震荡损伤减速箱/同步带
  double max_f0_hz = 1.0;        // 最大基础调制频率 (Hz)，2阶谐波总带宽 <= 2.0 Hz
  // 云台 Yaw 约束（超电不给云台供电！3号步兵实测：额定 3 Nm、额定转速 120 rpm，含同步带余量）
  double yaw_tau_rated = 3.0;    // 云台 Yaw 额定力矩 (N*m)
  double yaw_w_rated = 12.566;   // 云台 Yaw 额定转速: 120 rpm (12.566 rad/s)
  double yaw_w_noload = 16.5;    // 云台 Yaw 空载极限转速 (rad/s)，超过 120 rpm 后可用力矩迅速衰减
  double yaw_j = 0.0146;         // 云台 Yaw 负载转动惯量 (kg*m^2)
  double yaw_rotor_j = 0.0025;   // Yaw 电机转子/滑环折算耦合惯量 (kg*m^2)
  double yaw_aim_reserve = 0.45; // 预留给自身自瞄跟踪与抑制同步带扭振的力矩余量比例 [0, 1]
  double yaw_ff_err = 0.25;      // 底盘前馈/同步带耦合残差系数（未完全抵消的底盘加减速扰动比例）
  double yaw_belt_stiff = 25.0;  // 同步带+闭环等效抗扰刚度 (N*m / rad)
  double enemy_spin_w = 6.0;     // 假想敌自身小陀螺转速 (rad/s)，用于我方还手评估
  bool sustainable = true;       // 可持续小陀螺：按完整周期积分净能量 >= 0
  // 旋转+平移工况底盘平动功耗参数（16 kg 步兵全向底盘）
  double chassis_mass_kg = 16.0; // 整车质量 (kg)
  double trans_kv1 = 8.0;        // 平动滚阻/摩擦线性系数 (W / (m/s))
  double trans_kv2 = 4.0;        // 平动二次阻尼/铜损系数 (W / (m/s)^2)
  double trans_ka = 0.6;         // 平动加减速电机铜损系数 (W / (m/s^2)^2)
  double trans_vw_c11 = 0.0;     // 平动-旋转耦合功耗系数 c11*|v*w| (W / (m/s * rad/s))
  double half_track_m = 0.2036;  // 半轮距 (m)，用于串腿外轮速度安全互锁 |v| + |w|*d <= wheel_safe_mps
  double wheel_safe_mps = 0.0;   // 外轮安全速度上限 (m/s)，0 表示不启用
  double self_move_v = 0.0;      // 我方侧向往复平移峰值速度 (m/s)，0 表示原地旋转
  double self_move_f = 0.35;     // 我方侧向往复频率 (Hz，周期 ~2.86 s)
  double enemy_move_v = 0.0;     // 敌方侧向往复平移峰值速度 (m/s)，0 表示原地旋转
  double enemy_move_f = 0.35;    // 敌方侧向往复频率 (Hz)
};

struct AdversaryVariant
{
  std::string name;
  double dist_m = 3.5;
  double fire_prob_thresh = 0.70;
  double fire_prob_thresh_far = 0.62;
  double fire_margin = 0.85;
  double delay_jitter_s = 0.005;
  double gun_sigma_deg = 0.20;
  float px_noise_sigma = 1.0f;
  double bullet_speed = 25.0;
  int adaptive_spin_mode = 0;  // 0=常规 EKF 对手，1=开启门控 Adaptive Q 的强队对手
  bool manual_aim = false;     // true=人手操作手对手（不走 EKF/Planner，见 ManualAimConfig）
};

// 人手操作手瞄准策略：
//   TrackPlate : 追单块装甲板跟瞄，换板后 reacq_s 停火（低速段极强，高速段易因换板停火掉输出）
//   HoldCenter : 定点架车体前沿中心（带少量横向偏置）持续连发刷板，无换板停火（高速小陀螺常用打法）
//   Hybrid     : 实战老手，感知转速 <= hybrid_switch_w 时追板吃满低速段，高于阈值时架中心连发不掉节奏
enum class ManualAimStyle
{
  TrackPlate = 0,
  HoldCenter = 1,
  Hybrid = 2,
};

// 人手操作手模型参数（经验假设，需用比赛录像校准）：
//   感知 react_s 之前的画面 -> 用 vel_window_s 窗口估计板面/车体速度并按 pursuit_gain 外推
//   (react_s + 弹丸飞行时间) -> 手部一阶跟随 hand_tau_s
struct ManualAimConfig
{
  ManualAimStyle style = ManualAimStyle::TrackPlate;
  double react_s = 0.20;          // 视觉感知 + 操作延迟 (s)
  double vel_window_s = 0.10;     // 人眼估计速度的时间窗 (s)
  double pursuit_gain = 0.75;     // 平滑追踪对速度的匹配比例 [0, 1]
  double hand_tau_s = 0.05;       // 鼠标手部一阶跟随时间常数 (s)
  double hand_sigma_deg = 0.30;   // 手部瞄准抖动 (deg，叠加在枪管散布上)
  double reacq_s = 0.12;          // 追板模式下换板后重新瞄准、暂不开火的时间 (s)
  double center_bias_m = 0.0;     // 架中心刷板时相对车体正中前沿的横向预瞄偏置 (m)
  double hybrid_switch_w = 3.2;   // 混合模式在追板与架中心之间切换的感知转速阈值 (rad/s)
  double view_cone_deg = 62.0;    // 可选中的装甲板最大正对夹角 (deg，与视觉可见性一致)
  double fire_hz = 10.0;          // 按住扳机射频 (Hz)
};

struct YamlDefaults
{
  double dist_near = 3.0;
  double dist_far = 5.0;
  double muzzle_z = 0.097;
  double delay_s = 0.040;
  double prob_near = 0.70;
  double prob_far = 0.62;
  double air_k = 0.0;
};

YamlDefaults load_yaml_defaults(const std::string & path)
{
  YamlDefaults d;
  try {
    auto y = tools::load(path);
    if (y["fire_prob_dist_near"]) d.dist_near = y["fire_prob_dist_near"].as<double>();
    if (y["fire_prob_dist_far"]) d.dist_far = y["fire_prob_dist_far"].as<double>();
    if (y["muzzle_z_offset"]) d.muzzle_z = y["muzzle_z_offset"].as<double>();
    if (y["high_speed_delay_time"]) d.delay_s = y["high_speed_delay_time"].as<double>();
    if (y["fire_prob_thresh"]) d.prob_near = y["fire_prob_thresh"].as<double>();
    if (y["fire_prob_thresh_far"]) d.prob_far = y["fire_prob_thresh_far"].as<double>();
    if (y["air_k"]) d.air_k = y["air_k"].as<double>();
  } catch (...) {
  }
  return d;
}

struct OptConfig
{
  std::string config_path = "configs/sim.yaml";
  std::string out_csv;
  std::string render_video;            // 导出左右分屏可视化对瞄对比视频 (.mp4)
  std::string chassis_type = "power";  // "power" (功率优先) 或 "hp" (血量优先)
  int level = 0;                       // 1..10 按 2027 表 5-17 自动查表；0 表示手动 --p-limit
  bool all_levels = false;             // 批量扫描 1..10 级输出各等级最优小陀螺参数表
  bool raw_dps = false;                // 去掉概率火控门槛，直接按纯几何开火并统计真实 3D 命中 DPS
  bool bench_dist = false;             // 对比不同距离下概率火控 vs 纯几何火控打匀速目标的收益
  bool eval_dists = false;             // 寻优后按 2..6m 分距离评估最优曲线 vs 匀速基准
  bool scenarios = false;              // 批量对比 4 大实战工况（原地/平移 × 我方/敌方）
  bool bench_vision = false;           // 视觉端抗变速小陀螺 A/B/C 零回归对比测试
  bool minimax = false;                // 混合假想敌（普通 EKF + 强队 Adaptive Q）Minimax 寻优
  bool bench_bipolar = false;          // 实测对比单向变速 vs 非对称双波峰正弦（过零停留时间约束）
  bool bench_manual = false;           // 人手操作手对手 vs EKF 对手：不同匀速/变速曲线下的命中对比
  double duration_s = 5.0;
  int iters = 100;                     // CMA-ES 代数上限（满足收敛判据提前停止）
  int popsize = 16;                    // CMA-ES 每代候选曲线数，整代批量并行评估
  std::vector<double> eval_curve;      // --eval-curve 给定曲线 [w0, f0, b1, a2, b2]，非空时跳过寻优
  int eval_seeds = 1;                  // 每条曲线评估的仿真种子组数（取平均削平目标函数尖点）
  uint32_t seed = 2027;
  int threads = 0;                     // evaluate_curve 并行线程数，0 = 进程允许的全部 CPU
  std::vector<int> cpus;               // 线程绑核列表（main 中由 sched_getaffinity 填充）
  bool test_mode = false;
  PowerConfig power;
  ManualAimConfig manual;              // --bench-manual 的标称操作手
  int hand_pop = 30;                   // 操作手群体规模（均分至追板 / 架中心 / 混合 3 类策略）
  double hand_tail_frac = 0.10;        // 人手计伤取最强前 10% 操作手（防强手，不标定平均水平）
  std::vector<ManualAimConfig> operators;
  YamlDefaults yaml_def;
};

// 操作手群体：覆盖 3 类实战打法（追板 / 架中心刷板 / 低速追板+高速架中心混合），
// 每类在经验参数区间内做固定种子拉丁超立方采样，无需录像标定即可覆盖策略与个体方差
std::vector<ManualAimConfig> make_operator_population(int n, uint32_t seed)
{
  struct Range
  {
    double lo, hi;
  };
  const std::array<Range, 6> ranges = {{
    {0.15, 0.35},    // react_s
    {0.50, 0.90},    // pursuit_gain
    {0.20, 0.50},    // hand_sigma_deg
    {0.08, 0.15},    // reacq_s
    {-0.035, 0.035}, // center_bias_m
    {2.50, 4.00},    // hybrid_switch_w
  }};
  n = std::max(1, n);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  // 将群体均分到 3 类策略，每类各自做拉丁超立方采样，避免某类在随机抽样下缺少强操作手
  const std::array<ManualAimStyle, 3> styles = {
    ManualAimStyle::TrackPlate, ManualAimStyle::HoldCenter, ManualAimStyle::Hybrid};
  std::vector<ManualAimConfig> pop;
  pop.reserve(n);
  for (int s = 0; s < 3; ++s) {
    const int sub_n = (n + 2 - s) / 3;
    if (sub_n <= 0) continue;
    std::array<std::vector<int>, 6> perm;
    for (auto & pm : perm) {
      pm.resize(sub_n);
      std::iota(pm.begin(), pm.end(), 0);
      std::shuffle(pm.begin(), pm.end(), rng);
    }
    for (int j = 0; j < sub_n; ++j) {
      std::array<double, 6> v{};
      for (int d = 0; d < 6; ++d) {
        const double q = (perm[d][j] + u01(rng)) / sub_n;
        v[d] = ranges[d].lo + q * (ranges[d].hi - ranges[d].lo);
      }
      ManualAimConfig op;
      op.style = styles[s];
      op.react_s = v[0];
      op.pursuit_gain = v[1];
      op.hand_sigma_deg = v[2];
      op.reacq_s = v[3];
      op.center_bias_m = v[4];
      op.hybrid_switch_w = v[5];
      pop.push_back(op);
    }
  }
  return pop;
}

// 最强 frac 部分（至少 1 人）的均值
double tail_mean(std::vector<double> v, double frac)
{
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end(), std::greater<double>());
  const size_t k = std::clamp<size_t>(
    static_cast<size_t>(std::ceil(frac * static_cast<double>(v.size()))), 1, v.size());
  return std::accumulate(v.begin(), v.begin() + k, 0.0) / static_cast<double>(k);
}

// 2027 规则手册 §5.5.2 表 5-17：步兵机器人底盘功率上限 (W)
double lookup_2027_infantry_power_limit(const std::string & chassis_type, int level)
{
  static constexpr double kPowerFirst[10] = {60, 65, 70, 75, 80, 85, 90, 95, 100, 100};
  static constexpr double kHpFirst[10] = {45, 50, 55, 60, 65, 70, 75, 80, 90, 100};
  const int idx = std::clamp(level, 1, 10) - 1;
  return (chassis_type == "hp") ? kHpFirst[idx] : kPowerFirst[idx];
}

// 规则表功率上限与电控内部预算取较小值
double effective_power_limit(const OptConfig & opt, int level)
{
  const double rule = lookup_2027_infantry_power_limit(opt.chassis_type, level);
  return opt.power.ec_budget_w > 1e-6 ? std::min(rule, opt.power.ec_budget_w) : rule;
}

// 2027 规则手册 §5.5.2 表 5-17：步兵机器人上限血量 (HP)
double lookup_2027_infantry_hp(const std::string & chassis_type, int level)
{
  static constexpr double kPowerFirstHp[10] = {150, 175, 200, 225, 250, 275, 300, 325, 350, 400};
  static constexpr double kHpFirstHp[10] = {200, 225, 250, 275, 300, 325, 350, 375, 400, 400};
  const int idx = std::clamp(level > 0 ? level : 5, 1, 10) - 1;
  return (chassis_type == "hp") ? kHpFirstHp[idx] : kPowerFirstHp[idx];
}

// 低频平滑小陀螺角速度曲线（2 阶谐波，固定一阶相位 a1=0, b1>=0 以消除相位平移过拟合）：
//   w(t) = w0 + b1*sin(2*pi*f0*t) + a2*cos(4*pi*f0*t) + b2*sin(4*pi*f0*t)
// 优化参数维数：5 维 [w0, f0, b1, a2, b2]
struct SpinCurve
{
  static constexpr int kHarmonics = 2;
  static constexpr int kOptDim = 5;  // [w0, f0, b1, a2, b2]

  double w0 = 6.0;
  double f0 = 0.8;
  std::array<double, kHarmonics> a{};  // a[0] 固定为 0.0
  std::array<double, kHarmonics> b{};  // b[0] >= 0.0

  static SpinCurve from_norm(const std::vector<double> & u, const PowerConfig & p)
  {
    // u in [0, 1]^5
    SpinCurve c;
    c.w0 = 2.0 + u[0] * (p.w_max - 2.0);
    c.f0 = 0.45 + u[1] * std::max(0.05, p.max_f0_hz - 0.45);
    const double lim1 = p.w_max * 0.45;
    const double lim2 = p.w_max * 0.225;
    c.a[0] = 0.0;
    c.b[0] = u[2] * lim1;
    c.a[1] = (2.0 * u[3] - 1.0) * lim2;
    c.b[1] = (2.0 * u[4] - 1.0) * lim2;
    return c;
  }

  std::vector<double> to_norm(const PowerConfig & p) const
  {
    std::vector<double> u(kOptDim, 0.5);
    u[0] = std::clamp((w0 - 2.0) / std::max(0.1, p.w_max - 2.0), 0.0, 1.0);
    u[1] = std::clamp((f0 - 0.45) / std::max(0.05, p.max_f0_hz - 0.45), 0.0, 1.0);
    const double lim1 = p.w_max * 0.45;
    const double lim2 = p.w_max * 0.225;
    u[2] = std::clamp(b[0] / std::max(0.1, lim1), 0.0, 1.0);
    u[3] = std::clamp(0.5 * (a[1] / std::max(0.1, lim2) + 1.0), 0.0, 1.0);
    u[4] = std::clamp(0.5 * (b[1] / std::max(0.1, lim2) + 1.0), 0.0, 1.0);
    return u;
  }

  void eval(double t, double & omega, double & alpha, double * out_jerk = nullptr) const
  {
    omega = w0;
    alpha = 0.0;
    double jerk = 0.0;
    const double base = 2.0 * M_PI * f0;
    for (int k = 0; k < kHarmonics; ++k) {
      const double wk = base * static_cast<double>(k + 1);
      const double phase = wk * t;
      const double c = std::cos(phase);
      const double s = std::sin(phase);
      omega += a[k] * c + b[k] * s;
      alpha += (-a[k] * s + b[k] * c) * wk;
      jerk += (-a[k] * c - b[k] * s) * (wk * wk);
    }
    if (out_jerk) *out_jerk = jerk;
  }
};

// 统计用低速区阈值 (rad/s)：仅用于报告最长低速停留，不参与约束
constexpr double kLowSpeedRadps = 2.5;

// 2 个周期内 |w| < w_low 的最长连续停留时间 (s)
double longest_low_speed_dwell(const SpinCurve & curve, double w_low)
{
  const double T = 1.0 / std::max(0.1, curve.f0);
  const double dt_s = 0.001;
  const int n_steps = static_cast<int>(std::round(2.0 * T / dt_s));
  double cur_dwell = 0.0, max_dwell = 0.0;
  for (int i = 0; i < n_steps; ++i) {
    double w = 0.0, a = 0.0;
    curve.eval(i * dt_s, w, a);
    if (std::abs(w) < w_low) {
      cur_dwell += dt_s;
      max_dwell = std::max(max_dwell, cur_dwell);
    } else {
      cur_dwell = 0.0;
    }
  }
  return max_dwell;
}

struct PowerTrace
{
  bool feasible = true;
  double violation = 0.0;
  double min_cap_j = 0.0;
  double end_cap_j = 0.0;
  double mean_power_w = 0.0;
  double peak_power_w = 0.0;
  double min_w = 1e9;
  double max_abs_w = 0.0;
  double max_abs_alpha = 0.0;
  double max_abs_jerk = 0.0;
};

struct EvalResult
{
  PowerTrace power;
  double fire_duty = 0.0;        // 敌方开火帧占比 [0, 1]
  double mean_p_hit = 0.0;       // 敌方平均命中概率
  double hit_flux = 0.0;         // 期望命中弹丸通量 sum(fire_rate * p_hit) / N
  double sim_hit_rate = 0.0;     // 敌方对我 3D 弹丸实际命中率
  double sim_hits_per_s = 0.0;   // 敌方每秒对我命中数
  double my_fire_duty = 0.0;     // 我方还手开火占空比
  double my_hit_rate = 0.0;      // 我方还手 3D 弹丸实际命中率
  double my_hits_per_s = 0.0;    // 我方每秒命中敌方数
  double net_hp_diff_10s = 0.0;  // 10秒同时间血量差 (我方DPS - 敌方DPS) * 10 * 10
  double win_rem_hp = 0.0;       // 打赢对手后我方剩余血量 (HP)
  double ekf_hits_per_s = 0.0;   // EKF 类对手平均每秒命中
  double manual_tail_hits_per_s = 0.0;  // 人手操作手群体最强 hand_tail_frac 部分的平均每秒命中
  double max_low_dwell_s = 0.0;  // 曲线 |w| < kLowSpeedRadps 的最长连续停留 (s，寻优输出而非约束)
  double cost = 0.0;             // 总优化代价（越低越好）
};

double compute_chassis_power(
  double omega, double alpha, const PowerConfig & cfg, double v_trans = 0.0, double a_trans = 0.0)
{
  const double p_static = cfg.p0_w + cfg.kf * std::abs(omega) + cfg.kd * omega * omega;
  const double p_copper_acc = cfg.ka * alpha * alpha;
  const double p_inert = cfg.j_eff * omega * alpha;
  const double p_dyn = (p_inert >= 0.0) ? p_inert : (cfg.regen_eff * p_inert);

  double p_trans = 0.0;
  if (std::abs(v_trans) > 1e-6 || std::abs(a_trans) > 1e-6) {
    const double p_t_stat =
      cfg.trans_kv1 * std::abs(v_trans) + cfg.trans_kv2 * v_trans * v_trans +
      cfg.trans_vw_c11 * std::abs(v_trans * omega) + cfg.trans_ka * a_trans * a_trans;
    const double p_t_inert = cfg.chassis_mass_kg * v_trans * a_trans;
    const double p_t_dyn = (p_t_inert >= 0.0) ? p_t_inert : (cfg.regen_eff * p_t_inert);
    p_trans = std::max(0.0, p_t_stat + p_t_dyn);
  }
  return std::max(0.0, p_static + p_copper_acc + p_dyn + p_trans);
}

void eval_lateral_motion(double t, double v_peak, double f_hz, double & y, double & vy, double & ay)
{
  if (v_peak <= 1e-6 || f_hz <= 1e-6) {
    y = 0.0;
    vy = 0.0;
    ay = 0.0;
    return;
  }
  const double w = 2.0 * M_PI * f_hz;
  const double amp = v_peak / w;
  const double phase = w * t;
  y = amp * std::sin(phase);
  vy = v_peak * std::cos(phase);
  ay = -v_peak * w * std::sin(phase);
}

PowerTrace simulate_power(const SpinCurve & curve, double duration_s, const PowerConfig & cfg)
{
  PowerTrace pt;
  // 可持续模式下，按完整周期从半电 (0.5*cap_max_j) 起步积分；
  // 若叠加侧向平移，取旋转周期与平移周期的较大值（或公倍近似）避免截断误差。
  double eval_T = std::max(0.5, duration_s);
  if (cfg.sustainable) {
    const double t_spin = 1.0 / std::max(0.1, curve.f0);
    if (cfg.self_move_v > 1e-6 && cfg.self_move_f > 1e-6) {
      eval_T = std::max(t_spin * 2.0, 1.0 / cfg.self_move_f);
    } else {
      eval_T = t_spin;
    }
  }
  const double cap_start =
    cfg.sustainable ? (0.5 * cfg.cap_max_j) : std::clamp(cfg.cap_init_j, 0.0, cfg.cap_max_j);
  double cap = cap_start;
  pt.min_cap_j = cap;

  const double dt = 0.002;  // 500 Hz 积分
  const int steps = static_cast<int>(std::round(eval_T / dt));
  double sum_p = 0.0;

  for (int i = 0; i < steps; ++i) {
    const double t = i * dt;
    double w = 0.0, a = 0.0, jerk = 0.0;
    curve.eval(t, w, a, &jerk);
    double y_m = 0.0, vy_m = 0.0, ay_m = 0.0;
    eval_lateral_motion(t, cfg.self_move_v, cfg.self_move_f, y_m, vy_m, ay_m);

    pt.min_w = std::min(pt.min_w, w);
    pt.max_abs_w = std::max(pt.max_abs_w, std::abs(w));
    pt.max_abs_alpha = std::max(pt.max_abs_alpha, std::abs(a));
    pt.max_abs_jerk = std::max(pt.max_abs_jerk, std::abs(jerk));

    if (w < cfg.w_min) {
      pt.feasible = false;
      pt.violation += (cfg.w_min - w) * 3.0 * dt;
    }
    if (std::abs(w) > cfg.w_max) {
      pt.feasible = false;
      pt.violation += (std::abs(w) - cfg.w_max) * 2.0 * dt;
    }
    if (std::abs(a) > cfg.alpha_max) {
      pt.feasible = false;
      pt.violation += (std::abs(a) - cfg.alpha_max) * 0.5 * dt;
    }
    if (std::abs(jerk) > cfg.jerk_max) {
      pt.feasible = false;
      pt.violation += (std::abs(jerk) - cfg.jerk_max) * 0.1 * dt;
    }
    if (cfg.wheel_safe_mps > 1e-6) {
      const double v_outer = std::abs(vy_m) + std::abs(w) * cfg.half_track_m;
      if (v_outer > cfg.wheel_safe_mps) {
        pt.feasible = false;
        pt.violation += (v_outer - cfg.wheel_safe_mps) * 10.0 * dt;
      }
    }

    // 云台 Yaw 力矩预算与拖偏同口径：(yaw_j * yaw_ff_err + yaw_rotor_j) * |a|
    const double over_rated = std::max(0.0, std::abs(w) - cfg.yaw_w_rated);
    const double span = std::max(0.5, cfg.yaw_w_noload - cfg.yaw_w_rated);
    const double yaw_tau_avail = cfg.yaw_tau_rated * std::clamp(1.0 - over_rated / span, 0.10, 1.0);
    const double yaw_tau_budget = yaw_tau_avail * (1.0 - cfg.yaw_aim_reserve);
    const double yaw_tau_disturb = (cfg.yaw_j * cfg.yaw_ff_err + cfg.yaw_rotor_j) * std::abs(a);
    if (yaw_tau_disturb > yaw_tau_budget) {
      pt.feasible = false;
      pt.violation += (yaw_tau_disturb - yaw_tau_budget) * 10.0 * dt;
    }

    if (cfg.steady_power_cap) {
      // 电控按稳态模型 c0..c11 预测功率并压指令，惯性项不参与，故稳态部分超限的波峰会被削平
      const double p_ss = compute_chassis_power(w, 0.0, cfg, vy_m, 0.0);
      if (p_ss > cfg.p_limit_w) {
        pt.feasible = false;
        pt.violation += (p_ss - cfg.p_limit_w) * 0.2 * dt;
      }
    }

    const double p = compute_chassis_power(w, a, cfg, vy_m, ay_m);
    sum_p += p;
    pt.peak_power_w = std::max(pt.peak_power_w, p);

    if (p > cfg.p_limit_w) {
      const double p_dis = p - cfg.p_limit_w;
      if (p_dis > cfg.p_cap_max_w) {
        pt.feasible = false;
        pt.violation += (p_dis - cfg.p_cap_max_w) * 0.05 * dt;
      }
      cap -= (p_dis / std::max(0.1, cfg.dis_eff)) * dt;
    } else {
      const double p_chg = cfg.p_limit_w - p;
      cap = std::min(cfg.cap_max_j, cap + p_chg * cfg.chg_eff * dt);
    }

    pt.min_cap_j = std::min(pt.min_cap_j, cap);
    if (cap < cfg.cap_min_j) {
      pt.feasible = false;
      pt.violation += (cfg.cap_min_j - cap) * 0.02 * dt;
    }
  }

  pt.end_cap_j = cap;
  pt.mean_power_w = sum_p / std::max(1, steps);

  if (cfg.sustainable && cap < cap_start - 1.0) {
    pt.feasible = false;
    pt.violation += (cap_start - cap) * 0.02;
  }
  return pt;
}

// 统一闭环仿真内核：可用于“敌方打我（target_curve=我的小陀螺，self_curve=nullptr）”
// 以及“我还手打敌（target_curve=敌方匀速小陀螺，self_curve=我的小陀螺含同步带/力矩耦合）”
struct SimRunOut
{
  double fire_duty = 0.0;
  double mean_p_hit = 0.0;
  double hit_flux = 0.0;
  double sim_hit_rate = 0.0;
  double sim_hits_per_s = 0.0;
};

struct VisFrame
{
  double t_sec = 0.0;
  double w_true = 0.0;
  double w_ekf = 0.0;
  double power_w = 0.0;
  Eigen::Vector2d cur_yp{0.0, 0.0};
  Eigen::Vector2d plan_yp{0.0, 0.0};
  bool control = false;
  bool fire_want = false;
  bool actual_fire = false;
  double p_hit = 0.0;
  uint32_t shots = 0;
  uint32_t hits = 0;
  double hit_rate = 0.0;
  Eigen::Vector3d car_center{3.0, 0.0, 0.0};
  std::vector<tools::SimArmorPlate> gt_plates;
  std::vector<Eigen::Vector4d> ekf_xyza;
  std::vector<std::array<double, 3>> bullets;
  std::vector<std::vector<cv::Point2f>> gt_px;
  std::vector<std::vector<cv::Point2f>> ekf_px;
  int hit_flash = 0;   // >0 刚命中
  int miss_flash = 0;  // >0 刚脱靶
};

SimRunOut run_closed_loop_sim(
  const SpinCurve & target_curve, const SpinCurve * self_curve, const OptConfig & opt,
  const auto_aim::Solver & base_solver, const AdversaryVariant & adv, double init_theta,
  uint32_t seed, double curve_t_offset = 0.0, double target_move_v = 0.0,
  double target_move_f = 0.35, double shooter_move_v = 0.0, double shooter_move_f = 0.35,
  int adaptive_spin_mode = 0, std::vector<VisFrame> * trace = nullptr)
{
  auto_aim::Planner planner(opt.config_path);
  planner.set_fire_margin(adv.fire_margin);
  if (adv.fire_prob_thresh > 0.0) {
    planner.set_fire_prob_schedule(
      adv.fire_prob_thresh, adv.fire_prob_thresh_far, opt.yaml_def.dist_near,
      opt.yaml_def.dist_far);
  } else {
    planner.set_fire_prob_schedule(
      0.0, 0.0, opt.yaml_def.dist_near, opt.yaml_def.dist_far);
  }
  planner.set_use_fire_mlp(true);
  planner.set_gun_sigma_deg(adv.gun_sigma_deg, adv.gun_sigma_deg);
  planner.set_fire_delay_jitter(adv.delay_jitter_s);

  auto_aim::Solver solver = base_solver;
  auto gimbal_model = io::SimGimbalModel::from_yaml(opt.config_path);
  const double air_k = planner.air_k();
  // SimMetrics 设高上限 25Hz，由 Planner 的 plan.fire_rate_hz 实际节流发弹
  tools::SimMetrics gt_metrics(25.0, air_k);
  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, opt.yaml_def.muzzle_z);

  const Eigen::Vector3d car_center(adv.dist_m, 0.0, 0.0);
  const double r1 = 0.24, r2 = 0.27, h_diff = 0.03;
  const double mount_pitch = 15.0 * M_PI / 180.0;

  std::mt19937 rng(seed);
  std::normal_distribution<double> n01(0.0, 1.0);
  std::normal_distribution<float> px_noise(0.0f, adv.px_noise_sigma);
  constexpr double D2R = M_PI / 180.0;

  const double dt = 0.01;  // 100 Hz
  const int steps = static_cast<int>(std::round(opt.duration_s / dt));
  // 视觉观测延迟队列：模拟相机曝光+传输+推理约 delay_s - 0.010s (30ms)；
  // 下方 pred_t.predict(obs_delay) 将 EKF 推回当前时刻 t，SimGimbalModel 内含 500 Hz LQI +
  // 速度/加速度前馈（力矩环滞后 6ms），不额外叠加 active_delay_time_ 以保持开火判据零相位对齐。
  const int obs_delay_frames =
    std::max(0, static_cast<int>(std::round((opt.yaml_def.delay_s - 0.010) / dt)));
  struct DelayedObs
  {
    std::vector<auto_aim::Armor> armors;
    int best_idx = -1;
    Eigen::Quaterniond q_g2w = Eigen::Quaterniond::Identity();
    Eigen::Vector3d shooter_vel = Eigen::Vector3d::Zero();
  };
  std::deque<DelayedObs> obs_queue;

  double theta = init_theta;
  bool target_init = false;
  int lost_count = 0;
  auto_aim::Target ekf_target;
  Eigen::VectorXd P0_dig(13);
  P0_dig << 1, 4, 1, 4, 1, 4, 0.4, 25, 0.01, 0.01, 0.005, 0.04, 0.04;

  gimbal_model.reset(0.0, 0.0, 0ULL);

  uint64_t ctrl_frames = 0, fire_frames = 0;
  double sum_p_hit = 0.0, sum_flux = 0.0;
  double fire_cooldown_s = 0.0;

  for (int k = 0; k < steps; ++k) {
    const double t_sec = k * dt;
    const uint64_t ts_ns = static_cast<uint64_t>(t_sec * 1e9);

    if (k > 0) {
      const int sub = 10;
      const double sub_dt = dt / sub;
      for (int s = 0; s < sub; ++s) {
        double w = 0.0, a = 0.0;
        target_curve.eval(curve_t_offset + (k - 1) * dt + (s + 0.5) * sub_dt, w, a);
        theta = tools::limit_rad(theta + w * sub_dt);
      }
    }

    // 若评估我方还手，计算我方底盘对云台 Yaw 的耦合扰动与同步带抖动
    double yaw_belt_lag = 0.0;
    double belt_vib_rad = 0.0;
    if (self_curve) {
      double w_s = 0.0, a_s = 0.0, j_s = 0.0;
      self_curve->eval(curve_t_offset + t_sec, w_s, a_s, &j_s);
      const double over_rated = std::max(0.0, std::abs(w_s) - opt.power.yaw_w_rated);
      const double span = std::max(0.5, opt.power.yaw_w_noload - opt.power.yaw_w_rated);
      const double yaw_avail = std::clamp(1.0 - over_rated / span, 0.15, 1.0);
      const double tau_res = (opt.power.yaw_j * opt.power.yaw_ff_err + opt.power.yaw_rotor_j) * a_s;
      yaw_belt_lag = tau_res / std::max(5.0, opt.power.yaw_belt_stiff * yaw_avail);
      belt_vib_rad = (0.00018 * std::abs(a_s) + 0.00004 * std::abs(j_s)) / yaw_avail;
    }

    double y_tgt = 0.0, vy_tgt = 0.0, ay_tgt = 0.0;
    double y_self = 0.0, vy_self = 0.0, ay_self = 0.0;
    eval_lateral_motion(curve_t_offset + t_sec, target_move_v, target_move_f, y_tgt, vy_tgt, ay_tgt);
    eval_lateral_motion(
      curve_t_offset + t_sec + 0.5, shooter_move_v, shooter_move_f, y_self, vy_self, ay_self);
    const Eigen::Vector3d rel_car_center = car_center + Eigen::Vector3d(0.0, y_tgt - y_self, 0.0);
    const Eigen::Vector3d shooter_vel(0.0, vy_self, 0.0);

    const Eigen::Vector2d cur_yp = gimbal_model.state_yp();
    const Eigen::Quaterniond q_g2w =
      Eigen::AngleAxisd(cur_yp[0] - yaw_belt_lag, Eigen::Vector3d::UnitZ()) *
      Eigen::AngleAxisd(cur_yp[1], Eigen::Vector3d::UnitY());
    solver.set_R_gimbal2world(q_g2w);

    std::vector<tools::SimArmorPlate> gt_plates;
    gt_plates.reserve(4);
    std::vector<auto_aim::Armor> vis_armors;
    vis_armors.reserve(4);
    int best_vis_idx = -1;
    double best_dot = -1.0;

    const float extra_px = static_cast<float>(belt_vib_rad * 1200.0);
    for (int i = 0; i < 4; ++i) {
      const double yaw = tools::limit_rad(theta + i * M_PI / 2.0);
      const bool odd = (i == 1 || i == 3);
      const double r = odd ? r2 : r1;
      const double z_off = odd ? h_diff : 0.0;
      const Eigen::Vector3d xyz =
        rel_car_center + Eigen::Vector3d(-r * std::cos(yaw), -r * std::sin(yaw), z_off);

      tools::SimArmorPlate p;
      p.center = xyz;
      p.yaw = yaw;
      p.mount_pitch = mount_pitch;
      p.width = 0.135;
      p.height = 0.125;
      gt_plates.push_back(p);

      const Eigen::Vector3d n_world(-std::cos(yaw), -std::sin(yaw), 0.0);
      const double dot = n_world.dot((-xyz).normalized());
      if (dot < std::cos(62.0 * D2R)) continue;

      auto px = solver.reproject_armor(
        xyz, yaw, auto_aim::ArmorType::small, auto_aim::ArmorName::four, 0.0, 0.0);
      if (px.size() != 4) continue;

      std::vector<cv::Point2f> noisy_pts(4);
      cv::Point2f center(0.f, 0.f);
      for (int j = 0; j < 4; ++j) {
        noisy_pts[j] = cv::Point2f(
          px[j].x + px_noise(rng) + extra_px * static_cast<float>(n01(rng)),
          px[j].y + px_noise(rng));
        center += noisy_pts[j];
      }
      auto_aim::Armor a(0, 4, 0.95f, cv::boundingRect(noisy_pts), noisy_pts);
      a.color = auto_aim::Color::blue;
      a.name = auto_aim::ArmorName::four;
      a.type = auto_aim::ArmorType::small;
      a.priority = auto_aim::ArmorPriority::first;
      a.center = center * 0.25f;
      a.center_norm = cv::Point2f(a.center.x / 1440.f, a.center.y / 1080.f);

      if (dot > best_dot) {
        best_dot = dot;
        best_vis_idx = static_cast<int>(vis_armors.size());
      }
      vis_armors.push_back(std::move(a));
    }

    obs_queue.push_back({std::move(vis_armors), best_vis_idx, q_g2w, shooter_vel});
    if (static_cast<int>(obs_queue.size()) > obs_delay_frames) {
      auto delayed = std::move(obs_queue.front());
      obs_queue.pop_front();
      if (target_init) ekf_target.predict(dt, delayed.shooter_vel);
      solver.set_R_gimbal2world(delayed.q_g2w);
      if (!delayed.armors.empty()) {
        if (!target_init || ekf_target.diverged() || lost_count >= 15) {
          auto & init_armor = delayed.armors[std::max(0, delayed.best_idx)];
          solver.solve(init_armor);
          ekf_target = auto_aim::Target(
            init_armor, std::chrono::steady_clock::time_point{}, 0.25, 4, P0_dig);
          ekf_target.set_adaptive_spin_mode(adaptive_spin_mode);
          target_init = true;
          lost_count = 0;
        } else {
          std::vector<auto_aim::Armor *> ptrs;
          ptrs.reserve(delayed.armors.size());
          for (auto & a : delayed.armors) ptrs.push_back(&a);
          if (ekf_target.update_uvl(ptrs, solver)) {
            lost_count = 0;
          } else {
            lost_count++;
          }
        }
      } else if (target_init) {
        lost_count++;
      }
    } else if (target_init) {
      ekf_target.predict(dt, shooter_vel);
    }

    auto_aim::SelfMotion sm;
    sm.vel = shooter_vel;
    sm.muzzle_in_gimbal = muzzle_in_gimbal;

    auto_aim::Plan plan{};
    if (target_init && ekf_target.convergened()) {
      // 将处于 (t - obs_delay) 的 EKF 状态前瞻 obs_delay (0.03s)，推回当前时刻 t 供 Planner 规划与开火判定
      auto pred_t = ekf_target;
      pred_t.predict(obs_delay_frames * dt, shooter_vel);
      plan = planner.plan(pred_t, adv.bullet_speed, cur_yp, sm);
    }

    if (plan.control) {
      gimbal_model.step(
        plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel, plan.pitch_acc, ts_ns);
    } else {
      gimbal_model.step(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ts_ns);
    }

    const bool active = (t_sec >= 0.6) && plan.control;
    const bool fire_want = active && plan.fire;
    fire_cooldown_s = std::max(0.0, fire_cooldown_s - dt);
    bool actual_fire = false;
    if (fire_want && fire_cooldown_s <= 1e-6) {
      actual_fire = true;
      const double rate = std::max(1.0, static_cast<double>(plan.fire_rate_hz > 0 ? plan.fire_rate_hz : 10.0f));
      fire_cooldown_s = 1.0 / rate;
    }

    if (active) {
      ctrl_frames++;
      sum_p_hit += plan.diag.p_hit;
      if (fire_want) {
        fire_frames++;
        sum_flux += static_cast<double>(plan.fire_rate_hz) * plan.diag.p_hit;
      }
    }

    const double shot_yaw = tools::limit_rad(
      cur_yp[0] - yaw_belt_lag + (adv.gun_sigma_deg * D2R + belt_vib_rad) * n01(rng));
    const double shot_pitch = cur_yp[1] + adv.gun_sigma_deg * D2R * n01(rng);
    const Eigen::Matrix3d R_g2w = q_g2w.toRotationMatrix();
    const Eigen::Vector3d muzzle_origin = R_g2w * muzzle_in_gimbal;

    const auto step_snap = gt_metrics.update(
      t_sec, Eigen::Vector3d(shot_yaw, shot_pitch, 0.0), plan.control, plan.yaw, plan.pitch,
      actual_fire, adv.bullet_speed, gt_plates, muzzle_origin, shooter_vel);

    if (trace) {
      VisFrame vf;
      vf.t_sec = t_sec;
      double wt = 0.0, at = 0.0;
      target_curve.eval(curve_t_offset + t_sec, wt, at);
      vf.w_true = wt;
      vf.w_ekf = target_init ? ekf_target.ekf_x()[7] : 0.0;
      vf.power_w = compute_chassis_power(wt, at, opt.power, vy_tgt, ay_tgt);
      vf.cur_yp = cur_yp;
      vf.plan_yp = Eigen::Vector2d(plan.yaw, plan.pitch);
      vf.control = plan.control;
      vf.fire_want = fire_want;
      vf.actual_fire = actual_fire;
      vf.p_hit = plan.diag.p_hit;
      vf.shots = step_snap.shots;
      vf.hits = step_snap.hits;
      vf.hit_rate = step_snap.hit_rate;
      vf.car_center = rel_car_center;
      vf.gt_plates = gt_plates;
      vf.bullets = step_snap.bullets;
      for (const auto & rs : step_snap.resolved_shots) {
        if (rs.outcome == 1) vf.hit_flash = 1;
        else vf.miss_flash = 1;
      }

      // 在当前真实云台视角下投影真值装甲板与 EKF 预测装甲板
      solver.set_R_gimbal2world(q_g2w);
      for (const auto & gp : gt_plates) {
        const Eigen::Vector3d nw(-std::cos(gp.yaw), -std::sin(gp.yaw), 0.0);
        if (nw.dot((-gp.center).normalized()) < std::cos(75.0 * D2R)) continue;
        auto px = solver.reproject_armor(
          gp.center, gp.yaw, auto_aim::ArmorType::small, auto_aim::ArmorName::four, 0.0, 0.0);
        if (px.size() == 4) vf.gt_px.push_back(std::move(px));
      }
      if (target_init && ekf_target.convergened()) {
        auto pred_vis = ekf_target;
        pred_vis.predict(obs_delay_frames * dt, shooter_vel);
        vf.ekf_xyza = pred_vis.armor_xyza_list();
        for (const auto & xyza : vf.ekf_xyza) {
          const Eigen::Vector3d pos = xyza.head<3>();
          const double yw = xyza[3];
          const Eigen::Vector3d nw(-std::cos(yw), -std::sin(yw), 0.0);
          if (nw.dot((-pos).normalized()) < std::cos(75.0 * D2R)) continue;
          auto px = solver.reproject_armor(
            pos, yw, auto_aim::ArmorType::small, auto_aim::ArmorName::four, 0.0, 0.0);
          if (px.size() == 4) vf.ekf_px.push_back(std::move(px));
        }
      }
      trace->push_back(std::move(vf));
    }
  }

  const auto snap = gt_metrics.update(
    opt.duration_s, Eigen::Vector3d(gimbal_model.state_yp()[0], gimbal_model.state_yp()[1], 0.0),
    false, 0.0, 0.0, false, adv.bullet_speed, {}, muzzle_in_gimbal, Eigen::Vector3d::Zero());

  SimRunOut out;
  out.fire_duty = ctrl_frames > 0 ? static_cast<double>(fire_frames) / ctrl_frames : 0.0;
  out.mean_p_hit = ctrl_frames > 0 ? sum_p_hit / ctrl_frames : 0.0;
  out.hit_flux = ctrl_frames > 0 ? sum_flux / ctrl_frames : 0.0;
  out.sim_hit_rate = snap.hit_rate;
  out.sim_hits_per_s = static_cast<double>(snap.hits) / std::max(0.5, opt.duration_s - 0.6);
  return out;
}

// 人手操作手闭环：不走 EKF/Planner，按 ManualAimConfig 的感知延迟 + 速度外推 + 手部跟随瞄准最正对板。
// 追踪残差约为 (1 - pursuit_gain) * 板面切向速度 * (react_s + 飞行时间) 加上变速带来的外推误差，
// 低转速或过零停留时残差落入板宽即被连续命中，为寻优提供“转得慢会被手打”的代价。
SimRunOut run_manual_aim_sim(
  const SpinCurve & target_curve, const OptConfig & opt, const ManualAimConfig & h,
  const AdversaryVariant & adv, double init_theta, uint32_t seed, double curve_t_offset = 0.0,
  double target_move_v = 0.0, double target_move_f = 0.35, double shooter_move_v = 0.0,
  double shooter_move_f = 0.35)
{
  tools::SimMetrics gt_metrics(h.fire_hz, opt.yaml_def.air_k);
  const Eigen::Vector3d muzzle_in_gimbal(0.06, 0.0, opt.yaml_def.muzzle_z);
  const Eigen::Vector3d car_center(adv.dist_m, 0.0, 0.0);
  const double r1 = 0.24, r2 = 0.27, h_diff = 0.03;
  const double mount_pitch = 15.0 * M_PI / 180.0;
  constexpr double D2R = M_PI / 180.0;

  std::mt19937 rng(seed);
  std::normal_distribution<double> n01(0.0, 1.0);

  const double dt = 0.01;  // 100 Hz
  const int steps = static_cast<int>(std::round(opt.duration_s / dt));
  const int delay_frames = std::max(1, static_cast<int>(std::round(h.react_s / dt)));
  const int vel_frames = std::max(1, static_cast<int>(std::round(h.vel_window_s / dt)));
  const double cos_cone = std::cos(h.view_cone_deg * D2R);

  // 装甲板编号随 theta 固定，history[k][i] 可直接差分得到同一块板的速度；
  // history_center[k] 记录相对车体中心位置，供架中心刷板与混合模式使用
  std::vector<std::vector<tools::SimArmorPlate>> history;
  std::vector<Eigen::Vector3d> history_center;
  history.reserve(steps);
  history_center.reserve(steps);
  const double r_avg = 0.5 * (r1 + r2);

  double theta = init_theta;
  double hand_yaw = 0.0, hand_pitch = 0.0;
  int last_sel = -1;
  bool last_hold_center = (h.style == ManualAimStyle::HoldCenter);
  double reacq_left = 0.0;
  uint64_t active_frames = 0, fire_frames = 0;

  for (int k = 0; k < steps; ++k) {
    const double t_sec = k * dt;
    if (k > 0) {
      const int sub = 10;
      const double sub_dt = dt / sub;
      for (int s = 0; s < sub; ++s) {
        double w = 0.0, a = 0.0;
        target_curve.eval(curve_t_offset + (k - 1) * dt + (s + 0.5) * sub_dt, w, a);
        theta = tools::limit_rad(theta + w * sub_dt);
      }
    }

    double y_tgt = 0.0, vy_tgt = 0.0, ay_tgt = 0.0;
    double y_self = 0.0, vy_self = 0.0, ay_self = 0.0;
    eval_lateral_motion(curve_t_offset + t_sec, target_move_v, target_move_f, y_tgt, vy_tgt, ay_tgt);
    eval_lateral_motion(
      curve_t_offset + t_sec + 0.5, shooter_move_v, shooter_move_f, y_self, vy_self, ay_self);
    const Eigen::Vector3d rel_car_center = car_center + Eigen::Vector3d(0.0, y_tgt - y_self, 0.0);
    const Eigen::Vector3d shooter_vel(0.0, vy_self, 0.0);

    std::vector<tools::SimArmorPlate> gt_plates;
    gt_plates.reserve(4);
    for (int i = 0; i < 4; ++i) {
      const double yaw = tools::limit_rad(theta + i * M_PI / 2.0);
      const bool odd = (i == 1 || i == 3);
      const double r = odd ? r2 : r1;
      tools::SimArmorPlate p;
      p.center = rel_car_center +
                 Eigen::Vector3d(-r * std::cos(yaw), -r * std::sin(yaw), odd ? h_diff : 0.0);
      p.yaw = yaw;
      p.mount_pitch = mount_pitch;
      gt_plates.push_back(p);
    }
    history.push_back(gt_plates);
    history_center.push_back(rel_car_center);

    // 感知 react_s 之前的画面，根据操作手策略选择瞄准点与开火逻辑
    int sel = -1;
    bool has_aim = false;
    bool hold_center_now = (h.style == ManualAimStyle::HoldCenter);
    Eigen::Vector3d aim_pos = Eigen::Vector3d::Zero();
    const int kd = k - delay_frames;
    if (kd >= vel_frames) {
      const auto & seen = history[kd];
      const Eigen::Vector3d & c_now = history_center[kd];
      const Eigen::Vector3d & c_prev = history_center[kd - vel_frames];
      const Eigen::Vector3d v_car = (c_now - c_prev) / (vel_frames * dt);

      double best_dot = cos_cone;
      for (int i = 0; i < 4; ++i) {
        const Eigen::Vector3d n_world(-std::cos(seen[i].yaw), -std::sin(seen[i].yaw), 0.0);
        const double dot = n_world.dot((-seen[i].center).normalized());
        if (dot > best_dot) {
          best_dot = dot;
          sel = i;
        }
      }

      if (h.style == ManualAimStyle::Hybrid) {
        // 混合老手：根据感知到的装甲板相对车体的角速度在追板与架中心间切换
        double w_est = 0.0;
        if (sel >= 0) {
          const Eigen::Vector3d rel_now = seen[sel].center - c_now;
          const Eigen::Vector3d rel_prev = history[kd - vel_frames][sel].center - c_prev;
          const double v_spin = (rel_now - rel_prev).head<2>().norm() / (vel_frames * dt);
          w_est = v_spin / r_avg;
        }
        hold_center_now = (sel < 0) || (w_est > h.hybrid_switch_w);
      }

      if (hold_center_now) {
        // 架车体前沿中心连发刷板：仅跟车体平动中心，不追单板、不触发换板停火
        const double t_fly = c_now.norm() / std::max(5.0, adv.bullet_speed);
        const Eigen::Vector3d pred_c = c_now + h.pursuit_gain * v_car * (h.react_s + t_fly);
        Eigen::Vector3d dir_front(-pred_c.x(), -pred_c.y(), 0.0);
        const double nrm = dir_front.norm();
        if (nrm > 1e-6) {
          dir_front /= nrm;
        } else {
          dir_front = Eigen::Vector3d(-1.0, 0.0, 0.0);
        }
        const Eigen::Vector3d dir_lat(-dir_front.y(), dir_front.x(), 0.0);
        aim_pos = pred_c + dir_front * r_avg + dir_lat * h.center_bias_m +
                  Eigen::Vector3d(0.0, 0.0, 0.5 * h_diff);
        has_aim = true;
      } else if (sel >= 0) {
        const Eigen::Vector3d p = seen[sel].center;
        const Eigen::Vector3d v = (p - history[kd - vel_frames][sel].center) / (vel_frames * dt);
        const double t_fly = p.norm() / std::max(5.0, adv.bullet_speed);
        aim_pos = p + h.pursuit_gain * v * (h.react_s + t_fly);
        has_aim = true;
      }
    }

    if (hold_center_now) {
      reacq_left = 0.0;
      last_sel = -1;
    } else {
      // 仅在追板模式下发生实际换板（而非刚从架中心顺手接住正面来板）时触发换板停火
      if (sel != last_sel) {
        if (sel >= 0 && !last_hold_center && last_sel >= 0) reacq_left = h.reacq_s;
        last_sel = sel;
      }
      reacq_left = std::max(0.0, reacq_left - dt);
    }
    last_hold_center = hold_center_now;

    const Eigen::Matrix3d R_hand =
      (Eigen::AngleAxisd(hand_yaw, Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(hand_pitch, Eigen::Vector3d::UnitY()))
        .toRotationMatrix();
    const Eigen::Vector3d muzzle_origin = R_hand * muzzle_in_gimbal;
    if (has_aim) {
      const tools::Trajectory3D traj(
        adv.bullet_speed, aim_pos - muzzle_origin, shooter_vel, opt.yaml_def.air_k);
      if (!traj.unsolvable) {
        const double a = std::min(1.0, dt / std::max(1e-3, h.hand_tau_s));
        hand_yaw = tools::limit_rad(hand_yaw + a * tools::limit_rad(traj.yaw - hand_yaw));
        hand_pitch += a * (-traj.pitch - hand_pitch);
      }
    }

    const bool active = (t_sec >= 0.6) && has_aim;
    const bool fire = active && (hold_center_now || reacq_left <= 1e-9);
    if (active) {
      active_frames++;
      if (fire) fire_frames++;
    }

    const double sigma = (adv.gun_sigma_deg + h.hand_sigma_deg) * D2R;
    const double shot_yaw = tools::limit_rad(hand_yaw + sigma * n01(rng));
    const double shot_pitch = hand_pitch + sigma * n01(rng);
    gt_metrics.update(
      t_sec, Eigen::Vector3d(shot_yaw, shot_pitch, 0.0), active, hand_yaw, hand_pitch, fire,
      adv.bullet_speed, gt_plates, muzzle_origin, shooter_vel);
  }

  const auto snap = gt_metrics.update(
    opt.duration_s, Eigen::Vector3d(hand_yaw, hand_pitch, 0.0), false, 0.0, 0.0, false,
    adv.bullet_speed, {}, muzzle_in_gimbal, Eigen::Vector3d::Zero());

  SimRunOut out;
  out.fire_duty = active_frames > 0 ? static_cast<double>(fire_frames) / active_frames : 0.0;
  out.sim_hit_rate = snap.hit_rate;
  out.sim_hits_per_s = static_cast<double>(snap.hits) / std::max(0.5, opt.duration_s - 0.6);
  return out;
}

// 进程允许运行的 CPU 列表（受 taskset 限制）
std::vector<int> allowed_cpus()
{
  std::vector<int> cpus;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    for (int c = 0; c < CPU_SETSIZE; ++c) {
      if (CPU_ISSET(c, &set)) cpus.push_back(c);
    }
  }
  return cpus;
}

void pin_current_thread(int cpu)
{
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// 并行执行 fn(0..n-1)：主线程绑 cpus[0] 并参与计算，其余线程依次绑 cpus[1..]。
// 每个线程固定单核：本机 i9-14900HX 在 P 核间迁移会清 MXCSR 异常屏蔽位触发 SIGFPE
void parallel_for(size_t n, const OptConfig & opt, const std::function<void(size_t)> & fn)
{
  const size_t n_threads = std::min(n, static_cast<size_t>(std::max(1, opt.threads)));
  if (n_threads <= 1 || opt.cpus.empty()) {
    for (size_t k = 0; k < n; ++k) fn(k);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::exception_ptr> errors(n_threads);
  auto work = [&](size_t t) {
    try {
      for (size_t k = next++; k < n; k = next++) fn(k);
    } catch (...) {
      errors[t] = std::current_exception();
      next = n;
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(n_threads - 1);
  for (size_t t = 1; t < n_threads; ++t) {
    pool.emplace_back([&, t] {
      pin_current_thread(opt.cpus[t % opt.cpus.size()]);
      work(t);
    });
  }
  work(0);
  for (auto & th : pool) th.join();
  for (auto & e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

// 对 2 个均匀错开初始角度与曲线时间初相取平均，防止一阶/二阶谐波相位过拟合
constexpr std::array<double, 2> kInitThetas = {0.2, 0.2 + M_PI / 4.0};

// 多种子评估时各组仿真种子的间隔（质数，远大于单组内 i/p/j 偏移与还手 +7919，组间不重叠）
constexpr uint32_t kEvalSeedStride = 104729;

// 一条曲线评估所需的全部仿真在批量任务表中的下标；样本维 = 种子组 s × 相位 p，下标 s * 2 + p
struct CurveJobs
{
  std::vector<std::vector<int>> enemy_job;               // [变体][样本] 敌方打我
  std::vector<std::vector<int>> my_job;                  // [变体][样本] 我方还手
  std::vector<std::vector<std::vector<int>>> manual_job; // [变体][操作手][样本] 人手打我
};

EvalResult aggregate_curve(
  const SpinCurve & curve, const OptConfig & opt, const std::vector<AdversaryVariant> & variants,
  const CurveJobs & cj, const std::vector<SimRunOut> & results)
{
  EvalResult agg;
  agg.power = simulate_power(curve, opt.duration_s, opt.power);
  agg.max_low_dwell_s = longest_low_speed_dwell(curve, kLowSpeedRadps);
  int count = 0;
  int ekf_count = 0;
  bool has_manual = false;

  const size_t n_samples = kInitThetas.size() * static_cast<size_t>(std::max(1, opt.eval_seeds));
  for (size_t i = 0; i < variants.size(); ++i) {
    if (variants[i].manual_aim) {
      // 人手对手：对操作手群体逐人取相位平均命中，再取最强 hand_tail_frac 部分的均值（防方差尾部而非平均水平）
      has_manual = true;
      std::vector<double> op_hits(opt.operators.size(), 0.0);
      for (size_t j = 0; j < opt.operators.size(); ++j) {
        for (size_t q = 0; q < n_samples; ++q) {
          op_hits[j] += results[cj.manual_job[i][j][q]].sim_hits_per_s /
                        static_cast<double>(n_samples);
        }
      }
      agg.manual_tail_hits_per_s =
        std::max(agg.manual_tail_hits_per_s, tail_mean(op_hits, opt.hand_tail_frac));
    }
    for (size_t q = 0; q < n_samples; ++q) {
      if (!variants[i].manual_aim) {
        const auto & r = results[cj.enemy_job[i][q]];
        agg.fire_duty += r.fire_duty;
        agg.mean_p_hit += r.mean_p_hit;
        agg.hit_flux += r.hit_flux;
        agg.sim_hit_rate += r.sim_hit_rate;
        agg.ekf_hits_per_s += r.sim_hits_per_s;
        ekf_count++;
      }

      if (!opt.raw_dps) {
        const auto & mr = results[cj.my_job[i][q]];
        agg.my_fire_duty += mr.fire_duty;
        agg.my_hit_rate += mr.sim_hit_rate;
        agg.my_hits_per_s += mr.sim_hits_per_s;
      }
      count++;
    }
  }
  const double inv_ekf = 1.0 / std::max(1, ekf_count);
  agg.fire_duty *= inv_ekf;
  agg.mean_p_hit *= inv_ekf;
  agg.hit_flux *= inv_ekf;
  agg.sim_hit_rate *= inv_ekf;
  agg.ekf_hits_per_s *= inv_ekf;
  // 按更危险的一类对手计伤：EKF 类取平均，人手类取群体尾部，避免人手被多个 EKF 对手平均掉
  agg.sim_hits_per_s =
    has_manual ? std::max(agg.ekf_hits_per_s, agg.manual_tail_hits_per_s) : agg.ekf_hits_per_s;

  const double inv_n = 1.0 / std::max(1, count);
  agg.my_fire_duty *= inv_n;
  agg.my_hit_rate *= inv_n;
  agg.my_hits_per_s *= inv_n;

  const double hp_max = lookup_2027_infantry_hp(opt.chassis_type, opt.level);
  const double my_hp_dps = agg.my_hits_per_s * 10.0;
  const double enemy_hp_dps = agg.sim_hits_per_s * 10.0;
  agg.net_hp_diff_10s = (my_hp_dps - enemy_hp_dps) * 10.0;
  if (my_hp_dps > 1.0) {
    const double t_kill = hp_max / my_hp_dps;
    agg.win_rem_hp = hp_max - enemy_hp_dps * t_kill;
  } else {
    agg.win_rem_hp = -hp_max;
  }

  if (opt.raw_dps) {
    agg.cost = 1.0 * agg.sim_hits_per_s + 0.15 * agg.sim_hit_rate + 0.05 * agg.fire_duty;
  } else {
    agg.cost = -(agg.win_rem_hp + 0.3 * agg.net_hp_diff_10s) * 0.02 + 0.5 * agg.fire_duty +
               0.05 * agg.hit_flux;
  }
  if (!agg.power.feasible) {
    agg.cost += 100.0 + 10.0 * agg.power.violation;
  }
  return agg;
}

// 批量评估：所有曲线的全部独立仿真进同一个任务表并行执行，再逐条按原串行顺序汇总
// （累加顺序不变，结果与单线程逐位一致）。闭环 EKF 仿真最重，全部先入队便于负载均衡
std::vector<EvalResult> evaluate_curves(
  const std::vector<SpinCurve> & curves, const OptConfig & opt, const auto_aim::Solver & solver,
  const std::vector<AdversaryVariant> & variants)
{
  SpinCurve enemy_curve;
  enemy_curve.w0 = opt.power.enemy_spin_w;
  enemy_curve.f0 = 0.8;

  // 每条曲线在 eval_seeds 组仿真种子 × 2 个初相位上取平均；第 0 组种子与单种子评估完全一致
  const size_t n_seeds = static_cast<size_t>(std::max(1, opt.eval_seeds));
  const size_t n_samples = kInitThetas.size() * n_seeds;
  std::vector<std::function<SimRunOut()>> jobs;
  std::vector<CurveJobs> cjs(curves.size());
  for (size_t c = 0; c < curves.size(); ++c) {
    const SpinCurve * cur = &curves[c];
    const double period_s = 1.0 / std::max(0.1, cur->f0);
    const std::array<double, 2> t_offsets = {0.0, 0.25 * period_s};
    auto & cj = cjs[c];
    cj.enemy_job.assign(variants.size(), std::vector<int>(n_samples, -1));
    cj.my_job.assign(variants.size(), std::vector<int>(n_samples, -1));
    cj.manual_job.resize(variants.size());
    for (size_t i = 0; i < variants.size(); ++i) {
      for (size_t q = 0; q < n_samples; ++q) {
        const size_t s = q / kInitThetas.size();
        const size_t p = q % kInitThetas.size();
        const uint32_t sd =
          opt.seed + static_cast<uint32_t>(s * kEvalSeedStride + i * 131 + p * 977);
        const double th = kInitThetas[p];
        const double toff = t_offsets[p];
        if (!variants[i].manual_aim) {
          // 敌方打我：target 是我方 (self_move)，shooter 是敌方 (enemy_move)
          cj.enemy_job[i][q] = static_cast<int>(jobs.size());
          jobs.push_back([&opt, &solver, &variants, cur, i, th, sd, toff] {
            return run_closed_loop_sim(
              *cur, nullptr, opt, solver, variants[i], th, sd, toff, opt.power.self_move_v,
              opt.power.self_move_f, opt.power.enemy_move_v, opt.power.enemy_move_f,
              variants[i].adaptive_spin_mode);
          });
        }
        if (!opt.raw_dps) {
          // 我方还手：target 是敌方 (enemy_move)，shooter 是我方 (self_move)，使用我方最新 Mode 1 视觉
          cj.my_job[i][q] = static_cast<int>(jobs.size());
          jobs.push_back([&opt, &solver, &variants, &enemy_curve, cur, i, th, sd, toff] {
            return run_closed_loop_sim(
              enemy_curve, cur, opt, solver, variants[i], th + 0.3, sd + 7919, toff,
              opt.power.enemy_move_v, opt.power.enemy_move_f, opt.power.self_move_v,
              opt.power.self_move_f, 1);
          });
        }
      }
    }
  }
  for (size_t c = 0; c < curves.size(); ++c) {
    const SpinCurve * cur = &curves[c];
    const double period_s = 1.0 / std::max(0.1, cur->f0);
    const std::array<double, 2> t_offsets = {0.0, 0.25 * period_s};
    for (size_t i = 0; i < variants.size(); ++i) {
      if (!variants[i].manual_aim) continue;
      auto & mj = cjs[c].manual_job[i];
      mj.assign(opt.operators.size(), std::vector<int>(n_samples, -1));
      for (size_t j = 0; j < opt.operators.size(); ++j) {
        for (size_t q = 0; q < n_samples; ++q) {
          const size_t s = q / kInitThetas.size();
          const size_t p = q % kInitThetas.size();
          const uint32_t sd =
            opt.seed + static_cast<uint32_t>(s * kEvalSeedStride + i * 131 + p * 977 + j * 53);
          const double th = kInitThetas[p];
          const double toff = t_offsets[p];
          mj[j][q] = static_cast<int>(jobs.size());
          jobs.push_back([&opt, &variants, cur, i, j, th, sd, toff] {
            return run_manual_aim_sim(
              *cur, opt, opt.operators[j], variants[i], th, sd, toff, opt.power.self_move_v,
              opt.power.self_move_f, opt.power.enemy_move_v, opt.power.enemy_move_f);
          });
        }
      }
    }
  }

  std::vector<SimRunOut> results(jobs.size());
  parallel_for(jobs.size(), opt, [&](size_t k) { results[k] = jobs[k](); });

  std::vector<EvalResult> out;
  out.reserve(curves.size());
  for (size_t c = 0; c < curves.size(); ++c) {
    out.push_back(aggregate_curve(curves[c], opt, variants, cjs[c], results));
  }
  return out;
}

EvalResult evaluate_curve(
  const SpinCurve & curve, const OptConfig & opt, const auto_aim::Solver & solver,
  const std::vector<AdversaryVariant> & variants)
{
  return evaluate_curves({curve}, opt, solver, variants).front();
}

void print_eval(const std::string & label, const SpinCurve & c, const EvalResult & r)
{
  std::cout << std::fixed << std::setprecision(2)
            << "[" << label << "] "
            << "我方还手=" << r.my_hits_per_s << "hits/s(" << (r.my_hit_rate * 100.0) << "%) "
            << "敌方命中=" << r.sim_hits_per_s << "hits/s(duty=" << (r.fire_duty * 100.0) << "%) "
            << "| 10s血量差=" << (r.net_hp_diff_10s >= 0 ? "+" : "") << r.net_hp_diff_10s << "HP "
            << "胜后余血=" << r.win_rem_hp << "HP "
            << "| P_avg=" << r.power.mean_power_w << "W E_min=" << r.power.min_cap_j << "J "
            << "w=[" << r.power.min_w << "," << r.power.max_abs_w << "] "
            << "a_max=" << r.power.max_abs_alpha << " jerk=" << r.power.max_abs_jerk << " "
            << (r.power.feasible ? "[OK]" : "[VIOLATION]") << "\n";
  std::cout << "  敌方分项: EKF均值=" << r.ekf_hits_per_s << "hits/s 人手尾部="
            << r.manual_tail_hits_per_s << "hits/s | |w|<" << kLowSpeedRadps
            << " 最长停留=" << std::setprecision(3) << r.max_low_dwell_s << "s\n"
            << std::setprecision(2);
  // 曲线参数保留 4 位：目标函数对参数很敏感，2 位小数复算可差 0.6 hits/s
  std::cout << std::setprecision(4) << "  w0=" << c.w0 << " f0=" << c.f0 << " Hz | b1=" << c.b[0]
            << " h2=(" << c.a[1] << "," << c.b[1] << ")\n"
            << std::setprecision(2);
}

bool export_csv(const std::string & path, const SpinCurve & curve, const OptConfig & opt)
{
  std::ofstream ofs(path);
  if (!ofs.is_open()) return false;
  ofs << "t_s,omega_rad_s,alpha_rad_s2,jerk_rad_s3,power_w,cap_j\n";

  double cap = opt.power.sustainable ? (0.5 * opt.power.cap_max_j)
                                     : std::clamp(opt.power.cap_init_j, 0.0, opt.power.cap_max_j);
  const double dt = 0.01;
  const int steps = static_cast<int>(std::round(opt.duration_s / dt));
  for (int i = 0; i < steps; ++i) {
    const double t = i * dt;
    double w = 0.0, a = 0.0, j = 0.0;
    curve.eval(t, w, a, &j);
    const double p = compute_chassis_power(w, a, opt.power);
    if (p > opt.power.p_limit_w) {
      cap -= ((p - opt.power.p_limit_w) / std::max(0.1, opt.power.dis_eff)) * dt;
    } else {
      cap = std::min(opt.power.cap_max_j, cap + (opt.power.p_limit_w - p) * opt.power.chg_eff * dt);
    }
    ofs << std::fixed << std::setprecision(4)
        << t << "," << w << "," << a << "," << j << "," << p << "," << cap << "\n";
  }
  return true;
}

void print_usage(const char * prog)
{
  std::cout
    << "用法: " << prog << " [选项]\n"
    << "  --config <path>      自瞄配置 YAML (默认 configs/sim.yaml)\n"
    << "  --chassis-type <t>   2027 步兵底盘类型: power (功率优先) | hp (血量优先)\n"
    << "  --level <1..10>      按 2027 规则表 5-17 自动设置对应等级底盘功率上限\n"
    << "  --all-levels         批量扫描 1..10 级，生成各等级最优小陀螺参数表\n"
    << "  --serial-leg         三号串联腿步兵预设：70 W + 2000 J 超电 (放电 <= 100 W)、角加速度 16 rad/s^2、仅原地小陀螺\n"
    << "  --p-limit <W>        手动指定底盘功率上限 (默认 80.0 W)\n"
    << "  --cap-max <J>        超级电容容量 (默认 2000.0 J)\n"
    << "  --cap-min <J>        超级电容保护下限 (默认 200.0 J)\n"
    << "  --w-min <rad/s>      最小自旋角速度安全底线 (默认 1.0 rad/s；防手打由人手群体尾部计伤决定)\n"
    << "  --w-max <rad/s>      最大自旋角速度 (默认 12.566 rad/s = 2 rev/s)\n"
    << "  --yaw-tau <Nm>       云台 Yaw 额定力矩 (默认 3.0 Nm)\n"
    << "  --yaw-rpm <rpm>      云台 Yaw 额定转速 (默认 120 rpm)\n"
    << "  --alpha-max <rad/s2> 底盘角加速度上限 (默认 45.0 rad/s^2)\n"
    << "  --jerk-max <rad/s3>  角加加速度上限 (默认 180.0 rad/s^3，防高频震荡)\n"
    << "  --max-f0 <Hz>        最大调制基频 (默认 1.0 Hz，2阶谐波总带宽<=2.0Hz)\n"
    << "  --iters <N>          CMA-ES 代数上限 (默认 100，收敛或连续 30 代无改进提前停止)\n"
    << "  --popsize <N>        CMA-ES 每代候选曲线数 (默认 16)\n"
    << "  --seed <N>           仿真噪声/操作手群体/寻优随机种子 (默认 2027)\n"
    << "  --eval-seeds <N>     每条曲线在 N 组仿真种子上取平均 (默认 1；寻优建议 3，耗时约 N 倍)\n"
    << "  --eval-curve <w0,f0,b1,a2,b2>  跳过寻优，只评估给定曲线与匀速基准 (可配合 --seed / --eval-dists)\n"
    << "  --threads <N>        仿真评估并行线程数 (默认 = 允许的 CPU 数，可用 taskset 限定；每线程固定单核)\n"
    << "  --duration <s >      单次仿真评估时长 (默认 5.0 s)\n"
    << "  --no-sustainable     允许期末超电能量净消耗（爆发模式）\n"
    << "  --raw-dps            去掉概率火控门槛，直接按真实 3D 物理命中 DPS 寻优\n"
    << "  --bench-dist         对比不同距离下概率火控 vs 纯几何火控打匀速目标的收益\n"
    << "  --eval-dists         寻优后输出 2~6m 各距离分项对抗效果对比表\n"
    << "  --self-move-v <m/s>  我方侧向往复平移峰值速度 (默认 0 = 原地)\n"
    << "  --enemy-move-v <m/s> 敌方侧向往复平移峰值速度 (默认 0 = 原地)\n"
    << "  --scenarios          批量测试 4 大实战工况（原地/平移 × 我方/敌方）\n"
    << "  --bench-vision       视觉端抗变速小陀螺 A/B/C 零回归对比测试\n"
    << "  --minimax            混合假想敌 (普通 EKF + 强队 Adaptive Q) 原地/平移双模 Minimax 寻优\n"
    << "  --bench-bipolar      对比单向防手打变速 vs 非对称正反双波峰正弦 (含低速停留时间统计)\n"
    << "  --bench-manual       人手操作手 vs EKF 对手在不同匀速/变速曲线下的命中对比\n"
    << "  --hand-react <s>     人手模型感知+操作延迟 (默认 0.20 s)\n"
    << "  --hand-gain <0..1>   人手模型对板面速度的追踪匹配比例 (默认 0.75)\n"
    << "  --hand-sigma <deg>   人手模型瞄准抖动 (默认 0.30 deg)\n"
    << "                       (以上 3 项仅作用于 --bench-manual 的标称操作手)\n"
    << "  --hand-pop <N>       寻优用操作手群体规模 (默认 30，追板/架中心/混合三类均分 LHS 采样)\n"
    << "  --hand-tail <0..1>   人手计伤取最强操作手比例 (默认 0.10 = 前 10%)\n"
    << "  --render-video <mp4> 渲染左右分屏高清对瞄对比视频 (匀速 vs 非对称双波峰)\n"
    << "  --out-csv <path>     导出最优小陀螺曲线 CSV\n"
    << "  --test               快速离线自检模式（验证约束与优化收益）\n";
}

// 三号串联腿步兵预设（参数取自 27-wheel-leg-wbc-feat-contact-joint-detect @ chassis 0aad8d7 的
// chassis_params.h + physical_profile_20260921.h）
// 功率模型对齐 MIT 轮力矩功率分配：母线功率 Στω + k_cu·Στ² + idle；
// 裁判功率 70 W，超出部分由超电补（最大放电 100 W，轮侧最多 170 W），低于 70 W 时富余功率给超电充电
void apply_serial_leg_preset(PowerConfig & p)
{
  p.p_limit_w = 70.0;                // CHASSIS_POWER_BASE_LIMIT_W（含平衡功率）
  p.ec_budget_w = 70.0;              // 能量反馈未接入，P_max 恒为基准值，不随等级上浮
  p.cap_max_j = 2000.0;              // 超电总容量
  p.cap_init_j = 2000.0;
  p.p_cap_max_w = 100.0;             // 超电最大放电功率
  p.steady_power_cap = false;        // 旧稳态指令限幅 CHASSIS_POWER_ENABLE=0（2026-11-13 起立排查临时关闭），恢复后改 true
  p.regen_eff = 0.65;                // CHASSIS_MIT_WHEEL_REGEN_EFF
  p.p0_w = 4.0 + 3.0;                // CHASSIS_MIT_WHEEL_IDLE_W (4 W) + 小陀螺微劈叉残余平衡功耗余量 (~3W，估计值)
  p.kf = 3.755907;                   // c6（开源文档系数，本车尚未辨识）
  p.kd = 0.287786;                   // c8
  p.trans_kv1 = 13.085010;           // c5
  p.trans_kv2 = 7.724018;            // c7
  p.trans_vw_c11 = 4.723325;         // c11
  p.chassis_mass_kg = 17.1;          // PHYS_TOTAL_MASS_KG
  // 车身 Iz 0.2740 + 轮 2×0.6279×d² + 腿 (1.605+1.481)×d² + 轮表观惯量 2×0.0045×(d/r)²，d=0.2311, r=0.06
  p.j_eff = 0.639;
  // 偏航加速力矩每轮 τ = J·α·r / (2d)，铜损 k_cu·Στ² = k_cu·J²·r²·α² / (2d²)，k_cu = 1.65 W/(N·m)^2
  p.ka = 0.0227;
  // 低腿档 (髋高 <= 0.23 m) 物理角加速度上限 16 rad/s^2；电控 BAL_MAX_CMD_WZ_ACC/DEC (12/10) 是为操作手感，
  // 小陀螺曲线需电控放开到 16。高腿档调度后 w_max 降到 6 rad/s、α 仅 BAL_ACC_HIGH_LEG / d ≈ 5.2 rad/s^2
  p.alpha_max = 16.0;
  p.w_max = 12.0;                    // BAL_MAX_WZ_RADPS
  p.w_min = 2.8;                     // 防人手打下限
  p.half_track_m = 0.2311;           // PHYS_HALF_TRACK_M
  p.wheel_safe_mps = 3.2;            // CHASSIS_SPIN_WHEEL_SAFE_MPS
  // 差速底盘边转边平移只能做到每半周期前进距离恒定而非匀速，串腿不采用
  p.spin_in_place = true;
}

bool parse_args(int argc, char ** argv, OptConfig & opt)
{
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--serial-leg") apply_serial_leg_preset(opt.power);
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need_val = [&](const std::string & flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "缺少参数值: " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      return false;
    } else if (a == "--config") {
      opt.config_path = need_val(a);
    } else if (a == "--chassis-type") {
      opt.chassis_type = need_val(a);
      if (opt.chassis_type != "power" && opt.chassis_type != "hp") {
        std::cerr << "--chassis-type 仅支持 power 或 hp\n";
        std::exit(2);
      }
    } else if (a == "--level") {
      opt.level = std::clamp(std::stoi(need_val(a)), 1, 10);
    } else if (a == "--all-levels") {
      opt.all_levels = true;
    } else if (a == "--serial-leg") {
      // 已在循环前预扫描应用，其余选项可在任意位置覆盖预设
    } else if (a == "--p-limit") {
      opt.power.p_limit_w = std::stod(need_val(a));
    } else if (a == "--cap-max") {
      opt.power.cap_max_j = std::stod(need_val(a));
      opt.power.cap_init_j = opt.power.cap_max_j;
    } else if (a == "--cap-min") {
      opt.power.cap_min_j = std::stod(need_val(a));
    } else if (a == "--w-min") {
      opt.power.w_min = std::stod(need_val(a));
    } else if (a == "--w-max") {
      opt.power.w_max = std::stod(need_val(a));
    } else if (a == "--yaw-tau") {
      opt.power.yaw_tau_rated = std::stod(need_val(a));
    } else if (a == "--yaw-rpm") {
      opt.power.yaw_w_rated = std::stod(need_val(a)) * (2.0 * M_PI / 60.0);
    } else if (a == "--alpha-max") {
      opt.power.alpha_max = std::stod(need_val(a));
    } else if (a == "--jerk-max") {
      opt.power.jerk_max = std::stod(need_val(a));
    } else if (a == "--max-f0") {
      opt.power.max_f0_hz = std::stod(need_val(a));
    } else if (a == "--threads") {
      opt.threads = std::max(1, std::stoi(need_val(a)));
    } else if (a == "--iters") {
      opt.iters = std::stoi(need_val(a));
    } else if (a == "--popsize") {
      opt.popsize = std::max(4, std::stoi(need_val(a)));
    } else if (a == "--eval-seeds") {
      opt.eval_seeds = std::max(1, std::stoi(need_val(a)));
    } else if (a == "--seed") {
      opt.seed = static_cast<uint32_t>(std::stoul(need_val(a)));
    } else if (a == "--eval-curve") {
      std::stringstream ss(need_val(a));
      std::string tok;
      opt.eval_curve.clear();
      while (std::getline(ss, tok, ',')) opt.eval_curve.push_back(std::stod(tok));
      if (opt.eval_curve.size() != 5) {
        std::cerr << "--eval-curve 需要 5 个逗号分隔的数: w0,f0,b1,a2,b2\n";
        std::exit(2);
      }
    } else if (a == "--duration") {
      opt.duration_s = std::stod(need_val(a));
    } else if (a == "--no-sustainable") {
      opt.power.sustainable = false;
    } else if (a == "--raw-dps") {
      opt.raw_dps = true;
    } else if (a == "--bench-dist") {
      opt.bench_dist = true;
    } else if (a == "--eval-dists") {
      opt.eval_dists = true;
    } else if (a == "--self-move-v") {
      opt.power.self_move_v = std::stod(need_val(a));
    } else if (a == "--enemy-move-v") {
      opt.power.enemy_move_v = std::stod(need_val(a));
    } else if (a == "--scenarios") {
      opt.scenarios = true;
    } else if (a == "--bench-vision") {
      opt.bench_vision = true;
    } else if (a == "--minimax") {
      opt.minimax = true;
    } else if (a == "--bench-bipolar") {
      opt.bench_bipolar = true;
    } else if (a == "--bench-manual") {
      opt.bench_manual = true;
    } else if (a == "--hand-react") {
      opt.manual.react_s = std::stod(need_val(a));
    } else if (a == "--hand-gain") {
      opt.manual.pursuit_gain = std::clamp(std::stod(need_val(a)), 0.0, 1.0);
    } else if (a == "--hand-sigma") {
      opt.manual.hand_sigma_deg = std::stod(need_val(a));
    } else if (a == "--hand-pop") {
      opt.hand_pop = std::max(1, std::stoi(need_val(a)));
    } else if (a == "--hand-tail") {
      opt.hand_tail_frac = std::clamp(std::stod(need_val(a)), 0.01, 1.0);
    } else if (a == "--render-video") {
      opt.render_video = need_val(a);
    } else if (a == "--out-csv") {
      opt.out_csv = need_val(a);
    } else if (a == "--test") {
      opt.test_mode = true;
      opt.iters = 10;
      opt.duration_s = 3.5;
    } else {
      std::cerr << "未知选项: " << a << "\n";
      print_usage(argv[0]);
      std::exit(2);
    }
  }
  if (opt.power.spin_in_place && opt.power.self_move_v > 1e-6) {
    std::cerr << "--serial-leg 只支持原地小陀螺，不能与 --self-move-v 同用\n";
    std::exit(2);
  }
  return true;
}

struct OptSummary
{
  SpinCurve best_curve;
  EvalResult best_eval;
  EvalResult const_eval;
};

// 满足功率/超电约束的最高匀速小陀螺（0.25 rad/s 步进向下搜索）
SpinCurve max_sustainable_const_curve(const OptConfig & opt)
{
  SpinCurve c;
  c.w0 = 2.0;
  c.f0 = std::min(0.8, opt.power.max_f0_hz);
  for (double w = opt.power.w_max; w >= 2.0; w -= 0.25) {
    SpinCurve tmp;
    tmp.w0 = w;
    tmp.f0 = c.f0;
    if (simulate_power(tmp, opt.duration_s, opt.power).feasible) {
      c.w0 = w;
      break;
    }
  }
  return c;
}

// --eval-curve：不寻优，只评估给定曲线与匀速基准（换 --seed 检验最优曲线是否过拟合固定种子）
OptSummary evaluate_fixed_curve(
  const OptConfig & opt, const auto_aim::Solver & solver,
  const std::vector<AdversaryVariant> & variants)
{
  SpinCurve curve;
  curve.w0 = opt.eval_curve[0];
  curve.f0 = opt.eval_curve[1];
  curve.b[0] = opt.eval_curve[2];
  curve.a[1] = opt.eval_curve[3];
  curve.b[1] = opt.eval_curve[4];
  const SpinCurve const_curve = max_sustainable_const_curve(opt);
  const auto evals = evaluate_curves({const_curve, curve}, opt, solver, variants);
  print_eval("Baseline-Const", const_curve, evals[0]);
  return {curve, evals[1], evals[0]};
}

OptSummary optimize_for_config(
  const OptConfig & opt, const auto_aim::Solver & solver,
  const std::vector<AdversaryVariant> & variants, bool verbose)
{
  const SpinCurve const_curve = max_sustainable_const_curve(opt);
  const double max_const_w = const_curve.w0;
  const auto const_eval = evaluate_curve(const_curve, opt, solver, variants);
  if (verbose) print_eval("Baseline-Const", const_curve, const_eval);

  SpinCurve sine_curve;
  sine_curve.w0 = std::min(opt.power.w_max * 0.65, max_const_w + 0.5);
  sine_curve.f0 = std::min(0.8, opt.power.max_f0_hz);
  sine_curve.b[0] = 2.0;
  const auto sine_eval = evaluate_curve(sine_curve, opt, solver, variants);
  if (verbose) print_eval("Baseline-Sine", sine_curve, sine_eval);

  std::mt19937 rng(opt.seed);
  std::normal_distribution<double> n01(0.0, 1.0);

  SpinCurve best_curve = sine_eval.cost < const_eval.cost ? sine_curve : const_curve;
  EvalResult best_eval = sine_eval.cost < const_eval.cost ? sine_eval : const_eval;
  if (!best_eval.power.feasible) {
    best_curve = const_curve;
    best_eval = const_eval;
  }

  // 在归一化 [0, 1]^5 空间做 CMA-ES（Hansen 标准参数），每代 popsize 条候选曲线批量并行评估
  constexpr int n = SpinCurve::kOptDim;
  using Vec = Eigen::Matrix<double, n, 1>;
  using Mat = Eigen::Matrix<double, n, n>;
  const int lambda = std::max(4, opt.popsize);
  const int mu = lambda / 2;
  Eigen::VectorXd w(mu);
  for (int i = 0; i < mu; ++i) w(i) = std::log(mu + 0.5) - std::log(i + 1.0);
  w /= w.sum();
  const double mueff = 1.0 / w.squaredNorm();
  const double cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n);
  const double cs = (mueff + 2.0) / (n + mueff + 5.0);
  const double c1 = 2.0 / ((n + 1.3) * (n + 1.3) + mueff);
  const double cmu =
    std::min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) * (n + 2.0) + mueff));
  const double damps = 1.0 + 2.0 * std::max(0.0, std::sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs;
  const double chi_n = std::sqrt(static_cast<double>(n)) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
  constexpr double kTolStd = 1e-3;  // 收敛判据：各维标准差均小于归一化空间 1e-3
  constexpr int kMaxStall = 30;     // 或连续 30 代没有刷新最优

  const std::vector<double> u0 = best_curve.to_norm(opt.power);
  Vec mean = Eigen::Map<const Vec>(u0.data());
  double sigma = 0.2;
  Mat C = Mat::Identity();
  Vec pc = Vec::Zero();
  Vec ps = Vec::Zero();
  int stall = 0;
  int gen = 0;
  std::string stop_reason = "达到代数上限";

  for (; gen < opt.iters; ++gen) {
    const Eigen::SelfAdjointEigenSolver<Mat> eig(C);
    const Mat B = eig.eigenvectors();
    const Vec D = eig.eigenvalues().cwiseMax(1e-20).cwiseSqrt();

    std::vector<Vec> xs(lambda);
    std::vector<SpinCurve> cands(lambda);
    for (int k = 0; k < lambda; ++k) {
      Vec z;
      for (int d = 0; d < n; ++d) z(d) = n01(rng);
      // 越界分量截断到边界，更新时使用截断后的实际评估点
      xs[k] = (mean + sigma * B * D.cwiseProduct(z)).cwiseMax(0.0).cwiseMin(1.0);
      cands[k] = SpinCurve::from_norm(std::vector<double>(xs[k].data(), xs[k].data() + n), opt.power);
    }
    const auto evals = evaluate_curves(cands, opt, solver, variants);
    std::vector<int> order(lambda);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return evals[a].cost < evals[b].cost; });

    if (evals[order[0]].cost < best_eval.cost) {
      best_curve = cands[order[0]];
      best_eval = evals[order[0]];
      stall = 0;
    } else {
      ++stall;
    }

    const Vec old_mean = mean;
    mean.setZero();
    for (int i = 0; i < mu; ++i) mean += w(i) * xs[order[i]];
    const Vec y_w = (mean - old_mean) / sigma;
    const Mat C_inv_sqrt = B * D.cwiseInverse().asDiagonal() * B.transpose();
    ps = (1.0 - cs) * ps + std::sqrt(cs * (2.0 - cs) * mueff) * C_inv_sqrt * y_w;
    const bool hsig = ps.norm() / std::sqrt(1.0 - std::pow(1.0 - cs, 2.0 * (gen + 1))) / chi_n <
                      1.4 + 2.0 / (n + 1.0);
    pc = (1.0 - cc) * pc + (hsig ? std::sqrt(cc * (2.0 - cc) * mueff) : 0.0) * y_w;
    Mat rank_mu = Mat::Zero();
    for (int i = 0; i < mu; ++i) {
      const Vec y = (xs[order[i]] - old_mean) / sigma;
      rank_mu += w(i) * y * y.transpose();
    }
    C = (1.0 - c1 - cmu) * C + c1 * (pc * pc.transpose() + (hsig ? 0.0 : cc * (2.0 - cc)) * C) +
        cmu * rank_mu;
    C = 0.5 * (C + C.transpose());
    sigma *= std::exp((cs / damps) * (ps.norm() / chi_n - 1.0));

    const double max_std = sigma * std::sqrt(C.diagonal().maxCoeff());
    if (verbose && gen % 5 == 0) {
      std::cout << std::fixed << std::setprecision(4) << "  [CMA-ES 第 " << std::setw(3) << gen
                << " 代] 本代最优 cost=" << evals[order[0]].cost << " 全局最优 cost=" << best_eval.cost
                << " sigma=" << sigma << " 最大标准差=" << max_std << "\n";
    }
    if (max_std < kTolStd) {
      stop_reason = "已收敛 (各维标准差 < 1e-3)";
      ++gen;
      break;
    }
    if (stall >= kMaxStall) {
      stop_reason = "连续 30 代未刷新最优";
      ++gen;
      break;
    }
  }
  if (verbose) {
    std::cout << "  [CMA-ES 结束] " << gen << " 代 x " << lambda << " = " << gen * lambda
              << " 次评估，停止原因: " << stop_reason << "\n";
  }

  return {best_curve, best_eval, const_eval};
}

bool render_comparison_video(
  const std::string & out_path, const std::vector<VisFrame> & left_tr,
  const std::vector<VisFrame> & right_tr, const std::string & left_title,
  const std::string & right_title)
{
  const int W = 1440, H = 820;
  const int halfW = 720, camH = 540, plotH = H - camH;
  const int n_frames = static_cast<int>(std::min(left_tr.size(), right_tr.size()));
  if (n_frames <= 0) return false;

  // 100 Hz 仿真按每 2 帧采样 1 帧 -> 50 fps 1x 实时播放，直接管道送系统 ffmpeg 编 H.264
  std::ostringstream cmd;
  cmd << "ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s " << W << "x" << H
      << " -r 50 -i - -c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart '" << out_path
      << "'";
  FILE * pipe = popen(cmd.str().c_str(), "w");
  if (!pipe) return false;

  int hit_cd_l = 0, miss_cd_l = 0, hit_cd_r = 0, miss_cd_r = 0;

  auto draw_side = [&](cv::Mat & canvas, int x0, const std::vector<VisFrame> & tr, int idx,
                       const std::string & title, int & hit_cd, int & miss_cd) {
    const auto & f = tr[idx];
    if (f.hit_flash) hit_cd = 12;
    if (f.miss_flash) miss_cd = 12;

    // 1) 上半部分：第一人称炮口视角 (720 x 540，以当前炮口光轴 cur_yp 为中心标准针孔投影)
    cv::Rect cam_rc(x0, 0, halfW, camH);
    cv::Mat cam_roi = canvas(cam_rc);
    cam_roi.setTo(cv::Scalar(18, 22, 28));

    const int cx = halfW / 2;
    const int cy = camH / 2;
    cv::line(cam_roi, {0, cy}, {halfW, cy}, cv::Scalar(35, 42, 50), 1);
    cv::line(cam_roi, {cx, 0}, {cx, camH}, cv::Scalar(35, 42, 50), 1);

    // 炮口世界系旋转 R_w2m：视觉系 x 前、y 左、z 上；pitch 抬头为负
    const Eigen::Matrix3d R_m2w =
      (Eigen::AngleAxisd(f.cur_yp[0], Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(f.cur_yp[1], Eigen::Vector3d::UnitY()))
        .toRotationMatrix();
    const Eigen::Matrix3d R_w2m = R_m2w.transpose();
    const double focal = 1100.0;
    auto project_world = [&](const Eigen::Vector3d & pw, cv::Point & out_pt) -> bool {
      const Eigen::Vector3d pm = R_w2m * pw;
      if (pm.x() < 0.2) return false;
      // 图像 u 向右对应 -pm.y()，图像 v 向下对应 -pm.z()
      const double u = cx - focal * (pm.y() / pm.x());
      const double v = cy - focal * (pm.z() / pm.x());
      if (u < -200 || u > halfW + 200 || v < -200 || v > camH + 200) return false;
      out_pt = cv::Point(static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v)));
      return true;
    };
    auto draw_armor_3d = [&](const Eigen::Vector3d & center, double yaw, double w_m, double h_m,
                             const cv::Scalar & col, int thickness) {
      const Eigen::Vector3d n_world(-std::cos(yaw), -std::sin(yaw), 0.0);
      if (n_world.dot((-center).normalized()) < std::cos(78.0 * M_PI / 180.0)) return;
      const Eigen::Vector3d t_y(-std::sin(yaw), std::cos(yaw), 0.0);
      const Eigen::Vector3d t_z(0.0, 0.0, 1.0);
      const double hw = 0.5 * w_m, hh = 0.5 * h_m;
      const std::array<Eigen::Vector3d, 4> corners = {
        center - t_y * hw + t_z * hh,
        center + t_y * hw + t_z * hh,
        center + t_y * hw - t_z * hh,
        center - t_y * hw - t_z * hh,
      };
      std::vector<cv::Point> pts;
      pts.reserve(4);
      for (const auto & c : corners) {
        cv::Point p;
        if (!project_world(c, p)) return;
        pts.push_back(p);
      }
      cv::polylines(cam_roi, pts, true, col, thickness, cv::LINE_AA);
    };

    // 绘制 EKF 预测装甲板（黄色细框）与真实装甲板（绿色粗框）
    for (const auto & xyza : f.ekf_xyza) {
      draw_armor_3d(xyza.head<3>(), xyza[3], 0.135, 0.125, cv::Scalar(0, 215, 255), 1);
    }
    for (const auto & gp : f.gt_plates) {
      draw_armor_3d(gp.center, gp.yaw, gp.width, gp.height, cv::Scalar(80, 255, 100), 2);
    }
    // 3D 飞行弹丸投影（亮白发光点）
    for (const auto & b : f.bullets) {
      cv::Point bp;
      if (project_world(Eigen::Vector3d(b[0], b[1], b[2]), bp)) {
        cv::circle(cam_roi, bp, 4, cv::Scalar(255, 255, 255), cv::FILLED, cv::LINE_AA);
        cv::circle(cam_roi, bp, 6, cv::Scalar(0, 220, 255), 1, cv::LINE_AA);
      }
    }

    // 绘制炮口实际准星（红十字）与 Planner 期望瞄准点（青圈）
    const double dyaw = tools::limit_rad(f.plan_yp[0] - f.cur_yp[0]);
    const double dpitch = f.plan_yp[1] - f.cur_yp[1];
    const int aim_x = std::clamp(cx - static_cast<int>(dyaw * focal), 10, halfW - 10);
    const int aim_y = std::clamp(cy + static_cast<int>(dpitch * focal), 10, camH - 10);
    if (f.control) {
      cv::circle(cam_roi, {aim_x, aim_y}, 9, cv::Scalar(255, 220, 40), 2, cv::LINE_AA);
    }
    const cv::Scalar muzzle_col = f.fire_want ? cv::Scalar(60, 80, 255) : cv::Scalar(160, 160, 180);
    cv::line(cam_roi, {cx - 14, cy}, {cx + 14, cy}, muzzle_col, 2);
    cv::line(cam_roi, {cx, cy - 14}, {cx, cy + 14}, muzzle_col, 2);
    if (f.actual_fire) {
      cv::circle(cam_roi, {cx, cy}, 16, cv::Scalar(0, 180, 255), 2, cv::LINE_AA);
    }

    // 2) 右上角 2D 俯视战术小地图 (200 x 200，严格裁剪在 map_roi 内)
    const int mapS = 200;
    const int mx0 = halfW - mapS - 12;
    const int my0 = 42;
    cv::Mat map_roi = cam_roi(cv::Rect(mx0, my0, mapS, mapS));
    map_roi.setTo(cv::Scalar(12, 16, 22));
    const int mcx = mapS / 2;
    const int mcy = mapS / 2;
    const double scale = 155.0;  // 1 m = 155 px
    auto world_to_map = [&](double wx, double wy) {
      const double dx = wx - f.car_center.x();
      const double dy = wy - f.car_center.y();
      return cv::Point(
        mcx - static_cast<int>(dy * scale), mcy - static_cast<int>(dx * scale));
    };
    cv::circle(map_roi, {mcx, mcy}, static_cast<int>(0.18 * scale), cv::Scalar(55, 60, 70), cv::FILLED);
    const cv::Point p_ray0 = world_to_map(f.car_center.x() - 0.62, std::tan(f.cur_yp[0]) * (f.car_center.x() - 0.62));
    const cv::Point p_ray1 = world_to_map(f.car_center.x() + 0.55, std::tan(f.cur_yp[0]) * (f.car_center.x() + 0.55));
    cv::line(map_roi, p_ray0, p_ray1, cv::Scalar(60, 60, 180), 1, cv::LINE_AA);
    for (const auto & xyza : f.ekf_xyza) {
      const double tx = -std::sin(xyza[3]) * 0.068;
      const double ty = std::cos(xyza[3]) * 0.068;
      cv::line(
        map_roi, world_to_map(xyza[0] - tx, xyza[1] - ty), world_to_map(xyza[0] + tx, xyza[1] + ty),
        cv::Scalar(0, 200, 255), 2, cv::LINE_AA);
    }
    for (const auto & gp : f.gt_plates) {
      const double tx = -std::sin(gp.yaw) * 0.068;
      const double ty = std::cos(gp.yaw) * 0.068;
      cv::line(
        map_roi, world_to_map(gp.center.x() - tx, gp.center.y() - ty),
        world_to_map(gp.center.x() + tx, gp.center.y() + ty), cv::Scalar(80, 255, 100), 3,
        cv::LINE_AA);
    }
    for (const auto & b : f.bullets) {
      const cv::Point bp = world_to_map(b[0], b[1]);
      if (bp.x > 3 && bp.x < mapS - 3 && bp.y > 3 && bp.y < mapS - 3) {
        cv::circle(map_roi, bp, 4, cv::Scalar(255, 255, 255), cv::FILLED, cv::LINE_AA);
      }
    }
    cv::rectangle(map_roi, {0, 0, mapS - 1, mapS - 1}, cv::Scalar(70, 85, 100), 1);
    cv::putText(
      map_roi, "Top-Down (Green:GT Yellow:EKF)", {6, mapS - 6},
      cv::FONT_HERSHEY_SIMPLEX, 0.34, cv::Scalar(180, 195, 210), 1, cv::LINE_AA);

    // 命中/脱靶提示灯
    if (hit_cd > 0) {
      cv::putText(
        cam_roi, "HIT!", {24, 92}, cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(80, 255, 100), 3,
        cv::LINE_AA);
      hit_cd--;
    } else if (miss_cd > 0) {
      cv::putText(
        cam_roi, "MISS", {24, 92}, cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(70, 70, 255), 3,
        cv::LINE_AA);
      miss_cd--;
    }

    // 顶部标题栏 + HUD
    cv::rectangle(cam_roi, {0, 0, halfW, 34}, cv::Scalar(28, 34, 44), cv::FILLED);
    cv::putText(
      cam_roi, title, {10, 23}, cv::FONT_HERSHEY_SIMPLEX, 0.54, cv::Scalar(240, 245, 255), 1,
      cv::LINE_AA);

    const double eval_s = std::max(0.1, f.t_sec - 0.6);
    const double dps = (f.t_sec > 0.6) ? (static_cast<double>(f.hits) / eval_s) : 0.0;
    char hud[160];
    std::snprintf(
      hud, sizeof(hud), "t=%.2fs | Hits:%u/%u (%.1f%%) | DPS:%.2f/s | P_hit:%.2f | Pwr:%.0fW",
      f.t_sec, f.hits, f.shots, f.hit_rate * 100.0, dps, f.p_hit, f.power_w);
    cv::putText(
      cam_roi, hud, {12, camH - 12}, cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(220, 230, 240),
      1, cv::LINE_AA);

    // 3) 下半部分：实时角速度波形图 w_true (青) vs w_ekf (橙)
    cv::Rect plt(x0, camH, halfW, plotH);
    cv::rectangle(canvas, plt, cv::Scalar(14, 17, 22), cv::FILLED);
    cv::line(canvas, {x0, camH}, {x0 + halfW, camH}, cv::Scalar(80, 95, 115), 2);

    const int px0 = x0 + 48, py0 = camH + 28, pw = halfW - 64, ph = plotH - 48;
    const double w_lim = 8.0;
    auto w_to_y = [&](double w) {
      const double n = std::clamp((w + w_lim) / (2.0 * w_lim), 0.0, 1.0);
      return py0 + static_cast<int>((1.0 - n) * ph);
    };
    // ±2.5 rad/s 低速区灰带
    cv::rectangle(
      canvas, cv::Point(px0, w_to_y(2.5)), cv::Point(px0 + pw, w_to_y(-2.5)),
      cv::Scalar(32, 36, 44), cv::FILLED);
    cv::line(canvas, {px0, w_to_y(0.0)}, {px0 + pw, w_to_y(0.0)}, cv::Scalar(75, 85, 95), 1);
    cv::rectangle(canvas, {px0, py0, pw, ph}, cv::Scalar(65, 75, 90), 1);

    // Y 轴刻度
    for (double lv : {-6.0, -2.5, 0.0, 2.5, 6.0}) {
      char lb[16];
      std::snprintf(lb, sizeof(lb), "%+.1f", lv);
      cv::putText(
        canvas, lb, {x0 + 6, w_to_y(lv) + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.36,
        cv::Scalar(150, 160, 175), 1, cv::LINE_AA);
    }

    // 滚动 4.0s 窗口 (400 帧)
    const int win = 400;
    const int i_start = std::max(0, idx - win);
    for (int i = i_start + 1; i <= idx; ++i) {
      const int x1 = px0 + static_cast<int>(static_cast<double>(i - 1 - i_start) / win * pw);
      const int x2 = px0 + static_cast<int>(static_cast<double>(i - i_start) / win * pw);
      cv::line(
        canvas, {x1, w_to_y(tr[i - 1].w_true)}, {x2, w_to_y(tr[i].w_true)},
        cv::Scalar(255, 220, 40), 2, cv::LINE_AA);
      cv::line(
        canvas, {x1, w_to_y(tr[i - 1].w_ekf)}, {x2, w_to_y(tr[i].w_ekf)},
        cv::Scalar(40, 140, 255), 2, cv::LINE_AA);
    }

    char leg[128];
    std::snprintf(
      leg, sizeof(leg), "w_true=%+.2f rad/s (Cyan)  vs  w_ekf=%+.2f rad/s (Orange)  | Gray: |w|<2.5",
      f.w_true, f.w_ekf);
    cv::putText(
      canvas, leg, {px0 + 4, camH + 20}, cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(210, 220, 230),
      1, cv::LINE_AA);
  };

  cv::Mat frame(H, W, CV_8UC3);
  for (int i = 0; i < n_frames; i += 2) {
    frame.setTo(cv::Scalar(10, 12, 16));
    draw_side(frame, 0, left_tr, i, left_title, hit_cd_l, miss_cd_l);
    draw_side(frame, halfW, right_tr, i, right_title, hit_cd_r, miss_cd_r);
    cv::line(frame, {halfW, 0}, {halfW, H}, cv::Scalar(110, 130, 155), 2);
    std::fwrite(frame.data, 1, static_cast<size_t>(W) * H * 3, pipe);
  }
  const int rc = pclose(pipe);
  return rc == 0;
}

}  // namespace

int main(int argc, char ** argv)
{
  tools::logger()->set_level(spdlog::level::warn);
  OptConfig opt;
  if (!parse_args(argc, argv, opt)) return 0;
  opt.cpus = allowed_cpus();
  if (opt.threads <= 0) opt.threads = static_cast<int>(opt.cpus.size());
  if (!opt.cpus.empty()) pin_current_thread(opt.cpus[0]);
  opt.yaml_def = load_yaml_defaults(opt.config_path);
  opt.operators = make_operator_population(opt.hand_pop, opt.seed + 99);

  if (opt.level > 0) {
    opt.power.p_limit_w = effective_power_limit(opt, opt.level);
  }

  auto_aim::Solver solver(opt.config_path);
  solver.set_R_gimbal2world(Eigen::Quaterniond::Identity());

  if (opt.bench_dist) {
    SpinCurve const_spin;
    const_spin.w0 = 6.0;
    const_spin.f0 = 0.8;
    opt.duration_s = 8.0;

    std::cout << "=== 概率火控 (" << opt.yaml_def.prob_near << "->" << opt.yaml_def.prob_far
              << ") vs 纯几何火控 (margin=0.85 / 1.00) 不同距离打匀速目标 (w=6.0 rad/s) ===\n\n"
              << "Dist(m) | [Prob火控] duty / hit_rate / DPS    | [Margin 0.85] duty / hit_rate / DPS      | [Margin 1.00] duty / hit_rate / DPS\n"
              << "--------+----------------------------------------+------------------------------------------+-----------------------------------------\n";
    for (double d : {2.0, 3.0, 4.0, 5.0, 6.0}) {
      const AdversaryVariant v_prob{"prob", d, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0};
      const AdversaryVariant v_m85{"m85", d, 0.00, 0.00, 0.85, 0.005, 0.20, 1.0f, 25.0};
      const AdversaryVariant v_m10{"m10", d, 0.00, 0.00, 1.00, 0.005, 0.20, 1.0f, 25.0};
      const auto rp = run_closed_loop_sim(const_spin, nullptr, opt, solver, v_prob, 0.2, 11);
      const auto rm85 = run_closed_loop_sim(const_spin, nullptr, opt, solver, v_m85, 0.2, 11);
      const auto rm10 = run_closed_loop_sim(const_spin, nullptr, opt, solver, v_m10, 0.2, 11);
      std::cout << std::fixed << std::setprecision(1) << std::setw(5) << d << " m | "
                << std::setw(5) << (rp.fire_duty * 100.0) << "% / "
                << std::setw(5) << (rp.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << rp.sim_hits_per_s << "/s | "
                << std::setprecision(1) << std::setw(5) << (rm85.fire_duty * 100.0) << "% / "
                << std::setw(5) << (rm85.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << rm85.sim_hits_per_s << "/s   | "
                << std::setprecision(1) << std::setw(5) << (rm10.fire_duty * 100.0) << "% / "
                << std::setw(5) << (rm10.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << rm10.sim_hits_per_s << "/s\n";
    }
    return 0;
  }

  // 人手操作手假想敌 (2.5m)：唯一会因低转速/过零停留而多命中的对手，避免寻优结果只贴着 w_min 硬约束
  const AdversaryVariant manual_variant{
    "near_manual", 2.5, 0.0, 0.0, 0.85, 0.005, 0.20, 1.0f, 25.0, 0, true};

  // 域随机化假想敌集合：普通 EKF 近/中/远距、强队 Adaptive Q 中距、人手操作手近距
  // （远距 5 m 防止曲线只针对近中距调优；延迟抖动/枪口散布按近中距趋势外推）
  std::vector<AdversaryVariant> variants = {
    {"near_prob", 2.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0},
    {"mid_prob", 3.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.006, 0.22, 1.0f, 25.0},
    {"mid_strong", 3.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.006, 0.22, 1.0f, 25.0, 1},
    {"far_prob", 5.0, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.007, 0.24, 1.0f, 25.0},
    manual_variant,
  };
  if (opt.raw_dps) {
    variants = {
      {"near_raw_dps", 2.5, 0.00, 0.00, 1.00, 0.005, 0.20, 1.0f, 25.0},
      {"mid_raw_dps", 3.5, 0.00, 0.00, 1.00, 0.006, 0.22, 1.0f, 25.0},
      manual_variant,
    };
  }
  if (opt.test_mode) {
    variants = {variants.front(), manual_variant};
  }

  if (opt.bench_manual) {
    opt.duration_s = 6.0;
    auto make_wave = [](double w0, double f0, double b1, double a2 = 0.0, double b2 = 0.0) {
      SpinCurve c;
      c.w0 = w0;
      c.f0 = f0;
      c.b[0] = b1;
      c.a[1] = a2;
      c.b[1] = b2;
      return c;
    };
    struct ManualCase
    {
      std::string name;
      SpinCurve curve;
    };
    std::vector<ManualCase> cases;
    for (double w : {1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0}) {
      std::ostringstream nm;
      nm << "匀速 w=" << std::fixed << std::setprecision(1) << w;
      cases.push_back({nm.str(), make_wave(w, 0.8, 0.0)});
    }
    cases.push_back({"单向变速 [2.5,7.1] (旧默认寻优)", make_wave(4.92, 0.61, 0.36, 1.72, -1.12)});
    cases.push_back({"非对称双波峰 [-4.6,+6.2]", make_wave(0.8, 0.85, 5.4)});

    const AdversaryVariant ekf_near{
      "near_prob", 2.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0};
    std::cout << "=== 人手操作手 (追板 / 架中心 / 混合) vs 普通 EKF 对手 @2.5m (3 相位平均, 6.0s) | 群体 N="
              << opt.operators.size() << " 尾部前 " << std::setprecision(0) << std::fixed
              << (opt.hand_tail_frac * 100.0) << "% ===\n"
              << "曲线                              | 追板尾部 | 架中心尾 | 混合尾部 | 群体尾部 | EKF hits/s (命中率)\n"
              << "----------------------------------+----------+----------+----------+----------+--------------------\n";
    for (const auto & cs : cases) {
      const double T = 1.0 / std::max(0.1, cs.curve.f0);
      SimRunOut ekf;
      std::vector<double> op_hits(opt.operators.size(), 0.0);
      const int kPhases = 3;
      for (int p = 0; p < kPhases; ++p) {
        const double th = 0.2 + p * (M_PI / 6.0);
        const double toff = p * (T / 3.0);
        const auto re = run_closed_loop_sim(cs.curve, nullptr, opt, solver, ekf_near, th, 101 + p * 313, toff);
        ekf.sim_hits_per_s += re.sim_hits_per_s / kPhases;
        ekf.sim_hit_rate += re.sim_hit_rate / kPhases;
        for (size_t j = 0; j < opt.operators.size(); ++j) {
          op_hits[j] += run_manual_aim_sim(
                          cs.curve, opt, opt.operators[j], manual_variant, th,
                          101 + p * 313 + static_cast<uint32_t>(j) * 53, toff)
                          .sim_hits_per_s /
                        kPhases;
        }
      }
      std::vector<double> track_hits, center_hits, hybrid_hits;
      for (size_t j = 0; j < opt.operators.size(); ++j) {
        if (opt.operators[j].style == ManualAimStyle::TrackPlate) track_hits.push_back(op_hits[j]);
        else if (opt.operators[j].style == ManualAimStyle::HoldCenter) center_hits.push_back(op_hits[j]);
        else hybrid_hits.push_back(op_hits[j]);
      }
      std::cout << std::left << std::setw(34) << cs.name << " | " << std::right << std::fixed
                << std::setprecision(2) << std::setw(8) << tail_mean(track_hits, opt.hand_tail_frac)
                << " | " << std::setw(8) << tail_mean(center_hits, opt.hand_tail_frac)
                << " | " << std::setw(8) << tail_mean(hybrid_hits, opt.hand_tail_frac)
                << " | " << std::setw(8) << tail_mean(op_hits, opt.hand_tail_frac)
                << " | " << std::setw(5) << ekf.sim_hits_per_s << " ("
                << std::setprecision(1) << std::setw(5) << (ekf.sim_hit_rate * 100.0) << "%)\n";
    }
    return 0;
  }

  if (opt.bench_vision) {
    opt.duration_s = 6.0;
    struct VisionTargetCase
    {
      std::string name;
      SpinCurve curve;
      double move_v;
      double self_v;
    };
    auto make_const = [](double w0) {
      SpinCurve c;
      c.w0 = w0;
      c.f0 = 0.8;
      return c;
    };
    auto make_sin = [](double w0, double f_hz, double amp) {
      SpinCurve c;
      c.w0 = w0;
      c.f0 = f_hz;
      c.b[0] = amp;
      return c;
    };

    auto make_h2 = [](double w0, double f0, double b1, double a2, double b2) {
      SpinCurve c;
      c.w0 = w0;
      c.f0 = f0;
      c.b[0] = b1;
      c.a[1] = a2;
      c.b[1] = b2;
      return c;
    };

    // 13 大全频段/全工况矩阵：常规基线 (5 项) + 不同频率变速 (6 项含 w_min=2.8 最优曲线) + 变速平移联合 (2 项)
    const std::vector<VisionTargetCase> cases = {
      {"01.静止/极低速 (w=0.5)", make_const(0.5), 0.0, 0.0},
      {"02.中速匀速陀螺 (w=4.5)", make_const(4.5), 0.0, 0.0},
      {"03.高速匀速陀螺 (w=7.5)", make_const(7.5), 0.0, 0.0},
      {"04.匀速陀螺+敌平移 (w=6.0, v=1.2)", make_const(6.0), 1.2, 0.0},
      {"05.我跑打+敌匀速 (w=6.0, self=1.2)", make_const(6.0), 0.0, 1.2},
      {"06.低频变速 0.4Hz (w=4.0±2.5)", make_sin(4.0, 0.40, 2.5), 0.0, 0.0},
      {"07.中低频变速 0.6Hz (w=3.5±3.0)", make_sin(3.5, 0.60, 3.0), 0.0, 0.0},
      {"08.强队变速 0.9Hz (w=3.0±3.8)", make_sin(3.0, 0.90, 3.8), 0.0, 0.0},
      {"09.中高频变速 1.25Hz (w=3.5±3.0)", make_sin(3.5, 1.25, 3.0), 0.0, 0.0},
      {"10.高频变速 1.8Hz (w=4.5±2.5)", make_sin(4.5, 1.80, 2.5), 0.0, 0.0},
      {"11.低频变速+敌平移 (0.6Hz, v=1.2)", make_sin(3.0, 0.60, 2.8), 1.2, 0.0},
      {"12.中频变速+敌平移 (1.24Hz, v=1.2)", make_sin(2.0, 1.24, 2.85), 1.2, 0.0},
      {"13.w_min=2.8最优 (1.14Hz,[2.8,7.0])", make_h2(4.92, 0.57, 0.0, 1.91, -0.85), 0.0, 0.0},
    };

    std::cout << "=== 视觉端 Base vs Mode 1 (门控Q) vs Mode 2 (残差投影IAE) 13 工况压测 (3 相位平均, 6.0s) ===\n"
              << "工况                                | Base (DPS/Hit) | M1 门控 (DPS/Hit) | M2 残差 (DPS/Hit) | M2-Base      | M2-M1\n"
              << "------------------------------------+----------------+-------------------+-------------------+--------------+-------------\n";

    int pass_m1 = 0, pass_m2 = 0;
    for (const auto & tc : cases) {
      const double T = 1.0 / std::max(0.1, tc.curve.f0);
      double sum_dps0 = 0.0, sum_dps1 = 0.0, sum_dps2 = 0.0;
      double sum_hit0 = 0.0, sum_hit1 = 0.0, sum_hit2 = 0.0;
      for (double d : {2.0, 3.0, 4.0, 5.0}) {
        const AdversaryVariant vp{
          "prob", d, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0};
        auto eval_mode = [&](int mode) {
          SimRunOut acc;
          const int kPhases = 3;
          for (int p = 0; p < kPhases; ++p) {
            const double th = 0.2 + p * (M_PI / 6.0);
            const double toff = p * (T / 3.0);
            const auto r = run_closed_loop_sim(
              tc.curve, nullptr, opt, solver, vp, th, 101 + p * 313, toff, tc.move_v, 0.35,
              tc.self_v, 0.35, mode);
            acc.fire_duty += r.fire_duty / kPhases;
            acc.sim_hit_rate += r.sim_hit_rate / kPhases;
            acc.sim_hits_per_s += r.sim_hits_per_s / kPhases;
          }
          return acc;
        };
        const auto r0 = eval_mode(0);
        const auto r1 = eval_mode(1);
        const auto r2 = eval_mode(2);
        sum_dps0 += r0.sim_hits_per_s;
        sum_dps1 += r1.sim_hits_per_s;
        sum_dps2 += r2.sim_hits_per_s;
        sum_hit0 += r0.sim_hit_rate;
        sum_hit1 += r1.sim_hit_rate;
        sum_hit2 += r2.sim_hit_rate;
      }
      const double d0 = sum_dps0 / 4.0, h0 = sum_hit0 / 4.0 * 100.0;
      const double d1 = sum_dps1 / 4.0, h1 = sum_hit1 / 4.0 * 100.0;
      const double d2 = sum_dps2 / 4.0, h2 = sum_hit2 / 4.0 * 100.0;
      if (d1 - d0 >= -0.15 && h1 - h0 >= -1.5) pass_m1++;
      if (d2 - d0 >= -0.15 && h2 - h0 >= -1.5) pass_m2++;
      std::cout << std::left << std::setw(35) << tc.name << " | " << std::right << std::fixed
                << std::setprecision(2) << std::setw(5) << d0 << " (" << std::setprecision(1)
                << std::setw(5) << h0 << "%) | " << std::setprecision(2) << std::setw(5) << d1
                << " (" << std::setprecision(1) << std::setw(5) << h1 << "%)    | "
                << std::setprecision(2) << std::setw(5) << d2 << " (" << std::setprecision(1)
                << std::setw(5) << h2 << "%)    | " << std::setprecision(2)
                << ((d2 - d0) >= 0 ? "+" : "") << (d2 - d0) << " / " << std::setprecision(1)
                << ((h2 - h0) >= 0 ? "+" : "") << (h2 - h0) << "% | " << std::setprecision(2)
                << ((d2 - d1) >= 0 ? "+" : "") << (d2 - d1) << " / " << std::setprecision(1)
                << ((h2 - h1) >= 0 ? "+" : "") << (h2 - h1) << "%\n";
    }
    std::cout << "\n汇总 (2~5m 四距离均值): M1 达标=" << pass_m1 << "/" << cases.size()
              << ", M2 达标=" << pass_m2 << "/" << cases.size() << "\n";
    return 0;
  }

  if (!opt.render_video.empty()) {
    opt.duration_s = 8.0;
    const AdversaryVariant adv{
      "strong_3m", 3.0, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f,
      25.0, 1};
    SpinCurve c_const;
    c_const.w0 = 5.82;
    c_const.f0 = 0.80;

    SpinCurve c_bipolar;
    c_bipolar.w0 = 0.80;
    c_bipolar.f0 = 0.85;
    c_bipolar.b[0] = 5.40;  // 非对称双波峰 [-4.6, +6.2] @ 0.85 Hz

    std::vector<VisFrame> tr_left, tr_right;
    const auto rl = run_closed_loop_sim(
      c_const, nullptr, opt, solver, adv, 0.2, 2027, 0.0, 0.0, 0.35, 0.0, 0.35, 1, &tr_left);
    const auto rr = run_closed_loop_sim(
      c_bipolar, nullptr, opt, solver, adv, 0.2, 2027, 0.0, 0.0, 0.35, 0.0, 0.35, 1, &tr_right);

    if (!render_comparison_video(
          opt.render_video, tr_left, tr_right,
          "LEFT: Const Spin (w=5.82) vs Strong AdaptQ Aim @ 3.0m",
          "RIGHT: Asym Bipolar [-4.6,+6.2]@0.85Hz vs Strong AdaptQ Aim @ 3.0m")) {
      std::cerr << "视频导出失败: " << opt.render_video << "\n";
      return 1;
    }
    std::cout << std::fixed << std::setprecision(2)
              << "视频已生成: " << opt.render_video << "\n"
              << "  左侧(匀速):      hit_rate=" << (rl.sim_hit_rate * 100.0) << "% | DPS="
              << rl.sim_hits_per_s << "/s | duty=" << (rl.fire_duty * 100.0) << "%\n"
              << "  右侧(非对称双峰): hit_rate=" << (rr.sim_hit_rate * 100.0) << "% | DPS="
              << rr.sim_hits_per_s << "/s | duty=" << (rr.fire_duty * 100.0) << "%\n";
    return 0;
  }

  if (opt.bench_bipolar) {
    opt.duration_s = 6.0;
    const std::vector<AdversaryVariant> std_adv = {
      {"near_std", 2.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0, 0},
      {"mid_std", 3.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.006, 0.22, 1.0f, 25.0, 0},
    };
    const std::vector<AdversaryVariant> strong_adv = {
      {"near_strong", 2.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0, 1},
      {"mid_strong", 3.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.006, 0.22, 1.0f, 25.0, 1},
    };
    const std::vector<AdversaryVariant> manual_adv = {manual_variant};

    struct BipolarCase
    {
      std::string name;
      SpinCurve curve;
      double self_v;
    };
    auto make_wave = [](double w0, double f0, double b1, double a2 = 0.0, double b2 = 0.0) {
      SpinCurve c;
      c.w0 = w0;
      c.f0 = f0;
      c.b[0] = b1;
      c.a[1] = a2;
      c.b[1] = b2;
      return c;
    };

    const std::vector<BipolarCase> cases = {
      // 原地对比
      {"1.原地单向Minimax [2.9,6.9]", make_wave(5.11, 0.58, 0.49, 1.70, -0.35), 0.0},
      {"2.原地对称双波峰 [-5.5,+5.5] @0.80Hz", make_wave(0.0, 0.80, 5.5), 0.0},
      {"3.原地非对称双波峰 [-4.6,+6.2] @0.85Hz", make_wave(0.8, 0.85, 5.4), 0.0},
      {"4.原地非对称双波峰 [-4.2,+6.6] @0.95Hz", make_wave(1.2, 0.95, 5.4), 0.0},
      // 平移对比 (self_v = 1.2 m/s)
      {"5.平移单向Minimax [2.7,4.7]", make_wave(3.69, 0.68, 0.0, 0.19, -0.97), 1.2},
      {"6.平移非对称双波峰 [-3.8,+5.2] @0.85Hz", make_wave(0.7, 0.85, 4.5), 1.2},
      {"7.平移非对称双波峰 [-3.6,+5.0] @1.00Hz", make_wave(0.7, 1.00, 4.3), 1.2},
    };

    std::cout << "=== 非对称正反双波峰正弦 vs 单向变速 闭环实测 (P_limit=80W, 低速区 |w|<2.5 rad/s) ===\n"
              << "方案                                    | P_avg / a_max / 最长低速停留 | 我方还手     | 普通EKF(命中/余血)  | 强队AdaptQ(命中/余血) | 人手@2.5m(命中/余血)\n"
              << "----------------------------------------+------------------------------+--------------+---------------------+-----------------------+---------------------\n";

    for (const auto & cs : cases) {
      if (opt.power.spin_in_place && cs.self_v > 1e-6) continue;
      OptConfig c_opt = opt;
      c_opt.power.self_move_v = cs.self_v;
      c_opt.power.w_min = -12.566;  // 放开正反双向，改统计连续低速停留时间

      const double max_dwell = longest_low_speed_dwell(cs.curve, kLowSpeedRadps);

      const auto ev_std = evaluate_curve(cs.curve, c_opt, solver, std_adv);
      const auto ev_str = evaluate_curve(cs.curve, c_opt, solver, strong_adv);
      const auto ev_man = evaluate_curve(cs.curve, c_opt, solver, manual_adv);
      const bool p_ok = ev_std.power.feasible;
      std::cout << std::left << std::setw(39) << cs.name << " | "
                << std::right << std::fixed << std::setprecision(1)
                << std::setw(5) << ev_std.power.mean_power_w << "W / "
                << std::setw(4) << ev_std.power.max_abs_alpha << " / "
                << std::setprecision(3) << std::setw(5) << max_dwell << "s "
                << (p_ok ? "[OK]" : "[HI]") << " | "
                << std::setprecision(2) << std::setw(4) << ev_str.my_hits_per_s << "("
                << std::setprecision(0) << std::setw(3) << (ev_str.my_hit_rate * 100.0) << "%) | "
                << std::setprecision(2) << std::setw(4) << ev_std.sim_hits_per_s << "/s / "
                << std::setprecision(1) << std::setw(6) << ev_std.win_rem_hp << "HP | "
                << std::setprecision(2) << std::setw(4) << ev_str.sim_hits_per_s << "/s / "
                << std::setprecision(1) << std::setw(6) << ev_str.win_rem_hp << "HP  | "
                << std::setprecision(2) << std::setw(4) << ev_man.sim_hits_per_s << "/s / "
                << std::setprecision(1) << std::setw(6) << ev_man.win_rem_hp << "HP\n";
    }
    return 0;
  }

  if (opt.minimax) {
    // 混合假想敌池：普通 EKF (mode=0) + 强队 Adaptive Q (mode=1)
    const std::vector<AdversaryVariant> mix_variants = {
      {"near_std", 2.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0, 0},
      {"mid_std", 3.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.006, 0.22, 1.0f, 25.0, 0},
      {"near_strong", 2.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0, 1},
      {"mid_strong", 3.5, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.006, 0.22, 1.0f, 25.0, 1},
      manual_variant,
    };
    const std::vector<AdversaryVariant> std_only = {mix_variants[0], mix_variants[1]};
    const std::vector<AdversaryVariant> strong_only = {mix_variants[2], mix_variants[3]};
    const std::vector<AdversaryVariant> manual_only = {manual_variant};

    struct ModeSpec
    {
      std::string label;
      double self_v;
    };
    const std::vector<ModeSpec> modes = {
      {"原地模式 (self_v=0.0 m/s)", 0.0},
      {"平移模式 (self_v=1.2 m/s)", 1.2},
    };
    std::cout << "=== 混合假想敌 (普通 EKF + 强队 Adaptive Q) Minimax 最优小陀螺寻优 (P_limit="
              << opt.power.p_limit_w << "W) ===\n\n";
    for (const auto & m : modes) {
      if (opt.power.spin_in_place && m.self_v > 1e-6) continue;
      OptConfig m_opt = opt;
      m_opt.power.self_move_v = m.self_v;
      m_opt.power.enemy_move_v = 0.0;
      std::cout << ">>> [" << m.label << "]\n";
      const auto res = optimize_for_config(m_opt, solver, mix_variants, false);
      const auto ev_std = evaluate_curve(res.best_curve, m_opt, solver, std_only);
      const auto ev_strong = evaluate_curve(res.best_curve, m_opt, solver, strong_only);
      const auto ev_manual = evaluate_curve(res.best_curve, m_opt, solver, manual_only);
      print_eval("Minimax-Mix   ", res.best_curve, res.best_eval);
      std::cout << std::fixed << std::setprecision(2)
                << "  ├─ 对阵 [普通 EKF]:      敌方命中=" << ev_std.sim_hits_per_s
                << " hits/s (" << (ev_std.sim_hit_rate * 100.0) << "%) | 胜后余血="
                << ev_std.win_rem_hp << " HP\n"
                << "  ├─ 对阵 [强队 AdaptQ]:   敌方命中=" << ev_strong.sim_hits_per_s
                << " hits/s (" << (ev_strong.sim_hit_rate * 100.0) << "%) | 胜后余血="
                << ev_strong.win_rem_hp << " HP\n"
                << "  └─ 对阵 [人手群体尾部]:  敌方命中=" << ev_manual.sim_hits_per_s
                << " hits/s | 胜后余血="
                << ev_manual.win_rem_hp << " HP\n\n";
    }
    return 0;
  }

  if (opt.scenarios) {
    struct ScenarioSpec
    {
      std::string label;
      double self_v;
      double enemy_v;
    };
    const std::vector<ScenarioSpec> specs = {
      {"1.我原地 vs 敌原地", 0.0, 0.0},
      {"2.我平移 vs 敌原地", 1.2, 0.0},
      {"3.我原地 vs 敌平移", 0.0, 1.2},
      {"4.我平移 vs 敌平移", 1.2, 1.2},
    };
    std::cout << "=== 4 大实战工况最优小陀螺对比 (P_limit=" << opt.power.p_limit_w
              << "W, 平移峰值 1.2 m/s @ 0.35 Hz, sustainable="
              << (opt.power.sustainable ? "true" : "false") << ") ===\n\n";
    for (const auto & sc : specs) {
      if (opt.power.spin_in_place && sc.self_v > 1e-6) continue;
      OptConfig sc_opt = opt;
      sc_opt.power.self_move_v = sc.self_v;
      sc_opt.power.enemy_move_v = sc.enemy_v;
      std::cout << ">>> [" << sc.label << "]\n";
      const auto res = optimize_for_config(sc_opt, solver, variants, false);
      print_eval("Const   ", [&]() {
        SpinCurve c;
        c.w0 = 2.0;
        for (double w = sc_opt.power.w_max; w >= 2.0; w -= 0.25) {
          SpinCurve tmp;
          tmp.w0 = w;
          tmp.f0 = std::min(0.8, sc_opt.power.max_f0_hz);
          if (simulate_power(tmp, sc_opt.duration_s, sc_opt.power).feasible) {
            c.w0 = w;
            break;
          }
        }
        c.f0 = std::min(0.8, sc_opt.power.max_f0_hz);
        return c;
      }(), res.const_eval);
      print_eval("Optimal ", res.best_curve, res.best_eval);
      std::cout << "\n";
    }
    return 0;
  }

  if (opt.all_levels) {
    std::cout << "=== 2027 步兵全等级 (Lv1~Lv10) 双向对射最优小陀螺参数表 ["
              << (opt.chassis_type == "hp" ? "血量优先" : "功率优先") << "] ===\n"
              << "SuperCap=" << opt.power.cap_max_j << " J, max_f0=" << opt.power.max_f0_hz
              << " Hz, jerk_max=" << opt.power.jerk_max << " rad/s^3\n\n"
              << "Lv | P_lim | Const余血 | Opt余血 | 10s血量差 | w0    | f0(Hz) | b1    | h2(a2,b2)       | P_avg\n"
              << "---+-------+-----------+---------+-----------+-------+--------+-------+-----------------+------\n";
    for (int lv = 1; lv <= 10; ++lv) {
      OptConfig lv_opt = opt;
      lv_opt.level = lv;
      lv_opt.power.p_limit_w = effective_power_limit(opt, lv);
      const auto res = optimize_for_config(lv_opt, solver, variants, false);
      std::cout << std::setw(2) << lv << " | "
                << std::fixed << std::setprecision(0) << std::setw(5) << lv_opt.power.p_limit_w << " | "
                << std::setprecision(1) << std::setw(9) << res.const_eval.win_rem_hp << " | "
                << std::setw(7) << res.best_eval.win_rem_hp << " | "
                << std::setw(9) << res.best_eval.net_hp_diff_10s << " | "
                << std::setprecision(2) << std::setw(5) << res.best_curve.w0 << " | "
                << std::setw(6) << res.best_curve.f0 << " | "
                << std::setw(5) << res.best_curve.b[0] << " | ("
                << std::setw(5) << res.best_curve.a[1] << "," << std::setw(5) << res.best_curve.b[1] << ")   | "
                << std::setprecision(1) << std::setw(5) << res.best_eval.power.mean_power_w << "\n";
    }
    return 0;
  }

  std::cout << "=== 小陀螺曲线双向对抗寻优 (攻防双闭环 + 带宽/Jerk保护) ===\n";
  if (opt.level > 0) {
    std::cout << "2027 规则等级查表: " << (opt.chassis_type == "hp" ? "血量优先" : "功率优先")
              << " Lv" << opt.level << " -> P_limit=" << opt.power.p_limit_w << " W\n";
  }
  std::cout << "约束: P_limit=" << opt.power.p_limit_w << " W, SuperCap=" << opt.power.cap_max_j
            << " J, J_eff=" << opt.power.j_eff << ", ka=" << opt.power.ka
            << ", max_f0=" << opt.power.max_f0_hz << " Hz, jerk_max=" << opt.power.jerk_max
            << " rad/s^3, sustainable=" << (opt.power.sustainable ? "true" : "false") << "\n\n";

  const auto summary = opt.eval_curve.empty() ? optimize_for_config(opt, solver, variants, true)
                                              : evaluate_fixed_curve(opt, solver, variants);
  const auto & best_curve = summary.best_curve;
  const auto & best_eval = summary.best_eval;
  const auto & const_eval = summary.const_eval;

  std::cout << "\n";
  print_eval("Optimized-Spin", best_curve, best_eval);

  const double duty_drop_pct =
    (const_eval.fire_duty > 1e-6)
      ? (const_eval.fire_duty - best_eval.fire_duty) / const_eval.fire_duty * 100.0
      : 0.0;
  std::cout << std::fixed << std::setprecision(1)
            << "\n=> 相对匀速小陀螺: 敌方开火占空比 "
            << (duty_drop_pct >= 0.0 ? "-" : "+") << std::abs(duty_drop_pct)
            << "%, 10s血量差 " << const_eval.net_hp_diff_10s << " -> " << best_eval.net_hp_diff_10s
            << " HP, 胜后余血 " << const_eval.win_rem_hp << " -> " << best_eval.win_rem_hp << " HP\n";

  if (opt.eval_dists) {
    SpinCurve const_curve;
    const_curve.w0 = 2.0;
    for (double w = opt.power.w_max; w >= 2.0; w -= 0.25) {
      if (compute_chassis_power(w, 0.0, opt.power) <= opt.power.p_limit_w) {
        const_curve.w0 = w;
        break;
      }
    }
    const_curve.f0 = std::min(0.8, opt.power.max_f0_hz);

    SpinCurve enemy_curve;
    enemy_curve.w0 = opt.power.enemy_spin_w;
    enemy_curve.f0 = 0.8;
    const double best_T = 1.0 / std::max(0.1, best_curve.f0);

    std::cout << "\n=== 分距离双向对抗效果 (Const w=" << std::setprecision(2) << const_curve.w0
              << " vs Optimized-Spin) ===\n"
              << "Dist(m) | [敌方Prob打我] Const(duty/hit/DPS) -> Opt(duty/hit/DPS)   | [敌方Margin打我] Const(hit/DPS) -> Opt(hit/DPS) | [我方还手] Const(hit/DPS) -> Opt(hit/DPS)\n"
              << "--------+---------------------------------------------------------+-------------------------------------------------+------------------------------------------\n";
    for (double d : {2.0, 3.0, 4.0, 5.0, 6.0}) {
      const AdversaryVariant vp{"prob", d, opt.yaml_def.prob_near, opt.yaml_def.prob_far, 0.85, 0.005, 0.20, 1.0f, 25.0};
      const AdversaryVariant vm{"margin", d, 0.00, 0.00, 0.85, 0.005, 0.20, 1.0f, 25.0};
      auto avg2 = [&](const SpinCurve & tc, const SpinCurve * sc, const AdversaryVariant & v, double T, uint32_t sd) {
        const auto a = run_closed_loop_sim(tc, sc, opt, solver, v, 0.2, sd, 0.0);
        const auto b = run_closed_loop_sim(tc, sc, opt, solver, v, 0.2 + M_PI / 4.0, sd + 977, 0.25 * T);
        SimRunOut m;
        m.fire_duty = 0.5 * (a.fire_duty + b.fire_duty);
        m.sim_hit_rate = 0.5 * (a.sim_hit_rate + b.sim_hit_rate);
        m.sim_hits_per_s = 0.5 * (a.sim_hits_per_s + b.sim_hits_per_s);
        return m;
      };
      const auto cp = avg2(const_curve, nullptr, vp, 1.25, 21);
      const auto op = avg2(best_curve, nullptr, vp, best_T, 21);
      const auto cm = avg2(const_curve, nullptr, vm, 1.25, 21);
      const auto om = avg2(best_curve, nullptr, vm, best_T, 21);
      const auto myc = avg2(enemy_curve, &const_curve, vp, 1.25, 7940);
      const auto myo = avg2(enemy_curve, &best_curve, vp, best_T, 7940);
      std::cout << std::fixed << std::setprecision(1) << std::setw(5) << d << " m | "
                << std::setw(5) << (cp.fire_duty * 100.0) << "% / "
                << std::setw(5) << (cp.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << cp.sim_hits_per_s << " -> "
                << std::setprecision(1) << std::setw(5) << (op.fire_duty * 100.0) << "% / "
                << std::setw(5) << (op.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << op.sim_hits_per_s << " | "
                << std::setprecision(1) << std::setw(5) << (cm.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << cm.sim_hits_per_s << " -> "
                << std::setprecision(1) << std::setw(5) << (om.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << om.sim_hits_per_s << "   | "
                << std::setprecision(1) << std::setw(5) << (myc.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << myc.sim_hits_per_s << " -> "
                << std::setprecision(1) << std::setw(5) << (myo.sim_hit_rate * 100.0) << "% / "
                << std::setprecision(2) << std::setw(5) << myo.sim_hits_per_s << "\n";
    }
  }

  if (!opt.out_csv.empty()) {
    if (export_csv(opt.out_csv, best_curve, opt)) {
      std::cout << "已导出最优小陀螺曲线至: " << opt.out_csv << "\n";
    } else {
      std::cerr << "导出 CSV 失败: " << opt.out_csv << "\n";
      return 1;
    }
  }

  if (opt.test_mode) {
    if (!best_eval.power.feasible) {
      std::cerr << "[FAIL] 最优曲线违反功率/超电/机械约束！\n";
      return 1;
    }
    if (best_eval.cost > const_eval.cost) {
      std::cerr << "[FAIL] 寻优结果未优于匀速基准！\n";
      return 1;
    }
    std::cout << "[PASS] spin_curve_opt 自检通过。\n";
  }

  return 0;
}
