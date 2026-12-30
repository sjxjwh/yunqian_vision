#ifndef AUTO_AIM__FIRE_DP_SCHEDULER_HPP
#define AUTO_AIM__FIRE_DP_SCHEDULER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace auto_aim
{

// 有限时域 O(K) 滚动动态规划事件调度器（零堆分配，全 double 精度）。
// 目标：在最小触发间隔（冷却 D 拍）与资源影子价格 lambda 下最大化期望累计净效用：
//   V_j = max( gamma * V_{j+1}, (p_j - lambda) + gamma^D * V_{j+D} )
// 其中 j >= K 时 V_j = terminal_value。
// 同时支持基于动作价值差 (Q_act - Q_wait) 的滞回切换成本（C_on / C_off）。
namespace fire_dp
{

constexpr std::size_t kMaxHorizon = 64;

struct ScheduleConfig
{
  double shadow_price = 0.55;      // 资源影子价格 lambda ∈ [0, 1]（单次触发静态盈亏平衡概率）
  double p_floor = 0.0;            // 逐事件硬成功率下界 ∈ [0, 1]；p_j < p_floor 在 DP 内外均禁止执行
  int cooldown_steps = 10;         // 最小触发间隔 D = ceil(T_c / dt) >= 1
  double survival_per_step = 1.0;  // 单步机会留存率 gamma ∈ (0, 1]（1 - 丢失风险 q）
  double terminal_value = 0.0;     // 终端延续价值 V_K（避免时域截断偏差）
  double rho_per_step = 0.0;       // 单位自然时间步平均净收益率 rho ∈ [0, (1-lambda)/D]（0 退化旧式）
  double switch_on_cost = 0.0;     // OFF -> ON 切换成本 C_on >= 0
  double switch_off_cost = 0.0;    // ON -> OFF 切换成本 C_off >= 0
  bool currently_active = false;   // 当前是否处于连续触发状态
};

struct ScheduleResult
{
  bool fire_now = false;     // 当前拍 j=0 是否应当触发
  double q_act = 0.0;        // 立即触发的动作价值 Q(0, u=1)
  double q_wait = 0.0;       // 等待至少一拍的动作价值 Q(0, u=0)
  double advantage = 0.0;    // 动作优势 A_0 = q_act - q_wait
  double total_value = 0.0;  // V_0 = max(q_act, q_wait)
  int first_fire_step = -1;  // 未来最优动作序列中首个 u_j=1 的索引（-1 表示不触发）
};

inline double finite_clamp(double x, double lo, double hi, double fallback) noexcept
{
  return std::isfinite(x) ? std::clamp(x, lo, hi) : fallback;
}

inline bool eligible_prob(double p, double p_floor) noexcept
{
  return std::isfinite(p) && std::isfinite(p_floor) &&
         p >= 0.0 && p <= 1.0 && p >= p_floor;
}

inline double geometric_sum(double gamma, std::size_t h) noexcept
{
  double s = 0.0;
  for (std::size_t i = 0; i < h; ++i) s = 1.0 + gamma * s;
  return s;
}

inline ScheduleResult solve_rolling_dp(
  const double * p_seq, std::size_t horizon, const ScheduleConfig & cfg) noexcept
{
  ScheduleResult res{};
  if (!p_seq || horizon == 0) return res;

  const std::size_t K = std::min(horizon, kMaxHorizon);
  const int D = std::max(1, cfg.cooldown_steps);
  const double gamma = finite_clamp(cfg.survival_per_step, 1e-6, 1.0, 1.0);
  const double gamma_D = std::pow(gamma, static_cast<double>(D));
  const double lambda = finite_clamp(cfg.shadow_price, 0.0, 1.0, 0.55);
  const double p_floor =
    (std::isfinite(cfg.p_floor) && cfg.p_floor >= 0.0 && cfg.p_floor <= 1.0) ? cfg.p_floor : 1.0;
  const double v_term = std::isfinite(cfg.terminal_value) ? cfg.terminal_value : 0.0;
  const double rho_max = (1.0 - lambda) / static_cast<double>(D);
  const double rho = finite_clamp(cfg.rho_per_step, 0.0, rho_max, 0.0);
  const double c_on = std::isfinite(cfg.switch_on_cost) ? std::max(0.0, cfg.switch_on_cost) : 0.0;
  const double c_off = std::isfinite(cfg.switch_off_cost) ? std::max(0.0, cfg.switch_off_cost) : 0.0;

  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  std::array<double, kMaxHorizon + 1> V{};
  std::array<bool, kMaxHorizon> act{};
  V[K] = v_term;

  for (std::size_t rev = 0; rev < K; ++rev) {
    const std::size_t j = K - 1 - rev;
    const double v_wait = gamma * V[j + 1];
    const std::size_t remaining = K - j;
    const std::size_t cd = static_cast<std::size_t>(D);
    // 精确折扣更新续值：冷却跨越终端时扣除 [K, j+D) 每拍 rho 的几何级数机会损失（rho=0 严格退化旧式）
    const double v_after_cd =
      (cd < remaining)
        ? (gamma_D * V[j + cd])
        : (std::pow(gamma, static_cast<double>(remaining)) *
           (v_term - ((rho > 0.0) ? (rho * geometric_sum(gamma, cd - remaining)) : 0.0)));
    // 硬概率门槛谓词在 DP 内部与 j=0 出口严格一致（U_plan == U_execute），NaN/Inf/越界 fail-closed
    const bool feasible = eligible_prob(p_seq[j], p_floor);
    const double v_act = feasible ? ((p_seq[j] - lambda) + v_after_cd) : kNegInf;

    if (j == 0) {
      res.q_act = v_act;
      res.q_wait = v_wait;
      res.advantage = feasible ? (v_act - v_wait) : kNegInf;
      const double thresh = cfg.currently_active ? -c_off : c_on;
      const bool take_act = feasible && (res.advantage >= thresh);
      act[0] = take_act;
      V[0] = take_act ? v_act : v_wait;
    } else {
      const bool take_act = feasible && (v_act >= v_wait);
      act[j] = take_act;
      V[j] = take_act ? v_act : v_wait;
    }
  }

  res.fire_now = act[0];
  res.total_value = V[0];
  for (std::size_t j = 0; j < K; ++j) {
    if (act[j]) {
      res.first_fire_step = static_cast<int>(j);
      break;
    }
  }
  return res;
}

// 概率校准评估统计器：累计 Brier Score 与负对数似然 (NLL)
struct CalibrationStats
{
  std::size_t count = 0;
  std::size_t skipped_non_finite = 0;
  double sum_brier = 0.0;
  double sum_nll = 0.0;
  double sum_p = 0.0;
  double sum_y = 0.0;

  void add(double p_pred, double y_true) noexcept
  {
    if (!(std::isfinite(p_pred) && std::isfinite(y_true))) {
      ++skipped_non_finite;
      return;
    }
    const double p = std::clamp(p_pred, 1e-6, 1.0 - 1e-6);
    const double y = std::clamp(y_true, 0.0, 1.0);
    const double err = p - y;
    ++count;
    sum_brier += err * err;
    sum_nll += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
    sum_p += p;
    sum_y += y;
  }

  double brier() const noexcept { return count > 0 ? sum_brier / count : 0.0; }
  double nll() const noexcept { return count > 0 ? sum_nll / count : 0.0; }
  double mean_pred() const noexcept { return count > 0 ? sum_p / count : 0.0; }
  double mean_true() const noexcept { return count > 0 ? sum_y / count : 0.0; }
  double bias() const noexcept { return mean_pred() - mean_true(); }
};

}  // namespace fire_dp
}  // namespace auto_aim

#endif  // AUTO_AIM__FIRE_DP_SCHEDULER_HPP
