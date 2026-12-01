#include "tools/spin_bandit.hpp"

#include <algorithm>
#include <cmath>

namespace tools
{
namespace
{
constexpr double kTwoPi = 2.0 * M_PI;
}  // namespace

SpinBandit::SpinBandit(const SpinBanditConfig & cfg) : cfg_(cfg), rng_state_(cfg.seed ? cfg.seed : 1u)
{
  // 5 套经过物理/功耗/防手打校验的安全原语（以 80 W 原地工况为基准，运行时按功率与平移自动缩放）：
  // Arm 0: 高转防手打匀速 — 抗人手打/英雄狙最强、云台最稳、适合我方加固区换血
  arms_[0] = {"HighConst", 5.60, 0.00, 0.80, 0.00, 1.30, 0.0, false, false, 0.0};
  // Arm 1: 单向 Minimax 变速 — 全程 w>=2.5 不反转，80W 稳拿 +90HP 优势且零过零点
  arms_[1] = {"UnidirMinimax", 5.10, 1.75, 1.16, 0.45, 0.58, 0.0, false, false, 0.0};
  // Arm 2: 非对称正反双波峰 — [-4.6,+6.2] @ 0.85Hz，仅 66W，但每周期两段约 0.18s 处于 |w|<2.5（被人手抓过零），默认禁用
  arms_[2] = {"AsymBipolar", 0.80, 5.40, 0.85, 0.00, 1.41, 0.5, true, false, 0.0};
  // Arm 3: 破周期非对称双波峰 — 平移/抗周期拟合专用 (0.95Hz + 0.52Hz 弱次频)，过零停留 < 0.19s
  arms_[3] = {"AsymBipolarDual", 0.75, 4.65, 0.92, 0.55, 0.52, 0.9, true, false, 0.0};
  // Arm 4: 超电爆发双波峰 — 仅高超电 (>900 J) 解锁，[-5.6,+7.4] @ 0.85Hz，过零仅 0.14s
  arms_[4] = {"SuperCapBurst", 0.90, 6.50, 0.85, 0.00, 1.37, 0.6, true, true, 900.0};

  reset();
}

void SpinBandit::reset()
{
  for (auto & row : log_weights_) {
    row.fill(0.0);
    // 温和先验：偏好 Arm 1 (单向变速)，允许双波峰时再偏好 Arm 2/3，降低冷启动探索代价
    row[1] = 0.20;
    row[2] = 0.35;
    row[3] = 0.20;
  }
  active_arm_ = cfg_.allow_bipolar ? 2 : 1;
  prev_arm_ = active_arm_;
  switch_time_s_ = -10.0;
  status_ = SpinBanditStatus{};
  status_.active_arm = active_arm_;
  status_.current_w_min = cfg_.w_min_radps;
}

int SpinBandit::bucket_index(const SpinContext & ctx) const
{
  const int moving = (ctx.self_speed_mps >= 0.35) ? 1 : 0;
  const int near = (ctx.enemy_dist_m < 2.8) ? 0 : 1;
  return moving * 2 + near;
}

bool SpinBandit::arm_allowed(int arm_idx, const SpinContext & ctx) const
{
  if (arm_idx < 0 || arm_idx >= kNumArms) return false;
  const auto & a = arms_[arm_idx];
  if (a.is_bipolar) {
    if (!cfg_.allow_bipolar || ctx.enemy_dist_m < cfg_.bipolar_min_dist_m) return false;
  }
  if (a.is_burst) {
    if (ctx.cap_energy_j < std::max(a.min_cap_req_j, cfg_.low_cap_protect_j)) return false;
  }
  return true;
}

SpinBandit::EffectiveWave SpinBandit::adapt_arm_to_context(
  int arm_idx, const SpinContext & ctx) const
{
  const auto & spec = arms_[std::clamp(arm_idx, 0, kNumArms - 1)];
  EffectiveWave ew;
  ew.f1 = spec.f1_hz;
  ew.f2 = spec.f2_hz;
  ew.phi2 = spec.phi2_rad;
  ew.is_bipolar = spec.is_bipolar;

  // 1) 防人手打最低转速下限：近距 (<2.5m) 适当抬高
  ew.w_min_eff = (ctx.enemy_dist_m < 2.5) ? cfg_.w_min_close_radps : cfg_.w_min_radps;

  // 2) 按裁判系统功率上限 (45~100 W) 缩放可用转速（以 80 W 为 1.0）
  const double p_ratio = std::clamp(ctx.power_limit_w / 80.0, 0.56, 1.25);
  const double w_scale = std::sqrt(p_ratio);
  const double amp_scale = (ctx.cap_energy_j < cfg_.low_cap_protect_j) ? 0.85 : 1.0;

  if (spec.is_bipolar) {
    // 非对称正反双波峰：正/负波峰分别对称按功率与平移压缩，保持高过零斜率（低速停留 < 0.20s）
    const double move_scale = std::clamp(1.0 - 0.14 * ctx.self_speed_mps, 0.78, 1.0);
    const double s_all = w_scale * move_scale * amp_scale;
    ew.w0 = spec.w0_80w * s_all;
    ew.a1 = spec.a1 * s_all;
    ew.a2 = spec.a2 * s_all;
    // 平移时略微抬升主频 (0.85->1.00Hz) 补偿幅值缩小，保证过零低速停留仍 <= 0.20s
    if (ctx.self_speed_mps >= 0.35) {
      ew.f1 = std::min(1.02, spec.f1_hz + 0.12);
    }
    const double peak_w = std::abs(ew.w0) + std::abs(ew.a1) + std::abs(ew.a2);
    if (peak_w > cfg_.w_max_radps && peak_w > 1e-6) {
      const double sc = cfg_.w_max_radps / peak_w;
      ew.w0 *= sc;
      ew.a1 *= sc;
      ew.a2 *= sc;
    }
  } else {
    // 单向防手打模式：平移时主动压低基底转速，且严格保证波谷 >= w_min_eff
    const double move_deduct = std::clamp(ctx.self_speed_mps * 0.85, 0.0, 1.35);
    ew.w0 = std::clamp(spec.w0_80w * w_scale - move_deduct, ew.w_min_eff + 0.15, cfg_.w_max_radps);
    ew.a1 = spec.a1 * amp_scale;
    ew.a2 = spec.a2 * amp_scale;

    const double total_amp = std::abs(ew.a1) + std::abs(ew.a2);
    const double max_amp_lo = std::max(0.0, ew.w0 - ew.w_min_eff);
    const double max_amp_hi = std::max(0.0, cfg_.w_max_radps - ew.w0);
    const double max_amp_allowed = std::min(max_amp_lo, max_amp_hi);
    if (total_amp > max_amp_allowed && total_amp > 1e-6) {
      const double s = max_amp_allowed / total_amp;
      ew.a1 *= s;
      ew.a2 *= s;
    }
  }

  // 6) 角加速度安全上限保护：|a1|*2pi*f1 + |a2|*2pi*f2 <= alpha_max
  const double peak_alpha =
    std::abs(ew.a1) * kTwoPi * ew.f1 + std::abs(ew.a2) * kTwoPi * ew.f2;
  if (peak_alpha > cfg_.alpha_max_radps2 && peak_alpha > 1e-6) {
    const double s = cfg_.alpha_max_radps2 / peak_alpha;
    ew.a1 *= s;
    ew.a2 *= s;
  }
  return ew;
}

void SpinBandit::eval_wave(
  const EffectiveWave & w, double t_s, double & omega, double & alpha) const
{
  const double w1 = kTwoPi * w.f1;
  const double w2 = kTwoPi * w.f2;
  const double p1 = w1 * t_s;
  const double p2 = w2 * t_s + w.phi2;
  omega = w.w0 + w.a1 * std::sin(p1) + w.a2 * std::sin(p2);
  alpha = w.a1 * w1 * std::cos(p1) + w.a2 * w2 * std::cos(p2);
  if (w.is_bipolar) {
    omega = std::clamp(omega, -cfg_.w_max_radps, cfg_.w_max_radps);
  } else if (omega < w.w_min_eff) {
    omega = w.w_min_eff;
    alpha = std::max(0.0, alpha);
  } else if (omega > cfg_.w_max_radps) {
    omega = cfg_.w_max_radps;
    alpha = std::min(0.0, alpha);
  }
}

std::array<double, SpinBandit::kNumArms> SpinBandit::compute_probs(
  int bucket, const SpinContext & ctx, int banned_arm) const
{
  std::array<double, kNumArms> probs{};
  const auto & lw = log_weights_[bucket];

  int allowed_cnt = 0;
  double max_lw = -1e18;
  for (int i = 0; i < kNumArms; ++i) {
    if (!arm_allowed(i, ctx) || i == banned_arm) continue;
    allowed_cnt++;
    max_lw = std::max(max_lw, lw[i]);
  }
  if (allowed_cnt == 0) {
    // 若禁用后无可用臂，退回允许集合中所有臂
    for (int i = 0; i < kNumArms; ++i) {
      if (!arm_allowed(i, ctx)) continue;
      allowed_cnt++;
      max_lw = std::max(max_lw, lw[i]);
    }
    banned_arm = -1;
  }

  double sum_exp = 0.0;
  for (int i = 0; i < kNumArms; ++i) {
    if (!arm_allowed(i, ctx) || i == banned_arm) continue;
    probs[i] = std::exp(std::clamp(lw[i] - max_lw, -20.0, 20.0));
    sum_exp += probs[i];
  }

  const double eps = std::clamp(cfg_.min_explore_prob * allowed_cnt, 0.0, 0.45);
  for (int i = 0; i < kNumArms; ++i) {
    if (!arm_allowed(i, ctx) || i == banned_arm) {
      probs[i] = 0.0;
      continue;
    }
    const double base_p = (sum_exp > 1e-12) ? (probs[i] / sum_exp) : (1.0 / allowed_cnt);
    probs[i] = (1.0 - eps) * base_p + eps / static_cast<double>(allowed_cnt);
  }
  return probs;
}

double SpinBandit::compute_reward(
  int arm_idx, const SpinContext & ctx, const SpinFeedback & fb) const
{
  const double win = std::max(0.2, fb.window_s);
  const double hits_rate = static_cast<double>(fb.hits_taken) / win;   // 受击 hits/s
  const double dmg_rate = fb.damage_taken_hp / win;                    // 扣血 HP/s

  // 1) 防御得分（核心项）：0 受击 -> 1.0，每多挨 10 HP/s 扣 0.14
  const double def_score = std::clamp(1.0 - 0.014 * dmg_rate - 0.06 * hits_rate, 0.0, 1.0);

  // 2) 还手得分：敌方主要打我方加固区 (×0.5) 时提高还手稳度权重
  const double atk_weight = ctx.enemy_hitting_reinforced ? 0.35 : 0.22;
  const double atk_score = std::clamp(fb.my_fire_duty, 0.0, 1.0);

  // 3) 超电消耗惩罚：低超电时大幅加重惩罚
  const double cap_pen_w = (ctx.cap_energy_j < cfg_.low_cap_protect_j) ? 0.25 : 0.06;
  const double cap_pen = cap_pen_w * std::clamp(fb.cap_net_used_j / 150.0, 0.0, 1.0);

  // 4) 防人手打低速风险惩罚：近距挨打时，对含过零点或低波谷的臂温和扣分，促使其切向高转匀速/爆发臂
  const auto ew = adapt_arm_to_context(arm_idx, ctx);
  double low_w_pen = 0.0;
  if (ctx.enemy_dist_m < 2.8 && fb.hits_taken >= 2) {
    if (ew.is_bipolar) {
      low_w_pen = 0.06;
    } else {
      const double wave_min_w = ew.w0 - (std::abs(ew.a1) + std::abs(ew.a2));
      if (wave_min_w < 3.0) low_w_pen = 0.12 * (3.0 - wave_min_w);
    }
  }

  return std::clamp((1.0 - atk_weight) * def_score + atk_weight * atk_score - cap_pen - low_w_pen,
                    0.0, 1.0);
}

int SpinBandit::sample_arm(const std::array<double, kNumArms> & probs)
{
  // 轻量 xorshift32，无堆分配、可移植 MCU
  uint32_t x = rng_state_;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rng_state_ = x ? x : 1u;
  const double u = static_cast<double>(rng_state_) / 4294967296.0;

  double cdf = 0.0;
  int last_valid = 0;
  for (int i = 0; i < kNumArms; ++i) {
    if (probs[i] <= 0.0) continue;
    last_valid = i;
    cdf += probs[i];
    if (u <= cdf) return i;
  }
  return last_valid;
}

int SpinBandit::update_and_select(
  double now_s, const SpinContext & ctx, const SpinFeedback & fb)
{
  const int b = bucket_index(ctx);
  const auto old_probs = compute_probs(b, ctx, -1);
  const double reward = compute_reward(active_arm_, ctx, fb);

  // 折扣遗忘旧权重，确保对手换人/换自瞄策略时能在 2~3 个窗口内快速适应
  auto & lw = log_weights_[b];
  for (int i = 0; i < kNumArms; ++i) {
    lw[i] *= cfg_.discount_gamma;
  }

  // EXP3 无偏重要性加权更新（以 0.5 为中心化基线减小方差）
  const double p_act = std::max(0.05, old_probs[active_arm_]);
  const double centered = reward - 0.55;
  lw[active_arm_] = std::clamp(lw[active_arm_] + cfg_.exp3_eta * (centered / p_act), -6.0, 6.0);

  // 快速止损：单窗口挨打过重时，额外降权并强制在下一窗口禁用该臂，立刻切换探索
  const bool stop_loss =
    (fb.hits_taken >= cfg_.stop_loss_hits) || (fb.damage_taken_hp >= cfg_.stop_loss_damage_hp);
  int banned = -1;
  if (stop_loss) {
    lw[active_arm_] = std::clamp(lw[active_arm_] - 0.8, -6.0, 6.0);
    banned = active_arm_;
  }

  const auto next_probs = compute_probs(b, ctx, banned);
  const int next_arm = sample_arm(next_probs);
  if (next_arm != active_arm_) {
    prev_arm_ = active_arm_;
    active_arm_ = next_arm;
    switch_time_s_ = now_s;
  }

  status_.active_arm = active_arm_;
  status_.context_bucket = b;
  status_.last_reward = reward;
  status_.current_w_min =
    (ctx.enemy_dist_m < 2.5) ? cfg_.w_min_close_radps : cfg_.w_min_radps;
  status_.stop_loss_triggered = stop_loss;
  status_.arm_probs = next_probs;
  return active_arm_;
}

void SpinBandit::eval_command(
  double now_s, const SpinContext & ctx, double & out_omega, double & out_alpha) const
{
  const auto cur_w = adapt_arm_to_context(active_arm_, ctx);
  double w_cur = 0.0, a_cur = 0.0;
  eval_wave(cur_w, now_s, w_cur, a_cur);

  const double dt_sw = now_s - switch_time_s_;
  bool allow_neg = cur_w.is_bipolar;
  if (prev_arm_ != active_arm_ && dt_sw >= 0.0 && dt_sw < cfg_.blend_duration_s) {
    const auto prev_w = adapt_arm_to_context(prev_arm_, ctx);
    allow_neg = allow_neg || prev_w.is_bipolar;
    double w_prev = 0.0, a_prev = 0.0;
    eval_wave(prev_w, now_s, w_prev, a_prev);

    // C1 余弦平滑过渡，保证切臂无速度阶跃、低 Jerk 冲击
    const double s = dt_sw / cfg_.blend_duration_s;
    const double blend = 0.5 * (1.0 - std::cos(M_PI * s));
    const double dblend_dt = 0.5 * (M_PI / cfg_.blend_duration_s) * std::sin(M_PI * s);
    out_omega = (1.0 - blend) * w_prev + blend * w_cur;
    out_alpha = (1.0 - blend) * a_prev + blend * a_cur + dblend_dt * (w_cur - w_prev);
  } else {
    out_omega = w_cur;
    out_alpha = a_cur;
  }

  if (allow_neg) {
    out_omega = std::clamp(out_omega, -cfg_.w_max_radps, cfg_.w_max_radps);
  } else {
    out_omega = std::clamp(out_omega, cur_w.w_min_eff, cfg_.w_max_radps);
  }
  out_alpha = std::clamp(out_alpha, -cfg_.alpha_max_radps2, cfg_.alpha_max_radps2);
}

const SpinArmSpec & SpinBandit::arm_spec(int idx) const
{
  return arms_[std::clamp(idx, 0, kNumArms - 1)];
}

}  // namespace tools
