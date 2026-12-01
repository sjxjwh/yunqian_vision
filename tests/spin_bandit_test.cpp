#include <cmath>
#include <iostream>
#include <vector>

#include "tools/spin_bandit.hpp"

namespace
{

// 模拟 4 种不同类型对手在给定臂下的期望受击与输出表现：
//   0 = 常规匀速 EKF 对手（极擅长打 HighConst，被变速克制）
//   1 = 强队 Adaptive Q 对手（能追低频变速，被 DualFreq/Burst 克制）
//   2 = 纯人手打/英雄近狙对手（专抓低波谷，被 HighConst/Burst 高基底克制）
tools::SpinFeedback simulate_opponent(int opp_type, int arm_idx, double window_s)
{
  // 各臂对不同对手的期望受击率 (hits/s) 与我方开火占空比
  static constexpr double kHitRate[3][5] = {
    // HighConst, EcoLowFreq, MinimaxMid, DualFreq, Burst
    {8.0, 1.5, 1.8, 2.0, 1.4},  // 普通 EKF：打匀速 8/s，打变速 < 2/s
    {8.2, 5.2, 2.5, 1.8, 1.6},  // 强队 Adaptive Q：能追 EcoLowFreq，打 DualFreq/Burst 弱
    {1.2, 4.8, 4.2, 4.0, 1.3},  // 人手打/近距狙：专打波谷低速，打 HighConst/Burst 极难
  };
  static constexpr double kFireDuty[5] = {0.85, 0.80, 0.78, 0.75, 0.72};
  static constexpr double kCapUse[5] = {-10.0, -25.0, -5.0, 0.0, 90.0};

  tools::SpinFeedback fb;
  fb.window_s = window_s;
  fb.hits_taken = static_cast<int>(std::lround(kHitRate[opp_type][arm_idx] * window_s));
  fb.damage_taken_hp = fb.hits_taken * 10.0;
  fb.my_fire_duty = kFireDuty[arm_idx];
  fb.cap_net_used_j = kCapUse[arm_idx];
  return fb;
}

}  // namespace

int main()
{
  tools::SpinBanditConfig cfg;
  cfg.w_min_radps = 2.5;
  cfg.w_min_close_radps = 2.8;
  tools::SpinBandit bandit(cfg);

  // Test 1: 默认配置（禁用双波峰）全工况下所有臂严格满足 w(t) >= w_min，且平滑切臂无阶跃
  {
    tools::SpinContext ctx;
    ctx.power_limit_w = 60.0;  // 1 级低功率严苛测试
    ctx.cap_energy_j = 300.0;  // 低超电测试
    ctx.self_speed_mps = 1.2;  // 边平移边陀螺
    ctx.enemy_dist_m = 2.2;    // 近距防手打 (w_min = 2.8)

    double prev_w = 0.0;
    bool first = true;
    double max_jump = 0.0;
    double min_w = 1e9;
    for (int k = 0; k < 600; ++k) {
      const double t = k * 0.01;
      if (k == 200) {
        // 触发一次切换
        tools::SpinFeedback bad_fb{1.5, 6, 60.0, 0.7, 0.0};
        const int next = bandit.update_and_select(t, ctx, bad_fb);
        if (next == 4) {
          std::cerr << "[FAIL] 低超电 (300J) 模式下违规选中了 SuperCapBurst 臂！\n";
          return 1;
        }
      }
      double w = 0.0, a = 0.0;
      bandit.eval_command(t, ctx, w, a);
      if (bandit.arm_spec(bandit.active_arm()).is_bipolar) {
        std::cerr << "[FAIL] 默认配置下选中了过零双波峰臂: " << bandit.arm_spec(bandit.active_arm()).name << "\n";
        return 1;
      }
      min_w = std::min(min_w, w);
      if (w < cfg.w_min_close_radps - 1e-6) {
        std::cerr << "[FAIL] 角速度跌破防手打下限: w=" << w << " < " << cfg.w_min_close_radps << "\n";
        return 1;
      }
      if (std::abs(a) > cfg.alpha_max_radps2 + 1e-6) {
        std::cerr << "[FAIL] 角加速度超限: |a|=" << std::abs(a) << "\n";
        return 1;
      }
      if (!first) max_jump = std::max(max_jump, std::abs(w - prev_w));
      prev_w = w;
      first = false;
    }
    if (max_jump > 0.6) {
      std::cerr << "[FAIL] 切臂瞬态阶跃过大: max_dw=" << max_jump << " rad/s per 10ms\n";
      return 1;
    }
    std::cout << "[Test 1] 防手打下限 + 低超电保护 + 平滑切臂 PASS (min_w=" << min_w
              << " rad/s, max_dw=" << max_jump << " rad/s/10ms)\n";
  }

  // Test 2: allow_bipolar=true 时，近距 (< bipolar_min_dist_m) 绝不选双波峰臂，中远距可以选
  {
    tools::SpinBanditConfig bcfg = cfg;
    bcfg.allow_bipolar = true;
    tools::SpinBandit bb(bcfg);
    tools::SpinContext ctx;
    ctx.cap_energy_j = 1400.0;
    const tools::SpinFeedback bad_fb{1.5, 6, 60.0, 0.7, 0.0};  // 每窗口止损，强制频繁切臂

    ctx.enemy_dist_m = 2.2;
    for (int step = 0; step < 40; ++step) {
      bb.update_and_select((step + 1) * 1.5, ctx, bad_fb);
      if (bb.arm_spec(bb.active_arm()).is_bipolar) {
        std::cerr << "[FAIL] 近距 2.2 m 选中了过零双波峰臂: " << bb.arm_spec(bb.active_arm()).name << "\n";
        return 1;
      }
    }
    int far_bipolar = 0;
    ctx.enemy_dist_m = 3.5;
    for (int step = 40; step < 80; ++step) {
      bb.update_and_select((step + 1) * 1.5, ctx, bad_fb);
      if (bb.arm_spec(bb.active_arm()).is_bipolar) far_bipolar++;
    }
    if (far_bipolar == 0) {
      std::cerr << "[FAIL] allow_bipolar=true 且中远距时从未选中双波峰臂\n";
      return 1;
    }
    std::cout << "[Test 2] 双波峰臂近距禁用 PASS (中远距 40 窗口选中 " << far_bipolar << " 次)\n";
  }

  // Test 3: 非平稳对抗自适应测试（allow_bipolar + 中远距；前 15 窗口遇强队 Adaptive Q，后 15 窗口切换为纯人手打）
  {
    tools::SpinBanditConfig bcfg = cfg;
    bcfg.allow_bipolar = true;
    tools::SpinBandit bandit(bcfg);
    tools::SpinContext ctx;
    ctx.power_limit_w = 80.0;
    ctx.cap_energy_j = 1400.0;
    ctx.self_speed_mps = 0.0;
    ctx.enemy_dist_m = 3.2;

    double dmg_bandit = 0.0;
    double dmg_const = 0.0;
    double dmg_eco = 0.0;

    int adapt_phase1_good = 0;
    int adapt_phase2_good = 0;

    for (int step = 0; step < 30; ++step) {
      const int opp = (step < 15) ? 1 : 2;  // 0..14: 强队 Adaptive Q；15..29: 纯人手打
      const int arm = bandit.active_arm();
      const auto fb = simulate_opponent(opp, arm, 1.5);
      dmg_bandit += fb.damage_taken_hp;
      dmg_const += simulate_opponent(opp, 0, 1.5).damage_taken_hp;
      dmg_eco += simulate_opponent(opp, 1, 1.5).damage_taken_hp;

      if (step >= 5 && step < 15 && (arm == 2 || arm == 3 || arm == 4)) adapt_phase1_good++;
      if (step >= 20 && (arm == 0 || arm == 4)) adapt_phase2_good++;

      bandit.update_and_select((step + 1) * 1.5, ctx, fb);
    }

    std::cout << "[Test 3] 非平稳对抗(强队->人手打) 累计扣血: Bandit=" << dmg_bandit
              << " HP vs 固定匀速=" << dmg_const << " HP vs 固定低频变速=" << dmg_eco
              << " HP | 阶段1克制=" << adapt_phase1_good << "/10, 阶段2切高转防手打="
              << adapt_phase2_good << "/10\n";

    if (dmg_bandit >= dmg_const || dmg_bandit >= dmg_eco) {
      std::cerr << "[FAIL] Bandit 未能同时优于固定匀速与固定低频变速策略！\n";
      return 1;
    }
    if (adapt_phase2_good < 6) {
      std::cerr << "[FAIL] 面对纯人手打对手未能及时切换至高基底防手打臂！\n";
      return 1;
    }
  }

  std::cout << "ALL SPIN BANDIT TESTS PASSED!\n";
  return 0;
}
