#ifndef AUTO_AIM__FIRE_LATENCY_SUPERVISOR_HPP
#define AUTO_AIM__FIRE_LATENCY_SUPERVISOR_HPP

#include <algorithm>
#include <array>
#include <cstdint>

#include "tools/logger.hpp"

namespace auto_aim
{

// 三态混合自动机（COLD / STARTING / WARM）：
// 为“停转后冷启动慢、持续连发快”的执行器提供锁存式前瞻延迟估计，消除冷→热瞬时切换导致的评估时刻倒跳。
// 全部时间采用整数微秒，零堆分配，严格单调，内置只读审计计数。
class FireLatencySupervisor
{
public:
  using TimeUs = std::int64_t;
  using Count = std::uint64_t;

  enum class Mode : std::uint8_t {
    COLD = 0,
    STARTING = 1,
    WARM = 2
  };

  struct Config
  {
    TimeUs warm_delay_us = 0;        // 热态持续连发延迟 (us)
    TimeUs cold_delay_us = -1;       // 冷启动首弹延迟 (us)；<0 表示关闭双态，退回标量 warm_delay_us
    TimeUs idle_thresh_us = 120000;  // 停火 >= 该阈值后判定为冷态 (us)
    TimeUs abort_lock_us = 20000;    // 启动阶段中止后最小关断驻留时间 (us)，防边界抖动
  };

  struct Audit
  {
    Count ticks_total = 0;
    Count ticks_cold_off = 0;
    Count ticks_starting_cold = 0;
    Count ticks_starting_warm = 0;
    Count ticks_warm_on = 0;
    Count ticks_warm_off = 0;

    Count rising_edges = 0;
    Count falling_edges = 0;
    Count cold_rising_edges = 0;
    Count warm_rising_edges = 0;
    Count completed_cold = 0;
    Count completed_warm = 0;
    Count aborted_cold = 0;
    Count aborted_warm = 0;

    Count lockout_entries = 0;
    Count ticks_locked_out = 0;
    Count remaining_increased = 0;
    Count deadline_identity_errors = 0;

    // 停火时长直方图 (ms): [0,10) [10,20) [20,40) [40,80) [80,110) [110,120) [120,130) [130,160) [160,240) [240,+inf)
    std::array<Count, 10> idle_histogram{};

    Count state_partition_sum() const
    {
      return ticks_cold_off + ticks_starting_cold + ticks_starting_warm + ticks_warm_on +
             ticks_warm_off;
    }
  };

  FireLatencySupervisor() = default;
  explicit FireLatencySupervisor(const Config & cfg) : cfg_(cfg) {}

  void set_config(const Config & cfg) { cfg_ = cfg; }
  const Config & config() const { return cfg_; }
  bool enabled() const { return cfg_.cold_delay_us >= 0; }

  Mode mode() const { return mode_; }
  bool command() const { return command_; }
  TimeUs latched_delay_us() const { return latched_delay_us_; }
  const Audit & audit() const { return audit_; }

  void reset(TimeUs now_us = 0, bool assume_cold = true)
  {
    initialized_ = (now_us > 0);
    last_time_us_ = now_us;
    command_ = false;
    activation_us_ = 0;
    latched_delay_us_ = 0;
    started_cold_ = false;
    prev_remaining_us_ = 0;
    has_prev_remaining_ = false;
    abort_lock_until_us_ = 0;
    audit_ = {};
    if (assume_cold) {
      mode_ = Mode::COLD;
      off_since_us_ = now_us - std::max<TimeUs>(0, cfg_.idle_thresh_us);
    } else {
      mode_ = Mode::WARM;
      off_since_us_ = now_us;
    }
  }

  // 语义 1：已发起起步的剩余倒计时 (us)。仅在 STARTING 阶段非零，严格满足 t + rem == t_act。
  TimeUs startup_remaining_us(TimeUs now_us) const
  {
    if (!enabled() || mode_ != Mode::STARTING) return 0;
    return std::max<TimeUs>(0, activation_us_ - now_us);
  }

  // 语义 2：若此刻发起一次新的上升沿，将选择的标称启动延迟 (us)。
  TimeUs edge_delay_us(TimeUs now_us) const
  {
    if (!enabled()) return std::max<TimeUs>(0, cfg_.warm_delay_us);
    if (!initialized_) return std::max<TimeUs>(0, cfg_.cold_delay_us);
    const TimeUs idle = std::max<TimeUs>(0, now_us - off_since_us_);
    return (idle >= cfg_.idle_thresh_us) ? std::max<TimeUs>(0, cfg_.cold_delay_us)
                                         : std::max<TimeUs>(0, cfg_.warm_delay_us);
  }

  // 兼容前瞻入口：STARTING 阶段严格返回剩余倒计时；其余阶段返回稳态/新上升沿延迟。
  TimeUs eval_delay_us(TimeUs now_us) const
  {
    if (!enabled()) return std::max<TimeUs>(0, cfg_.warm_delay_us);
    if (mode_ == Mode::STARTING) return startup_remaining_us(now_us);
    if (mode_ == Mode::WARM && command_) return std::max<TimeUs>(0, cfg_.warm_delay_us);
    return edge_delay_us(now_us);
  }

  double eval_delay_s(TimeUs now_us) const { return static_cast<double>(eval_delay_us(now_us)) * 1e-6; }

  bool is_locked_out(TimeUs now_us) const
  {
    return enabled() && !command_ && now_us < abort_lock_until_us_;
  }

  // 用本周期实际下发的开火布尔量更新自动机状态与只读审计计数。
  void commit_output(TimeUs now_us, bool fire_cmd, bool inhibit = false, bool log_periodic = false)
  {
    if (!enabled()) {
      command_ = fire_cmd && !inhibit;
      return;
    }

    if (!initialized_ || now_us < last_time_us_) {
      initialized_ = true;
      last_time_us_ = now_us;
      command_ = false;
      mode_ = Mode::COLD;
      off_since_us_ = now_us - std::max<TimeUs>(0, cfg_.idle_thresh_us);
      activation_us_ = 0;
      latched_delay_us_ = 0;
      started_cold_ = false;
      prev_remaining_us_ = 0;
      has_prev_remaining_ = false;
      abort_lock_until_us_ = 0;
    } else {
      last_time_us_ = now_us;
    }

    const bool locked_now = is_locked_out(now_us);
    if (locked_now) ++audit_.ticks_locked_out;

    const bool apply_fire = fire_cmd && !inhibit && !locked_now;

    if (apply_fire) {
      if (!command_) {
        // 上升沿 0->1：先读停火时长分类并记录直方图，再锁存绝对激活时刻 t_act
        const TimeUs idle = std::max<TimeUs>(0, now_us - off_since_us_);
        record_idle_bin(idle);
        const bool is_cold = (idle >= cfg_.idle_thresh_us);
        ++audit_.rising_edges;
        if (is_cold) {
          ++audit_.cold_rising_edges;
        } else {
          ++audit_.warm_rising_edges;
        }
        started_cold_ = is_cold;
        latched_delay_us_ = is_cold ? std::max<TimeUs>(0, cfg_.cold_delay_us)
                                    : std::max<TimeUs>(0, cfg_.warm_delay_us);
        activation_us_ = now_us + latched_delay_us_;
        prev_remaining_us_ = latched_delay_us_;
        has_prev_remaining_ = (latched_delay_us_ > 0);
        mode_ = (latched_delay_us_ > 0) ? Mode::STARTING : Mode::WARM;
        command_ = true;
      } else if (mode_ == Mode::STARTING) {
        if (now_us >= activation_us_) {
          if (started_cold_) {
            ++audit_.completed_cold;
          } else {
            ++audit_.completed_warm;
          }
          mode_ = Mode::WARM;
          activation_us_ = 0;
          latched_delay_us_ = 0;
          has_prev_remaining_ = false;
        } else {
          const TimeUs rem = activation_us_ - now_us;
          if (has_prev_remaining_ && rem > prev_remaining_us_) ++audit_.remaining_increased;
          if (now_us + rem != activation_us_) ++audit_.deadline_identity_errors;
          prev_remaining_us_ = rem;
          has_prev_remaining_ = true;
        }
      }
    } else {
      // apply_fire == false
      if (command_) {
        // 真实下降沿 1->0
        ++audit_.falling_edges;
        const bool aborted_start = (mode_ == Mode::STARTING && now_us < activation_us_);
        if (aborted_start) {
          if (started_cold_) {
            ++audit_.aborted_cold;
          } else {
            ++audit_.aborted_warm;
          }
        }
        command_ = false;
        off_since_us_ = now_us;
        activation_us_ = 0;
        latched_delay_us_ = 0;
        has_prev_remaining_ = false;
        // 中止后按物理空闲历史先进入 WARM/OFF，停满 idle_thresh_us 后才回 COLD
        mode_ = (cfg_.idle_thresh_us <= 0) ? Mode::COLD : Mode::WARM;
        // 仅在冷启动中止时启用驻留锁防起转抖动；热态短中止不锁，避免连续换板边缘误损失开火占空比
        if (aborted_start && started_cold_ && !inhibit && cfg_.abort_lock_us > 0) {
          abort_lock_until_us_ = now_us + cfg_.abort_lock_us;
          ++audit_.lockout_entries;
        }
      } else {
        const TimeUs idle = std::max<TimeUs>(0, now_us - off_since_us_);
        if (idle >= cfg_.idle_thresh_us) mode_ = Mode::COLD;
      }
    }

    // 互斥五态计数：满足 ticks_total == state_partition_sum()
    ++audit_.ticks_total;
    if (mode_ == Mode::STARTING) {
      if (started_cold_) {
        ++audit_.ticks_starting_cold;
      } else {
        ++audit_.ticks_starting_warm;
      }
    } else if (command_) {
      ++audit_.ticks_warm_on;
    } else if (mode_ == Mode::COLD) {
      ++audit_.ticks_cold_off;
    } else {
      ++audit_.ticks_warm_off;
    }

    if (log_periodic && (audit_.ticks_total % 200 == 0)) {
      tools::logger()->info(
        "[LatencySupAudit] ticks={} rise={}(cold={},warm={}) fall={} "
        "done=({},{}) abort=({},{}) lock_entries={} lock_ticks={} "
        "err=(rem_inc={},id={})",
        audit_.ticks_total, audit_.rising_edges, audit_.cold_rising_edges, audit_.warm_rising_edges,
        audit_.falling_edges, audit_.completed_cold, audit_.completed_warm, audit_.aborted_cold,
        audit_.aborted_warm, audit_.lockout_entries, audit_.ticks_locked_out,
        audit_.remaining_increased, audit_.deadline_identity_errors);
    }
  }

private:
  void record_idle_bin(TimeUs idle_us)
  {
    const TimeUs ms = idle_us / 1000;
    std::size_t bin = 9;
    if (ms < 10) bin = 0;
    else if (ms < 20) bin = 1;
    else if (ms < 40) bin = 2;
    else if (ms < 80) bin = 3;
    else if (ms < 110) bin = 4;
    else if (ms < 120) bin = 5;
    else if (ms < 130) bin = 6;
    else if (ms < 160) bin = 7;
    else if (ms < 240) bin = 8;
    ++audit_.idle_histogram[bin];
  }

  Config cfg_{};
  Mode mode_ = Mode::COLD;
  bool initialized_ = false;
  bool command_ = false;
  bool started_cold_ = false;
  bool has_prev_remaining_ = false;
  TimeUs last_time_us_ = 0;
  TimeUs off_since_us_ = 0;
  TimeUs activation_us_ = 0;
  TimeUs latched_delay_us_ = 0;
  TimeUs prev_remaining_us_ = 0;
  TimeUs abort_lock_until_us_ = 0;
  Audit audit_{};
};

}  // namespace auto_aim

#endif  // AUTO_AIM__FIRE_LATENCY_SUPERVISOR_HPP
