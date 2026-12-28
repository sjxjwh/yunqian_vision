#ifndef AUTO_AIM__FIRE_LATENCY_SUPERVISOR_HPP
#define AUTO_AIM__FIRE_LATENCY_SUPERVISOR_HPP

#include <algorithm>
#include <cstdint>

namespace auto_aim
{

// 三态混合自动机（COLD / STARTING / WARM）：
// 为“停转后冷启动慢、持续连发快”的执行器提供锁存式前瞻延迟估计，消除冷→热瞬时切换导致的评估时刻倒跳。
// 全部时间采用整数微秒，零堆分配，严格单调。
class FireLatencySupervisor
{
public:
  using TimeUs = std::int64_t;

  enum class Mode : std::uint8_t {
    COLD = 0,
    STARTING = 1,
    WARM = 2
  };

  struct Config
  {
    TimeUs warm_delay_us = 0;      // 热态持续连发延迟 (us)
    TimeUs cold_delay_us = -1;     // 冷启动首弹延迟 (us)；<0 表示关闭双态，退回标量 warm_delay_us
    TimeUs idle_thresh_us = 120000;  // 停火 >= 该阈值后判定为冷态 (us)
    TimeUs abort_lock_us = 20000;    // 启动阶段中止后最小关断驻留时间 (us)，防边界抖动
  };

  FireLatencySupervisor() = default;
  explicit FireLatencySupervisor(const Config & cfg) : cfg_(cfg) {}

  void set_config(const Config & cfg) { cfg_ = cfg; }
  const Config & config() const { return cfg_; }
  bool enabled() const { return cfg_.cold_delay_us >= 0; }

  Mode mode() const { return mode_; }
  bool command() const { return command_; }
  TimeUs latched_delay_us() const { return latched_delay_us_; }

  void reset(TimeUs now_us = 0, bool assume_cold = true)
  {
    initialized_ = (now_us > 0);
    last_time_us_ = now_us;
    command_ = false;
    activation_us_ = 0;
    latched_delay_us_ = 0;
    abort_lock_until_us_ = 0;
    if (assume_cold) {
      mode_ = Mode::COLD;
      off_since_us_ = now_us - std::max<TimeUs>(0, cfg_.idle_thresh_us);
    } else {
      mode_ = Mode::WARM;
      off_since_us_ = now_us;
    }
  }

  // 查询当前时刻应使用的前瞻延迟 (us)：
  // - 未启用双态：恒为 warm_delay_us
  // - STARTING 阶段：严格返回锁存激活时刻的剩余时间 max(0, t_act - now)，绝不重新分类冷/热态
  // - WARM/ON 阶段：返回 warm_delay_us
  // - OFF 阶段：按连续停火时长分类（>= idle_thresh_us -> cold，否则 warm）
  TimeUs eval_delay_us(TimeUs now_us) const
  {
    if (!enabled()) return std::max<TimeUs>(0, cfg_.warm_delay_us);
    if (mode_ == Mode::STARTING) {
      return std::max<TimeUs>(0, activation_us_ - now_us);
    }
    if (mode_ == Mode::WARM && command_) {
      return std::max<TimeUs>(0, cfg_.warm_delay_us);
    }
    if (!initialized_) return std::max<TimeUs>(0, cfg_.cold_delay_us);
    const TimeUs idle = std::max<TimeUs>(0, now_us - off_since_us_);
    return (idle >= cfg_.idle_thresh_us) ? std::max<TimeUs>(0, cfg_.cold_delay_us)
                                         : std::max<TimeUs>(0, cfg_.warm_delay_us);
  }

  double eval_delay_s(TimeUs now_us) const { return static_cast<double>(eval_delay_us(now_us)) * 1e-6; }

  bool is_locked_out(TimeUs now_us) const
  {
    return enabled() && !command_ && now_us < abort_lock_until_us_;
  }

  // 用本周期实际下发的开火布尔量更新自动机状态。
  void commit_output(TimeUs now_us, bool fire_cmd, bool inhibit = false)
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
      abort_lock_until_us_ = 0;
    } else {
      last_time_us_ = now_us;
    }

    const bool apply_fire = fire_cmd && !inhibit && !is_locked_out(now_us);

    if (apply_fire) {
      if (!command_) {
        // 上升沿 0->1：先读停火时长分类，再锁存绝对激活时刻 t_act
        const TimeUs idle = std::max<TimeUs>(0, now_us - off_since_us_);
        const bool is_cold = (idle >= cfg_.idle_thresh_us);
        latched_delay_us_ = is_cold ? std::max<TimeUs>(0, cfg_.cold_delay_us)
                                    : std::max<TimeUs>(0, cfg_.warm_delay_us);
        activation_us_ = now_us + latched_delay_us_;
        mode_ = (latched_delay_us_ > 0) ? Mode::STARTING : Mode::WARM;
        command_ = true;
      } else if (mode_ == Mode::STARTING && now_us >= activation_us_) {
        mode_ = Mode::WARM;
        activation_us_ = 0;
        latched_delay_us_ = 0;
      }
      return;
    }

    // apply_fire == false
    if (command_) {
      // 真实下降沿 1->0
      const bool aborted_start = (mode_ == Mode::STARTING && now_us < activation_us_);
      command_ = false;
      off_since_us_ = now_us;
      activation_us_ = 0;
      latched_delay_us_ = 0;
      // 中止后按物理空闲历史先进入 WARM/OFF，停满 idle_thresh_us 后才回 COLD
      mode_ = (cfg_.idle_thresh_us <= 0) ? Mode::COLD : Mode::WARM;
      if (aborted_start && !inhibit && cfg_.abort_lock_us > 0) {
        abort_lock_until_us_ = now_us + cfg_.abort_lock_us;
      }
    } else {
      const TimeUs idle = std::max<TimeUs>(0, now_us - off_since_us_);
      if (idle >= cfg_.idle_thresh_us) mode_ = Mode::COLD;
    }
  }

private:
  Config cfg_{};
  Mode mode_ = Mode::COLD;
  bool initialized_ = false;
  bool command_ = false;
  TimeUs last_time_us_ = 0;
  TimeUs off_since_us_ = 0;
  TimeUs activation_us_ = 0;
  TimeUs latched_delay_us_ = 0;
  TimeUs abort_lock_until_us_ = 0;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__FIRE_LATENCY_SUPERVISOR_HPP
