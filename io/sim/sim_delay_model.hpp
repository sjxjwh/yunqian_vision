#ifndef IO__SIM__SIM_DELAY_MODEL_HPP
#define IO__SIM__SIM_DELAY_MODEL_HPP

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <random>
#include <string>

#include "tools/logger.hpp"

namespace io
{

// 可配置的仿真指令下发 / 发弹链路延迟与抖动模型（默认关闭，零回归）。
// 用于复现真机 CAN/USB 通信抖动、拨盘冷热双态（停转后冷启动慢 vs 持续连发快）、
// 拨盘相位均匀分布及偶发重尾尖峰，评估闭环鲁棒性。
// 注意：cmd 延迟作用于云台控制量 (control, yaw, pitch, vel, acc, distance)；
//       fire 延迟独立作用于开火建议边沿 (fire_advice 0<->1)，两者正交解耦便于分项扫描。
struct SimDelayModelConfig
{
  bool enabled = false;

  // --- 指令下发链路延迟（视觉 PC → 下位机云台控制器） ---
  double cmd_delay_ms = 0.0;    // 固定单向延迟 (ms)
  double cmd_jitter_ms = 0.0;   // 高斯抖动标准差 (ms)
  double cmd_spike_prob = 0.0;  // 重尾尖峰概率 [0, 1)
  double cmd_spike_ms = 0.0;    // 尖峰附加延迟 (ms)

  // --- 开火/发弹链路延迟（fire_advice 边沿 → 弹丸出膛） ---
  double fire_delay_ms = 0.0;        // 热态持续连发上升沿 (0->1) 基础延迟 (ms)
  double fire_cold_delay_ms = -1.0;  // 停转后冷启动首弹 (0->1) 基础延迟 (ms)；<0 复用 fire_delay_ms
  double fire_cold_idle_ms = 120.0;  // 停火超过该阈值后判定为冷启动 (ms)
  double fire_stop_delay_ms = -1.0;  // 下降沿 (1->0) 延迟 (ms)；<0 复用 fire_delay_ms
  double fire_jitter_ms = 0.0;       // 边沿高斯抖动标准差 (ms)
  double fire_uniform_ms = 0.0;      // 上升沿均匀相位分布宽度 T_u (ms)，如拨盘齿距 U(0, T_u)
  double fire_spike_prob = 0.0;      // 上升沿重尾尖峰概率 [0, 1)
  double fire_spike_ms = 0.0;        // 上升沿尖峰附加延迟 (ms)

  uint32_t seed = 2027001;

  bool has_cmd_delay() const
  {
    return cmd_delay_ms > 0.0 || cmd_jitter_ms > 0.0 ||
           (cmd_spike_prob > 0.0 && cmd_spike_ms > 0.0);
  }

  bool has_fire_delay() const
  {
    return fire_delay_ms > 0.0 || fire_cold_delay_ms > 0.0 || fire_stop_delay_ms > 0.0 ||
           fire_jitter_ms > 0.0 || fire_uniform_ms > 0.0 ||
           (fire_spike_prob > 0.0 && fire_spike_ms > 0.0);
  }

  // 解析混合分布理论均值与标准差（高斯 + 均匀相位 + 伯努利重尾尖峰）
  double cmd_mean_ms() const
  {
    const double p = std::clamp(cmd_spike_prob, 0.0, 1.0);
    return cmd_delay_ms + p * cmd_spike_ms;
  }

  double cmd_std_ms() const
  {
    const double p = std::clamp(cmd_spike_prob, 0.0, 1.0);
    const double var = cmd_jitter_ms * cmd_jitter_ms + p * (1.0 - p) * cmd_spike_ms * cmd_spike_ms;
    return std::sqrt(std::max(0.0, var));
  }

  double fire_mean_ms() const
  {
    const double p = std::clamp(fire_spike_prob, 0.0, 1.0);
    return fire_delay_ms + 0.5 * fire_uniform_ms + p * fire_spike_ms;
  }

  double fire_std_ms() const
  {
    const double p = std::clamp(fire_spike_prob, 0.0, 1.0);
    const double var = fire_jitter_ms * fire_jitter_ms +
                       (fire_uniform_ms * fire_uniform_ms) / 12.0 +
                       p * (1.0 - p) * fire_spike_ms * fire_spike_ms;
    return std::sqrt(std::max(0.0, var));
  }
};

struct DelayedGimbalCmd
{
  bool control = false;
  double yaw = 0.0;
  double pitch = 0.0;
  double yaw_vel = 0.0;
  double yaw_acc = 0.0;
  double pitch_vel = 0.0;
  double pitch_acc = 0.0;
  double distance_m = 0.0;
};

class SimDelayModel
{
public:
  SimDelayModel() = default;
  explicit SimDelayModel(const SimDelayModelConfig & cfg) : cfg_(cfg), rng_(cfg.seed)
  {
    sanitize_config();
  }

  // 从 YAML (sim_delay_model 段) 加载，并允许环境变量覆盖（便于自动化扫描）。
  static SimDelayModel from_yaml(const std::string & config_path)
  {
    SimDelayModelConfig cfg;
    bool yaml_force_disabled = false;

    if (!config_path.empty()) {
      try {
        const auto root = YAML::LoadFile(config_path);
        const auto node = root["sim_delay_model"];
        if (node && node.IsMap()) {
          if (node["enabled"] && !node["enabled"].as<bool>()) yaml_force_disabled = true;
          if (node["cmd_delay_ms"]) cfg.cmd_delay_ms = node["cmd_delay_ms"].as<double>();
          if (node["cmd_jitter_ms"]) cfg.cmd_jitter_ms = node["cmd_jitter_ms"].as<double>();
          if (node["cmd_spike_prob"]) cfg.cmd_spike_prob = node["cmd_spike_prob"].as<double>();
          if (node["cmd_spike_ms"]) cfg.cmd_spike_ms = node["cmd_spike_ms"].as<double>();
          if (node["fire_delay_ms"]) cfg.fire_delay_ms = node["fire_delay_ms"].as<double>();
          if (node["fire_cold_delay_ms"]) {
            cfg.fire_cold_delay_ms = node["fire_cold_delay_ms"].as<double>();
          }
          if (node["fire_cold_idle_ms"]) {
            cfg.fire_cold_idle_ms = node["fire_cold_idle_ms"].as<double>();
          }
          if (node["fire_stop_delay_ms"]) {
            cfg.fire_stop_delay_ms = node["fire_stop_delay_ms"].as<double>();
          }
          if (node["fire_jitter_ms"]) cfg.fire_jitter_ms = node["fire_jitter_ms"].as<double>();
          if (node["fire_uniform_ms"]) cfg.fire_uniform_ms = node["fire_uniform_ms"].as<double>();
          if (node["fire_spike_prob"]) cfg.fire_spike_prob = node["fire_spike_prob"].as<double>();
          if (node["fire_spike_ms"]) cfg.fire_spike_ms = node["fire_spike_ms"].as<double>();
          if (node["seed"]) cfg.seed = node["seed"].as<uint32_t>();
        }
      } catch (const std::exception & e) {
        tools::logger()->warn("[SimDelayModel] 读取配置失败，保持关闭: {}", e.what());
      }
    }

    bool env_override = false;
    auto apply_env_double = [&env_override](const char * name, double & dst) {
      if (const char * val = std::getenv(name); val && *val) {
        char * end = nullptr;
        const double v = std::strtod(val, &end);
        if (end != val && std::isfinite(v)) {
          dst = v;
          env_override = true;
        }
      }
    };
    apply_env_double("SIM_CMD_DELAY_MS", cfg.cmd_delay_ms);
    apply_env_double("SIM_CMD_JITTER_MS", cfg.cmd_jitter_ms);
    apply_env_double("SIM_CMD_SPIKE_PROB", cfg.cmd_spike_prob);
    apply_env_double("SIM_CMD_SPIKE_MS", cfg.cmd_spike_ms);
    apply_env_double("SIM_FIRE_DELAY_MS", cfg.fire_delay_ms);
    apply_env_double("SIM_FIRE_COLD_DELAY_MS", cfg.fire_cold_delay_ms);
    apply_env_double("SIM_FIRE_COLD_IDLE_MS", cfg.fire_cold_idle_ms);
    apply_env_double("SIM_FIRE_STOP_DELAY_MS", cfg.fire_stop_delay_ms);
    apply_env_double("SIM_FIRE_JITTER_MS", cfg.fire_jitter_ms);
    apply_env_double("SIM_FIRE_UNIFORM_MS", cfg.fire_uniform_ms);
    apply_env_double("SIM_FIRE_SPIKE_PROB", cfg.fire_spike_prob);
    apply_env_double("SIM_FIRE_SPIKE_MS", cfg.fire_spike_ms);
    if (const char * val = std::getenv("SIM_DELAY_SEED"); val && *val) {
      char * end = nullptr;
      const unsigned long s = std::strtoul(val, &end, 10);
      if (end != val) cfg.seed = static_cast<uint32_t>(s);
    }

    if (yaml_force_disabled && !env_override) {
      cfg.enabled = false;
    } else {
      cfg.enabled = cfg.has_cmd_delay() || cfg.has_fire_delay();
    }

    SimDelayModel model(cfg);
    if (model.enabled()) {
      tools::logger()->info(
        "[SimDelayModel] 已启用延迟抖动模型: "
        "cmd(base={:.1f}ms, gauss={:.1f}ms, spike={:.2f}x{:.1f}ms -> mean={:.1f}ms std={:.1f}ms) | "
        "fire(base={:.1f}ms, cold={:.1f}ms@{:.0f}ms, stop={:.1f}ms, gauss={:.1f}ms, unif={:.1f}ms, "
        "spike={:.2f}x{:.1f}ms -> warm_mean={:.1f}ms std={:.1f}ms) seed={}",
        model.cfg_.cmd_delay_ms, model.cfg_.cmd_jitter_ms, model.cfg_.cmd_spike_prob,
        model.cfg_.cmd_spike_ms, model.cfg_.cmd_mean_ms(), model.cfg_.cmd_std_ms(),
        model.cfg_.fire_delay_ms,
        model.cfg_.fire_cold_delay_ms >= 0.0 ? model.cfg_.fire_cold_delay_ms
                                             : model.cfg_.fire_delay_ms,
        model.cfg_.fire_cold_idle_ms,
        model.cfg_.fire_stop_delay_ms >= 0.0 ? model.cfg_.fire_stop_delay_ms
                                             : model.cfg_.fire_delay_ms,
        model.cfg_.fire_jitter_ms, model.cfg_.fire_uniform_ms, model.cfg_.fire_spike_prob,
        model.cfg_.fire_spike_ms, model.cfg_.fire_mean_ms(), model.cfg_.fire_std_ms(),
        model.cfg_.seed);
    }
    return model;
  }

  bool enabled() const { return cfg_.enabled; }
  bool has_cmd_delay() const { return cfg_.enabled && cfg_.has_cmd_delay(); }
  bool has_fire_delay() const { return cfg_.enabled && cfg_.has_fire_delay(); }
  const SimDelayModelConfig & config() const { return cfg_.enabled ? cfg_ : disabled_cfg_; }

  void reset()
  {
    cmd_q_.clear();
    has_active_cmd_ = false;
    active_cmd_ = {};
    last_cmd_deliver_ns_ = 0;

    fire_edge_q_.clear();
    last_raw_shoot_ = false;
    active_shoot_ = false;
    last_fire_deliver_ns_ = 0;
    last_fire_high_ns_ = 0;
    has_ever_fired_ = false;
  }

  // 压入当前时刻的控制指令，并弹出所有已到达指令，返回最新到达值。
  // 若首个指令尚未到达（处于启动延迟期），返回 false。
  bool step_cmd(uint64_t now_ns, const DelayedGimbalCmd & in, DelayedGimbalCmd & out)
  {
    if (!has_cmd_delay()) {
      out = in;
      return true;
    }

    const uint64_t delay_ns = ms_to_ns(sample_cmd_delay_ms());
    uint64_t deliver_ns = now_ns + delay_ns;
    // 严格保持串行链路 FIFO 顺序，防止包乱序超车
    if (deliver_ns < last_cmd_deliver_ns_) deliver_ns = last_cmd_deliver_ns_;
    last_cmd_deliver_ns_ = deliver_ns;
    cmd_q_.push_back({deliver_ns, in});

    while (!cmd_q_.empty() && cmd_q_.front().deliver_ts_ns <= now_ns) {
      active_cmd_ = cmd_q_.front().cmd;
      has_active_cmd_ = true;
      cmd_q_.pop_front();
    }
    if (!has_active_cmd_) return false;
    out = active_cmd_;
    return true;
  }

  // 边沿触发的发弹延迟队列：仅在 raw_shoot 翻转时采样延迟并入队，避免稳态连发产生假抖动。
  // 首次开火或停火时长 >= fire_cold_idle_ms 时，按拨盘冷启动延迟 fire_cold_delay_ms 处理。
  bool step_fire(uint64_t now_ns, bool raw_shoot)
  {
    if (!has_fire_delay()) return raw_shoot;

    if (raw_shoot != last_raw_shoot_) {
      const bool cold_start =
        raw_shoot &&
        (!has_ever_fired_ ||
         (now_ns >= last_fire_high_ns_ &&
          (now_ns - last_fire_high_ns_) >= ms_to_ns(cfg_.fire_cold_idle_ms)));
      const double delay_ms = sample_fire_delay_ms(raw_shoot, cold_start);
      uint64_t deliver_ns = now_ns + ms_to_ns(delay_ms);
      if (deliver_ns < last_fire_deliver_ns_) deliver_ns = last_fire_deliver_ns_;
      last_fire_deliver_ns_ = deliver_ns;
      fire_edge_q_.push_back({deliver_ns, raw_shoot});
      last_raw_shoot_ = raw_shoot;
    }

    if (raw_shoot) {
      has_ever_fired_ = true;
      last_fire_high_ns_ = now_ns;
    }

    while (!fire_edge_q_.empty() && fire_edge_q_.front().deliver_ts_ns <= now_ns) {
      active_shoot_ = fire_edge_q_.front().state;
      fire_edge_q_.pop_front();
    }
    return active_shoot_;
  }

private:
  struct CmdEntry
  {
    uint64_t deliver_ts_ns = 0;
    DelayedGimbalCmd cmd{};
  };

  struct FireEdgeEntry
  {
    uint64_t deliver_ts_ns = 0;
    bool state = false;
  };

  static uint64_t ms_to_ns(double ms)
  {
    if (ms <= 0.0) return 0;
    return static_cast<uint64_t>(std::llround(ms * 1e6));
  }

  void sanitize_config()
  {
    cfg_.cmd_delay_ms = std::max(0.0, cfg_.cmd_delay_ms);
    cfg_.cmd_jitter_ms = std::max(0.0, cfg_.cmd_jitter_ms);
    cfg_.cmd_spike_prob = std::clamp(cfg_.cmd_spike_prob, 0.0, 1.0);
    cfg_.cmd_spike_ms = std::max(0.0, cfg_.cmd_spike_ms);
    cfg_.fire_delay_ms = std::max(0.0, cfg_.fire_delay_ms);
    if (cfg_.fire_cold_delay_ms >= 0.0) {
      cfg_.fire_cold_delay_ms = std::max(0.0, cfg_.fire_cold_delay_ms);
    }
    cfg_.fire_cold_idle_ms = std::max(0.0, cfg_.fire_cold_idle_ms);
    if (cfg_.fire_stop_delay_ms >= 0.0) {
      cfg_.fire_stop_delay_ms = std::max(0.0, cfg_.fire_stop_delay_ms);
    }
    cfg_.fire_jitter_ms = std::max(0.0, cfg_.fire_jitter_ms);
    cfg_.fire_uniform_ms = std::max(0.0, cfg_.fire_uniform_ms);
    cfg_.fire_spike_prob = std::clamp(cfg_.fire_spike_prob, 0.0, 1.0);
    cfg_.fire_spike_ms = std::max(0.0, cfg_.fire_spike_ms);
    cfg_.enabled = cfg_.enabled && (cfg_.has_cmd_delay() || cfg_.has_fire_delay());
  }

  double sample_cmd_delay_ms()
  {
    double d = cfg_.cmd_delay_ms;
    if (cfg_.cmd_jitter_ms > 0.0) {
      std::normal_distribution<double> nd(0.0, cfg_.cmd_jitter_ms);
      d += nd(rng_);
    }
    if (cfg_.cmd_spike_prob > 0.0 && cfg_.cmd_spike_ms > 0.0) {
      std::bernoulli_distribution bd(cfg_.cmd_spike_prob);
      if (bd(rng_)) d += cfg_.cmd_spike_ms;
    }
    return std::max(0.0, d);
  }

  double sample_fire_delay_ms(bool rising_edge, bool cold_start)
  {
    double d = 0.0;
    if (rising_edge) {
      d = (cold_start && cfg_.fire_cold_delay_ms >= 0.0) ? cfg_.fire_cold_delay_ms
                                                         : cfg_.fire_delay_ms;
    } else {
      d = (cfg_.fire_stop_delay_ms >= 0.0) ? cfg_.fire_stop_delay_ms : cfg_.fire_delay_ms;
    }
    if (cfg_.fire_jitter_ms > 0.0) {
      std::normal_distribution<double> nd(0.0, cfg_.fire_jitter_ms);
      d += nd(rng_);
    }
    if (rising_edge && cfg_.fire_uniform_ms > 0.0) {
      std::uniform_real_distribution<double> ud(0.0, cfg_.fire_uniform_ms);
      d += ud(rng_);
    }
    if (rising_edge && cfg_.fire_spike_prob > 0.0 && cfg_.fire_spike_ms > 0.0) {
      std::bernoulli_distribution bd(cfg_.fire_spike_prob);
      if (bd(rng_)) d += cfg_.fire_spike_ms;
    }
    return std::max(0.0, d);
  }

  SimDelayModelConfig cfg_{};
  inline static const SimDelayModelConfig disabled_cfg_{};
  std::mt19937 rng_{2027001};

  std::deque<CmdEntry> cmd_q_;
  bool has_active_cmd_ = false;
  DelayedGimbalCmd active_cmd_{};
  uint64_t last_cmd_deliver_ns_ = 0;

  std::deque<FireEdgeEntry> fire_edge_q_;
  bool last_raw_shoot_ = false;
  bool active_shoot_ = false;
  uint64_t last_fire_deliver_ns_ = 0;
  uint64_t last_fire_high_ns_ = 0;
  bool has_ever_fired_ = false;
};

}  // namespace io

#endif  // IO__SIM__SIM_DELAY_MODEL_HPP
