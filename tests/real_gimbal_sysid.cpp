// 实车云台端到端传递函数与惯量极限辨识采样工具。
// 支持串口 (io::Gimbal) 与 CAN (io::CBoard) 双通道，不依赖相机 SDK，可在 NUC / Orin NX / 本地 PC 直接编译。
// 安全特性：
//   1. 强制输入并校验 Yaw/Pitch 机械限位角度，自动预留安全余量并硬 clamp 所有输出指令；
//   2. 永不开火 (fire=false)；
//   3. 串口模式下默认等待遥控器进入 AUTO_AIM 才开始激励，中途退出 AUTO_AIM 或按 Ctrl+C 立即释放云台控制；
//   4. 扫频首尾加平滑窗，避免机械冲击。

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "io/cboard.hpp"
#include "io/command.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace
{

constexpr double DEG2RAD = M_PI / 180.0;
constexpr double RAD2DEG = 180.0 / M_PI;

// 对数扫频正弦及其解析一阶/二阶导数（给电控串级前馈下发一致的 pos / vel / acc）
void log_chirp_pva(
  double t, double T, double f0, double f1, double & p, double & v, double & a)
{
  const double k = std::log(f1 / f0) / T;
  const double w = 2.0 * M_PI * f0 * std::exp(k * t);  // 瞬时角频率 rad/s
  const double dw = k * w;
  const double phase = (w - 2.0 * M_PI * f0) / k;
  const double s = std::sin(phase);
  const double c = std::cos(phase);
  p = s;
  v = w * c;
  a = dw * c - w * w * s;
}

// 首尾各 fade_s 秒余弦缓启停窗及其一阶导数
void taper_window_pv(double t, double T, double & w, double & dw, double fade_s = 0.25)
{
  if (t < fade_s) {
    w = 0.5 * (1.0 - std::cos(M_PI * t / fade_s));
    dw = 0.5 * (M_PI / fade_s) * std::sin(M_PI * t / fade_s);
  } else if (t > T - fade_s) {
    const double u = T - t;
    w = 0.5 * (1.0 - std::cos(M_PI * u / fade_s));
    dw = -0.5 * (M_PI / fade_s) * std::sin(M_PI * u / fade_s);
  } else {
    w = 1.0;
    dw = 0.0;
  }
}

// 7 级反码重复 PRBS 序列（多项式 x^7 + x^6 + 1）：
// 127 拍 m 序列 + 127 拍取反 = 254 拍完整周期，严格零直流、云台不向限位漂移。
struct InvertedRepeatPrbs7
{
  static constexpr int HALF_PERIOD = 127;
  static constexpr int PERIOD = 254;
  std::array<double, PERIOD> chips{};

  InvertedRepeatPrbs7()
  {
    uint8_t lfsr = 0x7F;
    for (int i = 0; i < HALF_PERIOD; ++i) {
      const uint8_t bit = ((lfsr >> 6) ^ (lfsr >> 5)) & 1U;
      chips[i] = (lfsr & 1U) ? 1.0 : -1.0;
      chips[i + HALF_PERIOD] = -chips[i];
      lfsr = static_cast<uint8_t>(((lfsr << 1) | bit) & 0x7FU);
      if (lfsr == 0) lfsr = 0x7F;
    }
  }

  // 在给定局部时间 u (s) 计算平滑整形 PRBS 及其解析一/二阶导数：
  // - 每拍 chip_s 秒（默认 40 ms），跳变沿做 edge_s（15 ms）余弦平滑过渡避免位置环阶跃冲击；
  // - 首尾各 ramp_chips 拍线性斜坡缓启停。
  void eval(
    double u, int total_chips, double chip_s, double edge_s, int ramp_chips, double & p,
    double & v, double & a) const
  {
    if (u < 0.0 || total_chips <= 0) {
      p = v = a = 0.0;
      return;
    }
    const int idx = std::min(total_chips - 1, static_cast<int>(u / chip_s));
    const double local_t = u - idx * chip_s;
    const double cur = chips[idx % PERIOD];
    const double prev = (idx == 0) ? 0.0 : chips[(idx - 1) % PERIOD];

    // 首尾线性缓启停包络
    double env = 1.0;
    if (ramp_chips > 0) {
      if (idx < ramp_chips) {
        env = static_cast<double>(idx + 1) / static_cast<double>(ramp_chips);
      } else if (idx >= total_chips - ramp_chips) {
        env = static_cast<double>(total_chips - idx) / static_cast<double>(ramp_chips);
      }
    }

    if (edge_s > 1e-4 && local_t < edge_s && cur != prev) {
      const double phase = M_PI * local_t / edge_s;
      const double s = 0.5 * (1.0 - std::cos(phase));
      const double ds = 0.5 * (M_PI / edge_s) * std::sin(phase);
      const double d2s = 0.5 * (M_PI / edge_s) * (M_PI / edge_s) * std::cos(phase);
      const double diff = cur - prev;
      p = env * (prev + diff * s);
      v = env * (diff * ds);
      a = env * (diff * d2s);
    } else {
      p = env * cur;
      v = 0.0;
      a = 0.0;
    }
  }
};

}  // namespace

int main(int argc, char * argv[])
{
  const std::string keys =
    "{help h usage ?   |                        | 输出命令行参数说明}"
    "{bus b            | gimbal                 | 通信通道：gimbal (串口) 或 cboard (CAN)}"
    "{mode m           | full                   | 激励模式：full (阶跃+扫频+PRBS)、prbs (仅零直流PRBS)、chirp (旧版阶跃+扫频)}"
    "{axis             | both                   | 激励轴：both / yaw / pitch}"
    "{yaw-min          | -30.0                  | Yaw 机械/安全下限 (deg，360°云台可设 -180)}"
    "{yaw-max          | 30.0                   | Yaw 机械/安全上限 (deg，360°云台可设 180)}"
    "{pitch-min        | -15.0                  | Pitch 机械/安全下限 (deg，必填安全值)}"
    "{pitch-max        | 15.0                   | Pitch 机械/安全上限 (deg，必填安全值)}"
    "{margin           | 2.0                    | 距上下限额外保留的安全余量 (deg)}"
    "{yaw-amp          | 12.0                   | 期望 Yaw 阶跃/扫频幅值 (deg，自动按限位裁剪)}"
    "{pitch-amp        | 6.0                    | 期望 Pitch 阶跃/扫频幅值 (deg，自动按限位裁剪)}"
    "{prbs-yaw-amp     | 4.0                    | Yaw PRBS 激励幅值 (deg，零直流微幅宽带激励)}"
    "{prbs-pitch-amp   | 2.5                    | Pitch PRBS 激励幅值 (deg，零直流微幅宽带激励)}"
    "{prbs-periods     | 2                      | 每轴 PRBS 完整周期数 (1 周期=254拍=10.16s，推荐 2)}"
    "{prbs-chip-ms     | 40.0                   | PRBS 单拍时长 (ms，默认 40ms 覆盖 0.4~8Hz)}"
    "{rate r           | 100.0                  | 采样与控制频率 (Hz)}"
    "{f-max            | 8.0                    | Yaw 扫频最高频率 (Hz)}"
    "{with-ff          | true                   | 激励时同步下发解析速度/加速度前馈给电控}"
    "{skip-mode-wait   | false                  | 跳过等待遥控器切入 AUTO_AIM（仅台架测试用）}"
    "{out o            | gimbal_sysid_real.csv  | 输出 CSV 路径}"
    "{@config-path     | configs/standard3.yaml | yaml 配置文件路径}";

  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }

  const auto config_path = cli.get<std::string>(0);
  const auto bus = cli.get<std::string>("bus");
  const auto mode = cli.get<std::string>("mode");
  const auto axis = cli.get<std::string>("axis");
  const auto out_path = cli.get<std::string>("out");
  const double margin_deg = std::max(0.5, cli.get<double>("margin"));
  const double yaw_min_deg = cli.get<double>("yaw-min");
  const double yaw_max_deg = cli.get<double>("yaw-max");
  const double pitch_min_deg = cli.get<double>("pitch-min");
  const double pitch_max_deg = cli.get<double>("pitch-max");
  const double rate_hz = std::clamp(cli.get<double>("rate"), 20.0, 500.0);
  const double f_max = std::clamp(cli.get<double>("f-max"), 2.0, 15.0);
  const int prbs_periods = std::clamp(cli.get<int>("prbs-periods"), 1, 4);
  const double prbs_chip_s = std::clamp(cli.get<double>("prbs-chip-ms"), 20.0, 100.0) * 1e-3;
  const bool with_ff = cli.get<bool>("with-ff");
  const bool skip_mode_wait = cli.get<bool>("skip-mode-wait");

  if (bus != "gimbal" && bus != "cboard") {
    tools::logger()->error("[RealSysID] 不支持的 --bus={}，仅支持 gimbal 或 cboard", bus);
    return 1;
  }
  if (mode != "full" && mode != "prbs" && mode != "chirp") {
    tools::logger()->error("[RealSysID] 不支持的 --mode={}，仅支持 full / prbs / chirp", mode);
    return 1;
  }
  if (axis != "both" && axis != "yaw" && axis != "pitch") {
    tools::logger()->error("[RealSysID] 不支持的 --axis={}，仅支持 both / yaw / pitch", axis);
    return 1;
  }

  // 安全限位合法性校验
  const double safe_yaw_min = (yaw_min_deg + margin_deg) * DEG2RAD;
  const double safe_yaw_max = (yaw_max_deg - margin_deg) * DEG2RAD;
  const double safe_pitch_min = (pitch_min_deg + margin_deg) * DEG2RAD;
  const double safe_pitch_max = (pitch_max_deg - margin_deg) * DEG2RAD;

  if (safe_yaw_max <= safe_yaw_min + 2.0 * DEG2RAD) {
    tools::logger()->error(
      "[RealSysID] Yaw 限位过窄: [{:.1f}°, {:.1f}°] 扣除余量 {:.1f}° 后不足以激励",
      yaw_min_deg, yaw_max_deg, margin_deg);
    return 1;
  }
  if (safe_pitch_max <= safe_pitch_min + 2.0 * DEG2RAD) {
    tools::logger()->error(
      "[RealSysID] Pitch 限位过窄: [{:.1f}°, {:.1f}°] 扣除余量 {:.1f}° 后不足以激励",
      pitch_min_deg, pitch_max_deg, margin_deg);
    return 1;
  }

  const bool yaw_unlimited = (yaw_max_deg - yaw_min_deg >= 350.0);
  const double yaw_amp = std::min(
    std::abs(cli.get<double>("yaw-amp")) * DEG2RAD, 0.45 * (safe_yaw_max - safe_yaw_min));
  const double pitch_amp = std::min(
    std::abs(cli.get<double>("pitch-amp")) * DEG2RAD, 0.45 * (safe_pitch_max - safe_pitch_min));
  const double prbs_yaw_amp = std::min(
    std::abs(cli.get<double>("prbs-yaw-amp")) * DEG2RAD, 0.35 * (safe_yaw_max - safe_yaw_min));
  const double prbs_pitch_amp = std::min(
    std::abs(cli.get<double>("prbs-pitch-amp")) * DEG2RAD,
    0.35 * (safe_pitch_max - safe_pitch_min));

  std::ofstream csv(out_path, std::ios::out | std::ios::trunc);
  if (!csv.is_open()) {
    tools::logger()->error("[RealSysID] 无法打开输出 CSV: {}", out_path);
    return 1;
  }
  csv << "t_sim_s,t_wall_s,phase,cmd_yaw_rad,muzzle_yaw_rad,cmd_pitch_rad,muzzle_pitch_rad,"
         "cmd_yaw_vel,cmd_yaw_acc,cmd_pitch_vel,cmd_pitch_acc,"
         "yaw_vel_meas,pitch_vel_meas,bullet_speed,yaw_clamped,pitch_clamped,"
         "chassis_yaw_rad,chassis_wz_radps,chassis_pitch_rad,chassis_pitch_rate_radps\n";

  tools::Exiter exiter;
  std::unique_ptr<io::Gimbal> gimbal;
  std::unique_ptr<io::CBoard> cboard;

  if (bus == "gimbal") {
    gimbal = std::make_unique<io::Gimbal>(config_path);
  } else {
    cboard = std::make_unique<io::CBoard>(config_path);
  }

  double ch_yaw = std::numeric_limits<double>::quiet_NaN();
  double ch_wz = std::numeric_limits<double>::quiet_NaN();
  double ch_pitch = std::numeric_limits<double>::quiet_NaN();
  double ch_pr = std::numeric_limits<double>::quiet_NaN();

  auto read_state = [&](double & yaw, double & pitch, double & yv, double & pv, double & bs) {
    if (gimbal) {
      auto st = gimbal->state();
      yaw = st.yaw;
      pitch = st.pitch;
      yv = st.yaw_vel;
      pv = st.pitch_vel;
      bs = st.bullet_speed;
      ch_yaw = st.chassis_yaw;
      ch_wz = st.chassis_wz;
      ch_pitch = st.chassis_pitch;
      ch_pr = st.chassis_pitch_rate;
    } else {
      auto q = cboard->imu_at(std::chrono::steady_clock::now());
      auto ypr = tools::eulers(q, 2, 1, 0);
      yaw = ypr[0];
      pitch = ypr[1];
      yv = 0.0;
      pv = 0.0;
      bs = cboard->bullet_speed;
      ch_yaw = std::numeric_limits<double>::quiet_NaN();
      ch_wz = std::numeric_limits<double>::quiet_NaN();
      ch_pitch = std::numeric_limits<double>::quiet_NaN();
      ch_pr = std::numeric_limits<double>::quiet_NaN();
    }
  };

  auto send_cmd = [&](
                    bool control, double yaw, double yv, double ya, double pitch, double pv,
                    double pa) {
    if (gimbal) {
      gimbal->send(
        control, false, static_cast<float>(yaw), static_cast<float>(yv), static_cast<float>(ya),
        static_cast<float>(pitch), static_cast<float>(pv), static_cast<float>(pa));
    } else {
      io::Command cmd{control, false, yaw, pitch};
      cboard->send(cmd);
    }
  };

  // 等待串口/CAN 就绪与遥控器切入 AUTO_AIM（防止未就绪时突然甩头）
  if (gimbal && !skip_mode_wait) {
    tools::logger()->info("[RealSysID] 请将遥控器切入 AUTO_AIM 模式以开始辨识（Ctrl+C 随时急停）...");
    while (!exiter.exit() && gimbal->mode() != io::GimbalMode::AUTO_AIM) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (exiter.exit()) return 0;
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  double cur_yaw = 0, cur_pitch = 0, cur_yv = 0, cur_pv = 0, cur_bs = 0;
  read_state(cur_yaw, cur_pitch, cur_yv, cur_pv, cur_bs);

  // 360° 无限位云台围绕当前朝向摆动；有限位云台以安全限位中点为中心
  const double yaw0 = yaw_unlimited ? cur_yaw : 0.5 * (safe_yaw_min + safe_yaw_max);
  const double pitch0 = 0.5 * (safe_pitch_min + safe_pitch_max);

  // 构建分段激励时间表（支持 full / prbs / chirp 与 both / yaw / pitch）
  struct PhaseSeg
  {
    const char * name;
    double t_start;
    double duration;
  };
  const InvertedRepeatPrbs7 prbs;
  const int prbs_total_chips = prbs_periods * InvertedRepeatPrbs7::PERIOD;
  const double prbs_dur_s = prbs_total_chips * prbs_chip_s;
  const double prbs_edge_s = std::min(0.015, 0.375 * prbs_chip_s);
  constexpr int PRBS_RAMP_CHIPS = 10;

  std::vector<PhaseSeg> schedule;
  double cursor = 0.0;
  auto add_seg = [&](const char * name, double dur) {
    schedule.push_back({name, cursor, dur});
    cursor += dur;
  };

  const bool do_yaw = (axis == "both" || axis == "yaw");
  const bool do_pitch = (axis == "both" || axis == "pitch");
  const bool do_chirp = (mode == "full" || mode == "chirp");
  const bool do_prbs = (mode == "full" || mode == "prbs");

  add_seg("hold", 1.0);
  if (do_yaw) {
    if (do_chirp) {
      add_seg("yaw_step_pos", 1.0);
      add_seg("yaw_step_neg", 1.0);
      add_seg("yaw_step_zero", 1.0);
      add_seg("yaw_chirp", 8.0);
    }
    if (do_prbs) {
      add_seg("yaw_prbs", prbs_dur_s);
      add_seg("yaw_prbs_zero", 0.5);
    }
  }
  if (do_pitch) {
    if (do_chirp) {
      add_seg("pitch_step_up", 1.0);
      add_seg("pitch_step_down", 1.0);
      add_seg("pitch_step_zero", 1.0);
      add_seg("pitch_chirp", 6.0);
    }
    if (do_prbs) {
      add_seg("pitch_prbs", prbs_dur_s);
      add_seg("pitch_prbs_zero", 0.5);
    }
  }
  add_seg("return_zero", 1.0);
  const double total_duration = cursor;

  tools::logger()->info(
    "[RealSysID] 参数确认 | bus={} | mode={} | axis={} | rate={:.0f}Hz | 总时长={:.1f}s | "
    "yaw限位=[{:.1f}°, {:.1f}°] 中心={:.1f}° 扫频幅值={:.1f}° PRBS幅值={:.1f}° | "
    "pitch限位=[{:.1f}°, {:.1f}°] 中心={:.1f}° 扫频幅值={:.1f}° PRBS幅值={:.1f}° | 输出={}",
    bus, mode, axis, rate_hz, total_duration, yaw_min_deg, yaw_max_deg, yaw0 * RAD2DEG,
    yaw_amp * RAD2DEG, prbs_yaw_amp * RAD2DEG, pitch_min_deg, pitch_max_deg, pitch0 * RAD2DEG,
    pitch_amp * RAD2DEG, prbs_pitch_amp * RAD2DEG, out_path);

  const auto dt_us = std::chrono::microseconds(static_cast<int64_t>(1e6 / rate_hz));
  const auto wall_t0 = std::chrono::steady_clock::now();
  auto next_tick = wall_t0;

  int frames = 0;

  while (!exiter.exit()) {
    if (gimbal && !skip_mode_wait && gimbal->mode() != io::GimbalMode::AUTO_AIM) {
      tools::logger()->warn("[RealSysID] 检测到退出 AUTO_AIM，立即中止并释放云台！");
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    const double t = tools::delta_time(now, wall_t0);
    if (t > total_duration) break;

    read_state(cur_yaw, cur_pitch, cur_yv, cur_pv, cur_bs);
    const double rel_yaw = tools::limit_rad(cur_yaw - yaw0);
    const double rel_pitch = cur_pitch - pitch0;

    double dyaw = 0.0, dyaw_vel = 0.0, dyaw_acc = 0.0;
    double dpitch = 0.0, dpitch_vel = 0.0, dpitch_acc = 0.0;
    const char * phase = "return_zero";
    double u = 0.0;
    double seg_dur = 1.0;

    for (const auto & seg : schedule) {
      if (t >= seg.t_start && t < seg.t_start + seg.duration) {
        phase = seg.name;
        u = t - seg.t_start;
        seg_dur = seg.duration;
        break;
      }
    }

    const std::string phase_str(phase);
    if (phase_str == "yaw_step_pos") {
      dyaw = yaw_amp;
    } else if (phase_str == "yaw_step_neg") {
      dyaw = -yaw_amp;
    } else if (phase_str == "yaw_chirp") {
      double cp, cv, ca, w, dw;
      log_chirp_pva(u, seg_dur, 0.5, f_max, cp, cv, ca);
      taper_window_pv(u, seg_dur, w, dw);
      dyaw = yaw_amp * w * cp;
      if (with_ff) {
        dyaw_vel = yaw_amp * (dw * cp + w * cv);
        dyaw_acc = yaw_amp * (2.0 * dw * cv + w * ca);
      }
    } else if (phase_str == "yaw_prbs") {
      double pp, pv, pa;
      prbs.eval(u, prbs_total_chips, prbs_chip_s, prbs_edge_s, PRBS_RAMP_CHIPS, pp, pv, pa);
      dyaw = prbs_yaw_amp * pp;
      if (with_ff) {
        dyaw_vel = prbs_yaw_amp * pv;
        dyaw_acc = prbs_yaw_amp * pa;
      }
    } else if (phase_str == "pitch_step_up") {
      dpitch = -pitch_amp;
    } else if (phase_str == "pitch_step_down") {
      dpitch = pitch_amp;
    } else if (phase_str == "pitch_chirp") {
      const double fp_max = std::min(f_max, 6.0);
      double cp, cv, ca, w, dw;
      log_chirp_pva(u, seg_dur, 0.5, fp_max, cp, cv, ca);
      taper_window_pv(u, seg_dur, w, dw);
      dpitch = pitch_amp * w * cp;
      if (with_ff) {
        dpitch_vel = pitch_amp * (dw * cp + w * cv);
        dpitch_acc = pitch_amp * (2.0 * dw * cv + w * ca);
      }
    } else if (phase_str == "pitch_prbs") {
      double pp, pv, pa;
      prbs.eval(u, prbs_total_chips, prbs_chip_s, prbs_edge_s, PRBS_RAMP_CHIPS, pp, pv, pa);
      dpitch = prbs_pitch_amp * pp;
      if (with_ff) {
        dpitch_vel = prbs_pitch_amp * pv;
        dpitch_acc = prbs_pitch_amp * pa;
      }
    }

    // 硬限位保护（双重保险）：若触及限位则前馈归零并记录饱和标志
    int yaw_clamped = 0;
    int pitch_clamped = 0;
    double target_yaw = tools::limit_rad(yaw0 + dyaw);
    if (!yaw_unlimited) {
      const double clamped_y = std::clamp(target_yaw, safe_yaw_min, safe_yaw_max);
      if (clamped_y != target_yaw) {
        dyaw_vel = 0.0;
        dyaw_acc = 0.0;
        yaw_clamped = 1;
      }
      target_yaw = clamped_y;
      dyaw = tools::limit_rad(target_yaw - yaw0);
    }
    const double raw_pitch = pitch0 + dpitch;
    const double target_pitch = std::clamp(raw_pitch, safe_pitch_min, safe_pitch_max);
    if (target_pitch != raw_pitch) {
      dpitch_vel = 0.0;
      dpitch_acc = 0.0;
      pitch_clamped = 1;
    }
    dpitch = target_pitch - pitch0;

    send_cmd(true, target_yaw, dyaw_vel, dyaw_acc, target_pitch, dpitch_vel, dpitch_acc);

    csv << std::fixed << std::setprecision(6) << t << ',' << t << ',' << phase << ',' << dyaw
        << ',' << rel_yaw << ',' << dpitch << ',' << rel_pitch << ',' << dyaw_vel << ','
        << dyaw_acc << ',' << dpitch_vel << ',' << dpitch_acc << ',' << cur_yv << ',' << cur_pv
        << ',' << cur_bs << ',' << yaw_clamped << ',' << pitch_clamped << ',' << ch_yaw << ','
        << ch_wz << ',' << ch_pitch << ',' << ch_pr << '\n';
    frames++;

    next_tick += dt_us;
    const auto after = std::chrono::steady_clock::now();
    if (next_tick > after) {
      std::this_thread::sleep_until(next_tick);
    } else {
      next_tick = after;
    }
  }

  // 安全退出：释放云台控制，永不开火
  send_cmd(false, yaw0, 0.0, 0.0, pitch0, 0.0, 0.0);
  csv.flush();
  tools::logger()->info("[RealSysID] 辨识采样结束，共 {} 帧，已写入 {}", frames, out_path);
  return 0;
}
