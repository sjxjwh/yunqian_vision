// 端到端云台传递函数辨识采样工具（仿真共享内存通道）。
// 向云台注入安全幅值的阶跃 + 对数扫频（Chirp）指令，记录 (t, cmd_yaw, muzzle_yaw, cmd_pitch, muzzle_pitch)
// 到 CSV，配合 tools/fit_gimbal_tf.py 拟合纯延迟与一/二阶传递函数。
// 注意：与 sim_standard 共享同一块共享内存，运行前需先停止 sim_standard。

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "io/sim/sim_io.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace
{

constexpr double DEG2RAD = M_PI / 180.0;

// 对数扫频正弦：t in [0, T], 频率从 f0 指数扫到 f1
double log_chirp(double t, double T, double f0, double f1)
{
  const double k = std::log(f1 / f0) / T;
  const double phase = 2.0 * M_PI * f0 * (std::exp(k * t) - 1.0) / k;
  return std::sin(phase);
}

// 7 级反码重复 PRBS（与 real_gimbal_sysid 一致，零直流不漂移）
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

  double eval(double u, int total_chips, double chip_s, double edge_s, int ramp_chips) const
  {
    if (u < 0.0 || total_chips <= 0) return 0.0;
    const int idx = std::min(total_chips - 1, static_cast<int>(u / chip_s));
    const double local_t = u - idx * chip_s;
    const double cur = chips[idx % PERIOD];
    const double prev = (idx == 0) ? 0.0 : chips[(idx - 1) % PERIOD];
    double env = 1.0;
    if (ramp_chips > 0) {
      if (idx < ramp_chips) {
        env = static_cast<double>(idx + 1) / static_cast<double>(ramp_chips);
      } else if (idx >= total_chips - ramp_chips) {
        env = static_cast<double>(total_chips - idx) / static_cast<double>(ramp_chips);
      }
    }
    if (edge_s > 1e-4 && local_t < edge_s && cur != prev) {
      const double s = 0.5 * (1.0 - std::cos(M_PI * local_t / edge_s));
      return env * (prev + (cur - prev) * s);
    }
    return env * cur;
  }
};

}  // namespace

int main(int argc, char * argv[])
{
  const std::string keys =
    "{help h usage ? |                              | 输出命令行参数说明}"
    "{out o          | /tmp/opencode/gimbal_sysid.csv | 输出 CSV 路径}"
    "{mode m         | full                         | 激励模式：full (阶跃+扫频+PRBS)、prbs、chirp}"
    "{yaw-amp        | 8.0                          | Yaw 扫频幅值 (deg)}"
    "{pitch-amp      | 5.0                          | Pitch 扫频幅值 (deg)}"
    "{prbs-yaw-amp   | 4.0                          | Yaw PRBS 幅值 (deg)}"
    "{prbs-pitch-amp | 2.5                          | Pitch PRBS 幅值 (deg)}"
    "{prbs-periods   | 2                            | PRBS 完整周期数 (1 周期=10.16s)}"
    "{@config-path   | configs/sim.yaml             | yaml 配置文件路径}";

  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  const auto config_path = cli.get<std::string>(0);
  const auto out_path = cli.get<std::string>("out");
  const auto mode = cli.get<std::string>("mode");
  const double yaw_amp = cli.get<double>("yaw-amp") * DEG2RAD;
  const double pitch_amp = cli.get<double>("pitch-amp") * DEG2RAD;
  const double prbs_yaw_amp = cli.get<double>("prbs-yaw-amp") * DEG2RAD;
  const double prbs_pitch_amp = cli.get<double>("prbs-pitch-amp") * DEG2RAD;
  const int prbs_periods = std::clamp(cli.get<int>("prbs-periods"), 1, 4);

  std::ofstream csv(out_path, std::ios::out | std::ios::trunc);
  if (!csv.is_open()) {
    std::cerr << "无法打开输出 CSV: " << out_path << "\n";
    return 1;
  }
  csv << "t_sim_s,t_wall_s,phase,cmd_yaw_rad,muzzle_yaw_rad,cmd_pitch_rad,muzzle_pitch_rad\n";

  tools::Exiter exiter;
  io::SimCamera camera(config_path);
  io::SimGimbal gimbal(camera.client(), config_path);

  cv::Mat img;
  std::chrono::steady_clock::time_point ts;

  // 读两帧清掉旧缓存，再记录基准云台角，激励围绕 (yaw0, pitch0) 展开
  camera.read(img, ts);
  camera.read(img, ts);
  if (exiter.exit()) return 0;

  const Eigen::Vector3d ypr0 = tools::eulers(camera.muzzle_quaternion().toRotationMatrix(), 2, 1, 0);
  const double yaw0 = ypr0[0];
  const double pitch0 = std::clamp(ypr0[1], -0.25, 0.25);
  const uint64_t sim_t0_ns = camera.timestamp_ns();
  const auto wall_t0 = std::chrono::steady_clock::now();

  struct PhaseSeg
  {
    const char * name;
    double t_start;
    double duration;
  };
  const InvertedRepeatPrbs7 prbs;
  const int prbs_total_chips = prbs_periods * InvertedRepeatPrbs7::PERIOD;
  constexpr double PRBS_CHIP_S = 0.04;
  constexpr double PRBS_EDGE_S = 0.015;
  constexpr int PRBS_RAMP_CHIPS = 10;
  const double prbs_dur_s = prbs_total_chips * PRBS_CHIP_S;

  std::vector<PhaseSeg> schedule;
  double cursor = 0.0;
  auto add_seg = [&](const char * name, double dur) {
    schedule.push_back({name, cursor, dur});
    cursor += dur;
  };
  const bool do_chirp = (mode == "full" || mode == "chirp");
  const bool do_prbs = (mode == "full" || mode == "prbs");

  add_seg("hold", 0.8);
  if (do_chirp) {
    add_seg("yaw_step_pos", 1.0);
    add_seg("yaw_step_zero", 1.0);
    add_seg("yaw_chirp", 8.0);
  }
  if (do_prbs) {
    add_seg("yaw_prbs", prbs_dur_s);
    add_seg("yaw_prbs_zero", 0.5);
  }
  if (do_chirp) {
    add_seg("pitch_step_up", 1.0);
    add_seg("pitch_step_zero", 1.0);
    add_seg("pitch_chirp", 6.0);
  }
  if (do_prbs) {
    add_seg("pitch_prbs", prbs_dur_s);
    add_seg("pitch_prbs_zero", 0.5);
  }
  const double total_duration = cursor;

  tools::logger()->info(
    "[SysID] 开始端到端云台辨识采样 (mode={}, 总时长={:.1f}s)，基准 yaw={:.1f}° pitch={:.1f}°，输出 {}",
    mode, total_duration, yaw0 * 180.0 / M_PI, pitch0 * 180.0 / M_PI, out_path);

  int frames = 0;

  while (!exiter.exit()) {
    camera.read(img, ts);
    if (exiter.exit()) break;

    const double t_sim = static_cast<double>(camera.timestamp_ns() - sim_t0_ns) * 1e-9;
    const double t_wall = tools::delta_time(std::chrono::steady_clock::now(), wall_t0);
    if (t_sim > total_duration) break;

    const Eigen::Vector3d mz =
      tools::eulers(camera.muzzle_quaternion().toRotationMatrix(), 2, 1, 0);
    const double rel_mz_yaw = tools::limit_rad(mz[0] - yaw0);
    const double rel_mz_pitch = mz[1] - pitch0;

    double dyaw = 0.0;
    double dpitch = 0.0;
    const char * phase = "hold";
    double u = 0.0;
    double seg_dur = 1.0;

    for (const auto & seg : schedule) {
      if (t_sim >= seg.t_start && t_sim < seg.t_start + seg.duration) {
        phase = seg.name;
        u = t_sim - seg.t_start;
        seg_dur = seg.duration;
        break;
      }
    }

    const std::string phase_str(phase);
    if (phase_str == "yaw_step_pos") {
      dyaw = yaw_amp;
    } else if (phase_str == "yaw_chirp") {
      dyaw = yaw_amp * log_chirp(u, seg_dur, 0.5, 8.0);
    } else if (phase_str == "yaw_prbs") {
      dyaw = prbs_yaw_amp * prbs.eval(u, prbs_total_chips, PRBS_CHIP_S, PRBS_EDGE_S, PRBS_RAMP_CHIPS);
    } else if (phase_str == "pitch_step_up") {
      dpitch = -pitch_amp;
    } else if (phase_str == "pitch_chirp") {
      dpitch = pitch_amp * log_chirp(u, seg_dur, 0.5, 6.0);
    } else if (phase_str == "pitch_prbs") {
      dpitch = prbs_pitch_amp * prbs.eval(u, prbs_total_chips, PRBS_CHIP_S, PRBS_EDGE_S, PRBS_RAMP_CHIPS);
    }

    io::Command cmd;
    cmd.control = true;
    cmd.shoot = false;
    cmd.yaw = tools::limit_rad(yaw0 + dyaw);
    cmd.pitch = pitch0 + dpitch;
    gimbal.send(cmd, 2.0, camera.timestamp_ns(), 0.0, 0.0, 0.0, 0.0, Eigen::Vector2d(mz[0], mz[1]));

    csv << std::fixed << std::setprecision(6) << t_sim << ',' << t_wall << ',' << phase << ','
        << dyaw << ',' << rel_mz_yaw << ',' << dpitch << ',' << rel_mz_pitch << '\n';
    frames++;
  }

  // 结束时释放云台控制
  gimbal.send({false, false, 0, 0}, -1.0, camera.timestamp_ns());
  csv.flush();
  tools::logger()->info("[SysID] 采样完成，共 {} 帧，已写入 {}", frames, out_path);
  return 0;
}
