#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <deque>
#include <iomanip>
#include <random>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>
#include <opencv2/opencv.hpp>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "io/sim/sim_io.hpp"
#include "tasks/auto_aim/aim_corrector.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/base_motion_estimator.hpp"
#include "tools/gimbal_csv_logger.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/runtime_params.hpp"
#include "tools/sim_metrics.hpp"
#include "tools/web_viewer.hpp"

// 仿真闭环入口。循环与 src/standard.cpp 相同，只把相机和下位机换成仿真共享内存。
// 不链接海康/迈德威视 SDK，也不依赖 ROS2，所以 NUC 与 Orin NX 编的是同一份代码。

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{mode m         |                        | 控制模式：aimer 或 planner（留空按 yaml use_planner）}"
  "{log l          |                        | 可选：导出逐帧评估指标 CSV 路径}"
  "{gimbal-log g   |                        | 可选：导出逐帧当前云台/下发指令 CSV 路径（实机串口符号约定）}"
  "{dump-shots     |                        | 可选：导出每发弹丸特征与 recon/gt 结算对比 CSV 路径}"
  "{fire-hz f      | 20.0                   | 虚拟发弹评估射频 (Hz)，与仿真 cooldown=0.05s 对齐}"
  "{corrector      | false                  | 启用视觉弹道闭环预览（在画面叠加虚拟弹道/ROI/检测配对）}"
  "{burst          | false                  | 模拟电控上传高 DPS 爆发标志位（不分远近进入 ForceBurst）}"
  "{profile p      | false                  | 每秒输出视觉/控制分项耗时与帧率抖动(avg/p95/max/std) }"
  "{@config-path   | configs/sim.yaml       | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  auto sim_yaml = YAML::LoadFile(config_path);
  auto bullet_speed = sim_yaml["bullet_speed"].as<double>();
  if (bullet_speed < 14) {
    tools::logger()->warn(
      "[Sim] bullet_speed {:.1f} 低于 14，aimer 会把它改成 23，请在配置里给一个真实弹速", bullet_speed);
  }
  bool use_planner = sim_yaml["use_planner"] ? sim_yaml["use_planner"].as<bool>() : false;
  auto mode_arg = cli.get<std::string>("mode");
  if (mode_arg == "planner") use_planner = true;
  else if (mode_arg == "aimer") use_planner = false;
  tools::logger()->info("[Sim] 控制模式: {}", use_planner ? "MPC Planner" : "Aimer + Shooter");

  const double air_k = sim_yaml["air_k"] ? sim_yaml["air_k"].as<double>() : 0.0;
  const bool use_corrector =
    cli.get<bool>("corrector") ||
    (sim_yaml["use_corrector"] && sim_yaml["use_corrector"].as<bool>());
  const bool enable_profile = cli.get<bool>("profile");
  const double fire_hz = cli.get<double>("fire-hz");
  const auto fire_period =
    std::chrono::microseconds(static_cast<int64_t>(1e6 / std::max(1.0, fire_hz)));
  auto sim_tp = [](uint64_t ns) {
    return auto_aim::AimCorrector::Clock::time_point(std::chrono::nanoseconds(ns));
  };
  tools::Exiter exiter;

  const bool use_trt =
#ifdef SP_WITH_TENSORRT
    sim_yaml["trt_engine_path"] && !sim_yaml["trt_engine_path"].as<std::string>().empty();
#else
    false;
#endif

  // 若进程分配了充足的 CPU 核，自动做三级核隔离以消除线程抢占：
  //   OpenVINO CPU 模式：P 核全给推理，E 核给后台相机退化，独占 1 核给 100 Hz MPC 规划
  //   TensorRT GPU 模式：GPU 跑推理，2 个 P 核给主线程前/后处理，其余 P 核给相机退化，独占 1 核给 MPC 规划
  std::vector<int> infer_cpus;
  std::vector<int> capture_cpus;
  int plan_cpu = -1;
#ifdef __linux__
  {
    cpu_set_t avail;
    CPU_ZERO(&avail);
    if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
      std::vector<int> cpus;
      for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &avail)) cpus.push_back(c);
      }
      if (cpus.size() >= 8) {
        std::vector<std::pair<int, long>> cpu_freq;
        long max_f = 0, min_f = std::numeric_limits<long>::max();
        for (int c : cpus) {
          long f = 0;
          std::ifstream ifs(
            "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq");
          if (ifs >> f && f > 0) {
            max_f = std::max(max_f, f);
            min_f = std::min(min_f, f);
          }
          cpu_freq.push_back({c, f});
        }
        if (max_f > 0 && min_f < max_f * 85 / 100) {
          const long thresh = (max_f + min_f) / 2;
          std::vector<int> p_cpus, e_cpus;
          for (const auto & [c, f] : cpu_freq) {
            if (f >= thresh) p_cpus.push_back(c);
            else e_cpus.push_back(c);
          }
          if (use_trt && p_cpus.size() >= 6) {
            // TensorRT 模式下主线程轻量，把主力 P 核给 SimCameraModel 压到 ~3.5 ms
            infer_cpus.assign(p_cpus.begin(), p_cpus.begin() + 2);
            capture_cpus.assign(p_cpus.begin() + 2, p_cpus.end());
            plan_cpu = !e_cpus.empty() ? e_cpus.back() : p_cpus.back();
            if (e_cpus.empty()) capture_cpus.pop_back();
          } else if (p_cpus.size() >= 4 && e_cpus.size() >= 4) {
            infer_cpus = p_cpus;
            plan_cpu = e_cpus.back();
            capture_cpus.assign(e_cpus.begin(), e_cpus.end() - 1);
          }
        }
        if (infer_cpus.empty()) {
          plan_cpu = cpus.back();
          const size_t n_infer = use_trt ? 2 : std::min<size_t>(8, cpus.size() / 2);
          infer_cpus.assign(cpus.begin(), cpus.begin() + n_infer);
          capture_cpus.assign(cpus.begin() + n_infer, cpus.end() - 1);
        }
        tools::logger()->info(
          "[Sim] 启用核隔离({}): infer=[{}..{}]({}核) capture=[{}..{}]({}核) plan=[{}]",
          use_trt ? "TRT-GPU" : "OV-CPU", infer_cpus.front(), infer_cpus.back(), infer_cpus.size(),
          capture_cpus.front(), capture_cpus.back(), capture_cpus.size(), plan_cpu);
      }
    }
  }
#endif

  io::SimCamera camera(config_path, capture_cpus);
  io::SimGimbal gimbal(camera.client(), config_path);
  tools::WebViewer viewer;
  tools::SimMetrics metrics(fire_hz, air_k);
  tools::SimMetrics gt_metrics(fire_hz, air_k);
  struct SimFireTracker
  {
    bool initialized = false;
    uint32_t last_launch = 0;
    uint32_t base_launch = 0;
    uint32_t base_accurate = 0;
    uint32_t base_resolved = 0;

    void reset_to(const io::talos::SimRuntimeState & rt)
    {
      initialized = true;
      last_launch = rt.launch_count;
      base_launch = rt.launch_count;
      base_accurate = rt.accurate_count;
      base_resolved = rt.resolved_count;
    }

    int step(const io::talos::SimRuntimeState & rt)
    {
      if (
        !initialized || rt.launch_count < last_launch || rt.accurate_count < base_accurate ||
        rt.resolved_count < base_resolved) {
        reset_to(rt);
        return 0;
      }
      const uint32_t delta = rt.launch_count - last_launch;
      last_launch = rt.launch_count;
      return static_cast<int>(std::min<uint32_t>(delta, 4U));
    }

    uint32_t shots_since_reset(const io::talos::SimRuntimeState & rt) const
    {
      return (initialized && rt.launch_count >= base_launch) ? (rt.launch_count - base_launch) : 0;
    }

    uint32_t resolved_since_reset(const io::talos::SimRuntimeState & rt) const
    {
      return (initialized && rt.resolved_count >= base_resolved)
               ? (rt.resolved_count - base_resolved)
               : 0;
    }

    uint32_t hits_since_reset(const io::talos::SimRuntimeState & rt) const
    {
      if (!initialized || rt.accurate_count < base_accurate) return 0;
      return std::min(rt.accurate_count - base_accurate, resolved_since_reset(rt));
    }
  };
  SimFireTracker sim_fire_tracker;
  std::atomic<bool> reset_metrics_req{false};
  const uint8_t enemy_team =
    (sim_yaml["enemy_color"] && sim_yaml["enemy_color"].as<std::string>() == "red") ? 0 : 1;
  Eigen::Vector2d last_gt_dxy = Eigen::Vector2d::Zero();
  auto build_gt_plates = [&](
                           const std::vector<io::talos::GroundTruthRobot> & gt_robots,
                           const Eigen::Vector3d & odom_pos,
                           const std::vector<tools::SimArmorPlate> & ekf_plates) {
    // 计算当前 EKF 跟踪目标的 XY 中心；仅取与当前跟踪目标对应的那一台敌方机器人，
    // 避免 SimMetrics 将多台敌方机器人的装甲板混算成一个超大机身遮挡圆柱。
    Eigen::Vector2d ekf_xy = Eigen::Vector2d::Zero();
    const bool has_ekf = !ekf_plates.empty();
    if (has_ekf) {
      for (const auto & p : ekf_plates) ekf_xy += p.center.head<2>();
      ekf_xy /= static_cast<double>(ekf_plates.size());
    }

    const io::talos::GroundTruthRobot * best = nullptr;
    double best_d = 1e9;
    for (const auto & r : gt_robots) {
      if (r.team != enemy_team) continue;
      const Eigen::Vector2d rel_xy = (r.pos_world - odom_pos).head<2>();
      const double d = has_ekf ? (rel_xy - ekf_xy).norm() : rel_xy.norm();
      if (d < best_d) {
        best_d = d;
        best = &r;
      }
    }

    std::vector<tools::SimArmorPlate> out;
    if (!best) return out;
    const auto & r = *best;
    const Eigen::Vector3d rel_center = r.pos_world - odom_pos;
    // 若与当前 EKF 目标匹配且仿真未发布子底盘旋转角（父实体物理抖动 < 0.5 rad/s 视为未发布），
    // 将 EKF 装甲环刚性平移到仿真真值 XY 中心，保留真实深度/横向偏差惩罚，同时对齐真实旋转相位与装甲高度。
    if (has_ekf && !r.is_outpost && std::abs(r.vyaw) < 0.5 && best_d < 0.6) {
      const Eigen::Vector2d dxy = rel_center.head<2>() - ekf_xy;
      last_gt_dxy = dxy;
      out.reserve(ekf_plates.size());
      for (auto p : ekf_plates) {
        p.center.x() += dxy.x();
        p.center.y() += dxy.y();
        out.push_back(p);
      }
      return out;
    }

    const bool is_big = (r.armor_label == 1);
    const double radius = is_big ? 0.255 : 0.243;
    const double plate_w = is_big ? 0.230 : 0.135;
    const double plate_h = is_big ? 0.127 : 0.125;
    const double mount_pitch = r.is_outpost ? (-15.0 * M_PI / 180.0) : (15.0 * M_PI / 180.0);
    const int n_plates = r.is_outpost ? 3 : 4;
    out.reserve(n_plates);
    for (int i = 0; i < n_plates; ++i) {
      const double theta_out = tools::limit_rad(r.yaw + i * (2.0 * M_PI / n_plates));
      tools::SimArmorPlate p;
      p.center =
        rel_center + Eigen::Vector3d(radius * std::cos(theta_out), radius * std::sin(theta_out), 0.0);
      p.yaw = tools::limit_rad(theta_out + M_PI);
      p.mount_pitch = mount_pitch;
      p.width = plate_w;
      p.height = plate_h;
      out.push_back(p);
    }
    return out;
  };
  auto log_path = cli.get<std::string>("log");
  if (log_path == "true") {
    tools::logger()->warn("[Sim] 检测到 --log 未带 '='，请使用 --log=path.csv 指定路径");
    log_path.clear();
  }
  if (!log_path.empty()) {
    if (metrics.open_csv(log_path)) {
      tools::logger()->info("[Sim] 评估指标写入 {}", log_path);
    } else {
      tools::logger()->warn("[Sim] 无法打开指标 CSV：{}", log_path);
    }
  }
  tools::GimbalCsvLogger gimbal_log;
  auto gimbal_log_path = cli.get<std::string>("gimbal-log");
  if (gimbal_log_path == "true") {
    tools::logger()->warn(
      "[Sim] 检测到 --gimbal-log 未带 '='，请使用 --gimbal-log=path.csv 指定路径");
    gimbal_log_path.clear();
  }
  if (!gimbal_log_path.empty()) {
    if (gimbal_log.open(gimbal_log_path)) {
      tools::logger()->info("[Sim] 云台/下发指令写入 {}", gimbal_log_path);
    } else {
      tools::logger()->warn("[Sim] 无法打开云台 CSV：{}", gimbal_log_path);
    }
  }

  struct ShotDumpRecord
  {
    uint64_t dump_id = 0;
    double t_sec = 0.0;
    auto_aim::FireDiagnostics diag{};
    double muzzle_yaw_vel = 0.0;
    double muzzle_pitch_vel = 0.0;
    double q_xy_adap = 0.0;
    double q_w_adap = 0.0;
    double lambda_xy = 0.0;
    double lambda_w = 0.0;
    double actual_fire_yaw_world = 0.0;
    double self_spin = 0.0;
    Eigen::Vector2d gt_dxy = Eigen::Vector2d::Zero();
    bool has_recon = false;
    bool has_gt = false;
    tools::SimShotResolution recon_res{};
    tools::SimShotResolution gt_res{};
  };
  std::ofstream shot_dump_csv;
  std::unordered_map<uint64_t, ShotDumpRecord> pending_dumps;
  std::unordered_map<uint64_t, uint64_t> recon_sid_to_dump;
  std::unordered_map<uint64_t, uint64_t> gt_sid_to_dump;
  uint64_t next_dump_id = 1;
  auto dump_shots_path = cli.get<std::string>("dump-shots");
  if (dump_shots_path == "true") {
    tools::logger()->warn(
      "[Sim] 检测到 --dump-shots 未带 '='，请使用 --dump-shots=path.csv 指定路径");
    dump_shots_path.clear();
  }
  if (!dump_shots_path.empty()) {
    shot_dump_csv.open(dump_shots_path, std::ios::out | std::ios::trunc);
    if (shot_dump_csv.is_open()) {
      shot_dump_csv
        << "dump_id,t_sec,recon_outcome,gt_outcome,recon_ft,gt_ft,"
           "recon_y,recon_z,recon_cos,gt_y,gt_z,gt_cos,"
           "pred_valid,pred_y,pred_z,pred_cos,dist,fly_time,is_big,"
           "target_w,target_v_tan,self_speed,self_roll,"
           "ekf_sig_phase,ekf_sig_pos,ekf_sig_r,jumped,"
           "yaw_err_deg,pitch_err_deg,muzzle_yaw_vel,muzzle_pitch_vel,gt_dx,gt_dy,"
           "p_phys,sigma_y_m,sigma_z_m,sigma_y_ekf_m,q_xy_adap,q_w_adap,lambda_xy,lambda_w,"
           "pred_fire_yaw_world,actual_fire_yaw_world,fire_yaw_err_mrad,self_spin\n";
      tools::logger()->info("[Sim] 逐发归因日志写入 {}", dump_shots_path);
    } else {
      tools::logger()->warn("[Sim] 无法打开逐发归因 CSV：{}", dump_shots_path);
    }
  }
  auto flush_dump_if_ready = [&](uint64_t dump_id) {
    auto it = pending_dumps.find(dump_id);
    if (it == pending_dumps.end()) return;
    const auto & rec = it->second;
    if (!rec.has_recon || !rec.has_gt) return;
    constexpr double R2D = 180.0 / M_PI;
    shot_dump_csv << std::fixed << std::setprecision(5) << rec.dump_id << ',' << rec.t_sec << ','
                  << rec.recon_res.outcome << ',' << rec.gt_res.outcome << ','
                  << rec.recon_res.flight_time << ',' << rec.gt_res.flight_time << ','
                  << rec.recon_res.hit_y_norm << ',' << rec.recon_res.hit_z_norm << ','
                  << rec.recon_res.cos_inc << ',' << rec.gt_res.hit_y_norm << ','
                  << rec.gt_res.hit_z_norm << ',' << rec.gt_res.cos_inc << ','
                  << (rec.diag.valid ? 1 : 0) << ',' << rec.diag.hit_y_norm << ','
                  << rec.diag.hit_z_norm << ',' << rec.diag.cos_inc << ',' << rec.diag.dist << ','
                  << rec.diag.fly_time << ',' << (rec.diag.is_big_armor ? 1 : 0) << ','
                  << rec.diag.target_w << ',' << rec.diag.target_v_tan << ','
                  << rec.diag.self_speed << ',' << rec.diag.self_roll << ','
                  << rec.diag.ekf_sigma_phase << ',' << rec.diag.ekf_sigma_pos << ','
                  << rec.diag.ekf_sigma_r << ',' << (rec.diag.target_jumped ? 1 : 0) << ','
                  << rec.diag.yaw_err * R2D << ',' << rec.diag.pitch_err * R2D << ','
                  << rec.muzzle_yaw_vel << ',' << rec.muzzle_pitch_vel << ',' << rec.gt_dxy.x()
                  << ',' << rec.gt_dxy.y() << ',' << rec.diag.p_phys << ',' << rec.diag.sigma_y_m
                  << ',' << rec.diag.sigma_z_m << ',' << rec.diag.sigma_y_ekf_m << ','
                  << rec.q_xy_adap << ',' << rec.q_w_adap << ',' << rec.lambda_xy << ','
                  << rec.lambda_w << ',' << rec.diag.pred_fire_yaw_world << ','
                  << rec.actual_fire_yaw_world << ','
                  << tools::limit_rad(rec.actual_fire_yaw_world - rec.diag.pred_fire_yaw_world) *
                       1000.0
                  << ',' << rec.self_spin << '\n';
    shot_dump_csv.flush();
    pending_dumps.erase(it);
  };

#ifdef __linux__
  if (!infer_cpus.empty()) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu : infer_cpus) CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }
#endif
  auto_aim::YOLO detector(config_path, false);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);
  std::unique_ptr<auto_aim::Planner> planner;
  if (use_planner) {
    planner = std::make_unique<auto_aim::Planner>(config_path);
    if (cli.get<bool>("burst")) {
      planner->set_fire_tactical_mode(auto_aim::FireTacticalMode::Burst);
      tools::logger()->info("[Sim] 火控战术模式: ForceBurst（不分远近高 DPS）");
    }
  }
  std::unique_ptr<auto_aim::AimCorrector> corrector;
  if (use_corrector) {
    corrector = std::make_unique<auto_aim::AimCorrector>(config_path);
    tools::logger()->info("[Sim] 已启用 AimCorrector 弹道闭环预览");
  }
  viewer.set_api_handler([&](const std::string & path) -> std::string {
    if (path == "api/metrics/reset") {
      reset_metrics_req.store(true, std::memory_order_release);
      tools::logger()->info("[Sim] 已清零累计弹丸发射量与命中率统计");
      return nlohmann::json{{"ok", true}, {"msg", "已清除累计弹丸统计"}}.dump();
    }
    if (corrector) {
      if (path == "api/corrector/apply") {
        std::string msg;
        const bool ok = corrector->apply_suggestion(msg);
        return nlohmann::json{{"ok", ok}, {"msg", msg}}.dump();
      }
      if (path == "api/corrector/clear") {
        corrector->clear();
        return nlohmann::json{{"ok", true}, {"msg", "已清空弹道闭环样本"}}.dump();
      }
      if (path == "api/corrector/zero_offset") {
        // 直接把 planner/aimer 的 yaw/pitch 零偏归零（用于清除误应用的假偏差）
        auto & rp = tools::RuntimeParams::instance();
        rp.set("aimer.yaw_offset", 0.0);
        rp.set("aimer.pitch_offset", 0.0);
        rp.set("planner.yaw_offset", 0.0);
        rp.set("planner.pitch_offset", 0.0);
        return nlohmann::json{{"ok", true}, {"msg", "已将 yaw/pitch 零偏归零"}}.dump();
      }
      if (path.rfind("api/corrector/auto", 0) == 0) {
        const bool on = (path.find("v=1") != std::string::npos);
        tools::RuntimeParams::instance().set("corrector.auto_apply", on ? 1.0 : 0.0);
        return nlohmann::json{
          {"ok", true}, {"auto_apply", on}, {"msg", on ? "自动闭环已开启" : "自动闭环已关闭"}}
          .dump();
      }
    }
    return nlohmann::json{{"ok", false}, {"msg", "unknown api"}}.dump();
  });
  auto last_corr_shot = std::chrono::steady_clock::time_point{};

  cv::Mat img;
  std::chrono::steady_clock::time_point timestamp;
  auto last_report = std::chrono::steady_clock::now();
  std::atomic<int> vis_frames{0};
  std::atomic<int> plan_frames{0};
  struct ProfileWindow
  {
    std::mutex mtx;
    std::vector<double> pace_ms, wait_ms, recv_ms, model_ms, detect_ms, track_ms, vis_dt_ms;
    std::vector<double> plan_dt_ms, plan_exec_ms;

    static std::string fmt_stat(const std::vector<double> & v)
    {
      if (v.empty()) return "-";
      auto s = v;
      std::sort(s.begin(), s.end());
      double sum = 0.0;
      for (double x : s) sum += x;
      const double mean = sum / static_cast<double>(s.size());
      double var = 0.0;
      for (double x : s) var += (x - mean) * (x - mean);
      const double sd = std::sqrt(var / static_cast<double>(s.size()));
      const double p95 = s[std::min(s.size() - 1, static_cast<size_t>(s.size() * 0.95))];
      const double mx = s.back();
      char buf[96];
      std::snprintf(buf, sizeof(buf), "%.2f/%.2f/%.2f(sd=%.2f)", mean, p95, mx, sd);
      return std::string(buf);
    }

    void dump_and_clear()
    {
      std::lock_guard<std::mutex> lk(mtx);
      tools::logger()->info(
        "[Profile] vis_dt={}ms | pace={} wait={} recv={} model={} detect={} track={} | "
        "plan_dt={}ms plan_exec={}ms",
        fmt_stat(vis_dt_ms), fmt_stat(pace_ms), fmt_stat(wait_ms), fmt_stat(recv_ms),
        fmt_stat(model_ms), fmt_stat(detect_ms), fmt_stat(track_ms), fmt_stat(plan_dt_ms),
        fmt_stat(plan_exec_ms));
      pace_ms.clear();
      wait_ms.clear();
      recv_ms.clear();
      model_ms.clear();
      detect_ms.clear();
      track_ms.clear();
      vis_dt_ms.clear();
      plan_dt_ms.clear();
      plan_exec_ms.clear();
    }
  };
  ProfileWindow prof;
  Eigen::Vector3d last_gimbal_ypr{0, 0, 0};
  Eigen::Vector3d last_muzzle_ypr{0, 0, 0};
  tools::BaseMotionConfig base_cfg;
  base_cfg.jerk_psd = 75.0;
  base_cfg.default_vel_var = 0.015 * 0.015;
  base_cfg.default_acc_var = 0.25 * 0.25;
  // 可选 Singer/OU 加速度相关时间 τ_a (s)，抑制远距 T^5 方差爆炸（SIM_BASE_ACC_TAU_S=0.10）
  const auto read_env_double = [](const char * name, double def_val) {
    if (const char * v = std::getenv(name); v && *v) return std::atof(v);
    return def_val;
  };
  base_cfg.acc_tau_s = std::max(0.0, read_env_double("SIM_BASE_ACC_TAU_S", 0.12));
  tools::BaseMotionEstimator base_motion_est(base_cfg);
  // 可选仿真合成独立 MEMS 6 轴 IMU 加速度流（SIM_SYNTH_IMU=1）：
  // 200 ug/sqrt(Hz) @ 100 Hz ENBW -> sigma_a ≈ 0.02 m/s^2 + 低频 Gauss-Markov 零偏（初始 15 mg）
  const bool sim_synth_imu = [] {
    const char * v = std::getenv("SIM_SYNTH_IMU");
    return v && std::string(v) == "1";
  }();
  std::mt19937 synth_imu_rng(4242);
  std::normal_distribution<double> synth_imu_noise(0.0, 0.0196);
  std::normal_distribution<double> synth_imu_rw(0.0, 0.001);
  Eigen::Vector3d synth_imu_bias(0.147, -0.10, 0.05);  // ~15 mg 初始零偏
  if (sim_synth_imu || base_cfg.acc_tau_s > 0.0) {
    tools::logger()->info(
      "[Sim] BaseMotion 配置: jerk_psd={:.1f}, acc_tau_s={:.3f}s, synth_imu={}",
      base_cfg.jerk_psd, base_cfg.acc_tau_s, sim_synth_imu);
  }
  // 可选底盘通信延迟模拟（默认全 0 关闭，不影响原仿真行为）：
  // SIM_CHASSIS_DELAY_MS / SIM_CHASSIS_JITTER_MS / SIM_CHASSIS_RATE_HZ
  const double sim_chassis_delay_ms = std::max(0.0, read_env_double("SIM_CHASSIS_DELAY_MS", 0.0));
  const double sim_chassis_jitter_ms = std::max(0.0, read_env_double("SIM_CHASSIS_JITTER_MS", 0.0));
  const double sim_chassis_rate_hz = std::max(0.0, read_env_double("SIM_CHASSIS_RATE_HZ", 0.0));
  const bool sim_chassis_link_enabled =
    (sim_chassis_delay_ms > 0.0 || sim_chassis_jitter_ms > 0.0 || sim_chassis_rate_hz > 0.0);
  struct ChassisLinkSample
  {
    uint64_t deliver_ts_ns = 0;
    uint64_t sample_ts_ns = 0;
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    double wz = 0.0;
  };
  std::deque<ChassisLinkSample> chassis_link_q;
  std::mt19937 chassis_link_rng(2027);
  std::normal_distribution<double> chassis_jitter_dist(0.0, sim_chassis_jitter_ms);
  uint64_t last_chassis_tx_ns = 0;
  Eigen::Vector3d rx_self_vel = Eigen::Vector3d::Zero();
  Eigen::Vector3d rx_self_acc = Eigen::Vector3d::Zero();
  double rx_chassis_wz = 0.0;
  double rx_chassis_age_ms = 0.0;
  if (sim_chassis_link_enabled) {
    tools::logger()->info(
      "[Sim] 启用底盘 CAN+USB 通信延迟模拟: delay={:.1f}ms jitter={:.1f}ms rate={:.0f}Hz",
      sim_chassis_delay_ms, sim_chassis_jitter_ms, sim_chassis_rate_hz);
  }
  uint64_t last_rate_ts_ns = 0;

  // 100 Hz 独立 MPC 规划与发指令线程（与 src/standard_mpc.cpp 同构，消除视觉帧保持滞后）
  struct SharedVisionState
  {
    std::mutex mtx;
    bool ready = false;
    uint64_t frame_gen = 0;
    uint64_t frame_seq = 0;
    uint64_t sim_ts_ns = 0;
    std::chrono::steady_clock::time_point wall_ts{};
    Eigen::Vector3d gimbal_ypr{0, 0, 0};
    Eigen::Vector3d muzzle_ypr{0, 0, 0};
    Eigen::Quaterniond gimbal_q = Eigen::Quaterniond::Identity();
    Eigen::Quaterniond muzzle_q = Eigen::Quaterniond::Identity();
    double gimbal_yaw_vel = 0.0;
    double gimbal_pitch_vel = 0.0;
    double muzzle_yaw_vel = 0.0;
    double muzzle_pitch_vel = 0.0;
    Eigen::Matrix3d R_muzzle2world = Eigen::Matrix3d::Identity();
    Eigen::Vector3d muzzle_origin{0, 0, 0};
    Eigen::Vector3d muzzle_in_gimbal{0, 0, 0};
    Eigen::Vector3d self_vel{0, 0, 0};
    Eigen::Vector3d self_acc{0, 0, 0};
    bool has_base_cov_va = false;
    Eigen::Matrix<double, 6, 6> base_cov_va = Eigen::Matrix<double, 6, 6>::Zero();
    double base_jerk_psd = 75.0;
    double base_acc_tau_s = 0.0;
    Eigen::Vector3d base_normal_w = Eigen::Vector3d::UnitZ();
    bool base_normal_valid = false;
    Eigen::Vector3d chassis_rpy{0, 0, 0};
    double chassis_wz = 0.0;
    std::optional<auto_aim::Target> target;
    tools::ViewerFrame view_base;
    cv::Mat img;
    size_t armor_count = 0;
  };

  SharedVisionState shared;
  std::atomic<bool> quit{false};
  std::thread plan_thread;

  if (use_planner) {
    plan_thread = std::thread([&]() {
#ifdef __linux__
      if (plan_cpu >= 0 && plan_cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(plan_cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      }
#endif
      uint64_t last_pub_gen = 0;
      uint64_t last_logged_gen = 0;
      uint64_t last_est_sim_ts_ns = 0;
      uint64_t last_live_seq = 0;
      auto next_tick = std::chrono::steady_clock::now();
      auto last_plan_report = next_tick;
      uint64_t diag_ticks = 0, diag_valid = 0, diag_geo = 0, diag_conf = 0, diag_edge = 0;
      std::vector<double> win_sig_y_tot, win_sig_y_ekf, win_q_xy, win_q_w;
      uint64_t win_lam_cnt = 0, win_lam_xy_hit = 0, win_lam_w_hit = 0;
      auto last_plan_tick = std::chrono::steady_clock::time_point{};

      struct MuzzlePoseSample
      {
        uint64_t ts_ns = 0;
        Eigen::Vector3d ypr{0, 0, 0};
        Eigen::Vector3d origin{0, 0, 0};
      };
      std::deque<MuzzlePoseSample> muzzle_hist;

      while (!quit.load(std::memory_order_relaxed)) {
        const auto tick_start = std::chrono::steady_clock::now();
        if (enable_profile && last_plan_tick.time_since_epoch().count() > 0) {
          const double dt_ms =
            std::chrono::duration<double, std::milli>(tick_start - last_plan_tick).count();
          std::lock_guard<std::mutex> lk(prof.mtx);
          prof.plan_dt_ms.push_back(dt_ms);
        }
        last_plan_tick = tick_start;
        next_tick += std::chrono::milliseconds(10);  // 100 Hz

        bool has_data = false;
        uint64_t gen = 0;
        uint64_t frame_seq = 0;
        uint64_t sim_ts_ns = 0;
        std::chrono::steady_clock::time_point wall_ts;
        Eigen::Vector3d gimbal_ypr;
        Eigen::Vector3d muzzle_ypr;
        Eigen::Quaterniond gimbal_q = Eigen::Quaterniond::Identity();
        Eigen::Quaterniond muzzle_q = Eigen::Quaterniond::Identity();
        double gimbal_yaw_vel = 0.0;
        double gimbal_pitch_vel = 0.0;
        double muzzle_yaw_vel = 0.0;
        double muzzle_pitch_vel = 0.0;
        Eigen::Matrix3d R_muzzle2world = Eigen::Matrix3d::Identity();
        Eigen::Vector3d muzzle_origin;
        Eigen::Vector3d muzzle_in_gimbal{0, 0, 0};
        Eigen::Vector3d self_vel{0, 0, 0};
        Eigen::Vector3d self_acc{0, 0, 0};
        bool has_base_cov_va = false;
        Eigen::Matrix<double, 6, 6> base_cov_va = Eigen::Matrix<double, 6, 6>::Zero();
        double base_jerk_psd = 75.0;
        double base_acc_tau_s = 0.0;
        Eigen::Vector3d base_normal_w = Eigen::Vector3d::UnitZ();
        bool base_normal_valid = false;
        Eigen::Vector3d chassis_rpy{0, 0, 0};
        double chassis_wz = 0.0;
        std::optional<auto_aim::Target> opt_target;
        tools::ViewerFrame view;
        cv::Mat pub_img;
        size_t armor_count = 0;

        {
          std::lock_guard<std::mutex> lk(shared.mtx);
          if (shared.ready) {
            has_data = true;
            gen = shared.frame_gen;
            frame_seq = shared.frame_seq;
            sim_ts_ns = shared.sim_ts_ns;
            wall_ts = shared.wall_ts;
            gimbal_ypr = shared.gimbal_ypr;
            muzzle_ypr = shared.muzzle_ypr;
            gimbal_q = shared.gimbal_q;
            muzzle_q = shared.muzzle_q;
            gimbal_yaw_vel = shared.gimbal_yaw_vel;
            gimbal_pitch_vel = shared.gimbal_pitch_vel;
            muzzle_yaw_vel = shared.muzzle_yaw_vel;
            muzzle_pitch_vel = shared.muzzle_pitch_vel;
            R_muzzle2world = shared.R_muzzle2world;
            muzzle_origin = shared.muzzle_origin;
            muzzle_in_gimbal = shared.muzzle_in_gimbal;
            self_vel = shared.self_vel;
            self_acc = shared.self_acc;
            has_base_cov_va = shared.has_base_cov_va;
            base_cov_va = shared.base_cov_va;
            base_jerk_psd = shared.base_jerk_psd;
            base_acc_tau_s = shared.base_acc_tau_s;
            base_normal_w = shared.base_normal_w;
            base_normal_valid = shared.base_normal_valid;
            chassis_rpy = shared.chassis_rpy;
            chassis_wz = shared.chassis_wz;
            opt_target = shared.target;
            view = shared.view_base;
            armor_count = shared.armor_count;
            if (gen != last_pub_gen) {
              pub_img = shared.img;
              last_pub_gen = gen;
            }
          }
        }

        if (has_data) {
          const auto now = std::chrono::steady_clock::now();
          // 100 Hz 控制线程直接从共享内存窥视最新已提交的炮口姿态（跳过 write_idx 防止脏读，不外推避免拐点过冲）
          Eigen::Quaterniond live_muzzle_q;
          uint64_t live_seq = 0;
          if (camera.client().peek_gimbal_quat(live_muzzle_q, &live_seq)) {
            if (live_seq >= last_live_seq) {
              muzzle_q = live_muzzle_q;
              R_muzzle2world = live_muzzle_q.toRotationMatrix();
              muzzle_ypr = tools::eulers(R_muzzle2world, 2, 1, 0);
              if (muzzle_in_gimbal.squaredNorm() > 1e-12) {
                muzzle_origin = R_muzzle2world * muzzle_in_gimbal;
              }
              last_live_seq = live_seq;
            }
          }
          const double frame_age_s = std::clamp(tools::delta_time(now, wall_ts), 0.0, 0.25);
          const uint64_t raw_est_ts_ns =
            sim_ts_ns + static_cast<uint64_t>(frame_age_s * 1e9);
          const uint64_t est_sim_ts_ns =
            (raw_est_ts_ns > last_est_sim_ts_ns) ? raw_est_ts_ns : (last_est_sim_ts_ns + 1000000ULL);
          last_est_sim_ts_ns = est_sim_ts_ns;

          io::talos::SimRuntimeState sim_rt{};
          const bool has_sim_rt = camera.client().peek_runtime_state(sim_rt);
          const bool sim_following = sim_rt.following;
          // 始终使用仿真器真实炮口 muzzle_ypr 做开火判据与可视化，避免未开自瞄时虚拟模型假发弹。
          const Eigen::Vector2d fire_yp(muzzle_ypr[0], muzzle_ypr[1]);
          auto_aim::SelfMotion self_motion;
          self_motion.vel = self_vel;
          self_motion.acc = self_acc;
          self_motion.snapshot_age_s = frame_age_s;
          self_motion.has_cov_va = has_base_cov_va;
          self_motion.cov_va = base_cov_va;
          self_motion.jerk_psd = base_jerk_psd;
          self_motion.acc_tau_s = base_acc_tau_s;
          self_motion.normal_w = base_normal_w;
          self_motion.normal_valid = base_normal_valid;
          self_motion.roll = gimbal_ypr[2];
          self_motion.pitch = chassis_rpy[1];
          self_motion.muzzle_in_gimbal = muzzle_in_gimbal;
          self_motion.chassis_wz = chassis_wz;
          auto plan = planner->plan(opt_target, bullet_speed, fire_yp, frame_age_s, self_motion);

          io::Command command{plan.control, plan.fire, plan.yaw, plan.pitch};
          double distance = 0.0;
          double target_front = 0.0;  // 最前装甲面的水平距离（中心距离 - 半径 r1）
          double target_bearing = 0.0;
          std::vector<tools::SimArmorPlate> sim_plates;
          if (opt_target.has_value()) {
            auto pred_tgt = *opt_target;
            pred_tgt.predict(now, self_vel);
            auto state = pred_tgt.ekf_x();
            distance = std::hypot(state[0], state[2]);
            target_front = distance - state[8];
            target_bearing = std::atan2(state[2], state[0]) * 180.0 / M_PI;

            const bool is_big = (pred_tgt.armor_type == auto_aim::ArmorType::big);
            const double plate_w = is_big ? 0.230 : 0.135;
            const double plate_h = is_big ? 0.127 : 0.125;
            const double mount_pitch =
              (pred_tgt.name == auto_aim::ArmorName::outpost) ? (-15.0 * M_PI / 180.0)
                                                              : (15.0 * M_PI / 180.0);
            for (const auto & a : pred_tgt.armor_xyzayp_list()) {
              tools::SimArmorPlate p;
              p.center = a.head<3>();
              p.yaw = a[3];
              p.ring_roll = a[4];
              p.ring_pitch = a[5];
              p.mount_pitch = mount_pitch;
              p.width = plate_w;
              p.height = plate_h;
              sim_plates.push_back(p);
            }
          }

          const uint64_t wall_now_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
          gimbal.send(
            command, distance, wall_now_ns, plan.yaw_vel, plan.yaw_acc, plan.pitch_vel,
            plan.pitch_acc, Eigen::Vector2d(muzzle_ypr[0], muzzle_ypr[1]), chassis_wz);

          if (gimbal_log.is_open()) {
            const bool new_meas = (gen != last_logged_gen);
            last_logged_gen = gen;
            tools::GimbalLogSample sample;
            sample.t_sec = static_cast<double>(est_sim_ts_ns) * 1e-9;
            sample.sim_ts_ns = est_sim_ts_ns;
            sample.frame_seq = frame_seq;
            sample.new_meas = new_meas;
            sample.control = command.control;
            sample.fire = command.shoot;
            sample.distance_m = distance;
            sample.bullet_speed = bullet_speed;
            // 仿真中受控轴是炮口系 muzzle（水平为 0°，与 tx_yaw/tx_pitch 严格同零点）
            sample.gimbal_q = muzzle_q;
            sample.gimbal_yaw = muzzle_ypr[0];
            sample.gimbal_pitch = muzzle_ypr[1];
            sample.gimbal_yaw_vel = muzzle_yaw_vel;
            sample.gimbal_pitch_vel = muzzle_pitch_vel;
            sample.muzzle_yaw = muzzle_ypr[0];
            sample.muzzle_pitch = muzzle_ypr[1];
            sample.muzzle_yaw_vel = muzzle_yaw_vel;
            sample.muzzle_pitch_vel = muzzle_pitch_vel;
            sample.cmd_yaw = plan.yaw;
            sample.cmd_pitch = plan.pitch;
            sample.cmd_yaw_vel = plan.yaw_vel;
            sample.cmd_yaw_acc = plan.yaw_acc;
            sample.cmd_pitch_vel = plan.pitch_vel;
            sample.cmd_pitch_acc = plan.pitch_acc;
            sample.ref_yaw = plan.ref_yaw;
            sample.ref_pitch = plan.ref_pitch;
            sample.target_yaw = plan.target_yaw;
            sample.target_pitch = plan.target_pitch;
            gimbal_log.write(sample);
          }

          const double t_sec = static_cast<double>(est_sim_ts_ns) * 1e-9;
          if (muzzle_hist.empty() || est_sim_ts_ns > muzzle_hist.back().ts_ns) {
            muzzle_hist.push_back({est_sim_ts_ns, muzzle_ypr, muzzle_origin});
            if (muzzle_hist.size() > 32) muzzle_hist.pop_front();
          }
          const bool do_reset = reset_metrics_req.exchange(false, std::memory_order_acq_rel);
          if (do_reset) {
            metrics.reset();
            gt_metrics.reset();
            pending_dumps.clear();
            recon_sid_to_dump.clear();
            gt_sid_to_dump.clear();
            if (has_sim_rt) sim_fire_tracker.reset_to(sim_rt);
          }
          const int sim_new_shots = (has_sim_rt && !do_reset) ? sim_fire_tracker.step(sim_rt) : 0;

          // 按仿真器真实发射帧时间戳 sim_rt.timestamp_ns 插值出膛时刻炮口姿态，消除虚拟弹丸 0~15 ms 相位滞后
          double fire_t_sec = -1.0;
          Eigen::Vector3d fire_ypr = muzzle_ypr;
          Eigen::Vector3d fire_origin = muzzle_origin;
          if (sim_new_shots > 0 && has_sim_rt && sim_rt.timestamp_ns > 0 && !muzzle_hist.empty()) {
            const uint64_t fts = sim_rt.timestamp_ns;
            if (fts <= est_sim_ts_ns && (est_sim_ts_ns - fts) <= 100000000ULL) {
              fire_t_sec = static_cast<double>(fts) * 1e-9;
              if (fts <= muzzle_hist.front().ts_ns) {
                fire_ypr = muzzle_hist.front().ypr;
                fire_origin = muzzle_hist.front().origin;
              } else {
                for (size_t hi = 1; hi < muzzle_hist.size(); ++hi) {
                  if (muzzle_hist[hi].ts_ns >= fts) {
                    const auto & p0 = muzzle_hist[hi - 1];
                    const auto & p1 = muzzle_hist[hi];
                    const double span = static_cast<double>(p1.ts_ns - p0.ts_ns);
                    const double a =
                      (span > 1.0) ? std::clamp(static_cast<double>(fts - p0.ts_ns) / span, 0.0, 1.0) : 1.0;
                    fire_ypr[0] = tools::limit_rad(p0.ypr[0] + a * tools::limit_rad(p1.ypr[0] - p0.ypr[0]));
                    fire_ypr[1] = p0.ypr[1] + a * (p1.ypr[1] - p0.ypr[1]);
                    fire_ypr[2] = tools::limit_rad(p0.ypr[2] + a * tools::limit_rad(p1.ypr[2] - p0.ypr[2]));
                    fire_origin = p0.origin + a * (p1.origin - p0.origin);
                    break;
                  }
                }
              }
            }
          }

          if (corrector && sim_new_shots > 0) {
            // 实机同源：发射反馈时刻用 runtime_state 自带的发射帧时间戳 sim_rt.timestamp_ns
            // （与该帧弹丸出膛的 gimbal.rotation、姿态历史中该帧姿态同一 frame_stamp），
            // 不用 camera.timestamp_ns()（视觉当前帧时刻，可能比发射帧晚 0~2 帧，
            // 敌方旋转时这几帧时间差 × 云台角速度 = yaw 振荡偏差）。
            const auto t_feedback = sim_tp(sim_rt.timestamp_ns);
            // 弹丸撞上装甲板后会弹开，碰撞后的样本会污染 ey/ep：虚拟弹丸在最前装甲面前 0.30 m 结算（余量含 EKF 深度误差约 0.17 m、炮口前移 0.06 m）
            const double stop_r = (distance > 0.8) ? std::max(0.6, target_front - 0.30) : 25.0;
            for (int i = 0; i < sim_new_shots; ++i)
              corrector->add_shot(t_feedback, bullet_speed, air_k, stop_r);
            last_corr_shot = t_feedback;
          }

          // 视觉重建与仿真实际均严格按仿真器真实发弹事件同步：
          // 未开自瞄且未手动开火时不发弹；手动开火或自瞄开火时均沿真实炮口 muzzle_ypr 发射并计入命中率。
          const bool active_control = command.control && sim_following;
          const bool active_fire = (sim_following && command.shoot) || sim_rt.manual_shoot;
          if (sim_following) {
            ++diag_ticks;
            if (active_control) {
              ++diag_valid;
              if (plan.diag.geo_ok) {
                ++diag_geo;
                if (active_fire) ++diag_conf;
              } else if (active_fire) {
                ++diag_edge;
              }
              if (plan.diag.valid && opt_target.has_value()) {
                win_sig_y_tot.push_back(plan.diag.sigma_y_m);
                win_sig_y_ekf.push_back(plan.diag.sigma_y_ekf_m);
                win_q_xy.push_back(opt_target->q_xy_adap());
                win_q_w.push_back(opt_target->q_w_adap());
                ++win_lam_cnt;
                if (opt_target->last_lambda_xy() > 5.991) ++win_lam_xy_hit;
                if (opt_target->last_lambda_w() > 3.841) ++win_lam_w_hit;
              }
            }
          }
          const double recon_ref_yaw = plan.ref_yaw;
          const double recon_ref_pitch = plan.ref_pitch;
          uint64_t recon_fired_sid = 0;
          auto msnap = metrics.update(
            t_sec, muzzle_ypr, active_control, recon_ref_yaw, recon_ref_pitch, active_fire,
            bullet_speed, sim_plates, muzzle_origin, self_vel, &recon_fired_sid,
            has_sim_rt ? sim_new_shots : -1, fire_t_sec,
            (fire_t_sec >= 0.0) ? &fire_ypr : nullptr,
            (fire_t_sec >= 0.0) ? &fire_origin : nullptr);

          std::vector<io::talos::GroundTruthRobot> gt_robots;
          Eigen::Vector3d live_odom = camera.gimbal_in_world();
          camera.client().peek_odom_pos(live_odom);
          const bool has_gt = camera.client().peek_ground_truth(gt_robots);
          tools::SimMetricsSnapshot gsnap{};
          uint64_t gt_fired_sid = 0;
          std::vector<tools::SimArmorPlate> gt_plates;
          if (has_gt) {
            gt_plates = build_gt_plates(gt_robots, live_odom, sim_plates);
            gsnap = gt_metrics.update(
              t_sec, muzzle_ypr, active_control, plan.ref_yaw, plan.ref_pitch, active_fire,
              bullet_speed, gt_plates, muzzle_origin, self_vel, &gt_fired_sid,
              has_sim_rt ? sim_new_shots : -1, fire_t_sec,
              (fire_t_sec >= 0.0) ? &fire_ypr : nullptr,
              (fire_t_sec >= 0.0) ? &fire_origin : nullptr);
          }

          if (shot_dump_csv.is_open()) {
            if (recon_fired_sid > 0 && gt_fired_sid > 0) {
              const uint64_t did = next_dump_id++;
              ShotDumpRecord rec;
              rec.dump_id = did;
              rec.t_sec = t_sec;
              rec.diag = plan.diag;
              rec.muzzle_yaw_vel = muzzle_yaw_vel;
              rec.muzzle_pitch_vel = muzzle_pitch_vel;
              if (opt_target.has_value()) {
                rec.q_xy_adap = opt_target->q_xy_adap();
                rec.q_w_adap = opt_target->q_w_adap();
                rec.lambda_xy = opt_target->last_lambda_xy();
                rec.lambda_w = opt_target->last_lambda_w();
              }
              rec.gt_dxy = last_gt_dxy;
              const bool used_fire_ypr =
                (fire_t_sec >= 0.0 && fire_t_sec <= t_sec && (t_sec - fire_t_sec) <= 0.1);
              rec.actual_fire_yaw_world = used_fire_ypr ? fire_ypr[0] : muzzle_ypr[0];
              rec.self_spin = chassis_wz;
              pending_dumps.emplace(did, rec);
              recon_sid_to_dump[recon_fired_sid] = did;
              gt_sid_to_dump[gt_fired_sid] = did;
            }
            for (const auto & r : msnap.resolved_shots) {
              auto mit = recon_sid_to_dump.find(r.shot_id);
              if (mit != recon_sid_to_dump.end()) {
                const uint64_t did = mit->second;
                recon_sid_to_dump.erase(mit);
                auto pit = pending_dumps.find(did);
                if (pit != pending_dumps.end()) {
                  pit->second.has_recon = true;
                  pit->second.recon_res = r;
                  flush_dump_if_ready(did);
                }
              }
            }
            for (const auto & r : gsnap.resolved_shots) {
              auto mit = gt_sid_to_dump.find(r.shot_id);
              if (mit != gt_sid_to_dump.end()) {
                const uint64_t did = mit->second;
                gt_sid_to_dump.erase(mit);
                auto pit = pending_dumps.find(did);
                if (pit != pending_dumps.end()) {
                  pit->second.has_gt = true;
                  pit->second.gt_res = r;
                  flush_dump_if_ready(did);
                }
              }
            }
          }

          view.stamp_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
          view.muzzle_yaw = muzzle_ypr[0];
          view.muzzle_pitch = muzzle_ypr[1];
          view.command_yaw = command.yaw;
          view.command_pitch = command.pitch;
          view.ref_yaw = recon_ref_yaw;
          view.ref_pitch = recon_ref_pitch;
          view.control = active_control;
          view.shoot = active_fire;
          view.aim_valid = plan.control;
          if (plan.control) {
            view.aim_x = planner->debug_xyza[0];
            view.aim_y = planner->debug_xyza[1];
            view.aim_z = planner->debug_xyza[2];
          }
          view.shots = msnap.shots;
          view.hits = msnap.hits;
          view.resolved_shots = msnap.resolved;
          view.hit_rate = msnap.hit_rate;
          view.fire_duty = msnap.fire_duty;
          view.yaw_err_rms = msnap.yaw_err_rms;
          view.has_sim_metrics = has_sim_rt || has_gt;
          if (has_sim_rt) {
            const uint32_t sim_shots = sim_fire_tracker.shots_since_reset(sim_rt);
            const uint32_t sim_resolved = sim_fire_tracker.resolved_since_reset(sim_rt);
            const uint32_t sim_hits = sim_fire_tracker.hits_since_reset(sim_rt);
            view.sim_shots = sim_shots;
            view.sim_hits = sim_hits;
            view.sim_resolved_shots = sim_resolved;
            view.sim_hit_rate =
              (sim_resolved > 0) ? (static_cast<double>(sim_hits) / sim_resolved) : 0.0;
          } else if (has_gt) {
            view.sim_shots = gsnap.shots;
            view.sim_hits = gsnap.hits;
            view.sim_resolved_shots = gsnap.resolved;
            view.sim_hit_rate = gsnap.hit_rate;
          }
          if (!gt_plates.empty()) {
            view.has_gt_target = true;
            Eigen::Vector3d gt_c = Eigen::Vector3d::Zero();
            view.gt_armors.reserve(gt_plates.size());
            for (const auto & gp : gt_plates) {
              gt_c += gp.center;
              view.gt_armors.push_back({gp.center.x(), gp.center.y(), gp.center.z(), gp.yaw});
            }
            gt_c /= static_cast<double>(gt_plates.size());
            view.gt_target_center = {gt_c.x(), gt_c.y(), gt_c.z()};
          }
          view.bullets = msnap.bullets;
          view.hit_events.clear();
          view.hit_events.reserve(msnap.recent_hits.size());
          for (const auto & h : msnap.recent_hits) {
            view.hit_events.push_back({h.id, h.x, h.y, h.z, h.armor_id});
          }
          if (corrector) view.corrector_json = corrector->status().dump();
          viewer.publish(pub_img, view);
          plan_frames++;

          if (now - last_plan_report >= std::chrono::seconds(1)) {
            int vf = vis_frames.exchange(0);
            int pf = plan_frames.exchange(0);
            const double p_v = (diag_ticks > 0) ? (100.0 * diag_valid / diag_ticks) : 0.0;
            const double d_geo = (diag_valid > 0) ? (100.0 * diag_geo / diag_valid) : 0.0;
            const double d_conf = (diag_geo > 0) ? (100.0 * diag_conf / diag_geo) : 0.0;
            const double d_edge = (diag_valid > 0) ? (100.0 * diag_edge / diag_valid) : 0.0;
            auto vec_mean = [](const std::vector<double> & v) {
              if (v.empty()) return 0.0;
              return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
            };
            auto vec_med = [](std::vector<double> v) {
              if (v.empty()) return 0.0;
              std::sort(v.begin(), v.end());
              return v[v.size() / 2];
            };
            const double sy_tot_mean = vec_mean(win_sig_y_tot);
            const double sy_tot_med = vec_med(win_sig_y_tot);
            const double sy_ekf_mean = vec_mean(win_sig_y_ekf);
            const double sy_ekf_med = vec_med(win_sig_y_ekf);
            const double qxy_mean = vec_mean(win_q_xy);
            const double qxy_med = vec_med(win_q_xy);
            const double qw_mean = vec_mean(win_q_w);
            const double qw_med = vec_med(win_q_w);
            const double lxy_pct =
              (win_lam_cnt > 0) ? (100.0 * win_lam_xy_hit / win_lam_cnt) : 0.0;
            const double lw_pct =
              (win_lam_cnt > 0) ? (100.0 * win_lam_w_hit / win_lam_cnt) : 0.0;
            win_sig_y_tot.clear();
            win_sig_y_ekf.clear();
            win_q_xy.clear();
            win_q_w.clear();
            win_lam_cnt = 0;
            win_lam_xy_hit = 0;
            win_lam_w_hit = 0;
            tools::logger()->info(
              "[Sim] 视觉 {} FPS / 规划 {} Hz，检出装甲 {}，跟踪目标 {}，control={} "
              "cmd_yaw={:.1f}° cmd_pitch={:.1f}° muzzle_yaw={:.1f}° muzzle_pitch={:.1f}° "
              "dist={:.3f}m bearing={:.1f}° w={:.2f} r={:.3f} id={} "
              "recon_hit={:.1f}%({}/{}) sim_hit={:.1f}%({}/{}) "
              "fire_duty={:.1f}% [P(V)={:.1f}% D_geo={:.1f}% D_conf={:.1f}% D_edge={:.1f}%] yaw_rms={:.2f}° gt_dxy=({:+.3f},{:+.3f})m v_self={:.2f}m/s roll={:.1f}° "
              "sig_y={:.4f}/{:.4f}(med {:.4f}/{:.4f}) q=({:.1f},{:.1f},med {:.1f}/{:.1f}) lam=({:.1f}%,{:.1f}%)",
              vf, pf, armor_count, opt_target.has_value() ? 1 : 0, command.control,
              command.yaw * 180 / M_PI, command.pitch * 180 / M_PI, muzzle_ypr[0] * 180 / M_PI,
              muzzle_ypr[1] * 180 / M_PI, distance, target_bearing,
              opt_target.has_value() ? opt_target->ekf_x()[7] : 0.0,
              opt_target.has_value() ? opt_target->ekf_x()[8] : 0.0,
              opt_target.has_value() ? opt_target->last_id : -1, msnap.hit_rate * 100.0, msnap.hits,
              msnap.resolved, view.sim_hit_rate * 100.0, view.sim_hits, view.sim_resolved_shots,
              msnap.fire_duty * 100.0, p_v, d_geo, d_conf, d_edge, msnap.yaw_err_rms * 180 / M_PI,
              last_gt_dxy.x(), last_gt_dxy.y(), self_vel.norm(), gimbal_ypr[2] * 180 / M_PI,
              sy_tot_mean, sy_ekf_mean, sy_tot_med, sy_ekf_med, qxy_mean, qw_mean, qxy_med, qw_med,
              lxy_pct, lw_pct);
            last_plan_report = now;
            if (enable_profile) prof.dump_and_clear();
          }
        }

        const auto now_after = std::chrono::steady_clock::now();
        if (enable_profile) {
          const double exec_ms =
            std::chrono::duration<double, std::milli>(now_after - tick_start).count();
          std::lock_guard<std::mutex> lk(prof.mtx);
          prof.plan_exec_ms.push_back(exec_ms);
        }
        if (next_tick > now_after) {
          // 混合定时：提前 500us 结束 sleep_until，末段短自旋消除 Linux CFS 唤醒抖动
          constexpr auto kSpinWindow = std::chrono::microseconds(500);
          if (next_tick - now_after > kSpinWindow) {
            std::this_thread::sleep_until(next_tick - kSpinWindow);
          }
          while (std::chrono::steady_clock::now() < next_tick) {
            std::this_thread::yield();
          }
        } else {
          next_tick = now_after;
        }
      }
    });
  }

  auto last_vis_tp = std::chrono::steady_clock::time_point{};
  double vision_fps_ema = 0.0;
  while (!exiter.exit()) {
    camera.read(img, timestamp);
    if (exiter.exit()) break;
    const auto t_after_read = std::chrono::steady_clock::now();
    // 视觉主循环实测帧率（帧间隔 EMA），供网页相机画面左上角显示；同时供 profile vis_dt 复用
    const double vis_dt_s = (last_vis_tp.time_since_epoch().count() > 0)
                              ? tools::delta_time(t_after_read, last_vis_tp)
                              : 0.0;
    if (vis_dt_s > 1e-4 && vis_dt_s < 0.5) {
      const double fps = 1.0 / vis_dt_s;
      vision_fps_ema = (vision_fps_ema <= 0.0) ? fps : (0.9 * vision_fps_ema + 0.1 * fps);
    }
    last_vis_tp = t_after_read;
    auto q = camera.gimbal_quaternion();

    solver.set_R_gimbal2world(q);
    const auto img_sim_tp = sim_tp(camera.timestamp_ns());
    Eigen::Vector3d gimbal_ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);
    Eigen::Matrix3d R_muzzle2world = camera.muzzle_quaternion().toRotationMatrix();
    Eigen::Vector3d muzzle_ypr = tools::eulers(R_muzzle2world, 2, 1, 0);
    // 弹道闭环的虚拟弹丸出膛点：daedalus 生成弹丸时用 gimbal.rotation() * launch_offset.translation，
    // 即含 pose_correction 25° 的云台旋转（实测与 solver.R_gimbal2world() * muzzle_in_gimbal 吻合到 0.1 mm，
    // 与 R_muzzle2world * muzzle_in_gimbal 相差前向 4.5 cm / 垂直 1.7 cm）。MUZZLE_ORIGIN_ROT=muzzle 还原旧算法。
    // 规划线程的 muzzle_origin 仍沿用 R_muzzle2world 基准，不随之改变。
    Eigen::Vector3d muzzle_origin = R_muzzle2world * camera.muzzle_in_gimbal();
    static const bool origin_by_muzzle = [] {
      const char * e = std::getenv("MUZZLE_ORIGIN_ROT");
      return e && std::string(e) == "muzzle";
    }();
    const Eigen::Vector3d corrector_origin =
      origin_by_muzzle ? muzzle_origin
                       : Eigen::Vector3d(q.toRotationMatrix() * camera.muzzle_in_gimbal());

    double gimbal_yaw_vel = 0.0;
    double gimbal_pitch_vel = 0.0;
    double muzzle_yaw_vel = 0.0;
    double muzzle_pitch_vel = 0.0;
    if (last_rate_ts_ns != 0 && camera.timestamp_ns() > last_rate_ts_ns) {
      const double dt = static_cast<double>(camera.timestamp_ns() - last_rate_ts_ns) * 1e-9;
      if (dt > 1e-4 && dt < 0.2) {
        gimbal_yaw_vel = tools::limit_rad(gimbal_ypr[0] - last_gimbal_ypr[0]) / dt;
        gimbal_pitch_vel = (gimbal_ypr[1] - last_gimbal_ypr[1]) / dt;
        muzzle_yaw_vel = tools::limit_rad(muzzle_ypr[0] - last_muzzle_ypr[0]) / dt;
        muzzle_pitch_vel = (muzzle_ypr[1] - last_muzzle_ypr[1]) / dt;
      }
    }
    last_gimbal_ypr = gimbal_ypr;
    last_muzzle_ypr = muzzle_ypr;
    const Eigen::Vector3d self_vel_true = camera.chassis_vel_world();
    const Eigen::Vector3d self_acc_true = camera.chassis_acc_world();
    const double chassis_wz_true = camera.chassis_wz();
    Eigen::Vector3d self_vel = self_vel_true;
    Eigen::Vector3d self_acc_meas = self_acc_true;
    double chassis_wz_meas = chassis_wz_true;
    double extra_chassis_age_s = 0.0;
    if (sim_chassis_link_enabled) {
      const uint64_t now_ns = camera.timestamp_ns();
      const uint64_t period_ns =
        (sim_chassis_rate_hz > 1.0) ? static_cast<uint64_t>(1e9 / sim_chassis_rate_hz) : 0ULL;
      if (period_ns == 0 || last_chassis_tx_ns == 0 || now_ns >= last_chassis_tx_ns + period_ns) {
        last_chassis_tx_ns = now_ns;
        const double j_ms = (sim_chassis_jitter_ms > 0.0) ? chassis_jitter_dist(chassis_link_rng) : 0.0;
        const double d_ms = std::max(0.0, sim_chassis_delay_ms + j_ms);
        chassis_link_q.push_back(ChassisLinkSample{
          now_ns + static_cast<uint64_t>(d_ms * 1e6), now_ns, self_vel_true, self_acc_true,
          chassis_wz_true});
      }
      while (!chassis_link_q.empty() && chassis_link_q.front().deliver_ts_ns <= now_ns) {
        const auto & s = chassis_link_q.front();
        rx_self_vel = s.vel;
        rx_self_acc = s.acc;
        rx_chassis_wz = s.wz;
        rx_chassis_age_ms =
          (now_ns >= s.sample_ts_ns) ? static_cast<double>(now_ns - s.sample_ts_ns) * 1e-6 : 0.0;
        chassis_link_q.pop_front();
      }
      self_vel = rx_self_vel;
      self_acc_meas = rx_self_acc;
      chassis_wz_meas = rx_chassis_wz;
      extra_chassis_age_s = rx_chassis_age_ms * 1e-3;
    }
    const int64_t obs_ts_ns = static_cast<int64_t>(camera.timestamp_ns());
    const Eigen::Vector3d c_rpy = camera.chassis_rpy();
    const bool c_rpy_finite = c_rpy.allFinite();
    Eigen::Quaterniond q_WB = Eigen::Quaterniond::Identity();
    if (c_rpy_finite) {
      q_WB =
        Eigen::AngleAxisd(c_rpy[2], Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(c_rpy[1], Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(c_rpy[0], Eigen::Vector3d::UnitX());
    }
    if (sim_synth_imu) {
      // 合成独立 MEMS 6 轴 IMU + 2D 车体系轮速 (vx_B, vy_B)，兼容平地与斜坡
      const Eigen::Vector3d v_B = q_WB.toRotationMatrix().transpose() * self_vel;
      base_motion_est.update_velocity_body_2d(obs_ts_ns, q_WB, v_B.head<2>());
      // Gauss-Markov 低频零偏 + 独立白噪声（典型消费级 MEMS 200 ug/sqrt(Hz) @ 100Hz）
      synth_imu_bias = 0.999 * synth_imu_bias +
                       Eigen::Vector3d(
                         synth_imu_rw(synth_imu_rng), synth_imu_rw(synth_imu_rng),
                         synth_imu_rw(synth_imu_rng));
      const Eigen::Vector3d g_W(0.0, 0.0, -9.80665);
      const Eigen::Vector3d f_B =
        q_WB.toRotationMatrix().transpose() * (self_acc_meas - g_W) + synth_imu_bias +
        Eigen::Vector3d(
          synth_imu_noise(synth_imu_rng), synth_imu_noise(synth_imu_rng),
          synth_imu_noise(synth_imu_rng));
      base_motion_est.update_acceleration_body(obs_ts_ns, q_WB, f_B, -g_W);
    } else {
      // 兼容舵轮/全向轮/轮腿通用接口：仅补接底盘姿态与 Z 轴角速度，不改变 update_velocity 观测与噪声
      if (c_rpy_finite) {
        const Eigen::Vector3d omega_B = std::isfinite(chassis_wz_meas)
                                          ? Eigen::Vector3d(0.0, 0.0, chassis_wz_meas)
                                          : Eigen::Vector3d::Zero();
        base_motion_est.set_attitude(q_WB, omega_B);
      }
      base_motion_est.update_velocity(obs_ts_ns, self_vel);
      // 注：daedalus 的 chassis_observation.accel_xyz_mps2 目前是同源 v_body 差分，
      // 按 math-reasoner 审查结论默认不作为独立 KF 观测重复融合；待接入真实独立 IMU 加速度后设
      // SIM_FUSE_CHASSIS_ACC=1 开启（同时间戳更新，不再加 +1000ns 伪偏移）。
      static const bool fuse_chassis_acc = [] {
        const char * v = std::getenv("SIM_FUSE_CHASSIS_ACC");
        return v && std::string(v) == "1";
      }();
      if (fuse_chassis_acc) {
        base_motion_est.update_acceleration(obs_ts_ns, self_acc_meas);
      }
    }
    const auto base_est = base_motion_est.estimate();
    static bool logged_base_normal = false;
    if (!logged_base_normal) {
      logged_base_normal = true;
      tools::logger()->info(
        "[Sim] BaseMotion 姿态首帧透传至 SelfMotion: synth_imu={}, rpy_finite={}, "
        "normal_valid={}, base_normal_w=({:.4f},{:.4f},{:.4f})",
        sim_synth_imu, c_rpy_finite, base_est.normal_valid, base_est.normal_w.x(),
        base_est.normal_w.y(), base_est.normal_w.z());
    }
    last_rate_ts_ns = camera.timestamp_ns();
    (void)extra_chassis_age_s;

    if (corrector) {
      // 实机同源：每帧把当前 muzzle 姿态与世界系速度推入历史缓冲；launch_count 跳变时由 AimCorrector
      // 按 fire_delay 回溯出膛瞬间姿态与速度，并做动基座位移梯形积分补偿。
      corrector->push_pose(img_sim_tp, R_muzzle2world, corrector_origin, self_vel);
      {
        Eigen::Vector3d dbg_odom = camera.gimbal_in_world();
        camera.client().peek_odom_pos(dbg_odom);
        corrector->set_debug_frame(camera.frame_seq(), dbg_odom);
      }
      corrector->update(img, img_sim_tp, solver);
    }

    // 诊断：PLATFORM_DBG=高度,边长,距离。把平台顶面角点按相机外参/内参投到图上存盘，
    // 与渲染出的平台边缘比较，单独检验相机链路（与弹丸无关）。默认关闭。
    static const char * plat_dbg = std::getenv("PLATFORM_DBG");
    static int plat_dbg_n = 0;
    if (plat_dbg && ++plat_dbg_n == 300) {
      double ph = 0, ps = 0, pd = 0;
      std::sscanf(plat_dbg, "%lf,%lf,%lf", &ph, &ps, &pd);
      Eigen::Vector3d odom = camera.gimbal_in_world();
      camera.client().peek_odom_pos(odom);
      cv::Mat dbg = img.clone();
      const double xn = pd - ps / 2, xf = pd + ps / 2, h2 = ps / 2;
      const Eigen::Vector3d pts[4] = {
        {xn, h2, ph}, {xn, -h2, ph}, {xf, h2, ph}, {xf, -h2, ph}};
      tools::logger()->info("[PlatDbg] odom=({:.3f},{:.3f},{:.3f})", odom.x(), odom.y(), odom.z());
      for (const auto & pw : pts) {
        cv::Point2f px;
        if (solver.world2pixel(pw - odom, px)) {
          cv::drawMarker(dbg, px, {255, 0, 255}, cv::MARKER_CROSS, 30, 1);
          tools::logger()->info("[PlatDbg] ({:.2f},{:.2f},{:.2f}) -> px=({:.1f},{:.1f})", pw.x(), pw.y(), pw.z(), px.x, px.y);
        }
      }
      cv::imwrite("/tmp/opencode/plat_dbg.png", dbg);
    }

    const auto t_det0 = std::chrono::steady_clock::now();
    const Eigen::Vector3d chassis_rpy = camera.chassis_rpy();
    const double chassis_wz = sim_chassis_link_enabled ? chassis_wz_meas : camera.chassis_wz();
    const cv::Rect focus_roi = tracker.focus_roi(img.size(), timestamp, self_vel);
    auto armors = detector.detect(img, focus_roi);
    const auto t_det1 = std::chrono::steady_clock::now();
    // KI-005 诊断：EKF_DUMP=路径 时缓存前 500 帧 tracker 输入输出，第 500 帧一次性写盘（避免逐帧 IO 扰动时序）
    static const char * ekf_dump_path = std::getenv("EKF_DUMP");
    static std::ostringstream ekf_dump_buf;
    static int ekf_dump_n = 0;
    static const auto ekf_dump_t0 = timestamp;
    const bool ekf_dumping = ekf_dump_path && ekf_dump_n < 500;
    if (ekf_dumping) {
      ekf_dump_buf << "F," << std::chrono::duration_cast<std::chrono::nanoseconds>(timestamp - ekf_dump_t0).count()
                   << "," << q.w() << "," << q.x() << "," << q.y() << "," << q.z() << "," << self_vel.x()
                   << "," << self_vel.y() << "," << self_vel.z() << "," << armors.size() << "\n";
      for (const auto & a : armors) {
        ekf_dump_buf << "A," << a.color << "," << a.name << "," << a.type << "," << a.priority << ","
                     << a.confidence << "," << a.class_id;
        for (const auto & pt : a.points) ekf_dump_buf << "," << pt.x << "," << pt.y;
        ekf_dump_buf << "\n";
      }
    }
    auto targets = tracker.track(armors, timestamp, true, self_vel);
    if (ekf_dumping) {
      if (targets.empty()) {
        ekf_dump_buf << "T,0\n";
      } else {
        const auto x = targets.front().ekf_x();
        ekf_dump_buf << "T,1";
        for (int i = 0; i < x.size(); ++i) ekf_dump_buf << "," << x[i];
        ekf_dump_buf << "\n";
      }
      if (++ekf_dump_n == 500) std::ofstream(ekf_dump_path) << ekf_dump_buf.str();
    }
    const auto t_trk1 = std::chrono::steady_clock::now();

    if (enable_profile) {
      using Ms = std::chrono::duration<double, std::milli>;
      const auto rt = camera.last_read_timing();
      std::lock_guard<std::mutex> lk(prof.mtx);
      if (vis_dt_s > 1e-4) prof.vis_dt_ms.push_back(vis_dt_s * 1000.0);
      prof.pace_ms.push_back(rt.pace_ms);
      prof.wait_ms.push_back(rt.wait_ms);
      prof.recv_ms.push_back(rt.recv_ms);
      prof.model_ms.push_back(rt.model_ms);
      prof.detect_ms.push_back(Ms(t_det1 - t_det0).count());
      prof.track_ms.push_back(Ms(t_trk1 - t_det1).count());
    }

    const bool need_view = viewer.has_clients();
    cv::Mat pub_frame;
    if (need_view) {
      const bool has_focus_roi = (focus_roi.width < img.cols || focus_roi.height < img.rows);
      pub_frame = img.clone();
      if (has_focus_roi) {
        cv::rectangle(pub_frame, focus_roi, cv::Scalar(220, 220, 40), 1, cv::LINE_AA);
      }
      if (corrector) {
        const Eigen::Vector3d dir = R_muzzle2world.col(0);
        const double m_yaw = std::atan2(dir.y(), dir.x());
        const double m_pitch = std::atan2(dir.z(), std::hypot(dir.x(), dir.y()));
        auto_aim::AimCorrector::draw_ballistic(
          pub_frame, solver, m_yaw, m_pitch, bullet_speed, air_k, 0.8, {0, 220, 0}, 1,
          corrector->muzzle_z_offset());
        corrector->draw(pub_frame, solver, img_sim_tp);
      }
    }

    tools::ViewerFrame view;
    if (need_view) {
      view.stamp_ns = camera.timestamp_ns();
      view.vision_fps = vision_fps_ema;
      view.gimbal_yaw = gimbal_ypr[0];
      view.gimbal_pitch = gimbal_ypr[1];
      view.muzzle_yaw = muzzle_ypr[0];
      view.muzzle_pitch = muzzle_ypr[1];
      {
        const Eigen::Vector3d self_w = camera.gimbal_in_world();
        view.self_pos = {self_w.x(), self_w.y(), self_w.z()};
        const Eigen::Vector3d cam_g = camera.camera_in_gimbal();
        if (cam_g.norm() > 1e-4) view.camera_in_gimbal = {cam_g.x(), cam_g.y(), cam_g.z()};
        const Eigen::Vector3d muz_g = camera.muzzle_in_gimbal();
        if (muz_g.norm() > 1e-4) view.muzzle_in_gimbal = {muz_g.x(), muz_g.y(), muz_g.z()};
      }
      for (const auto & armor : armors) {
        if (armor.points.size() != 4) continue;
        std::array<double, 8> points{};
        for (int i = 0; i < 4; ++i) {
          points[i * 2] = armor.points[i].x;
          points[i * 2 + 1] = armor.points[i].y;
        }
        view.detections.push_back(points);
      }
      if (!targets.empty()) {
        auto & target = targets.front();
        const auto ekf_x = target.ekf_x();
        view.tracked = true;
        view.target_name = auto_aim::ARMOR_NAMES[target.name];
        view.target_is_big = (target.armor_type == auto_aim::ArmorType::big);
        view.target_center = {ekf_x[0], ekf_x[2], ekf_x[4]};
        view.target_vel = {ekf_x[1], ekf_x[3], ekf_x[5]};
        view.target_w = ekf_x[7];
        view.current_armor = target.last_id;
        for (auto & a : target.armor_xyzayp_list()) {
          view.armors.push_back({a[0], a[1], a[2], a[3], a[4], a[5]});
          auto projected = solver.reproject_armor(
            a.head(3), a[3], target.armor_type, target.name, a[4], a[5]);
          std::array<double, 8> pixels{};
          for (int i = 0; i < 4 && i < static_cast<int>(projected.size()); ++i) {
            pixels[i * 2] = projected[i].x;
            pixels[i * 2 + 1] = projected[i].y;
          }
          view.armor_pixels.push_back(pixels);
        }
      }
    }

    if (use_planner) {
      {
        std::lock_guard<std::mutex> lk(shared.mtx);
        shared.ready = true;
        shared.frame_gen++;
        shared.frame_seq = camera.frame_seq();
        shared.sim_ts_ns = camera.timestamp_ns();
        shared.wall_ts = timestamp;
        shared.gimbal_ypr = gimbal_ypr;
        shared.muzzle_ypr = muzzle_ypr;
        shared.gimbal_q = q;
        shared.muzzle_q = camera.muzzle_quaternion();
        shared.gimbal_yaw_vel = gimbal_yaw_vel;
        shared.gimbal_pitch_vel = gimbal_pitch_vel;
        shared.muzzle_yaw_vel = muzzle_yaw_vel;
        shared.muzzle_pitch_vel = muzzle_pitch_vel;
        shared.R_muzzle2world = R_muzzle2world;
        shared.muzzle_origin = muzzle_origin;
        // Planner::muzzle_offset_in_world 用 R_muzzle2world 旋转 muzzle_in_gimbal，
        // 这里换算到炮口系（吸收 pose_correction 25° 偏置），与 muzzle_origin 严格对齐。
        shared.muzzle_in_gimbal = R_muzzle2world.transpose() * muzzle_origin;
        shared.self_vel = self_vel;
        shared.self_acc = base_est.acceleration_W;
        shared.has_base_cov_va = base_est.initialized && base_est.velocity_valid;
        shared.base_cov_va = base_est.covariance_pva.block<6, 6>(3, 3);
        shared.base_jerk_psd = base_motion_est.config().jerk_psd;
        shared.base_acc_tau_s = base_motion_est.config().acc_tau_s;
        shared.base_normal_w = base_est.normal_w;
        shared.base_normal_valid = base_est.normal_valid;
        shared.chassis_rpy = chassis_rpy;
        shared.chassis_wz = chassis_wz;
        shared.target = targets.empty() ? std::nullopt : std::optional<auto_aim::Target>(targets.front());
        shared.view_base = std::move(view);
        shared.img = pub_frame;
        shared.armor_count = armors.size();
      }
      vis_frames++;
      continue;
    }

    // Aimer + Shooter 单线程路径
    io::Command command = aimer.aim(targets, timestamp, bullet_speed);
    command.shoot = shooter.shoot(command, aimer, targets, muzzle_ypr);

    double distance = 0;
    double target_front = 0;
    double target_bearing = 0;
    std::vector<tools::SimArmorPlate> sim_plates;
    if (!targets.empty()) {
      const auto & target = targets.front();
      auto state = target.ekf_x();
      distance = std::hypot(state[0], state[2]);
      target_front = distance - state[8];
      target_bearing = std::atan2(state[2], state[0]) * 180 / M_PI;
      const bool is_big = (target.armor_type == auto_aim::ArmorType::big);
      const double plate_w = is_big ? 0.230 : 0.135;
      const double plate_h = is_big ? 0.127 : 0.125;
      const double mount_pitch =
        (target.name == auto_aim::ArmorName::outpost) ? (-15.0 * M_PI / 180.0)
                                                      : (15.0 * M_PI / 180.0);
      for (const auto & a : target.armor_xyzayp_list()) {
        tools::SimArmorPlate p;
        p.center = a.head<3>();
        p.yaw = a[3];
        p.ring_roll = a[4];
        p.ring_pitch = a[5];
        p.mount_pitch = mount_pitch;
        p.width = plate_w;
        p.height = plate_h;
        sim_plates.push_back(p);
      }
    }
    gimbal.send(
      command, distance, camera.timestamp_ns(), 0.0, 0.0, 0.0, 0.0, std::nullopt, chassis_wz);

    if (gimbal_log.is_open()) {
      tools::GimbalLogSample sample;
      sample.t_sec = static_cast<double>(camera.timestamp_ns()) * 1e-9;
      sample.sim_ts_ns = camera.timestamp_ns();
      sample.frame_seq = camera.frame_seq();
      sample.new_meas = true;
      sample.control = command.control;
      sample.fire = command.shoot;
      sample.distance_m = distance;
      sample.bullet_speed = bullet_speed;
      sample.gimbal_q = camera.muzzle_quaternion();
      sample.gimbal_yaw = muzzle_ypr[0];
      sample.gimbal_pitch = muzzle_ypr[1];
      sample.gimbal_yaw_vel = muzzle_yaw_vel;
      sample.gimbal_pitch_vel = muzzle_pitch_vel;
      sample.muzzle_yaw = muzzle_ypr[0];
      sample.muzzle_pitch = muzzle_ypr[1];
      sample.muzzle_yaw_vel = muzzle_yaw_vel;
      sample.muzzle_pitch_vel = muzzle_pitch_vel;
      sample.cmd_yaw = command.yaw;
      sample.cmd_pitch = command.pitch;
      sample.ref_yaw = command.yaw;
      sample.ref_pitch = command.pitch;
      sample.target_yaw = command.yaw;
      sample.target_pitch = command.pitch;
      gimbal_log.write(sample);
    }

    const double t_sec = static_cast<double>(camera.timestamp_ns()) * 1e-9;
    io::talos::SimRuntimeState sim_rt{};
    const bool has_sim_rt = camera.client().peek_runtime_state(sim_rt);
    const bool sim_following = sim_rt.following;
    const bool do_reset = reset_metrics_req.exchange(false, std::memory_order_acq_rel);
    if (do_reset) {
      metrics.reset();
      gt_metrics.reset();
      if (has_sim_rt) sim_fire_tracker.reset_to(sim_rt);
    }
    const int sim_new_shots = (has_sim_rt && !do_reset) ? sim_fire_tracker.step(sim_rt) : 0;

    if (corrector && sim_new_shots > 0) {
      // 实机同源：发射反馈时刻用 runtime_state 发射帧时间戳 sim_rt.timestamp_ns（与出膛姿态同帧），
      // 姿态由 AimCorrector 按 fire_delay 回溯历史；不用当前帧 img_sim_tp（可能比发射帧晚）
      const auto t_feedback = sim_tp(sim_rt.timestamp_ns);
      const double stop_r = (distance > 0.8) ? std::max(0.6, target_front - 0.30) : 25.0;
      for (int i = 0; i < sim_new_shots; ++i)
        corrector->add_shot(t_feedback, bullet_speed, air_k, stop_r);
      last_corr_shot = t_feedback;
    }

    const bool active_control = command.control && sim_following;
    const bool active_fire = (sim_following && command.shoot) || sim_rt.manual_shoot;
    auto msnap = metrics.update(
      t_sec, muzzle_ypr, active_control, command.yaw, command.pitch, active_fire, bullet_speed,
      sim_plates, muzzle_origin, self_vel, nullptr, has_sim_rt ? sim_new_shots : -1);

    std::vector<io::talos::GroundTruthRobot> gt_robots;
    Eigen::Vector3d live_odom = camera.gimbal_in_world();
    camera.client().peek_odom_pos(live_odom);
    const bool has_gt = camera.client().peek_ground_truth(gt_robots);
    tools::SimMetricsSnapshot gsnap{};
    if (has_gt) {
      auto gt_plates = build_gt_plates(gt_robots, live_odom, sim_plates);
      gsnap = gt_metrics.update(
        t_sec, muzzle_ypr, active_control, command.yaw, command.pitch, active_fire, bullet_speed,
        gt_plates, muzzle_origin, self_vel, nullptr, has_sim_rt ? sim_new_shots : -1);
      if (!gt_plates.empty()) {
        view.has_gt_target = true;
        Eigen::Vector3d gt_c = Eigen::Vector3d::Zero();
        view.gt_armors.reserve(gt_plates.size());
        for (const auto & gp : gt_plates) {
          gt_c += gp.center;
          view.gt_armors.push_back({gp.center.x(), gp.center.y(), gp.center.z(), gp.yaw});
        }
        gt_c /= static_cast<double>(gt_plates.size());
        view.gt_target_center = {gt_c.x(), gt_c.y(), gt_c.z()};
      }
    }

    view.command_yaw = command.yaw;
    view.command_pitch = command.pitch;
    view.ref_yaw = command.yaw;
    view.ref_pitch = command.pitch;
    view.control = active_control;
    view.shoot = active_fire;
    view.aim_valid = aimer.debug_aim_point.valid;
    if (view.aim_valid) {
      view.aim_x = aimer.debug_aim_point.xyza[0];
      view.aim_y = aimer.debug_aim_point.xyza[1];
      view.aim_z = aimer.debug_aim_point.xyza[2];
    }
    view.shots = msnap.shots;
    view.hits = msnap.hits;
    view.resolved_shots = msnap.resolved;
    view.hit_rate = msnap.hit_rate;
    view.fire_duty = msnap.fire_duty;
    view.yaw_err_rms = msnap.yaw_err_rms;
    view.has_sim_metrics = has_sim_rt || has_gt;
    if (has_sim_rt) {
      const uint32_t sim_shots = sim_fire_tracker.shots_since_reset(sim_rt);
      const uint32_t sim_resolved = sim_fire_tracker.resolved_since_reset(sim_rt);
      const uint32_t sim_hits = sim_fire_tracker.hits_since_reset(sim_rt);
      view.sim_shots = sim_shots;
      view.sim_hits = sim_hits;
      view.sim_resolved_shots = sim_resolved;
      view.sim_hit_rate =
        (sim_resolved > 0) ? (static_cast<double>(sim_hits) / sim_resolved) : 0.0;
    } else if (has_gt) {
      view.sim_shots = gsnap.shots;
      view.sim_hits = gsnap.hits;
      view.sim_resolved_shots = gsnap.resolved;
      view.sim_hit_rate = gsnap.hit_rate;
    }
    view.bullets = msnap.bullets;
    view.hit_events.clear();
    view.hit_events.reserve(msnap.recent_hits.size());
    for (const auto & h : msnap.recent_hits) {
      view.hit_events.push_back({h.id, h.x, h.y, h.z, h.armor_id});
    }
    if (corrector) view.corrector_json = corrector->status().dump();
    viewer.publish(pub_frame, view);
    vis_frames++;

    auto now = std::chrono::steady_clock::now();
    if (now - last_report > std::chrono::seconds(1)) {
      int vf = vis_frames.exchange(0);
      tools::logger()->info(
        "[Sim] {} 帧/秒，检出装甲 {}，跟踪目标 {}，control={} cmd_yaw={:.1f}° cmd_pitch={:.1f}° "
        "muzzle_yaw={:.1f}° muzzle_pitch={:.1f}° dist={:.3f}m bearing={:.1f}° "
        "w={:.2f} r={:.3f} id={} hit_rate={:.1f}%({}/{}) yaw_rms={:.2f}°",
        vf, armors.size(), targets.size(), command.control, command.yaw * 180 / M_PI,
        command.pitch * 180 / M_PI, muzzle_ypr[0] * 180 / M_PI, muzzle_ypr[1] * 180 / M_PI,
        distance, target_bearing, targets.empty() ? 0.0 : targets.front().ekf_x()[7],
        targets.empty() ? 0.0 : targets.front().ekf_x()[8],
        targets.empty() ? -1 : targets.front().last_id, msnap.hit_rate * 100.0, msnap.hits,
        msnap.resolved, msnap.yaw_err_rms * 180 / M_PI);
      last_report = now;
    }
  }

  quit = true;
  if (plan_thread.joinable()) plan_thread.join();
  return 0;
}
