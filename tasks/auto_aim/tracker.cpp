#include "tracker.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdlib>
#include <tuple>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Tracker::Tracker(const std::string & config_path, Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now()),
  omni_target_priority_{ArmorPriority::fifth}
{
  auto yaml = YAML::LoadFile(config_path);
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>();
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>();
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>();
  normal_temp_lost_count_ = max_temp_lost_count_;
  use_uvl_ekf_ = yaml["use_uvl_ekf"] ? yaml["use_uvl_ekf"].as<bool>() : true;
  use_focus_roi_ = yaml["use_focus_roi"] ? yaml["use_focus_roi"].as<bool>() : true;
  use_adaptive_spin_q_ =
    yaml["use_adaptive_spin_q"] ? yaml["use_adaptive_spin_q"].as<bool>() : true;
  adaptive_spin_mode_ = yaml["adaptive_spin_mode"] ? yaml["adaptive_spin_mode"].as<int>()
                                                   : (use_adaptive_spin_q_ ? 1 : 0);
  spin_alpha_lookahead_gain_ =
    yaml["spin_alpha_lookahead_gain"] ? yaml["spin_alpha_lookahead_gain"].as<double>() : 0.0;
  if (yaml["iae_gain"]) iae_gain_ = yaml["iae_gain"].as<double>();
  if (yaml["iae_tau_down_xy"]) iae_tau_down_xy_ = yaml["iae_tau_down_xy"].as<double>();
  if (yaml["iae_tau_down_w"]) iae_tau_down_w_ = yaml["iae_tau_down_w"].as<double>();
  if (yaml["q_xy_max"]) q_xy_max_ = yaml["q_xy_max"].as<double>();
  if (yaml["q_w_max"]) q_w_max_ = yaml["q_w_max"].as<double>();
  if (yaml["ou_lambda"]) ou_lambda_ = yaml["ou_lambda"].as<double>();
  use_harmonic_predictor_ =
    yaml["use_harmonic_predictor"] ? yaml["use_harmonic_predictor"].as<bool>() : false;
  harmonic_omega_lag_s_ =
    yaml["harmonic_omega_lag_s"] ? yaml["harmonic_omega_lag_s"].as<double>() : 0.025;
  trans_predictor_cfg_.enabled =
    yaml["use_trans_predictor"] ? yaml["use_trans_predictor"].as<bool>() : false;
  if (yaml["trans_mu_ground"]) trans_predictor_cfg_.mu_ground = yaml["trans_mu_ground"].as<double>();
  if (yaml["trans_burst_factor"])
    trans_predictor_cfg_.burst_factor = yaml["trans_burst_factor"].as<double>();
  if (yaml["trans_tau_a"]) trans_predictor_cfg_.tau_a = yaml["trans_tau_a"].as<double>();
  if (yaml["trans_pos_lag_s"])
    trans_predictor_cfg_.pos_lag_s = yaml["trans_pos_lag_s"].as<double>();
  if (yaml["trans_enable_harmonic"])
    trans_predictor_cfg_.enable_harmonic = yaml["trans_enable_harmonic"].as<bool>();
  if (auto mn = yaml["ekf_measurement_noise"]; mn && mn.IsMap()) {
    if (mn["enabled"]) uvl_noise_cfg_.enabled = mn["enabled"].as<bool>();
    if (mn["variance_scale"]) uvl_noise_cfg_.variance_scale = mn["variance_scale"].as<double>();
    if (mn["uv_floor_px"]) uvl_noise_cfg_.uv_floor_px = mn["uv_floor_px"].as<double>();
    if (mn["uv_scale"]) uvl_noise_cfg_.uv_scale = mn["uv_scale"].as<double>();
    if (mn["length_floor_px"]) uvl_noise_cfg_.length_floor_px = mn["length_floor_px"].as<double>();
    if (mn["length_scale"]) uvl_noise_cfg_.length_scale = mn["length_scale"].as<double>();
    if (mn["angle_floor_rad"]) uvl_noise_cfg_.angle_floor_rad = mn["angle_floor_rad"].as<double>();
    if (mn["angle_endpoint_sigma_px"])
      uvl_noise_cfg_.angle_endpoint_sigma_px = mn["angle_endpoint_sigma_px"].as<double>();
    if (mn["angle_min_rad"]) uvl_noise_cfg_.angle_min_rad = mn["angle_min_rad"].as<double>();
    if (mn["angle_max_rad"]) uvl_noise_cfg_.angle_max_rad = mn["angle_max_rad"].as<double>();
    if (mn["angle_min_length_px"])
      uvl_noise_cfg_.angle_min_length_px = mn["angle_min_length_px"].as<double>();
    if (mn["diff_sigma_m"]) uvl_noise_cfg_.diff_sigma_m = mn["diff_sigma_m"].as<double>();
    uvl_noise_profile_ = uvl_noise_cfg_.enabled ? "yaml" : "base";
  }
  if (const char * env = std::getenv("UVL_R_PROFILE"); env != nullptr && env[0] != '\0') {
    const std::string prof(env);
    if (apply_uvl_noise_profile(prof, uvl_noise_cfg_)) {
      uvl_noise_profile_ = prof;
    } else {
      tools::logger()->warn("[Tracker] 未知 UVL_R_PROFILE='{}'，忽略并保留当前配置", prof);
    }
  }
  if (const char * vs = std::getenv("UVL_R_VAR_SCALE"); vs != nullptr && vs[0] != '\0') {
    char * end = nullptr;
    const double v = std::strtod(vs, &end);
    if (end != vs && std::isfinite(v) && v > 0.0) {
      uvl_noise_cfg_.variance_scale = v;
    } else {
      tools::logger()->warn("[Tracker] 无效 UVL_R_VAR_SCALE='{}'，忽略并保留当前配置", vs);
    }
  }
  tools::logger()->info(
    "[Tracker] 观测模式: {} | UVL_R_PROFILE={} (enabled={}, var_scale={:.3f}) | 动态聚焦 ROI: {} | "
    "门控变速 Q: mode={} (tau_down=({:.2f},{:.2f})) | 二阶前瞻增益: {:.2f} | 谐波预测: {} | 平移旁路预测: {}",
    use_uvl_ekf_ ? "UVL+Diff 图像重投影" : "YPDA PnP 位姿",
    uvl_noise_profile_,
    uvl_noise_cfg_.enabled,
    uvl_noise_cfg_.enabled ? uvl_noise_cfg_.variance_scale : 0.5,
    use_focus_roi_ ? "开启" : "关闭",
    adaptive_spin_mode_,
    iae_tau_down_xy_,
    iae_tau_down_w_,
    spin_alpha_lookahead_gain_,
    use_harmonic_predictor_ ? "开启" : "关闭",
    trans_predictor_cfg_.enabled ? "开启" : "关闭");
}

cv::Rect Tracker::focus_roi(
  const cv::Size & img_size, std::chrono::steady_clock::time_point now,
  const Eigen::Vector3d & self_vel) const
{
  const cv::Rect full_rect(0, 0, img_size.width, img_size.height);
  if (!use_focus_roi_) return full_rect;
  if (state_ != "tracking" && state_ != "temp_lost") return full_rect;
  if (!target_.isinit || target_.ekf_x().size() < 13) return full_rect;
  // 前哨站为静止建筑，单板切换周期约 0.834s，保持聚焦放大 ROI 覆盖完整换板周期，避免退回全图导致远距像素骤缩
  const double lost_timeout_s = (target_.name == ArmorName::outpost) ? 0.85 : 0.25;
  return target_.focus_roi(solver_, img_size, now, lost_timeout_s, 1.0, self_vel);
}

std::string Tracker::state() const { return state_; }

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, bool use_enemy_color,
  const Eigen::Vector3d & self_vel)
{
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }
  // 过滤掉非我方装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });

  // 过滤前哨站顶部装甲板
  // armors.remove_if([this](const auto_aim::Armor & a) {
  //   return a.name == ArmorName::outpost &&
  //          solver_.oupost_reprojection_error(a, 27.5 * CV_PI / 180.0) <
  //            solver_.oupost_reprojection_error(a, -15 * CV_PI / 180.0);
  // });

  // 优先选择靠近图像中心的装甲板
  armors.sort([](const Armor & a, const Armor & b) {
    cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
    auto distance_1 = cv::norm(a.center - img_center);
    auto distance_2 = cv::norm(b.center - img_center);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort(
    [](const auto_aim::Armor & a, const auto_aim::Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t, self_vel);
  }

  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {};
  }

  // 收敛效果检测：
  if (
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
    (0.4 * target_.ekf().window_size)) {
    tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {};
  }

  if (state_ == "lost") return {};

  std::list<Target> targets = {target_};
  return targets;
}

std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  omniperception::DetectionResult switch_target{std::list<Armor>(), t, 0, 0};
  omniperception::DetectionResult temp_target{std::list<Armor>(), t, 0, 0};
  if (!detection_queue.empty()) {
    temp_target = detection_queue.front();
  }

  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  // 优先选择靠近图像中心的装甲板
  armors.sort([](const Armor & a, const Armor & b) {
    cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
    auto distance_1 = cv::norm(a.center - img_center);
    auto distance_2 = cv::norm(b.center - img_center);
    return distance_1 < distance_2;
  });

  // 按优先级排序，优先级最高在首位(优先级越高数字越小，1的优先级最高)
  armors.sort([](const Armor & a, const Armor & b) { return a.priority < b.priority; });

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  // 此时主相机画面中出现了优先级更高的装甲板，切换目标
  else if (state_ == "tracking" && !armors.empty() && armors.front().priority < target_.priority) {
    found = set_target(armors, t);
    tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[armors.front().name]);
  }

  // 此时全向感知相机画面中出现了优先级更高的装甲板，切换目标
  else if (
    state_ == "tracking" && !temp_target.armors.empty() &&
    temp_target.armors.front().priority < target_.priority && target_.convergened()) {
    state_ = "switching";
    switch_target = omniperception::DetectionResult{
      temp_target.armors, t, temp_target.delta_yaw, temp_target.delta_pitch};
    omni_target_priority_ = temp_target.armors.front().priority;
    found = false;
    tools::logger()->debug("omniperception find higher priority target");
  }

  else if (state_ == "switching") {
    found = !armors.empty() && armors.front().priority == omni_target_priority_;
  }

  else if (state_ == "detecting" && pre_state_ == "switching") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  pre_state_ = state_;
  // 更新状态机
  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {switch_target, {}};  // 返回switch_target和空的targets
  }

  if (state_ == "lost") return {switch_target, {}};  // 返回switch_target和空的targets

  std::list<Target> targets = {target_};
  return {switch_target, targets};
}

void Tracker::state_machine(bool found)
{
  if (state_ == "lost") {
    if (!found) return;

    state_ = "detecting";
    detect_count_ = 1;
  }

  else if (state_ == "detecting") {
    if (found) {
      detect_count_++;
      if (detect_count_ >= min_detect_count_) state_ = "tracking";
    } else {
      detect_count_ = 0;
      state_ = "lost";
    }
  }

  else if (state_ == "tracking") {
    if (found) return;

    temp_lost_count_ = 1;
    state_ = "temp_lost";
  }

  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) state_ = "lost";
    }
  }

  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
    } else {
      temp_lost_count_++;
      if (target_.name == ArmorName::outpost)
        //前哨站的temp_lost_count需要设置的大一些
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      else
        max_temp_lost_count_ = normal_temp_lost_count_;

      if (temp_lost_count_ > max_temp_lost_count_) state_ = "lost";
    }
  }
}

bool Tracker::set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  if (armors.empty()) return false;

  auto & armor = armors.front();
  solver_.solve(armor);

  // 根据兵种优化初始化参数。
  // 1 号是英雄：四块大装甲，90° 分布。只有 3/4/5 号的大装甲才是平衡两板。
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1, 0.04, 0.04}};
    target_ = Target(armor, t, 0.2, 2, P0_dig);
  }

  else if (armor.name == ArmorName::outpost) {
    // KI-002：复用 x[9]/x[10] 在线估计板 1/板 2 相对板 0 的高度差（P0=0.09 -> 1σ=0.30m）
    Eigen::VectorXd P0_dig{{1, 4, 1, 4, 1, 4, 0.4, 100, 1e-4, 0.09, 0.09, 0, 0}};
    target_ = Target(armor, t, 0.2765, 3, P0_dig);
  }

  else if (armor.name == ArmorName::base) {
    Eigen::VectorXd P0_dig{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0, 0, 0}};
    target_ = Target(armor, t, 0.3205, 3, P0_dig);
  }

  else {
    // 后两维是装甲环 roll/pitch。初始方差约 12°，允许斜面，但不会被单帧法向拉飞。
    // 1 号英雄的装甲环比步兵大，初值用 0.25 m，仍由观测在线修正，不写入四块板各自半径。
    // r/l/h 按制作规范 S121/S124 给合理先验方差（std 约 0.03/0.10/0.07 m），
    // 避免单板 UVL 观测把深度残差对半灌进 r/l 导致首帧即 r<0 发散。
    // KI-005：只看到单板时 r 与 w 不可分（仅 w*r 可观测），r 先验过宽会锁进 r≈0.11、w≈16 的错解。
    // r 的 std 取 0.03 m，规则内步兵/重装（r 约 0.12~0.35 m）实测均能收敛。
    // r 初值取常规步兵/英雄中位数（0.23 / 0.26 m），std 取 0.04 m（P0=0.0016），
    // 既覆盖 0.15~0.35 m 实车半径范围，又防止单板阶段滑向 KI-005 错解。
    const double radius = armor.name == ArmorName::one ? 0.26 : 0.23;
    Eigen::VectorXd P0_dig{{1, 4, 1, 4, 1, 4, 0.4, 25, 0.0016, 0.01, 0.005, 0.04, 0.04}};
    target_ = Target(armor, t, radius, 4, P0_dig);
  }

  target_.set_adaptive_spin_mode(adaptive_spin_mode_);
  target_.set_alpha_lookahead_gain(spin_alpha_lookahead_gain_);
  target_.set_adaptive_q_params(iae_gain_, q_xy_max_, q_w_max_, ou_lambda_);
  target_.set_iae_tau_down(iae_tau_down_xy_, iae_tau_down_w_);
  target_.set_harmonic_predictor(use_harmonic_predictor_, harmonic_omega_lag_s_);
  target_.set_trans_predictor_config(trans_predictor_cfg_);
  target_.set_uvl_noise_config(uvl_noise_cfg_);
  return true;
}

bool Tracker::update_target(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t,
  const Eigen::Vector3d & self_vel)
{
  target_.predict(t, self_vel);

  int found_count = 0;
  double min_x = 1e10;  // 画面最左侧
  for (const auto & armor : armors) {
    if (armor.name != target_.name || armor.type != target_.armor_type) continue;
    found_count++;
    min_x = armor.center.x < min_x ? armor.center.x : min_x;
  }

  if (found_count == 0) return false;

  if (use_uvl_ekf_) {
    std::vector<Armor *> same_armors;
    for (auto & armor : armors) {
      if (armor.name != target_.name || armor.type != target_.armor_type) continue;
      same_armors.push_back(&armor);
    }
    return target_.update_uvl(same_armors, solver_);
  }

  bool updated = false;
  for (auto & armor : armors) {
    if (armor.name != target_.name || armor.type != target_.armor_type) continue;

    solver_.solve(armor);
    // solve() 里的 yaw 优化按固定 15° 搜索，斜面上有两个代价接近的极小值。
    // 这里先按位置选出当前板，再用该板的预测 yaw 消歧，板面 yaw 仍进 EKF。
    // 状态、观测、雅可比都不变。
    if (target_.update(armor, solver_)) updated = true;
  }

  return updated;
}

}  // namespace auto_aim