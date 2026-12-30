#!/usr/bin/env bash
# 三号步兵（standard3-orin：张紧同步带 Yaw + 连杆 Pitch）一键标定引导与自测入口。
#
# 用法示例：
#   ./scripts/calib_standard3.sh --mode checklist
#   ./scripts/calib_standard3.sh --mode self-test
#   ./scripts/calib_standard3.sh --mode serial
#   ./scripts/calib_standard3.sh --mode sysid
#   ./scripts/calib_standard3.sh --mode imu
#   ./scripts/calib_standard3.sh --mode belt
#   ./scripts/calib_standard3.sh --mode ballistic
#   ./scripts/calib_standard3.sh --mode noise

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="checklist"

usage() {
  cat <<EOF
用法: $(basename "$0") [--mode MODE]

可选模式 (MODE):
  checklist   打印三号步兵完整安全标定流程与编译/录包/门控清单（默认）
  self-test   依次运行 3 个零依赖标定脚本的 --self-test 并汇总 PASS/FAIL
  serial      串口稳定性检查与原始日志采集命令
  imu         IMU 零偏/漂移/符号/重力与 frame_dt 硬门控检查命令
  belt        同步带柔性模态（Yaw）与连杆回差/滞回（Pitch）辨识命令
  sysid       串联 real_gimbal_sysid + tools/fit_gimbal_tf.py 的安全辨识命令
  ballistic   多距离静态弹道与偏置解耦标定命令（tools/fit_static_ballistic.py）
  noise       装甲板灯条尺寸复核与 ekf_measurement_noise/IAE YAML 生成命令
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage
      exit 2
      ;;
  esac
done

print_safety_banner() {
  cat <<'EOF'
========================================================================
  三号步兵 (standard3-orin: 张紧同步带 Yaw + 连杆 Pitch) 安全红线提醒
  1. 实车启动必须强制带: --no-fire --sync-record=auto
  2. 机械软限位: Pitch [-20°, +30°]，辨识前确认云台四周无遮挡、摩擦轮已关闭
  3. Orin NX 编译: cmake -B build -DWITH_OPENVINO=OFF（确认零 libopenvino 依赖）
  4. 联盟赛老装甲板默认: 0.135 / 0.230 / 0.056 m，勿将 sim.yaml 专属值覆写进实车
  5. URDF 参考 (RL_WheelLeg): J_yaw≈0.0097 / J_pitch≈0.0075 kg·m², Pitch 平行四杆 1:1；轮腿底盘 disp_q_normal_ratio 首轮保持 1.0
  6. 当前仅打印/执行离线标定引导，不会自动修改 configs/standard3.yaml
========================================================================
EOF
}

run_self_tests() {
  local failed=0
  local summary=()
  local scripts=(
    "tools/calib_belt_flex.py"
    "tools/calib_imu_health.py"
    "tools/calib_armor_and_noise.py"
  )

  for s in "${scripts[@]}"; do
    echo ""
    echo ">>> 运行自测: python3 ${s} --self-test"
    if python3 "${ROOT_DIR}/${s}" --self-test; then
      summary+=("PASS  ${s}")
    else
      summary+=("FAIL  ${s}")
      failed=1
    fi
  done

  echo ""
  echo "================ 自测汇总 ================"
  for line in "${summary[@]}"; do
    echo "  ${line}"
  done
  echo "=========================================="
  return "${failed}"
}

print_serial() {
  cat <<'EOF'
[Stage 0] 串口通信稳定性与日志采集（只收不发 / 安全 mode=0）:
  # 1. 只收不发 20s 并导出 CSV（供 calib_imu_health.py 复查）
  python3 tools/test_gimbal_serial.py --port /dev/ttyACM0 --duration 20 --csv serial_log.csv

  # 2. 双向 100 Hz 安全压测（mode=0 不驱动云台）
  python3 tools/test_gimbal_serial.py --port /dev/ttyACM0 --tx-hz 100 --duration 60

  # 3. 安全启动自瞄并同步录包（强制 --no-fire 与 --sync-record=auto）
  ./scripts/run_standard.sh -c configs/standard3.yaml --no-fire --web --sync-record=auto
EOF
}

print_imu() {
  cat <<'EOF'
[Stage 0 / Stage 2] IMU 零偏 / 漂移 / 符号 / 重力 / frame_dt 硬门控检查:
  # 1. 检查 SyncRecorder 同步录包目录（自动读取 imu.csv + frames.csv，验证 P95-P50 < 0.5 ms）
  python3 tools/calib_imu_health.py logs/sync_YYYY-MM-DD_HH-MM-SS/

  # 2. 单独检查串口日志或指定 frames.csv
  python3 tools/calib_imu_health.py serial_log.csv
  python3 tools/calib_imu_health.py imu.csv --frames frames.csv --angle-unit auto

  # 判定标准：只有四元数模长正常、符号一致、漂移率 <= 1.0 °/min 时才建议 use_euler_q: false
EOF
}

print_belt() {
  cat <<'EOF'
[Stage 4 前置] 同步带柔性模态 (Yaw) 与连杆回差/滞回 (Pitch) 辨识:
  # 1. 单 CSV（含 t, imu_pos, imu_vel, enc_pos, enc_vel, 可选 axis/cmd）
  python3 tools/calib_belt_flex.py belt_yaw.csv --axis yaw --angle-unit rad --gear-ratio 1.0
  python3 tools/calib_belt_flex.py linkage_pitch.csv --axis pitch --angle-unit deg --gear-ratio 1.0

  # 2. 双 CSV 自动重采样对齐（例如 IMU 1000Hz 与电机编码器 CSV）
  python3 tools/calib_belt_flex.py --imu imu.csv --enc enc.csv --axis yaw --gear-ratio 1.0 --angle-unit rad

  # 若列名非默认，可用 --col-t / --col-imu-pos / --col-imu-vel / --col-enc-pos / --col-enc-vel 覆盖
  # 若检出 f_r ∈ [25, 100] Hz，按建议核对陷波中心频率与 max_yaw_acc
EOF
}

print_sysid() {
  cat <<'EOF'
[Stage 4] 串联 real_gimbal_sysid + tools/fit_gimbal_tf.py（安全限位辨识）:
  # 1. Orin NX 无 OpenVINO 编译（零 libopenvino 依赖）
  cmake -B build -DWITH_OPENVINO=OFF
  cmake --build build --target standard_mpc real_gimbal_sysid -j$(nproc)
  ldd build/standard_mpc | grep -i openvino || echo "OK: 零 libopenvino 依赖"

  # 2. 运行一键辨识（脚本内自动调用 build/real_gimbal_sysid 并在结束后跑 tools/fit_gimbal_tf.py）
  #    安全提醒：确认周围无障碍、摩擦轮已关闭、Pitch 严格限制在 [-20°, +30°] 内
  ./tools/run_real_sysid.sh configs/standard3.yaml \
    --bus gimbal --mode full --axis both \
    --yaw-min -40 --yaw-max 40 \
    --pitch-min -18 --pitch-max 25 \
    --margin 2 --out gimbal_sysid_standard3.csv

  # 3. 离线单独复跑传递函数拟合与 6 项质量门控反查
  python3 tools/fit_gimbal_tf.py gimbal_sysid_standard3.csv
EOF
}

print_ballistic() {
  cat <<'EOF'
[Stage 5] 多距离静态弹道与零偏解耦标定:
  # 1. 生成采集模板 CSV
  python3 tools/fit_static_ballistic.py --init-csv static_ballistic_standard3.csv

  # 2. 按 2.0 / 3.5 / 5.5 m 静止打靶填写 CSV（实弹前确保已完成 Stage 1~4 且人工确认安全区）
  python3 tools/fit_static_ballistic.py static_ballistic_standard3.csv \
    --yaml configs/standard3.yaml --air-k 0.02043

  # 3. 闭环跟踪阶段先用安全调试模式（强制 --no-fire 与 --sync-record=auto）
  ./scripts/run_standard.sh -c configs/standard3.yaml --no-fire --web --sync-record=auto
EOF
}

print_noise() {
  cat <<'EOF'
[Stage 1 & Stage 2.5] 装甲板灯条卡尺复核 + EKF 观测噪声/IAE YAML 生成:
  # 1. 卡尺复核灯条物理中心距（联盟赛老装甲板默认 0.135 / 0.230 / 0.056 m）
  python3 tools/calib_armor_and_noise.py caliper --small-w 135 --big-w 230 --bar-len 56 \
    --pair 2.0:2.01 --pair 3.5:3.52 --pair 5.5:5.53

  # 2. 先运行 EKF 一致性审计并留存日志
  ./build/ekf_consistency_audit configs/standard3.yaml | tee ekf_audit_standard3.log

  # 3. 生成保守 Profile A / 候选 B_fix YAML（严禁与 iae_tau_down 同时修改）
  python3 tools/calib_armor_and_noise.py noise --audit-log ekf_audit_standard3.log --profile A --tau-level conservative
  python3 tools/calib_armor_and_noise.py noise --audit-log ekf_audit_standard3.log --profile B_fix --tau-level sim
EOF
}

case "${MODE}" in
  self-test)
    run_self_tests
    ;;
  checklist)
    print_safety_banner
    echo ""
    echo ">>> Orin NX 推荐编译命令:"
    echo "  cmake -B build -DWITH_OPENVINO=OFF && cmake --build build --target standard_mpc real_gimbal_sysid -j\$(nproc)"
    echo "  ./scripts/run_standard.sh -c configs/standard3.yaml --no-fire --web --sync-record=auto"
    echo ""
    print_serial
    echo ""
    print_imu
    echo ""
    print_belt
    echo ""
    print_sysid
    echo ""
    print_ballistic
    echo ""
    print_noise
    ;;
  serial)
    print_safety_banner
    echo ""
    print_serial
    ;;
  imu)
    print_safety_banner
    echo ""
    print_imu
    ;;
  belt)
    print_safety_banner
    echo ""
    print_belt
    ;;
  sysid)
    print_safety_banner
    echo ""
    print_sysid
    ;;
  ballistic)
    print_safety_banner
    echo ""
    print_ballistic
    ;;
  noise)
    print_safety_banner
    echo ""
    print_noise
    ;;
  *)
    echo "错误: 不支持的 --mode '${MODE}'" >&2
    usage
    exit 2
    ;;
esac
