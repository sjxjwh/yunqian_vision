#!/usr/bin/env bash
# 无人值守仿真评估与多模态采样脚本（供 AI Agent 闭环调参使用）。
# 自动拉起 daedalus + sim_standard，等待预热后抓取 WebViewer 遥测摘要与标注关键帧，最后自动清理全部进程。
#
# 用法示例:
#   ./scripts/sim_eval_run.sh
#   ./scripts/sim_eval_run.sh --dist 4.0 --duration 8 --out /tmp/opencode/sim_eval_4m
#   ./scripts/sim_eval_run.sh --config configs/sim.yaml --no-spin

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG="configs/sim.yaml"
OUT_DIR="/tmp/opencode/sim_eval"
WARMUP=4
DURATION=8
ENEMY_DIST="${DAEDALUS_ENEMY_DIST:-3.0}"
ENEMY_LATERAL="${DAEDALUS_ENEMY_LATERAL:-0.0}"
AUTO_SPIN="${DAEDALUS_AUTO_SPIN:-1}"
EXTRA_ARGS=()

usage() {
  cat <<EOF
用法: $(basename "$0") [选项] [透传给 run_sim.sh 的参数...]

选项:
  -c, --config FILE   视觉配置文件（默认: configs/sim.yaml）
  -o, --out DIR       输出目录（默认: /tmp/opencode/sim_eval）
  --warmup SEC        预热秒数（默认: 4）
  --duration SEC      采样秒数（默认: 8）
  --dist M            敌方车距离（默认: 3.0）
  --lateral M         敌方车横向偏移（默认: 0.0）
  --no-spin           关闭敌方小陀螺（默认开启）
  -h, --help          显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--config) CONFIG="$2"; shift 2 ;;
    -o|--out) OUT_DIR="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --dist) ENEMY_DIST="$2"; shift 2 ;;
    --lateral) ENEMY_LATERAL="$2"; shift 2 ;;
    --no-spin) AUTO_SPIN=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "${OUT_DIR}"
SIM_WRAPPER_LOG="${OUT_DIR}/run_sim.log"
METRICS_CSV="${OUT_DIR}/metrics.csv"

RUN_PID=""
cleanup() {
  pkill -TERM -x sim_standard 2>/dev/null || true
  pkill -TERM -x daedalus 2>/dev/null || true
  if [[ -n "${RUN_PID}" ]] && kill -0 "${RUN_PID}" 2>/dev/null; then
    kill -TERM "${RUN_PID}" 2>/dev/null || true
  fi
  sleep 0.8
  pkill -KILL -x sim_standard 2>/dev/null || true
  pkill -KILL -x daedalus 2>/dev/null || true
  if [[ -n "${RUN_PID}" ]]; then
    wait "${RUN_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# 清理可能残留的旧实例，避免端口 8090 或共享内存冲突
pkill -x sim_standard 2>/dev/null || true
pkill -x daedalus 2>/dev/null || true
sleep 0.5

export DAEDALUS_SCENE="${DAEDALUS_SCENE:-simple}"
export DAEDALUS_ENEMY_DIST="${ENEMY_DIST}"
export DAEDALUS_ENEMY_LATERAL="${ENEMY_LATERAL}"
export DAEDALUS_AUTO_SPIN="${AUTO_SPIN}"
export DAEDALUS_AUTO_AIM="${DAEDALUS_AUTO_AIM:-1}"
export DAEDALUS_GIMBAL_PITCH="${DAEDALUS_GIMBAL_PITCH:--25}"

cd "${ROOT_DIR}"
./scripts/run_sim.sh -c "${CONFIG}" --log="${METRICS_CSV}" "${EXTRA_ARGS[@]}" >"${SIM_WRAPPER_LOG}" 2>&1 &
RUN_PID=$!

# 等待 WebViewer 端口就绪后再预热
for _ in $(seq 1 50); do
  if ! kill -0 "${RUN_PID}" 2>/dev/null; then
    echo "[错误] run_sim.sh 提前退出，最后 30 行日志：" >&2
    tail -n 30 "${SIM_WRAPPER_LOG}" >&2 || true
    exit 1
  fi
  if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', 8090), 0.3); s.close()" 2>/dev/null; then
    break
  fi
  sleep 0.4
done

if [[ "${WARMUP}" -gt 0 ]]; then
  sleep "${WARMUP}"
fi

python3 "${ROOT_DIR}/tools/sim_agent_probe.py" \
  --wait --wait-timeout 15 \
  --duration "${DURATION}" \
  --out "${OUT_DIR}"

echo "[sim_eval] 完成 | 摘要: ${OUT_DIR}/summary.json | 指标CSV: ${METRICS_CSV}"
