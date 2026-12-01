#!/usr/bin/env bash
# 增量编译本地自包含仿真器（.sim/daedalus -> .rust/target/release/daedalus）。
# 固定 RUSTFLAGS / PKG_CONFIG / CARGO_TARGET_DIR，保证改动 src/ 后增量编译只需数秒。
#
# 用法：
#   ./scripts/build_daedalus.sh            # 编译 release 版 daedalus
#   ./scripts/build_daedalus.sh --check    # 仅做 cargo check

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

SIM_SRC="${ROOT_DIR}/.sim/daedalus"
if [[ ! -f "${SIM_SRC}/Cargo.toml" ]]; then
  echo "[错误] 未找到本地仿真源码目录: ${SIM_SRC}" >&2
  exit 1
fi

export RUSTUP_HOME="${ROOT_DIR}/.rust/rustup"
export CARGO_HOME="${ROOT_DIR}/.rust/cargo"
export CARGO_TARGET_DIR="${ROOT_DIR}/.rust/target"
export PATH="${CARGO_HOME}/bin:${PATH}"
export PKG_CONFIG_SYSROOT_DIR="${ROOT_DIR}/.sys/root"
export PKG_CONFIG_PATH="${ROOT_DIR}/.sys/root/usr/lib/x86_64-linux-gnu/pkgconfig:${ROOT_DIR}/.sys/root/usr/share/pkgconfig"
export LIBRARY_PATH="${ROOT_DIR}/.sys/lib:${ROOT_DIR}/.sys/root/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
export RUSTFLAGS="-L native=${ROOT_DIR}/.sys/lib"

cd "${SIM_SRC}"
if [[ "${1:-}" == "--check" ]]; then
  echo "[daedalus] cargo check..."
  cargo check --release --bin daedalus
else
  echo "[daedalus] 增量编译 release 版..."
  cargo build --release --bin daedalus
  ls -lh "${CARGO_TARGET_DIR}/release/daedalus"
fi
