#!/usr/bin/env python3
"""
三号步兵 IMU 健康度、零偏/漂移/符号/时间戳与编码器一致性检查脚本（纯 Python 3 标准库）。

兼容输入：
  - SyncRecorder 录制目录（自动读取目录内的 imu.csv 与 frames.csv）
  - SyncRecorder / 串口日志单个 CSV（兼容 t/ts_ns/t_ns/t_rel_s、q_w/q_x/q_y/q_z 或 qw/qx/qy/qz、
    yaw/pitch、yaw_vel/pitch_vel、可选 enc_yaw/enc_pitch、ax/ay/az、frame_dt_ms）

核心检查：
  1. 静止段角速度零偏与白噪声（deg/s, rad/s）；
  2. 四元数 vs 编码器一致性对比（符号检查、漂移率 °/min、时间延迟 ms），
     明确给出 configs/standard3.yaml 中 `use_euler_q` 能否从 true 切回 false 的建议；
  3. 若含 ax/ay/az，检查静止重力模长（目标 9.80665 m/s^2）与方向；
  4. 若含帧时间戳（frame_dt_ms 列或 --frames frames.csv），输出 P50/P95/P99/max
     并执行 SOP Stage 0 硬门控：`P95 - P50 < 0.5 ms`。

用法示例：
  python3 tools/calib_imu_health.py logs/sync_2026-12-25_12-00-00/
  python3 tools/calib_imu_health.py imu.csv --frames frames.csv
  python3 tools/calib_imu_health.py serial_log.csv
  python3 tools/calib_imu_health.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

RAD2DEG = 180.0 / math.pi
DEG2RAD = math.pi / 180.0
G_STD = 9.80665

TIME_COLS = ["t", "t_s", "t_sec", "t_rel_s", "time", "time_s", "ts_ns", "t_ns", "timestamp_ns", "timestamp"]
QW_COLS = ["q_w", "qw", "raw_qw", "rx_qw"]
QX_COLS = ["q_x", "qx", "raw_qx", "rx_qx"]
QY_COLS = ["q_y", "qy", "raw_qy", "rx_qy"]
QZ_COLS = ["q_z", "qz", "raw_qz", "rx_qz"]
YAW_COLS = ["yaw", "yaw_deg", "yaw_rad", "rx_yaw_deg"]
PITCH_COLS = ["pitch", "pitch_deg", "pitch_rad", "rx_pitch_up_deg"]
ROLL_COLS = ["roll", "roll_deg", "roll_rad"]
YAW_VEL_COLS = ["yaw_vel", "rx_yaw_vel_rad_s", "gz", "gyro_z", "wz"]
PITCH_VEL_COLS = ["pitch_vel", "rx_pitch_up_vel_rad_s", "gy", "gyro_y", "wy"]
ROLL_VEL_COLS = ["roll_vel", "gx", "gyro_x", "wx"]
ENC_YAW_COLS = ["enc_yaw", "enc_yaw_deg", "enc_yaw_rad", "encoder_yaw"]
ENC_PITCH_COLS = ["enc_pitch", "enc_pitch_deg", "enc_pitch_rad", "encoder_pitch"]
AX_COLS = ["ax", "acc_x", "accel_x"]
AY_COLS = ["ay", "acc_y", "accel_y"]
AZ_COLS = ["az", "acc_z", "accel_z"]
FRAME_DT_COLS = ["frame_dt_ms", "frame_dt"]


# ---------------------------------------------------------------------------
# Pure-stdlib math helpers
# ---------------------------------------------------------------------------

def percentile(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = max(0.0, min(1.0, p)) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, math.sqrt(max(0.0, var))


def unwrap_rad(angles: Sequence[float]) -> List[float]:
    if not angles:
        return []
    out = [angles[0]]
    offset = 0.0
    for i in range(1, len(angles)):
        d = angles[i] - angles[i - 1]
        while d > math.pi:
            offset -= 2.0 * math.pi
            d -= 2.0 * math.pi
        while d < -math.pi:
            offset += 2.0 * math.pi
            d += 2.0 * math.pi
        out.append(angles[i] + offset)
    return out


def quat_to_euler_zyx(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert unit quaternion (w, x, y, z) to ZYX Euler angles (yaw, pitch, roll) in rad."""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return 0.0, 0.0, 0.0
    w, x, y, z = w / n, x / n, y / n, z / n
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return yaw, pitch, roll


def linear_slope(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """Return (slope, intercept) of ordinary least-squares fit y = slope * x + intercept."""
    n = len(xs)
    if n < 2:
        return 0.0, ys[0] if ys else 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx < 1e-15:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def finite_diff(vals: Sequence[float], ts: Sequence[float]) -> List[float]:
    n = len(vals)
    if n < 2:
        return [0.0] * n
    out = [0.0] * n
    dt0 = max(1e-9, ts[1] - ts[0])
    out[0] = (vals[1] - vals[0]) / dt0
    for i in range(1, n - 1):
        dt = max(1e-9, ts[i + 1] - ts[i - 1])
        out[i] = (vals[i + 1] - vals[i - 1]) / dt
    dtn = max(1e-9, ts[-1] - ts[-2])
    out[-1] = (vals[-1] - vals[-2]) / dtn
    return out


def pearson_corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    ma = sum(a[:n]) / n
    mb = sum(b[:n]) / n
    sa = math.sqrt(sum((a[i] - ma) ** 2 for i in range(n)))
    sb = math.sqrt(sum((b[i] - mb) ** 2 for i in range(n)))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / (sa * sb)


def estimate_lag_ms(ref: Sequence[float], test: Sequence[float], dt: float, max_lag_ms: float = 30.0) -> Tuple[float, float]:
    """
    Estimate lag_ms where test(t) ≈ ref(t - lag_ms), allowing either +1 or -1 sign.
    Returns (lag_ms, signed_peak_corr).
    """
    n = min(len(ref), len(test))
    max_k = min(n // 4, max(1, int(round(max_lag_ms * 1e-3 / dt))))
    mr = sum(ref[:n]) / n
    mt = sum(test[:n]) / n
    r0 = [ref[i] - mr for i in range(n)]
    t0 = [test[i] - mt for i in range(n)]
    nr = math.sqrt(sum(v * v for v in r0))
    nt = math.sqrt(sum(v * v for v in t0))
    if nr < 1e-12 or nt < 1e-12:
        return 0.0, 0.0

    corrs: Dict[int, float] = {}
    best_k = 0
    best_c = 0.0
    for k in range(-max_k, max_k + 1):
        s = 0.0
        lo = max(0, k)
        hi = min(n, n + k)
        for i in range(lo, hi):
            s += t0[i] * r0[i - k]
        c = s / (nr * nt)
        corrs[k] = c
        if abs(c) > abs(best_c):
            best_c = c
            best_k = k

    frac = 0.0
    if -max_k < best_k < max_k:
        y_l = abs(corrs[best_k - 1])
        y_0 = abs(corrs[best_k])
        y_r = abs(corrs[best_k + 1])
        denom = y_l - 2.0 * y_0 + y_r
        if abs(denom) > 1e-12:
            frac = max(-0.5, min(0.5, 0.5 * (y_l - y_r) / denom))
    return (best_k + frac) * dt * 1000.0, best_c


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _pick(fields: Sequence[str], aliases: Sequence[str]) -> Optional[str]:
    lmap = {f.strip().lower(): f for f in fields}
    for a in aliases:
        if a.lower() in lmap:
            return lmap[a.lower()]
    return None


def _col_is_deg(col: str, unit_opt: str) -> bool:
    if unit_opt == "deg":
        return True
    if unit_opt == "rad":
        return False
    return "deg" in col.lower()


def _to_sec(vals: List[float], col_name: str) -> List[float]:
    if not vals:
        return []
    if "ns" in col_name.lower() or (len(vals) >= 2 and abs(vals[-1] - vals[0]) > 1e6):
        t0 = vals[0]
        return [(v - t0) * 1e-9 for v in vals]
    if "ms" in col_name.lower():
        t0 = vals[0]
        return [(v - t0) * 1e-3 for v in vals]
    t0 = vals[0]
    return [v - t0 for v in vals]


def _read_csv(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError(f"CSV 为空或缺少表头: {path}")
    return list(reader.fieldnames), list(reader)


def load_frames_dt_ms(path: str) -> List[float]:
    fields, rows = _read_csv(path)
    c_dt = _pick(fields, FRAME_DT_COLS)
    if c_dt:
        return [float(r[c_dt]) for r in rows if r.get(c_dt, "").strip() != ""]
    c_t = _pick(fields, TIME_COLS)
    if not c_t:
        raise ValueError(f"frames CSV 中未找到时间戳或 frame_dt 列: {fields}")
    ts = _to_sec([float(r[c_t]) for r in rows], c_t)
    return [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts)) if ts[i] >= ts[i - 1]]


def load_imu_dataset(path: str, frames_path: str = "", angle_unit: str = "auto") -> Dict[str, object]:
    if os.path.isdir(path):
        imu_path = os.path.join(path, "imu.csv")
        if not frames_path:
            cand = os.path.join(path, "frames.csv")
            if os.path.exists(cand):
                frames_path = cand
    else:
        imu_path = path

    fields, rows = _read_csv(imu_path)
    c_t = _pick(fields, TIME_COLS)
    if not c_t:
        raise ValueError(f"IMU CSV 缺少时间列，可用列: {fields}")
    t = _to_sec([float(r[c_t]) for r in rows], c_t)

    def read_opt(aliases: Sequence[str], is_angle: bool = False) -> Optional[List[float]]:
        col = _pick(fields, aliases)
        if not col:
            return None
        scale = DEG2RAD if (is_angle and _col_is_deg(col, angle_unit)) else 1.0
        vals = [float(r[col]) * scale for r in rows]
        return vals

    qw = read_opt(QW_COLS)
    qx = read_opt(QX_COLS)
    qy = read_opt(QY_COLS)
    qz = read_opt(QZ_COLS)
    quats = list(zip(qw, qx, qy, qz)) if (qw and qx and qy and qz) else None

    yaw = read_opt(YAW_COLS, is_angle=True)
    pitch = read_opt(PITCH_COLS, is_angle=True)
    roll = read_opt(ROLL_COLS, is_angle=True)
    yaw_vel = read_opt(YAW_VEL_COLS, is_angle=True)
    pitch_vel = read_opt(PITCH_VEL_COLS, is_angle=True)
    roll_vel = read_opt(ROLL_VEL_COLS, is_angle=True)
    enc_yaw = read_opt(ENC_YAW_COLS, is_angle=True)
    enc_pitch = read_opt(ENC_PITCH_COLS, is_angle=True)
    ax = read_opt(AX_COLS)
    ay = read_opt(AY_COLS)
    az = read_opt(AZ_COLS)

    frame_dt_ms: Optional[List[float]] = None
    if frames_path:
        frame_dt_ms = load_frames_dt_ms(frames_path)
    else:
        c_fdt = _pick(fields, FRAME_DT_COLS)
        if c_fdt:
            frame_dt_ms = [float(r[c_fdt]) for r in rows if r.get(c_fdt, "").strip() != ""]

    return {
        "source": imu_path,
        "t": t,
        "quats": quats,
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "yaw_vel": yaw_vel,
        "pitch_vel": pitch_vel,
        "roll_vel": roll_vel,
        "enc_yaw": enc_yaw,
        "enc_pitch": enc_pitch,
        "ax": ax,
        "ay": ay,
        "az": az,
        "frame_dt_ms": frame_dt_ms,
    }


# ---------------------------------------------------------------------------
# Core health analysis
# ---------------------------------------------------------------------------

def dt_summary(dts_ms: Sequence[float]) -> Dict[str, float]:
    pos = [d for d in dts_ms if d >= 0.0]
    if not pos:
        return {"count": 0, "mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "jitter": 0.0}
    m, s = mean_std(pos)
    p50 = percentile(pos, 0.50)
    p95 = percentile(pos, 0.95)
    p99 = percentile(pos, 0.99)
    return {
        "count": len(pos),
        "mean": m,
        "std": s,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max": max(pos),
        "jitter": p95 - p50,
    }


def analyze_imu_health(data: Dict[str, object], still_gyro_deg_s: float = 0.6) -> Dict[str, object]:
    t: List[float] = data["t"]  # type: ignore
    n = len(t)
    if n < 5:
        raise ValueError(f"有效样本过少: {n}")

    raw_dts_ms = [(t[i] - t[i - 1]) * 1000.0 for i in range(1, n)]
    non_monotonic = sum(1 for d in raw_dts_ms if d <= 0.0)
    imu_dt = dt_summary(raw_dts_ms)
    dt_med = max(1e-6, imu_dt["p50"] * 1e-3)

    # 1. Stationary mask detection using angular velocity magnitude
    yv: Optional[List[float]] = data.get("yaw_vel")  # type: ignore
    pv: Optional[List[float]] = data.get("pitch_vel")  # type: ignore
    rv: Optional[List[float]] = data.get("roll_vel")  # type: ignore
    quats: Optional[List[Tuple[float, float, float, float]]] = data.get("quats")  # type: ignore

    thresh_rad = still_gyro_deg_s * DEG2RAD
    mag_vel = [0.0] * n
    for i in range(n):
        s2 = 0.0
        if yv is not None:
            s2 += yv[i] ** 2
        if pv is not None:
            s2 += pv[i] ** 2
        if rv is not None:
            s2 += rv[i] ** 2
        mag_vel[i] = math.sqrt(s2)

    if yv is not None or pv is not None or rv is not None:
        still_idx = [i for i in range(n) if mag_vel[i] <= thresh_rad]
        if len(still_idx) < max(20, n // 20):
            # Fall back to quietest 20% samples
            order = sorted(range(n), key=lambda i: mag_vel[i])
            still_idx = sorted(order[: max(10, n // 5)])
    else:
        still_idx = list(range(n))

    gyro_stats: Dict[str, Dict[str, float]] = {}
    gyro_grade = "PASS"
    for name, arr in (("yaw_vel", yv), ("pitch_vel", pv), ("roll_vel", rv)):
        if arr is None:
            continue
        m_rad, s_rad = mean_std([arr[i] for i in still_idx])
        m_deg, s_deg = m_rad * RAD2DEG, s_rad * RAD2DEG
        gyro_stats[name] = {
            "bias_deg_s": m_deg,
            "noise_deg_s": s_deg,
            "bias_rad_s": m_rad,
            "noise_rad_s": s_rad,
        }
        if abs(m_deg) > 1.5:
            gyro_grade = "FAIL"
        elif abs(m_deg) > 0.5 and gyro_grade != "FAIL":
            gyro_grade = "WARN"

    # 2. Quaternion norm & Quat vs Encoder consistency
    q_norm_max_err: Optional[float] = None
    q_yaw: Optional[List[float]] = None
    q_pitch: Optional[List[float]] = None
    q_roll: Optional[List[float]] = None
    if quats is not None:
        q_norms = [math.sqrt(w * w + x * x + y * y + z * z) for w, x, y, z in quats]
        q_norm_max_err = max(abs(qn - 1.0) for qn in q_norms)
        eulers = [quat_to_euler_zyx(w, x, y, z) for w, x, y, z in quats]
        q_yaw = unwrap_rad([e[0] for e in eulers])
        q_pitch = unwrap_rad([e[1] for e in eulers])
        q_roll = unwrap_rad([e[2] for e in eulers])

    enc_yaw: Optional[List[float]] = data.get("enc_yaw")  # type: ignore
    enc_pitch: Optional[List[float]] = data.get("enc_pitch")  # type: ignore
    if enc_yaw is None and data.get("yaw") is not None and quats is not None:
        # In standard SyncRecorder/serial logs, yaw/pitch often come from motor encoder
        enc_yaw = data["yaw"]  # type: ignore
    if enc_pitch is None and data.get("pitch") is not None and quats is not None:
        enc_pitch = data["pitch"]  # type: ignore

    cmp_res: Dict[str, Dict[str, object]] = {}
    if quats is not None:
        for axis_name, qa, ea in (("yaw", q_yaw, enc_yaw), ("pitch", q_pitch, enc_pitch)):
            if qa is None or ea is None:
                continue
            ea_u = unwrap_rad(ea)
            dqa = finite_diff(qa, t)
            dea = finite_diff(ea_u, t)
            lag_ms, peak_c = estimate_lag_ms(dea, dqa, dt_med)
            if abs(peak_c) < 0.25:
                # Try angle correlation directly (for very slow drift/ramps)
                sign = 0
                corr_val = pearson_corr(ea_u, qa)
                if abs(corr_val) > 0.5:
                    sign = 1 if corr_val > 0 else -1
                else:
                    sign = 1  # Static; assume aligned
            else:
                sign = 1 if peak_c > 0 else -1

            # Drift rate on sign-aligned difference (deg/min)
            diff_deg = [(qa[i] - sign * ea_u[i]) * RAD2DEG for i in range(n)]
            # Shift-compensate drift regression using time in minutes
            t_min = [ti / 60.0 for ti in t]
            slope_deg_min, offset_deg = linear_slope(t_min, diff_deg)
            still_drift_deg_min = slope_deg_min
            if len(still_idx) >= 20 and (t[still_idx[-1]] - t[still_idx[0]]) >= 0.5:
                st_min = [t[i] / 60.0 for i in still_idx]
                st_diff = [diff_deg[i] for i in still_idx]
                still_drift_deg_min, _ = linear_slope(st_min, st_diff)

            cmp_res[axis_name] = {
                "sign": sign,
                "corr": peak_c,
                "lag_ms": lag_ms,
                "offset_deg": offset_deg,
                "drift_deg_per_min": slope_deg_min,
                "still_drift_deg_per_min": still_drift_deg_min,
            }

    # Recommend use_euler_q true -> false?
    euler_q_rec = "KEEP_TRUE"
    euler_q_reason = "未同时检测到四元数与编码器/参考角度，暂保持 use_euler_q: true。"
    if quats is not None and cmp_res:
        bad_norm = (q_norm_max_err is not None and q_norm_max_err > 0.01)
        bad_sign = any(v["sign"] < 0 for v in cmp_res.values())
        max_drift = max(abs(float(v["drift_deg_per_min"])) for v in cmp_res.values())
        if bad_norm:
            euler_q_rec = "KEEP_TRUE"
            euler_q_reason = f"四元数模长偏差过大 (max |‖q‖-1|={q_norm_max_err:.4f} > 0.01)，请保持 use_euler_q: true。"
        elif bad_sign:
            euler_q_rec = "KEEP_TRUE"
            euler_q_reason = "检测到四元数与编码器符号相反（-1），请先核对 R_gimbal2imu / pitch_up_positive 后再切换。"
        elif max_drift > 3.0:
            euler_q_rec = "KEEP_TRUE"
            euler_q_reason = f"漂移率过大 ({max_drift:.2f} °/min > 3.0 °/min)，请先校准下位机陀螺零偏，保持 use_euler_q: true。"
        elif max_drift > 1.0:
            euler_q_rec = "WARN_CALIB_FIRST"
            euler_q_reason = f"漂移率偏高 ({max_drift:.2f} °/min，介于 1~3 °/min)，建议先重做下位机零偏校准后再切 use_euler_q: false。"
        else:
            euler_q_rec = "CAN_SWITCH_FALSE"
            euler_q_reason = f"四元数模长正常、符号一致、漂移率低 ({max_drift:.2f} °/min <= 1.0 °/min)，可将 use_euler_q 切回 false！"

    # 3. Gravity check (ax/ay/az)
    ax: Optional[List[float]] = data.get("ax")  # type: ignore
    ay: Optional[List[float]] = data.get("ay")  # type: ignore
    az: Optional[List[float]] = data.get("az")  # type: ignore
    grav_res: Optional[Dict[str, object]] = None
    if ax is not None and ay is not None and az is not None:
        norms = [math.sqrt(ax[i] ** 2 + ay[i] ** 2 + az[i] ** 2) for i in still_idx]
        nm, ns = mean_std(norms)
        mx = sum(ax[i] for i in still_idx) / len(still_idx)
        my = sum(ay[i] for i in still_idx) / len(still_idx)
        mz = sum(az[i] for i in still_idx) / len(still_idx)
        vec_n = max(1e-9, math.sqrt(mx * mx + my * my + mz * mz))
        ux, uy, uz = mx / vec_n, my / vec_n, mz / vec_n
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, uz))))
        err = abs(nm - G_STD)
        if err <= 0.25 and tilt_deg <= 5.0:
            g_grade = "PASS"
        elif err <= 0.50 and tilt_deg <= 15.0:
            g_grade = "WARN"
        else:
            g_grade = "FAIL"
        grav_res = {
            "mean_norm": nm,
            "std_norm": ns,
            "err_norm": nm - G_STD,
            "unit_dir": (ux, uy, uz),
            "tilt_from_z_deg": tilt_deg,
            "grade": g_grade,
        }

    # 4. Frame dt hard gate: P95 - P50 < 0.5 ms (SOP Stage 0)
    frame_dt_raw: Optional[List[float]] = data.get("frame_dt_ms")  # type: ignore
    frame_res: Optional[Dict[str, object]] = None
    if frame_dt_raw:
        st = dt_summary(frame_dt_raw)
        frame_res = {
            **st,
            "gate_pass": st["jitter"] < 0.5,
            "gate_limit_ms": 0.5,
        }

    overall_fail = (
        gyro_grade == "FAIL"
        or non_monotonic > 0
        or (grav_res is not None and grav_res["grade"] == "FAIL")
        or (frame_res is not None and not frame_res["gate_pass"])
        or euler_q_rec == "KEEP_TRUE" and (q_norm_max_err is not None and q_norm_max_err > 0.01)
    )

    return {
        "source": data["source"],
        "n_samples": n,
        "duration_s": t[-1] - t[0],
        "non_monotonic": non_monotonic,
        "imu_dt_ms": imu_dt,
        "still_count": len(still_idx),
        "gyro_stats": gyro_stats,
        "gyro_grade": gyro_grade,
        "q_norm_max_err": q_norm_max_err,
        "q_vs_enc": cmp_res,
        "euler_q_rec": euler_q_rec,
        "euler_q_reason": euler_q_reason,
        "gravity": grav_res,
        "frame_dt": frame_res,
        "overall_pass": not overall_fail,
    }


def print_report(res: Dict[str, object]) -> None:
    idt = res["imu_dt_ms"]
    print("================ IMU 健康度与编码器一致性报告 ================")
    print(
        f"来源: {res['source']} | 样本: {res['n_samples']} | 时长: {res['duration_s']:.2f} s "
        f"| 静止样本: {res['still_count']}"
    )
    print(
        f"[IMU 时间戳] dt mean={idt['mean']:.3f}ms P50={idt['p50']:.3f}ms P95={idt['p95']:.3f}ms "
        f"P99={idt['p99']:.3f}ms max={idt['max']:.3f}ms | 非单调={res['non_monotonic']}"
    )

    if res["gyro_stats"]:
        print(f"[陀螺静止零偏 & 白噪声] ({res['gyro_grade']})")
        for name, st in res["gyro_stats"].items():
            print(
                f"  - {name:<9}: bias={st['bias_deg_s']:+.4f} °/s ({st['bias_rad_s']:+.6f} rad/s) "
                f"| std={st['noise_deg_s']:.4f} °/s ({st['noise_rad_s']:.6f} rad/s)"
            )
    else:
        print("[陀螺静止零偏 & 白噪声] 无角速度列，已跳过")

    if res["q_norm_max_err"] is not None:
        print(f"[四元数模长] max |‖q‖ - 1| = {res['q_norm_max_err']:.6f}")

    if res["q_vs_enc"]:
        print("[四元数 vs 编码器一致性]")
        for ax, st in res["q_vs_enc"].items():
            sign_s = "+1 (一致)" if st["sign"] > 0 else "-1 (反向!)" if st["sign"] < 0 else "0 (无相关)"
            print(
                f"  - {ax:<5}: sign={sign_s} | lag={st['lag_ms']:+.3f} ms (corr={st['corr']:+.4f}) "
                f"| offset={st['offset_deg']:+.3f}° | drift={st['drift_deg_per_min']:+.3f} °/min "
                f"(静止段 {st['still_drift_deg_per_min']:+.3f} °/min)"
            )
    print(f"[use_euler_q 建议] {res['euler_q_rec']} — {res['euler_q_reason']}")

    if res["gravity"] is not None:
        g = res["gravity"]
        ux, uy, uz = g["unit_dir"]
        print(
            f"[重力检查 ax/ay/az] ({g['grade']}) 模长={g['mean_norm']:.4f}±{g['std_norm']:.4f} m/s² "
            f"(目标 {G_STD:.5f}, 偏差 {g['err_norm']:+.4f}) | 方向=({ux:+.3f}, {uy:+.3f}, {uz:+.3f}) "
            f"| 相对+Z倾角={g['tilt_from_z_deg']:.2f}°"
        )
    else:
        print("[重力检查 ax/ay/az] 无加速度计列，已跳过")

    if res["frame_dt"] is not None:
        f = res["frame_dt"]
        status = "PASS" if f["gate_pass"] else "FAIL"
        print(
            f"[相机 frame_dt 硬门控] ({status}) n={f['count']} | mean={f['mean']:.3f}ms "
            f"P50={f['p50']:.3f}ms P95={f['p95']:.3f}ms P99={f['p99']:.3f}ms max={f['max']:.3f}ms "
            f"| P95-P50={f['jitter']:.3f}ms (SOP 门控 < 0.500 ms)"
        )
    else:
        print("[相机 frame_dt 硬门控] 无帧时间戳列（可传 SyncRecorder 目录或 --frames frames.csv），已跳过")

    print(f"[综合判定] {'PASS' if res['overall_pass'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _euler_zyx_to_quat(yaw: float, pitch: float, roll: float = 0.0) -> Tuple[float, float, float, float]:
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return w, x, y, z


def run_self_test() -> int:
    rng = random.Random(20261226)
    fs = 1000.0
    dt = 1.0 / fs
    duration_s = 12.0
    n = int(fs * duration_s)

    true_bias_yaw_deg_s = 0.18
    true_bias_pitch_deg_s = -0.10
    true_drift_deg_per_min = 0.60
    true_lag_ms = 2.0
    true_tilt_deg = 0.8

    t = [i * dt for i in range(n)]
    enc_yaw = [0.0] * n
    enc_pitch = [0.0] * n
    enc_yw = [0.0] * n
    enc_pw = [0.0] * n
    for i, ti in enumerate(t):
        if ti < 4.0:
            enc_yaw[i] = 0.0
            enc_pitch[i] = 0.0
            enc_yw[i] = 0.0
            enc_pw[i] = 0.0
        else:
            tau = ti - 4.0
            enc_yaw[i] = 0.35 * (1.0 - math.cos(2.0 * math.pi * 0.5 * tau))
            enc_yw[i] = 0.35 * (2.0 * math.pi * 0.5) * math.sin(2.0 * math.pi * 0.5 * tau)
            enc_pitch[i] = 0.18 * math.sin(2.0 * math.pi * 0.4 * tau)
            enc_pw[i] = 0.18 * (2.0 * math.pi * 0.4) * math.cos(2.0 * math.pi * 0.4 * tau)

    lag_steps = int(round(true_lag_ms * 1e-3 / dt))
    quats = []
    yaw_vel = []
    pitch_vel = []
    ax = []
    ay = []
    az = []
    tilt_rad = true_tilt_deg * DEG2RAD
    for i, ti in enumerate(t):
        idx = max(0, i - lag_steps)
        drift_rad = (true_drift_deg_per_min * (ti / 60.0)) * DEG2RAD
        qy = enc_yaw[idx] + drift_rad + 0.04 * DEG2RAD + rng.gauss(0.0, 0.0002)
        qp = enc_pitch[idx] - 0.02 * DEG2RAD + rng.gauss(0.0, 0.0002)
        quats.append(_euler_zyx_to_quat(qy, qp, 0.0))
        yaw_vel.append(enc_yw[idx] + true_bias_yaw_deg_s * DEG2RAD + rng.gauss(0.0, 0.05 * DEG2RAD))
        pitch_vel.append(enc_pw[idx] + true_bias_pitch_deg_s * DEG2RAD + rng.gauss(0.0, 0.05 * DEG2RAD))
        ax.append(G_STD * math.sin(tilt_rad) + rng.gauss(0.0, 0.03))
        ay.append(rng.gauss(0.0, 0.03))
        az.append(G_STD * math.cos(tilt_rad) + rng.gauss(0.0, 0.03))

    # Good frame_dt at 200 FPS (jitter P95-P50 ≈ 0.16 ms < 0.5 ms)
    frame_dt_good = [5.0 + rng.gauss(0.0, 0.10) for _ in range(1000)]
    data_good = {
        "source": "<synthetic_good>",
        "t": t,
        "quats": quats,
        "yaw_vel": yaw_vel,
        "pitch_vel": pitch_vel,
        "enc_yaw": enc_yaw,
        "enc_pitch": enc_pitch,
        "ax": ax,
        "ay": ay,
        "az": az,
        "frame_dt_ms": frame_dt_good,
    }
    res_good = analyze_imu_health(data_good)
    print_report(res_good)

    # Bad frame_dt gate check (P95-P50 > 0.5 ms -> must fail)
    frame_dt_bad = [5.0 + rng.gauss(0.0, 0.60) for _ in range(1000)]
    data_bad = dict(data_good)
    data_bad["source"] = "<synthetic_bad_jitter>"
    data_bad["frame_dt_ms"] = frame_dt_bad
    res_bad = analyze_imu_health(data_bad)

    bias_y = res_good["gyro_stats"]["yaw_vel"]["bias_deg_s"]
    drift_y = res_good["q_vs_enc"]["yaw"]["drift_deg_per_min"]
    grav_n = res_good["gravity"]["mean_norm"]
    lag_y = res_good["q_vs_enc"]["yaw"]["lag_ms"]

    ok = (
        abs(bias_y - true_bias_yaw_deg_s) < 0.03
        and abs(drift_y - true_drift_deg_per_min) < 0.15
        and abs(grav_n - G_STD) < 0.05
        and abs(lag_y - true_lag_ms) < 0.4
        and res_good["euler_q_rec"] == "CAN_SWITCH_FALSE"
        and res_good["frame_dt"]["gate_pass"] is True
        and res_bad["frame_dt"]["gate_pass"] is False
        and res_good["overall_pass"] is True
    )
    print("\n================ --self-test 校验 ================")
    print(
        f"bias_yaw={bias_y:+.4f}°/s (真值 {true_bias_yaw_deg_s:+.2f}), "
        f"drift={drift_y:+.3f}°/min (真值 {true_drift_deg_per_min:+.2f}), "
        f"lag={lag_y:+.3f}ms (真值 {true_lag_ms:+.2f}), "
        f"g_norm={grav_n:.4f} (真值 {G_STD:.5f})"
    )
    print(
        f"frame_dt 门控: good={res_good['frame_dt']['gate_pass']} (P95-P50={res_good['frame_dt']['jitter']:.3f}ms), "
        f"bad={res_bad['frame_dt']['gate_pass']} (P95-P50={res_bad['frame_dt']['jitter']:.3f}ms)"
    )
    print(f"结果: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="三号步兵 IMU 健康度与编码器一致性检查（纯 Python 标准库）")
    ap.add_argument("input", nargs="?", default="", help="SyncRecorder 目录或 IMU/串口 CSV 文件路径")
    ap.add_argument("--frames", default="", help="可选：相机 frames.csv 路径")
    ap.add_argument("--angle-unit", choices=["auto", "rad", "deg"], default="auto", help="角度/角速度单位（默认 auto 按列名判断）")
    ap.add_argument("--still-gyro-thresh", type=float, default=0.6, help="静止段角速度阈值 deg/s（默认 0.6）")
    ap.add_argument("--self-test", action="store_true", help="运行内置合成数据自测")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        return run_self_test()
    if not args.input:
        build_parser().print_help()
        return 2
    data = load_imu_dataset(args.input, frames_path=args.frames, angle_unit=args.angle_unit)
    res = analyze_imu_health(data, still_gyro_deg_s=args.still_gyro_thresh)
    print_report(res)
    return 0 if res["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
