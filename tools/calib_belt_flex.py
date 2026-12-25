#!/usr/bin/env python3
"""
三号步兵同步带柔性模态与连杆回差/滞回离线辨识脚本（纯 Python 3 标准库，零 numpy/scipy 依赖）。

适用结构：
  - Yaw 轴：张紧同步带传动（关注柔性谐振峰 f_r、阻尼比 zeta_belt、反谐振谷 f_ar、扭转误差与间隙回差）
  - Pitch 轴：连杆传动（关注间隙回差/滞回、传输延迟与速度滑移）

输入模式：
  1. 单 CSV：包含时间列 t、IMU 位置/速度（imu_pos/imu_vel）、电机编码器位置/速度（enc_pos/enc_vel），
     可选 axis 与 cmd 列；支持常见列名别名及 --col-* 显式覆盖。
  2. 双 CSV：--imu imu.csv --enc enc.csv，自动按共同时间窗线性重采样对齐。

核心算法：
  1. 角度 unwrap + 互相关估计 IMU 相对编码器的时间偏移 lag_ms（抛物线亚采样插值）；
  2. 传动扭转误差 twist = imu_pos - enc_pos（RMS、P95、max）与速度差 slip = imu_vel - enc_vel；
  3. 50% 重叠 Hann 窗 Welch 互谱频响 G(jw) = S_{imu,enc}(w) / S_{enc,enc}(w) 与相干度 gamma^2(w)
     （基-2 Cooley-Tukey FFT，支持 5~120 Hz，自动受 Nyquist 限制）；
  4. 自动检测谐振峰 f_r（Hz）、峰值增益（dB）、反谐振谷 f_ar、半功率带宽 -3 dB 与二阶幅频拟合估算 zeta_belt；
  5. 回差/滞回检查：正向运动 vs 反向运动的 twist 中位数差（°），评估同步带张紧/连杆间隙健康度；
  6. 输出可直接粘贴到 configs/standard3.yaml 的建议参数与 PASS/WARN/FAIL 判定。

用法示例：
  python3 tools/calib_belt_flex.py belt_yaw.csv --axis yaw --angle-unit rad
  python3 tools/calib_belt_flex.py --imu imu.csv --enc enc.csv --gear-ratio 1.0 --angle-unit deg
  python3 tools/calib_belt_flex.py --self-test
"""

from __future__ import annotations

import argparse
import cmath
import csv
import math
import random
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

RAD2DEG = 180.0 / math.pi
DEG2RAD = math.pi / 180.0

TIME_ALIASES = [
    "t", "t_s", "t_sec", "t_rel_s", "t_sim_s", "time", "time_s",
    "t_ns", "ts_ns", "timestamp_ns", "timestamp",
]
IMU_POS_ALIASES = [
    "imu_pos", "imu_angle", "imu_rad", "imu_deg",
    "imu_yaw", "imu_yaw_rad", "imu_yaw_deg", "q_yaw_deg", "q_yaw",
    "imu_pitch", "imu_pitch_rad", "imu_pitch_deg", "q_pitch_deg", "q_pitch",
    "muzzle_yaw_rad", "muzzle_pitch_rad",
]
IMU_VEL_ALIASES = [
    "imu_vel", "imu_omega", "imu_gyro", "imu_rate",
    "imu_yaw_vel", "imu_pitch_vel", "yaw_vel", "pitch_vel",
    "yaw_vel_meas", "pitch_vel_meas", "gyro_z", "gyro_y",
]
ENC_POS_ALIASES = [
    "enc_pos", "encoder_pos", "enc_angle", "motor_pos", "motor_angle",
    "enc_yaw", "enc_yaw_rad", "enc_yaw_deg", "enc_pitch", "enc_pitch_rad", "enc_pitch_deg",
    "encoder_yaw", "encoder_pitch", "yaw", "yaw_deg", "pitch", "pitch_deg",
]
ENC_VEL_ALIASES = [
    "enc_vel", "encoder_vel", "motor_vel", "motor_omega", "enc_rate",
    "enc_yaw_vel", "enc_pitch_vel", "encoder_yaw_vel", "encoder_pitch_vel",
]
AXIS_ALIASES = ["axis", "joint", "channel"]
CMD_ALIASES = ["cmd", "cmd_pos", "cmd_yaw_rad", "cmd_pitch_rad", "ref", "u"]


# ---------------------------------------------------------------------------
# Pure-stdlib DSP & statistics helpers
# ---------------------------------------------------------------------------

def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fft_radix2(buf: List[complex], inverse: bool = False) -> List[complex]:
    """Iterative radix-2 Cooley-Tukey FFT. Length must be a power of 2."""
    n = len(buf)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FFT length must be power of 2, got {n}")
    a = list(buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        ang = sign * 2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1

    if inverse:
        inv_n = 1.0 / n
        a = [x * inv_n for x in a]
    return a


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


def rms(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return math.sqrt(sum(v * v for v in vals) / len(vals))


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


def finite_diff(vals: Sequence[float], dt: float) -> List[float]:
    n = len(vals)
    if n == 0:
        return []
    if n == 1:
        return [0.0]
    out = [0.0] * n
    out[0] = (vals[1] - vals[0]) / dt
    for i in range(1, n - 1):
        out[i] = (vals[i + 1] - vals[i - 1]) / (2.0 * dt)
    out[-1] = (vals[-1] - vals[-2]) / dt
    return out


def resample_linear(ts: Sequence[float], vals: Sequence[float], grid: Sequence[float]) -> List[float]:
    n = len(ts)
    out: List[float] = []
    j = 0
    for t in grid:
        while j + 1 < n and ts[j + 1] < t:
            j += 1
        if j + 1 < n and ts[j + 1] > ts[j]:
            a = (t - ts[j]) / (ts[j + 1] - ts[j])
            out.append(vals[j] + a * (vals[j + 1] - vals[j]))
        else:
            out.append(vals[j])
    return out


def shift_series(vals: Sequence[float], shift_samples: float) -> List[float]:
    """Return out[i] = vals[i + shift_samples] via linear interpolation (clamped)."""
    n = len(vals)
    out = [0.0] * n
    for i in range(n):
        pos = i + shift_samples
        if pos <= 0.0:
            out[i] = vals[0]
        elif pos >= n - 1:
            out[i] = vals[-1]
        else:
            lo = int(math.floor(pos))
            a = pos - lo
            out[i] = vals[lo] * (1.0 - a) + vals[lo + 1] * a
    return out


def wrap_phase(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def unwrap_phase(phases: Sequence[float]) -> List[float]:
    return unwrap_rad(phases)


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _pick_column(fieldnames: Sequence[str], explicit: str, aliases: Sequence[str], required: bool = True, label: str = "") -> Optional[str]:
    if explicit:
        if explicit not in fieldnames:
            raise ValueError(f"指定列名 '{explicit}' ({label}) 不存在，可选列: {list(fieldnames)}")
        return explicit
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    if required:
        raise ValueError(f"未找到 {label} 列（尝试别名: {list(aliases)}），可用列: {list(fieldnames)}")
    return None


def _time_to_seconds(ts: List[float], col_name: str) -> List[float]:
    if not ts:
        return []
    col_l = col_name.lower()
    if "ns" in col_l or (len(ts) >= 2 and abs(ts[-1] - ts[0]) > 1e6):
        t0 = ts[0]
        return [(v - t0) * 1e-9 for v in ts]
    if "ms" in col_l:
        t0 = ts[0]
        return [(v - t0) * 1e-3 for v in ts]
    t0 = ts[0]
    return [v - t0 for v in ts]


def _angle_scale(unit: str, col_name: str) -> float:
    if unit == "deg":
        return DEG2RAD
    if unit == "rad":
        return 1.0
    if "deg" in col_name.lower():
        return DEG2RAD
    return 1.0


def _read_csv_rows(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError(f"CSV 文件为空或缺少表头: {path}")
    return list(reader.fieldnames), list(reader)


def _load_single_csv(args: argparse.Namespace) -> Tuple[List[float], List[float], List[float], List[float], List[float], str]:
    fields, rows = _read_csv_rows(args.csv)
    c_t = _pick_column(fields, args.col_t, TIME_ALIASES, True, "time")
    c_axis = _pick_column(fields, args.col_axis, AXIS_ALIASES, False, "axis")
    c_ip = _pick_column(fields, args.col_imu_pos, IMU_POS_ALIASES, True, "imu_pos")
    c_iv = _pick_column(fields, args.col_imu_vel, IMU_VEL_ALIASES, False, "imu_vel")
    c_ep = _pick_column(fields, args.col_enc_pos, ENC_POS_ALIASES, True, "enc_pos")
    c_ev = _pick_column(fields, args.col_enc_vel, ENC_VEL_ALIASES, False, "enc_vel")

    axis_label = args.axis or "yaw"
    if c_axis and args.axis:
        target = args.axis.strip().lower()
        rows = [r for r in rows if r[c_axis].strip().lower() == target]
        if not rows:
            raise ValueError(f"在列 '{c_axis}' 中未找到 axis='{args.axis}' 的数据行")
    elif c_axis and not args.axis:
        first_axis = rows[0][c_axis].strip().lower()
        axis_label = first_axis
        rows = [r for r in rows if r[c_axis].strip().lower() == first_axis]

    ts_raw = [float(r[c_t]) for r in rows]
    ts = _time_to_seconds(ts_raw, c_t)

    ip_scale = _angle_scale(args.angle_unit, c_ip)
    ep_scale = _angle_scale(args.angle_unit, c_ep)
    imu_pos = unwrap_rad([float(r[c_ip]) * ip_scale for r in rows])
    enc_pos = unwrap_rad([(float(r[c_ep]) * ep_scale) / args.gear_ratio for r in rows])

    # Sort monotonically by timestamp just in case
    if any(ts[i + 1] < ts[i] for i in range(len(ts) - 1)):
        order = sorted(range(len(ts)), key=lambda i: ts[i])
        ts = [ts[i] for i in order]
        imu_pos = [imu_pos[i] for i in order]
        enc_pos = [enc_pos[i] for i in order]
        rows = [rows[i] for i in order]

    dts = [ts[i + 1] - ts[i] for i in range(len(ts) - 1) if ts[i + 1] > ts[i]]
    if not dts:
        raise ValueError("有效时间间隔不足，无法估计采样率")
    dt = statistics.median(dts)
    t_grid = [ts[0] + i * dt for i in range(int(round((ts[-1] - ts[0]) / dt)) + 1)]
    t_grid = [t for t in t_grid if t <= ts[-1] + 1e-12]

    imu_pos_u = resample_linear(ts, imu_pos, t_grid)
    enc_pos_u = resample_linear(ts, enc_pos, t_grid)

    if c_iv:
        iv_scale = _angle_scale(args.angle_unit, c_iv)
        imu_vel_raw = [float(r[c_iv]) * iv_scale for r in rows]
        imu_vel_u = resample_linear(ts, imu_vel_raw, t_grid)
    else:
        imu_vel_u = finite_diff(imu_pos_u, dt)

    if c_ev:
        ev_scale = _angle_scale(args.angle_unit, c_ev)
        enc_vel_raw = [(float(r[c_ev]) * ev_scale) / args.gear_ratio for r in rows]
        enc_vel_u = resample_linear(ts, enc_vel_raw, t_grid)
    else:
        enc_vel_u = finite_diff(enc_pos_u, dt)

    return t_grid, imu_pos_u, imu_vel_u, enc_pos_u, enc_vel_u, axis_label


def _load_dual_csv(args: argparse.Namespace) -> Tuple[List[float], List[float], List[float], List[float], List[float], str]:
    f_imu, r_imu = _read_csv_rows(args.imu)
    f_enc, r_enc = _read_csv_rows(args.enc)

    c_it = _pick_column(f_imu, args.col_imu_t or args.col_t, TIME_ALIASES, True, "imu.time")
    c_ip = _pick_column(f_imu, args.col_imu_pos, IMU_POS_ALIASES, True, "imu.pos")
    c_iv = _pick_column(f_imu, args.col_imu_vel, IMU_VEL_ALIASES, False, "imu.vel")

    c_et = _pick_column(f_enc, args.col_enc_t or args.col_t, TIME_ALIASES, True, "enc.time")
    c_ep = _pick_column(f_enc, args.col_enc_pos, ENC_POS_ALIASES, True, "enc.pos")
    c_ev = _pick_column(f_enc, args.col_enc_vel, ENC_VEL_ALIASES, False, "enc.vel")

    ti = _time_to_seconds([float(r[c_it]) for r in r_imu], c_it)
    te = _time_to_seconds([float(r[c_et]) for r in r_enc], c_et)

    ip = unwrap_rad([float(r[c_ip]) * _angle_scale(args.angle_unit, c_ip) for r in r_imu])
    ep = unwrap_rad([(float(r[c_ep]) * _angle_scale(args.angle_unit, c_ep)) / args.gear_ratio for r in r_enc])

    iv = [float(r[c_iv]) * _angle_scale(args.angle_unit, c_iv) for r in r_imu] if c_iv else None
    ev = [(float(r[c_ev]) * _angle_scale(args.angle_unit, c_ev)) / args.gear_ratio for r in r_enc] if c_ev else None

    t_start = max(ti[0], te[0])
    t_end = min(ti[-1], te[-1])
    if t_end <= t_start:
        raise ValueError("双 CSV 时间范围无重叠，请检查时间戳列与单位")

    dts_i = [ti[k + 1] - ti[k] for k in range(len(ti) - 1) if ti[k + 1] > ti[k]]
    dts_e = [te[k + 1] - te[k] for k in range(len(te) - 1) if te[k + 1] > te[k]]
    dt = min(statistics.median(dts_i), statistics.median(dts_e))
    n = int((t_end - t_start) / dt) + 1
    t_grid = [t_start + k * dt for k in range(n) if t_start + k * dt <= t_end + 1e-12]

    imu_pos_u = resample_linear(ti, ip, t_grid)
    enc_pos_u = resample_linear(te, ep, t_grid)
    imu_vel_u = resample_linear(ti, iv, t_grid) if iv is not None else finite_diff(imu_pos_u, dt)
    enc_vel_u = resample_linear(te, ev, t_grid) if ev is not None else finite_diff(enc_pos_u, dt)

    return t_grid, imu_pos_u, imu_vel_u, enc_pos_u, enc_vel_u, args.axis or "yaw"


# ---------------------------------------------------------------------------
# Core identification algorithms
# ---------------------------------------------------------------------------

def estimate_xcorr_lag_ms(enc_sig: Sequence[float], imu_sig: Sequence[float], dt: float, max_lag_ms: float = 40.0) -> Tuple[float, float]:
    """
    Estimate lag_ms where imu(t) ≈ enc(t - lag_ms) via normalized cross-correlation
    with parabolic sub-sample interpolation.
    Returns (lag_ms, peak_corr).
    """
    n = len(enc_sig)
    max_k = min(n // 4, max(1, int(round(max_lag_ms * 1e-3 / dt))))
    m_e = sum(enc_sig) / n
    m_i = sum(imu_sig) / n
    e0 = [v - m_e for v in enc_sig]
    i0 = [v - m_i for v in imu_sig]
    norm_e = math.sqrt(sum(v * v for v in e0))
    norm_i = math.sqrt(sum(v * v for v in i0))
    if norm_e < 1e-12 or norm_i < 1e-12:
        return 0.0, 0.0

    corrs: Dict[int, float] = {}
    best_k = 0
    best_c = -2.0
    for k in range(-max_k, max_k + 1):
        # imu[t] correlated with enc[t - k]
        s = 0.0
        lo = max(0, k)
        hi = min(n, n + k)
        for t in range(lo, hi):
            s += i0[t] * e0[t - k]
        c = s / (norm_e * norm_i)
        corrs[k] = c
        if c > best_c:
            best_c = c
            best_k = k

    frac = 0.0
    if -max_k < best_k < max_k:
        y_l = corrs[best_k - 1]
        y_0 = corrs[best_k]
        y_r = corrs[best_k + 1]
        denom = y_l - 2.0 * y_0 + y_r
        if abs(denom) > 1e-12:
            frac = 0.5 * (y_l - y_r) / denom
            frac = max(-0.5, min(0.5, frac))

    lag_ms = (best_k + frac) * dt * 1000.0
    return lag_ms, best_c


def welch_frf(
    enc_sig: Sequence[float],
    imu_sig: Sequence[float],
    fs: float,
    f_min: float = 5.0,
    f_max: float = 120.0,
    nfft: Optional[int] = None,
) -> Tuple[List[float], List[complex], List[float], int]:
    """
    50%-overlap Hann-windowed Welch cross-spectral estimator:
      G(jw) = S_{imu,enc}(w) / S_{enc,enc}(w)
      gamma^2(w) = |S_{imu,enc}|^2 / (S_{imu,imu} * S_{enc,enc})
    """
    n = min(len(enc_sig), len(imu_sig))
    if nfft is None:
        # Target ~1-2 Hz frequency resolution, power of 2
        target = int(round(fs * 0.512))
        nfft = next_pow2(max(64, min(target, n)))
        if nfft > n:
            nfft = max(32, nfft >> 1)
    hop = max(1, nfft // 2)
    if n < nfft:
        raise ValueError(f"信号点数 {n} 小于 FFT 窗长 {nfft}")

    win = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (nfft - 1))) for i in range(nfft)]
    see = [0.0] * (nfft // 2 + 1)
    sii = [0.0] * (nfft // 2 + 1)
    sie = [0.0 + 0.0j] * (nfft // 2 + 1)

    n_seg = 0
    start = 0
    while start + nfft <= n:
        xe_seg = enc_sig[start : start + nfft]
        xi_seg = imu_sig[start : start + nfft]
        me = sum(xe_seg) / nfft
        mi = sum(xi_seg) / nfft
        fe = fft_radix2([complex((xe_seg[k] - me) * win[k], 0.0) for k in range(nfft)])
        fi = fft_radix2([complex((xi_seg[k] - mi) * win[k], 0.0) for k in range(nfft)])
        for k in range(nfft // 2 + 1):
            ek = fe[k]
            ik = fi[k]
            see[k] += (ek * ek.conjugate()).real
            sii[k] += (ik * ik.conjugate()).real
            sie[k] += ik * ek.conjugate()
        n_seg += 1
        start += hop

    eff_fmax = min(f_max, 0.45 * fs)
    freqs: List[float] = []
    frf: List[complex] = []
    coh: List[float] = []
    df = fs / nfft
    for k in range(1, nfft // 2):
        f = k * df
        if f < f_min or f > eff_fmax:
            continue
        if see[k] <= 1e-18 or sii[k] <= 1e-18:
            continue
        g = sie[k] / see[k]
        g2 = (abs(sie[k]) ** 2) / (see[k] * sii[k])
        g2 = max(0.0, min(1.0, g2))
        freqs.append(f)
        frf.append(g)
        coh.append(g2)

    return freqs, frf, coh, n_seg


def _second_order_resp(f_hz: float, f_n: float, zeta: float, lag_s: float = 0.0) -> complex:
    r = f_hz / f_n
    h = 1.0 / complex(1.0 - r * r, 2.0 * zeta * r)
    if lag_s != 0.0:
        ang = -2.0 * math.pi * f_hz * lag_s
        h *= complex(math.cos(ang), math.sin(ang))
    return h


def fit_second_order_and_delay(
    freqs: Sequence[float],
    frf: Sequence[complex],
    coh: Sequence[float],
    f_min_fit: float = 5.0,
    f_max_fit: float = 120.0,
) -> Tuple[float, float, float, float]:
    """
    Fit G(jw) = [wn^2 / (wn^2 - w^2 + j*2*zeta*wn*w)] * exp(-j*w*tau_lag)
    Two-stage:
      1. Magnitude-only coarse+fine grid search for (f_n, zeta) — immune to pure delay!
      2. Coherence-weighted phase residual linear regression for pure delay tau_lag (ms),
         followed by local complex joint refinement.
    Returns (f_n_hz, zeta, lag_ms, rel_fit_err_pct).
    """
    pts = [
        (f, g, max(0.0, c))
        for f, g, c in zip(freqs, frf, coh)
        if f_min_fit <= f <= f_max_fit and c >= 0.35
    ]
    if len(pts) < 5:
        pts = [(f, g, max(0.05, c)) for f, g, c in zip(freqs, frf, coh)]
    if not pts:
        return 0.0, 0.5, 0.0, 100.0

    # Stage 1: Magnitude-only fit (completely invariant to pure time delay!)
    def mag_cost(f_n: float, zeta: float) -> float:
        num = 0.0
        den = 0.0
        for f, g, w in pts:
            wt = w * w
            m_hat = abs(_second_order_resp(f, f_n, zeta, 0.0))
            m_obs = abs(g)
            err = m_hat - m_obs
            num += wt * err * err
            den += wt
        return num / max(den, 1e-12)

    f_lo = max(10.0, pts[0][0])
    f_hi = min(140.0, max(pts[-1][0] * 1.15, f_lo + 10.0))
    best_fn = 50.0
    best_z = 0.5
    best_c = float("inf")
    fn = f_lo
    while fn <= f_hi:
        z = 0.05
        while z <= 1.20:
            c = mag_cost(fn, z)
            if c < best_c:
                best_c = c
                best_fn = fn
                best_z = z
            z += 0.05
        fn += 2.0

    # Fine magnitude search
    for step_f, step_z in ((0.5, 0.015), (0.15, 0.005)):
        f0, z0 = best_fn, best_z
        for df_i in range(-6, 7):
            cand_f = max(5.0, min(160.0, f0 + df_i * step_f))
            for dz_i in range(-6, 7):
                cand_z = max(0.02, min(1.50, z0 + dz_i * step_z))
                c = mag_cost(cand_f, cand_z)
                if c < best_c:
                    best_c = c
                    best_fn = cand_f
                    best_z = cand_z

    # Stage 2: Extract pure delay from phase residual: angle(G / H_plant) ≈ -2*pi*f*lag_s
    res_phases = []
    res_freqs = []
    res_weights = []
    for f, g, w in pts:
        h = _second_order_resp(f, best_fn, best_z, 0.0)
        if abs(h) < 1e-9:
            continue
        res_phases.append(cmath.phase(g / h))
        res_freqs.append(f)
        res_weights.append(w * w)

    # Robust grid search over lag_ms to avoid phase unwrapping jumps at noisy high freqs
    def lag_cost(lag_ms: float) -> float:
        lag_s = lag_ms * 1e-3
        num = 0.0
        den = 0.0
        for f, ph, wt in zip(res_freqs, res_phases, res_weights):
            d = wrap_phase(ph + 2.0 * math.pi * f * lag_s)
            num += wt * d * d
            den += wt
        return num / max(den, 1e-12)

    best_lag = 0.0
    best_lc = float("inf")
    lag = -20.0
    while lag <= 30.0:
        c = lag_cost(lag)
        if c < best_lc:
            best_lc = c
            best_lag = lag
        lag += 0.25

    for step in (0.05, 0.01):
        l0 = best_lag
        for k in range(-8, 9):
            cand = l0 + k * step
            c = lag_cost(cand)
            if c < best_lc:
                best_lc = c
                best_lag = cand

    # Stage 3: Joint complex refinement of (f_n, zeta, lag_ms)
    def complex_cost(f_n: float, zeta: float, lag_ms: float) -> Tuple[float, float]:
        lag_s = lag_ms * 1e-3
        num = 0.0
        den = 0.0
        for f, g, w in pts:
            wt = w * w
            diff = _second_order_resp(f, f_n, zeta, lag_s) - g
            num += wt * (diff.real * diff.real + diff.imag * diff.imag)
            den += wt * (g.real * g.real + g.imag * g.imag)
        return num / max(len(pts), 1), 100.0 * math.sqrt(num / max(den, 1e-12))

    best_cc, rel_err = complex_cost(best_fn, best_z, best_lag)
    for sf, sz, sl in ((1.0, 0.03, 0.08), (0.25, 0.01, 0.02)):
        f0, z0, l0 = best_fn, best_z, best_lag
        for df_i in range(-3, 4):
            cf = max(5.0, min(160.0, f0 + df_i * sf))
            for dz_i in range(-3, 4):
                cz = max(0.02, min(1.50, z0 + dz_i * sz))
                for dl_i in range(-3, 4):
                    cl = l0 + dl_i * sl
                    cc, err_pct = complex_cost(cf, cz, cl)
                    if cc < best_cc:
                        best_cc = cc
                        rel_err = err_pct
                        best_fn, best_z, best_lag = cf, cz, cl

    return best_fn, best_z, best_lag, rel_err


def detect_modes(
    freqs: Sequence[float],
    frf: Sequence[complex],
    coh: Sequence[float],
    coh_thresh: float = 0.35,
) -> Dict[str, Optional[float]]:
    """Detect resonant peak, anti-resonance valley, and -3 dB half-power damping ratio."""
    mags_db = [20.0 * math.log10(max(1e-6, abs(g))) for g in frf]
    valid = [i for i, c in enumerate(coh) if c >= coh_thresh]
    if not valid:
        valid = list(range(len(freqs)))
    if not valid:
        return {
            "f_peak_hz": None,
            "peak_db": None,
            "f_ar_hz": None,
            "ar_db": None,
            "zeta_hp": None,
        }

    # Find magnitude peak among coherent points
    i_peak = max(valid, key=lambda i: mags_db[i])
    f_peak = freqs[i_peak]
    peak_db = mags_db[i_peak]

    # Half-power (-3 dB) bandwidth estimate around peak
    target_db = peak_db - 3.0
    f_lo: Optional[float] = None
    f_hi: Optional[float] = None
    for i in range(i_peak, 0, -1):
        if mags_db[i - 1] <= target_db <= mags_db[i]:
            a = (target_db - mags_db[i - 1]) / max(1e-9, mags_db[i] - mags_db[i - 1])
            f_lo = freqs[i - 1] + a * (freqs[i] - freqs[i - 1])
            break
    for i in range(i_peak, len(freqs) - 1):
        if mags_db[i + 1] <= target_db <= mags_db[i]:
            a = (target_db - mags_db[i]) / max(1e-9, mags_db[i + 1] - mags_db[i])
            f_hi = freqs[i] + a * (freqs[i + 1] - freqs[i])
            break

    zeta_hp: Optional[float] = None
    if f_lo is not None and f_hi is not None and f_hi > f_lo:
        zeta_hp = (f_hi - f_lo) / (2.0 * f_peak)
    elif f_hi is not None and f_hi > f_peak:
        # One-sided -3 dB estimate for moderately damped systems (zeta >= 0.35)
        zeta_hp = (f_hi - f_peak) / f_peak * 0.707

    # Anti-resonance valley detection (local minimum below -3 dB among coherent points)
    f_ar: Optional[float] = None
    ar_db: Optional[float] = None
    local_mins = []
    for idx in range(1, len(freqs) - 1):
        if coh[idx] < coh_thresh:
            continue
        if mags_db[idx] < mags_db[idx - 1] and mags_db[idx] < mags_db[idx + 1]:
            if mags_db[idx] < peak_db - 4.0 and mags_db[idx] < -2.0:
                # Ignore monotonic high-frequency rolloff at the very edge
                if freqs[idx] < freqs[-1] * 0.92:
                    local_mins.append(idx)
    if local_mins:
        i_ar = min(local_mins, key=lambda i: mags_db[i])
        f_ar = freqs[i_ar]
        ar_db = mags_db[i_ar]

    return {
        "f_peak_hz": f_peak,
        "peak_db": peak_db,
        "f_ar_hz": f_ar,
        "ar_db": ar_db,
        "zeta_hp": zeta_hp,
    }


def estimate_backlash(
    enc_pos: Sequence[float],
    imu_pos: Sequence[float],
    enc_vel: Sequence[float],
    dt: float,
    total_lag_ms: float,
    vel_thresh_deg_s: float = 15.0,
) -> Dict[str, float]:
    """
    Estimate bidirectional backlash / hysteresis in degrees.
    Shifts IMU by total_lag_ms (cancels transport + low-freq dynamic phase delay),
    then compares median(twist) for forward (enc_vel > +thresh) vs reverse (enc_vel < -thresh).
    """
    imu_aligned = shift_series(imu_pos, total_lag_ms * 1e-3 / dt)
    twist_deg = [(ip - ep) * RAD2DEG for ip, ep in zip(imu_aligned, enc_pos)]
    # Remove global DC offset for symmetric reporting
    med_all = statistics.median(twist_deg)
    twist_deg_z = [v - med_all for v in twist_deg]

    fwd_vals: List[float] = []
    rev_vals: List[float] = []
    # Restrict to low-to-moderate speeds when available to minimize high-freq resonance leakage
    abs_vels_deg = [abs(v) * RAD2DEG for v in enc_vel]
    v_cap = max(vel_thresh_deg_s * 3.0, percentile(abs_vels_deg, 0.70))
    for i in range(len(twist_deg_z)):
        vd = enc_vel[i] * RAD2DEG
        if vel_thresh_deg_s <= vd <= v_cap:
            fwd_vals.append(twist_deg_z[i])
        elif -v_cap <= vd <= -vel_thresh_deg_s:
            rev_vals.append(twist_deg_z[i])

    if not fwd_vals or not rev_vals:
        # Retry without upper velocity cap
        fwd_vals = [twist_deg_z[i] for i in range(len(twist_deg_z)) if enc_vel[i] * RAD2DEG >= vel_thresh_deg_s]
        rev_vals = [twist_deg_z[i] for i in range(len(twist_deg_z)) if enc_vel[i] * RAD2DEG <= -vel_thresh_deg_s]

    if not fwd_vals or not rev_vals:
        return {
            "backlash_deg": 0.0,
            "fwd_median_deg": 0.0,
            "rev_median_deg": 0.0,
            "fwd_count": len(fwd_vals),
            "rev_count": len(rev_vals),
        }

    fwd_med = statistics.median(fwd_vals)
    rev_med = statistics.median(rev_vals)
    return {
        "backlash_deg": abs(fwd_med - rev_med),
        "fwd_median_deg": fwd_med,
        "rev_median_deg": rev_med,
        "fwd_count": len(fwd_vals),
        "rev_count": len(rev_vals),
    }


def grade_health(twist_rms_deg: float, backlash_deg: float) -> Tuple[str, str]:
    if backlash_deg > 0.50 or twist_rms_deg > 0.80:
        return "FAIL", "间隙/柔性变形过大：请先检查同步带张紧轮、联轴器顶丝或连杆关节轴承，再重测！"
    if backlash_deg > 0.20 or twist_rms_deg > 0.30:
        return "WARN", "存在轻微松弛/滞回：建议复紧同步带/连杆并降低加速度上限后复测。"
    return "PASS", "传动刚性与回差健康，可进入实车传递函数与 MPC 整定。"


def analyze_belt_data(
    t: Sequence[float],
    imu_pos: Sequence[float],
    imu_vel: Sequence[float],
    enc_pos: Sequence[float],
    enc_vel: Sequence[float],
    axis_label: str = "yaw",
    f_min: float = 5.0,
    f_max: float = 120.0,
) -> Dict[str, object]:
    dt = statistics.median([t[i + 1] - t[i] for i in range(len(t) - 1) if t[i + 1] > t[i]])
    fs = 1.0 / dt

    # 1. Cross-correlation lag (total apparent delay on velocity signal)
    xcorr_lag_ms, xcorr_peak = estimate_xcorr_lag_ms(enc_vel, imu_vel, dt)

    # 2. Welch FRF on velocity signals (better SNR across 5-120 Hz, immune to slow DC/backlash drift)
    freqs, frf, coh, n_seg = welch_frf(enc_vel, imu_vel, fs, f_min=f_min, f_max=f_max)

    # 3. Mode detection & 2nd-order + pure-delay fit
    modes = detect_modes(freqs, frf, coh)
    f_n_hz, zeta_fit, pure_lag_ms, fit_err_pct = fit_second_order_and_delay(
        freqs, frf, coh, f_min_fit=f_min, f_max_fit=min(f_max, 0.45 * fs)
    )

    # 4. Compute exact low-frequency group delay from identified 2nd-order plant + pure delay:
    #    tau_lf = pure_lag + 2*zeta / (2*pi*f_r)
    if f_n_hz > 0.0 and fit_err_pct < 35.0:
        lf_lag_ms = pure_lag_ms + 1000.0 * (2.0 * zeta_fit) / (2.0 * math.pi * f_n_hz)
    else:
        lf_lag_ms = xcorr_lag_ms

    # Twist & slip after aligning by lf_lag_ms (cancels pure lag + low-freq dynamic phase delay)
    imu_pos_al = shift_series(imu_pos, lf_lag_ms * 1e-3 / dt)
    imu_vel_al = shift_series(imu_vel, lf_lag_ms * 1e-3 / dt)
    twist_raw_deg = [(ip - ep) * RAD2DEG for ip, ep in zip(imu_pos_al, enc_pos)]
    twist_dc = statistics.median(twist_raw_deg)
    twist_deg = [v - twist_dc for v in twist_raw_deg]
    twist_abs = [abs(v) for v in twist_deg]
    slip_rad = [iv - ev for iv, ev in zip(imu_vel_al, enc_vel)]
    slip_abs = [abs(v) for v in slip_rad]

    # 5. Backlash / hysteresis (forward vs reverse median twist difference)
    bl = estimate_backlash(enc_pos, imu_pos, enc_vel, dt, lf_lag_ms)

    # Use fitted f_n as primary resonant natural frequency; report peak frequency too
    f_r_hz = f_n_hz if f_n_hz > 0.0 else (modes["f_peak_hz"] or 0.0)
    zeta_belt = zeta_fit

    # Health grade
    twist_rms_deg = rms(twist_deg)
    grade, msg = grade_health(twist_rms_deg, bl["backlash_deg"])

    # Suggested configs/standard3.yaml snippets
    rec_acc = 45.0
    if f_r_hz > 0.0 and f_r_hz < 35.0:
        rec_acc = 30.0
    elif grade == "WARN":
        rec_acc = 35.0
    elif grade == "FAIL":
        rec_acc = 25.0

    use_notch = 25.0 <= f_r_hz <= 100.0

    return {
        "axis": axis_label,
        "fs_hz": fs,
        "duration_s": t[-1] - t[0],
        "n_samples": len(t),
        "n_seg": n_seg,
        "xcorr_lag_ms": xcorr_lag_ms,
        "xcorr_peak": xcorr_peak,
        "pure_lag_ms": pure_lag_ms,
        "lf_lag_ms": lf_lag_ms,
        "twist_dc_deg": twist_dc,
        "twist_rms_deg": twist_rms_deg,
        "twist_p95_deg": percentile(twist_abs, 0.95),
        "twist_max_deg": max(twist_abs) if twist_abs else 0.0,
        "slip_rms_rad_s": rms(slip_rad),
        "slip_p95_rad_s": percentile(slip_abs, 0.95),
        "slip_max_rad_s": max(slip_abs) if slip_abs else 0.0,
        "f_r_hz": f_r_hz,
        "f_peak_hz": modes["f_peak_hz"],
        "peak_db": modes["peak_db"],
        "f_ar_hz": modes["f_ar_hz"],
        "ar_db": modes["ar_db"],
        "zeta_hp": modes["zeta_hp"],
        "zeta_fit": zeta_fit,
        "zeta_belt": zeta_belt,
        "frf_fit_err_pct": fit_err_pct,
        "coh_median": statistics.median(coh) if coh else 0.0,
        "backlash_deg": bl["backlash_deg"],
        "fwd_median_deg": bl["fwd_median_deg"],
        "rev_median_deg": bl["rev_median_deg"],
        "fwd_count": bl["fwd_count"],
        "rev_count": bl["rev_count"],
        "grade": grade,
        "grade_msg": msg,
        "use_notch": use_notch,
        "rec_acc": rec_acc,
        "freqs": freqs,
        "frf": frf,
        "coh": coh,
    }


def print_report(res: Dict[str, object]) -> None:
    print("================ 同步带柔性模态 & 连杆回差辨识报告 ================")
    print(
        f"轴: {res['axis']} | 采样率: {res['fs_hz']:.1f} Hz | 时长: {res['duration_s']:.2f} s "
        f"| 样本: {res['n_samples']} | Welch 分帧数: {res['n_seg']}"
    )
    print(
        f"[延迟] 互相关滞后 xcorr_lag = {res['xcorr_lag_ms']:.3f} ms (corr={res['xcorr_peak']:.4f}) "
        f"| 去模态纯延迟 pure_lag = {res['pure_lag_ms']:.3f} ms "
        f"| 低频群延迟 lf_lag = {res['lf_lag_ms']:.3f} ms"
    )
    print(
        f"[扭转 twist=imu-enc] 零偏={res['twist_dc_deg']:+.3f}° | RMS={res['twist_rms_deg']:.4f}° "
        f"| P95={res['twist_p95_deg']:.4f}° | max={res['twist_max_deg']:.4f}°"
    )
    print(
        f"[滑移 slip=d(twist)/dt] RMS={res['slip_rms_rad_s']:.4f} rad/s ({res['slip_rms_rad_s'] * RAD2DEG:.2f}°/s) "
        f"| P95={res['slip_p95_rad_s']:.4f} rad/s | max={res['slip_max_rad_s']:.4f} rad/s"
    )
    f_pk = f"{res['f_peak_hz']:.2f} Hz ({res['peak_db']:+.2f} dB)" if res["f_peak_hz"] is not None else "N/A"
    f_ar = f"{res['f_ar_hz']:.2f} Hz ({res['ar_db']:+.2f} dB)" if res["f_ar_hz"] is not None else "未检出明显反谐振谷"
    z_hp = f"{res['zeta_hp']:.3f}" if res["zeta_hp"] is not None else "N/A"
    print(
        f"[频响 FRF] 中位相干度 gamma^2 = {res['coh_median']:.3f} | 拟合相对误差 = {res['frf_fit_err_pct']:.2f}%"
    )
    print(
        f"[模态] 拟合自然谐振 f_r = {res['f_r_hz']:.2f} Hz | 阻尼比 zeta_belt = {res['zeta_fit']:.3f} "
        f"(半功率 -3dB 估算: {z_hp})"
    )
    print(f"       幅频峰值点 = {f_pk} | 反谐振谷 f_ar = {f_ar}")
    print(
        f"[回差/滞回] backlash = {res['backlash_deg']:.4f}° "
        f"(正向中位 {res['fwd_median_deg']:+.4f}° n={res['fwd_count']}, "
        f"反向中位 {res['rev_median_deg']:+.4f}° n={res['rev_count']})"
    )
    print(f"[健康判定] {res['grade']} — {res['grade_msg']}")
    print("\n--- 建议粘贴到 configs/standard3.yaml / 电控参考参数 ---")
    if res["axis"] == "yaw":
        print(f"max_yaw_acc: {res['rec_acc']:.1f}  # 依据 f_r={res['f_r_hz']:.1f}Hz, backlash={res['backlash_deg']:.3f}° ({res['grade']})")
    else:
        print(f"max_pitch_acc: {min(91.2, res['rec_acc'] * 1.8):.1f}  # 依据 f_r={res['f_r_hz']:.1f}Hz, backlash={res['backlash_deg']:.3f}° ({res['grade']})")
    if res["use_notch"]:
        print(f"# 检测到 f_r={res['f_r_hz']:.1f} Hz 落在 [25, 100] Hz 区间，建议启用/对齐下位机陷波器:")
        print(f"enable_50hz_notch: true  # 实际中心频率建议设为 {res['f_r_hz']:.1f} Hz, 阻尼 zeta≈{res['zeta_belt']:.2f}")
    else:
        print(f"# f_r={res['f_r_hz']:.1f} Hz 不在 [25, 100] Hz 区间，暂无需启用 50Hz 陷波器")
    print(f"# 张紧/回差状态: {res['grade']} (backlash={res['backlash_deg']:.3f}°, twist_rms={res['twist_rms_deg']:.3f}°)")


# ---------------------------------------------------------------------------
# Self-test with synthetic 1000 Hz signal
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    rng = random.Random(20261225)
    fs = 1000.0
    dt = 1.0 / fs
    duration_s = 8.0
    n = int(fs * duration_s)

    true_fr_hz = 55.0
    true_zeta = 0.50
    true_lag_ms = 2.0
    true_backlash_deg = 0.15

    # Build excitation: slow bidirectional sweep (good for backlash) + multisine 5..115 Hz (good for FRF)
    freqs_ms = [6.0 + 3.5 * k for k in range(32)]  # 6 .. 114.5 Hz
    phases_ms = [rng.uniform(0.0, 2.0 * math.pi) for _ in freqs_ms]
    amp_ms_vel = 0.18  # rad/s per tone (small enough that backlash doesn't swamp FRF)

    t = [i * dt for i in range(n)]
    enc_vel = [0.0] * n
    enc_pos = [0.0] * n
    pos = 0.0
    for i, ti in enumerate(t):
        # Slow smooth bidirectional velocity (+/- 0.8 rad/s at 0.5 Hz)
        v_slow = 0.8 * math.sin(2.0 * math.pi * 0.5 * ti)
        v_hf = sum(amp_ms_vel * math.sin(2.0 * math.pi * f * ti + ph) for f, ph in zip(freqs_ms, phases_ms))
        v = v_slow + v_hf
        enc_vel[i] = v
        if i > 0:
            # Trapezoidal integration avoids artificial 0.5*dt Euler phase lag between pos and vel
            pos += 0.5 * (enc_vel[i - 1] + v) * dt
        enc_pos[i] = pos

    # Simulate exact 2nd-order belt dynamics using RK4 with sub-stepping
    wn = 2.0 * math.pi * true_fr_hz
    wn2 = wn * wn
    c = 2.0 * true_zeta * wn
    imu_pos_nd = [0.0] * n
    imu_vel_nd = [0.0] * n
    y = enc_pos[0]
    yd = 0.0
    sub = 4
    h = dt / sub
    for i in range(n):
        u0 = enc_pos[i]
        u1 = enc_pos[i + 1] if i + 1 < n else enc_pos[i]
        imu_pos_nd[i] = y
        imu_vel_nd[i] = yd
        for s in range(sub):
            a = s / sub
            u = u0 + a * (u1 - u0)
            u_m = u0 + (a + 0.5 / sub) * (u1 - u0)
            u_e = u0 + ((s + 1) / sub) * (u1 - u0)

            def acc(py: float, pv: float, pu: float) -> float:
                return wn2 * (pu - py) - c * pv

            k1y, k1v = yd, acc(y, yd, u)
            k2y, k2v = yd + 0.5 * h * k1v, acc(y + 0.5 * h * k1y, yd + 0.5 * h * k1v, u_m)
            k3y, k3v = yd + 0.5 * h * k2v, acc(y + 0.5 * h * k2y, yd + 0.5 * h * k2v, u_m)
            k4y, k4v = yd + h * k3v, acc(y + h * k3y, yd + h * k3v, u_e)
            y += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
            yd += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    # Apply pure delay lag = 2.0 ms and known backlash hysteresis = 0.15 deg
    lag_steps = int(round(true_lag_ms * 1e-3 / dt))
    half_bl_rad = 0.5 * true_backlash_deg * DEG2RAD
    imu_pos = [0.0] * n
    imu_vel = [0.0] * n
    bl_state = 0.0
    for i in range(n):
        idx = max(0, i - lag_steps)
        v_slow_d = 0.8 * math.sin(2.0 * math.pi * 0.5 * max(0.0, t[i] - true_lag_ms * 1e-3))
        if v_slow_d > 0.05:
            bl_state = -half_bl_rad
        elif v_slow_d < -0.05:
            bl_state = +half_bl_rad
        imu_pos[i] = imu_pos_nd[idx] + bl_state + rng.gauss(0.0, 0.00015)
        imu_vel[i] = imu_vel_nd[idx] + rng.gauss(0.0, 0.01)

    res = analyze_belt_data(t, imu_pos, imu_vel, enc_pos, enc_vel, axis_label="yaw")
    print_report(res)

    err_fr = abs(res["f_r_hz"] - true_fr_hz)
    err_zeta = abs(res["zeta_fit"] - true_zeta)
    err_lag = abs(res["pure_lag_ms"] - true_lag_ms)
    err_bl = abs(res["backlash_deg"] - true_backlash_deg)

    ok = (err_fr < 3.0) and (err_zeta < 0.08) and (err_lag < 0.4) and (err_bl < 0.04)
    print("\n================ --self-test 校验 ================")
    print(f"真值: f_r={true_fr_hz:.2f} Hz, zeta={true_zeta:.3f}, lag={true_lag_ms:.2f} ms, backlash={true_backlash_deg:.3f}°")
    print(
        f"误差: |Δf_r|={err_fr:.2f} Hz (<3.0), |Δzeta|={err_zeta:.3f} (<0.08), "
        f"|Δlag|={err_lag:.3f} ms (<0.4), |Δbacklash|={err_bl:.4f}° (<0.04)"
    )
    print(f"结果: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="三号步兵同步带柔性模态与连杆回差辨识（纯 Python 标准库）")
    ap.add_argument("csv", nargs="?", default="", help="单 CSV 文件路径")
    ap.add_argument("--imu", default="", help="双 CSV 模式：IMU CSV 路径")
    ap.add_argument("--enc", default="", help="双 CSV 模式：编码器 CSV 路径")
    ap.add_argument("--axis", default="", help="筛选或标注轴名称（如 yaw / pitch）")
    ap.add_argument("--gear-ratio", type=float, default=1.0, help="编码器到负载端减速比（默认 1.0）")
    ap.add_argument("--angle-unit", choices=["rad", "deg"], default="rad", help="角度/角速度单位（默认 rad）")
    ap.add_argument("--f-min", type=float, default=5.0, help="FRF 最低频率 Hz（默认 5）")
    ap.add_argument("--f-max", type=float, default=120.0, help="FRF 最高频率 Hz（默认 120）")
    ap.add_argument("--col-t", default="", help="单 CSV 时间列名覆盖")
    ap.add_argument("--col-imu-t", default="", help="双 CSV IMU 时间列名覆盖")
    ap.add_argument("--col-enc-t", default="", help="双 CSV 编码器时间列名覆盖")
    ap.add_argument("--col-imu-pos", default="", help="IMU 位置列名覆盖")
    ap.add_argument("--col-imu-vel", default="", help="IMU 速度列名覆盖")
    ap.add_argument("--col-enc-pos", default="", help="编码器位置列名覆盖")
    ap.add_argument("--col-enc-vel", default="", help="编码器速度列名覆盖")
    ap.add_argument("--col-axis", default="", help="axis 列名覆盖")
    ap.add_argument("--col-cmd", default="", help="cmd 列名覆盖（预留兼容）")
    ap.add_argument("--self-test", action="store_true", help="运行内置合成数据自测")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        return run_self_test()
    if args.imu or args.enc:
        if not (args.imu and args.enc):
            print("错误: 双 CSV 模式必须同时指定 --imu 和 --enc", file=sys.stderr)
            return 2
        t, ip, iv, ep, ev, axis_label = _load_dual_csv(args)
    elif args.csv:
        t, ip, iv, ep, ev, axis_label = _load_single_csv(args)
    else:
        build_parser().print_help()
        return 2

    if args.gear_ratio <= 0.0:
        print("错误: --gear-ratio 必须 > 0", file=sys.stderr)
        return 2

    res = analyze_belt_data(t, ip, iv, ep, ev, axis_label=axis_label, f_min=args.f_min, f_max=args.f_max)
    print_report(res)
    return 0 if res["grade"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
