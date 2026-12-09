#!/usr/bin/env python3
"""
三阶段端到端云台系统辨识脚本（纯 Python 3 标准库，无 numpy/scipy 依赖）。
吸收 Reborn 战队“PRBS 激励 → 非参数辨识 → 参数辨识与频响反查 → 质量门控”三阶段架构，
适配上位机 100 Hz 位置/前馈闭环端到端辨识（兼容旧版阶跃+扫频 CSV 与新版含 PRBS CSV）：
  Stage 1: 读取激励与限幅饱和统计（支持 step / chirp / zero-DC PRBS）
  Stage 2: 非参数辨识
           - 50% 重叠 Hann 窗 Welch 互谱频响 G_hat(jw) 与相干度 gamma^2(w)
           - 差分互相关脉冲峰值延迟 peak_lag_ms（免模型纯延迟校验）
           - 40 ms 窗口角度增量 vs 角速度积分一致性自检 (alpha, corr)
  Stage 3: 参数拟合 + 复频响反查 + 6 项硬性拒收门控
           - 一阶+延迟 / 二阶(+速度前馈零点)+延迟双通道联合拟合
           - 高相干频点复频响相对误差 frf_match_err_pct（含低频/高频分段，破除“高 R^2 骗局”）
           - 任一质量门控不通过则输出 REJECT 与具体 fail_reasons，防止脏参数写入 YAML
"""

import argparse
import cmath
import csv
import math


NONPARAM_FREQS_HZ = [0.40, 0.65, 1.00, 1.60, 2.50, 3.60, 4.70, 6.00]


def load_csv(path):
    rows = []
    with open(path, "r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "t": float(r["t_sim_s"]),
                "phase": r["phase"],
                "uy": float(r["cmd_yaw_rad"]),
                "yy": float(r["muzzle_yaw_rad"]),
                "up": float(r["cmd_pitch_rad"]),
                "yp": float(r["muzzle_pitch_rad"]),
                "uvy": float(r["cmd_yaw_vel"]) if r.get("cmd_yaw_vel") else None,
                "uvp": float(r["cmd_pitch_vel"]) if r.get("cmd_pitch_vel") else None,
                "vy": float(r["yaw_vel_meas"]) if r.get("yaw_vel_meas") else None,
                "vp": float(r["pitch_vel_meas"]) if r.get("pitch_vel_meas") else None,
                "bs": float(r["bullet_speed"]) if r.get("bullet_speed") else None,
                "cy": int(float(r["yaw_clamped"])) if r.get("yaw_clamped") not in (None, "") else 0,
                "cp": int(float(r["pitch_clamped"])) if r.get("pitch_clamped") not in (None, "") else 0,
            })
    return rows


def resample_series(ts, vals, dt=0.005):
    t0, t1 = ts[0], ts[-1]
    n = int((t1 - t0) / dt) + 1
    out = []
    j = 0
    for i in range(n):
        t = t0 + i * dt
        while j + 1 < len(ts) and ts[j + 1] < t:
            j += 1
        if j + 1 < len(ts) and ts[j + 1] > ts[j]:
            a = (t - ts[j]) / (ts[j + 1] - ts[j])
            v = vals[j] + a * (vals[j + 1] - vals[j])
        else:
            v = vals[j]
        out.append(v)
    return out


def resample_uniform(ts, us, ys, dt=0.005):
    t0, t1 = ts[0], ts[-1]
    n = int((t1 - t0) / dt) + 1
    out_t, out_u, out_y = [], [], []
    j = 0
    for i in range(n):
        t = t0 + i * dt
        while j + 1 < len(ts) and ts[j + 1] < t:
            j += 1
        if j + 1 < len(ts) and ts[j + 1] > ts[j]:
            a = (t - ts[j]) / (ts[j + 1] - ts[j])
            u = us[j] + a * (us[j + 1] - us[j])
            y = ys[j] + a * (ys[j + 1] - ys[j])
        else:
            u, y = us[j], ys[j]
        out_t.append(t)
        out_u.append(u)
        out_y.append(y)
    return out_t, out_u, out_y


def sim_first_order(u, dt, delay_steps, tau):
    n = len(u)
    y = [0.0] * n
    a = math.exp(-dt / max(1e-5, tau))
    b = 1.0 - a
    cur = u[0]
    for i in range(n):
        idx = i - delay_steps
        ui = u[idx] if idx >= 0 else u[0]
        cur = a * cur + b * ui
        y[i] = cur
    return y


def sim_second_order_pva(u_pos, u_vel, dt, delay_steps, wn, zeta, ff_ratio=0.0):
    """
    二阶 + 速度前馈 + 纯延迟模型：
      y_ddot + 2*zeta*wn*y_dot + wn^2*y = wn^2*u_pos(t-tau) + (ff_ratio*2*zeta*wn)*u_vel(t-tau)
    返回 (y_pos, y_vel) 双通道输出，用于联合拟合 (角度, 角速度)。
    """
    n = len(u_pos)
    y_pos = [0.0] * n
    y_vel = [0.0] * n
    pos = u_pos[0]
    vel = 0.0
    wn2 = wn * wn
    c = 2.0 * zeta * wn
    kv = ff_ratio * c
    sub = max(1, int(math.ceil(dt * wn * max(1.0, 2.0 * zeta) / 0.15)))
    h = dt / sub
    for i in range(n):
        idx = i - delay_steps
        up = u_pos[idx] if idx >= 0 else u_pos[0]
        uv = (u_vel[idx] if idx >= 0 else 0.0) if u_vel is not None else 0.0
        for _ in range(sub):
            acc1 = wn2 * (up - pos) + kv * uv - c * vel
            p_mid = pos + 0.5 * h * vel
            v_mid = vel + 0.5 * h * acc1
            acc2 = wn2 * (up - p_mid) + kv * uv - c * v_mid
            pos += h * v_mid
            vel += h * acc2
        y_pos[i] = pos
        y_vel[i] = vel
    return y_pos, y_vel


def sim_second_order(u, dt, delay_steps, wn, zeta):
    yp, _ = sim_second_order_pva(u, None, dt, delay_steps, wn, zeta, 0.0)
    return yp


def mse_and_r2(y_meas, y_pred, start_idx=0):
    ys = y_meas[start_idx:]
    yp = y_pred[start_idx:]
    n = len(ys)
    mean_y = sum(ys) / n
    ss_res = sum((a - b) ** 2 for a, b in zip(ys, yp))
    ss_tot = sum((a - mean_y) ** 2 for a in ys) + 1e-12
    rmse = math.sqrt(ss_res / n)
    r2 = 1.0 - ss_res / ss_tot
    return rmse, r2


def sensor_consistency_check(y_pos, y_vel, dt, win_s=0.04):
    """
    Stage 2 自检（借鉴 Reborn 陀螺仪 vs 编码器窗口积分回归）：
    在 40 ms 窗口内对比实测角度增量 dtheta 与角速度梯形积分 int(omega dt)。
      alpha = sum(dtheta * int_w) / sum(dtheta^2)
      corr  = sum(dtheta * int_w) / sqrt(sum(dtheta^2) * sum(int_w^2))
    正常应满足 alpha ≈ 1.0, corr ≈ 1.0；
    alpha < 0 表示角度与角速度正方向反接；|alpha| < 0.75 表示角速度通道衰减或标度错误。
    """
    step = max(2, int(round(win_s / dt)))
    n = min(len(y_pos), len(y_vel))
    s_xx = 0.0
    s_yy = 0.0
    s_xy = 0.0
    windows = 0
    for i in range(0, n - step, step):
        dtheta = y_pos[i + step] - y_pos[i]
        int_w = 0.0
        for k in range(i, i + step):
            int_w += 0.5 * (y_vel[k] + y_vel[k + 1]) * dt
        s_xx += dtheta * dtheta
        s_yy += int_w * int_w
        s_xy += dtheta * int_w
        windows += 1
    if windows < 5 or s_xx < 1e-10 or s_yy < 1e-10:
        return {"valid": False, "alpha": 0.0, "corr": 0.0, "windows": windows}
    alpha = s_xy / s_xx
    corr = s_xy / math.sqrt(s_xx * s_yy)
    return {"valid": True, "alpha": alpha, "corr": corr, "windows": windows}


def welch_frf_coherence(u, y, dt, freqs_hz=None, seg_s=5.08):
    """
    Stage 2 非参数频响与相干度（50% 重叠 Hann 窗 Welch 互谱法）：
      G_hat(jw) = S_uy(jw) / S_uu(w)
      gamma^2(w) = |S_uy(jw)|^2 / (S_uu(w) * S_yy(w))
    对上位机闭环辨识而言，激励指令 u(t) 与输出传感器噪声统计独立，
    因此 S_uy / S_uu 天然抑制输出噪声偏置。
    """
    if freqs_hz is None:
        freqs_hz = NONPARAM_FREQS_HZ
    n = min(len(u), len(y))
    if n < 40:
        return {"segments": 0, "points": [], "mean_coh": 0.0}

    seg_len = int(round(seg_s / dt))
    if seg_len > n:
        # 兼容较短的扫频段：尽量拆成至少 3 段 50% 重叠窗以获得有效相干度
        seg_len = max(40, n // 2)
    hop = max(1, seg_len // 2)
    starts = list(range(0, n - seg_len + 1, hop))
    if not starts:
        starts = [0]
        seg_len = n

    # 预计算 Hann 窗
    denom = max(1, seg_len - 1)
    win = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom)) for i in range(seg_len)]

    points = []
    valid_cohs = []
    for f in freqs_hz:
        # 频率不能超过奈奎斯特，且至少在窗内包含 1.5 个周期
        if f >= 0.45 / dt or f * (seg_len * dt) < 1.2:
            continue
        w = 2.0 * math.pi * f
        rot = cmath.exp(-1j * w * dt)
        s_uu = 0.0
        s_yy = 0.0
        s_uy = 0j
        for st in starts:
            su_seg = u[st:st + seg_len]
            sy_seg = y[st:st + seg_len]
            mu = sum(su_seg) / seg_len
            my = sum(sy_seg) / seg_len
            U = 0j
            Y = 0j
            phasor = 1.0 + 0j
            for k in range(seg_len):
                wk = win[k]
                U += (su_seg[k] - mu) * wk * phasor
                Y += (sy_seg[k] - my) * wk * phasor
                phasor *= rot
            s_uu += (U.real * U.real + U.imag * U.imag)
            s_yy += (Y.real * Y.real + Y.imag * Y.imag)
            s_uy += U.conjugate() * Y

        if s_uu < 1e-10 or s_yy < 1e-10:
            continue
        G = s_uy / s_uu
        coh = min(1.0, max(0.0, (abs(s_uy) ** 2) / (s_uu * s_yy)))
        gain_db = 20.0 * math.log10(max(1e-9, abs(G)))
        phase_deg = math.degrees(cmath.phase(G))
        points.append({
            "freq": f,
            "G": G,
            "gain_db": gain_db,
            "phase_deg": phase_deg,
            "coh": coh,
            "s_uu": s_uu,
        })
        valid_cohs.append(coh)

    mean_coh = sum(valid_cohs) / len(valid_cohs) if valid_cohs else 0.0
    return {"segments": len(starts), "seg_s": seg_len * dt, "points": points, "mean_coh": mean_coh}


def estimate_peak_lag_ms(u, y, dt, max_lag_s=0.16):
    """
    Stage 2 免模型脉冲峰值延迟估计：
    对一阶差分 du, dy 做归一化互相关，返回峰值相关对应的延迟 (ms) 与峰值相关系数。
    """
    n = min(len(u), len(y))
    if n < 20:
        return 0.0, 0.0
    du = [u[i] - u[i - 1] for i in range(1, n)]
    dy = [y[i] - y[i - 1] for i in range(1, n)]
    m = len(du)
    max_lag = min(int(round(max_lag_s / dt)), m // 4)
    best_lag = 0
    best_corr = -1e9
    for lag in range(0, max_lag + 1):
        s_xy = 0.0
        s_xx = 0.0
        s_yy = 0.0
        for i in range(m - lag):
            a = du[i]
            b = dy[i + lag]
            s_xy += a * b
            s_xx += a * a
            s_yy += b * b
        if s_xx > 1e-12 and s_yy > 1e-12:
            c = s_xy / math.sqrt(s_xx * s_yy)
            if c > best_corr:
                best_corr = c
                best_lag = lag
    return best_lag * dt * 1000.0, (best_corr if best_corr > -1e8 else 0.0)


def eval_param_frf(freq, tau_d, wn, zeta, ff_ratio):
    w = 2.0 * math.pi * freq
    s = 1j * w
    kv = ff_ratio * 2.0 * zeta * wn
    H = (kv * s + wn * wn) / (s * s + 2.0 * zeta * wn * s + wn * wn)
    return H * cmath.exp(-1j * w * tau_d)


def compute_frf_match_error(nonparam, tau_d, wn, zeta, ff_ratio, min_coh=0.70):
    """
    Stage 3 复频响反查：
    在高相干频点（gamma^2 >= min_coh）对比参数模型 G_param(jw) 与实测非参数 G_hat(jw)，
    计算整体与低/高频分段的复数相对误差（%）。
    """
    pts = nonparam["points"]
    trust_coh = nonparam["segments"] >= 3
    all_errs = []
    low_errs = []
    high_errs = []
    table = []
    for p in pts:
        f = p["freq"]
        Gp = eval_param_frf(f, tau_d, wn, zeta, ff_ratio)
        mag_meas = abs(p["G"])
        rel_err = abs(Gp - p["G"]) / max(1e-6, mag_meas) * 100.0
        used = (p["coh"] >= min_coh) if trust_coh else True
        if used:
            all_errs.append(rel_err)
            if f <= 1.65:
                low_errs.append(rel_err)
            elif f >= 2.45:
                high_errs.append(rel_err)
        table.append({
            "freq": f,
            "meas_db": p["gain_db"],
            "meas_deg": p["phase_deg"],
            "coh": p["coh"],
            "param_db": 20.0 * math.log10(max(1e-9, abs(Gp))),
            "param_deg": math.degrees(cmath.phase(Gp)),
            "err_pct": rel_err,
            "used": used,
        })
    overall = math.sqrt(sum(e * e for e in all_errs) / len(all_errs)) if all_errs else None
    low_err = math.sqrt(sum(e * e for e in low_errs) / len(low_errs)) if low_errs else None
    high_err = math.sqrt(sum(e * e for e in high_errs) / len(high_errs)) if high_errs else None
    return {
        "frf_match_err_pct": overall,
        "low_freq_err_pct": low_err,
        "high_freq_err_pct": high_err,
        "used_points": len(all_errs),
        "table": table,
    }


def evaluate_quality_gate(
    n_samples, nonparam, r2_2, frf_check, sensor_check, clamped_pct, wn, zeta
):
    """
    Stage 3 六项硬性质量门控（吸收 Reborn 拒收机制）：
      1. INSUFFICIENT_SAMPLES: 有效样本不足
      2. LOW_COHERENCE: 多段 Welch 平均相干度 < 0.50
      3. LOW_R2: 时域二阶拟合 R^2 < 0.80
      4. HIGH_FRF_MISMATCH: 高相干频点复频响误差 > 35%
      5. SENSOR_MISMATCH: 角度/角速度自检异常（符号反接、严重衰减或失步）
      6. HIGH_SATURATION / PARAM_OUT_OF_RANGE: 限幅饱和 > 5% 或物理参数越界
    """
    reasons = []
    warnings = []
    if n_samples < 200:
        reasons.append(f"INSUFFICIENT_SAMPLES(n={n_samples}<200)")
    if nonparam["segments"] >= 3 and nonparam["mean_coh"] < 0.50:
        reasons.append(f"LOW_COHERENCE(mean={nonparam['mean_coh']:.3f}<0.50)")
    elif nonparam["segments"] >= 3 and nonparam["mean_coh"] < 0.75:
        warnings.append(f"MODERATE_COHERENCE(mean={nonparam['mean_coh']:.3f})")
    if r2_2 < 0.80:
        reasons.append(f"LOW_R2(R2={r2_2:.4f}<0.80)")
    frf_err = frf_check["frf_match_err_pct"]
    if frf_err is not None:
        if frf_err > 35.0:
            reasons.append(f"HIGH_FRF_MISMATCH(err={frf_err:.1f}%>35%)")
        elif frf_err > 20.0:
            warnings.append(f"ELEVATED_FRF_MISMATCH(err={frf_err:.1f}%>20%)")
    if sensor_check is not None and sensor_check["valid"]:
        a = sensor_check["alpha"]
        c = sensor_check["corr"]
        if a < 0.0:
            reasons.append(f"SENSOR_SIGN_FLIP(alpha={a:.3f}<0)")
        elif a < 0.75 or a > 1.30 or c < 0.90:
            reasons.append(f"SENSOR_MISMATCH(alpha={a:.3f},corr={c:.3f})")
    if clamped_pct > 5.0:
        reasons.append(f"HIGH_SATURATION(clamped={clamped_pct:.1f}%>5%)")
    if wn < 3.0 or wn > 200.0 or zeta < 0.15 or zeta > 2.5:
        reasons.append(f"PARAM_OUT_OF_RANGE(wn={wn:.1f},zeta={zeta:.2f})")
    return {"valid": len(reasons) == 0, "fail_reasons": reasons, "warnings": warnings}


def estimate_kinematic_limits(u, y, dt):
    """从平滑重采样序列估计云台最大角速度、有效最大角加速度（反映惯量）与阶跃超调。"""
    n = len(y)
    ys = [sum(y[max(0, i - 2):min(n, i + 3)]) / (min(n, i + 3) - max(0, i - 2)) for i in range(n)]
    vel = [(ys[i + 1] - ys[i - 1]) / (2.0 * dt) for i in range(1, n - 1)]
    acc = [(vel[i + 1] - vel[i - 1]) / (2.0 * dt) for i in range(1, len(vel) - 1)]
    abs_v = sorted(abs(v) for v in vel)
    abs_a = sorted(abs(a) for a in acc)
    max_vel = abs_v[int(0.99 * (len(abs_v) - 1))] if abs_v else 0.0
    max_acc = abs_a[int(0.98 * (len(abs_a) - 1))] if abs_a else 0.0

    u_peak = max(abs(x) for x in u) if u else 0.0
    y_peak = max(abs(x) for x in y) if y else 0.0
    overshoot_pct = max(0.0, (y_peak - u_peak) / u_peak * 100.0) if u_peak > 1e-3 else 0.0
    return max_vel, max_acc, overshoot_pct


def fit_axis(
    name,
    rows,
    u_key,
    y_key,
    phases,
    dt=0.005,
    uv_key=None,
    vy_key=None,
    clamp_key=None,
    prbs_phase=None,
    chirp_phase=None,
    verbose=True,
):
    sub = [r for r in rows if r["phase"] in phases]
    if len(sub) < 30:
        if verbose:
            print(f"[{name}] 有效样本不足 ({len(sub)})，跳过")
        return None

    ts = [r["t"] for r in sub]
    us = [r[u_key] for r in sub]
    ys = [r[y_key] for r in sub]
    ut, u, y = resample_uniform(ts, us, ys, dt=dt)

    has_uv = uv_key is not None and any(r[uv_key] is not None and abs(r[uv_key]) > 1e-4 for r in sub)
    has_vy = vy_key is not None and any(r[vy_key] is not None and abs(r[vy_key]) > 1e-4 for r in sub)
    u_vel = resample_series(ts, [r[uv_key] or 0.0 for r in sub], dt=dt) if has_uv else None
    y_vel_meas = resample_series(ts, [r[vy_key] or 0.0 for r in sub], dt=dt) if has_vy else None

    clamped_cnt = sum(1 for r in sub if clamp_key and r.get(clamp_key, 0))
    clamped_pct = 100.0 * clamped_cnt / max(1, len(sub))

    skip = int(0.1 / dt)
    y_span = max(y[skip:]) - min(y[skip:])
    if y_span < 0.005:
        if verbose:
            print(f"\n[{name}] 警告：实测云台幅值仅 {math.degrees(y_span):.3f} deg，几乎未响应指令")
        return None

    # ---------- Stage 2: 非参数辨识与传感器自检 ----------
    sensor_check = sensor_consistency_check(y[skip:], y_vel_meas[skip:], dt) if has_vy else None

    # 优先用零直流 PRBS 段做多段 Welch 频响；若无 PRBS 段则回退到扫频段
    np_source = "all"
    np_rows = sub
    if prbs_phase is not None:
        prbs_rows = [r for r in rows if r["phase"] == prbs_phase]
        if len(prbs_rows) >= 100:
            # 去掉首尾各 0.4 s 缓启停斜坡
            t_p0, t_p1 = prbs_rows[0]["t"] + 0.4, prbs_rows[-1]["t"] - 0.4
            trimmed = [r for r in prbs_rows if t_p0 <= r["t"] <= t_p1]
            if len(trimmed) >= 80:
                np_rows = trimmed
                np_source = prbs_phase
    if np_source == "all" and chirp_phase is not None:
        chirp_rows = [r for r in rows if r["phase"] == chirp_phase]
        if len(chirp_rows) >= 80:
            np_rows = chirp_rows
            np_source = chirp_phase

    _, u_np, y_np = resample_uniform(
        [r["t"] for r in np_rows],
        [r[u_key] for r in np_rows],
        [r[y_key] for r in np_rows],
        dt=dt,
    )
    seg_s = 5.08 if "prbs" in np_source else 2.5
    nonparam = welch_frf_coherence(u_np, y_np, dt, NONPARAM_FREQS_HZ, seg_s=seg_s)
    peak_lag_ms, peak_lag_corr = estimate_peak_lag_ms(u_np, y_np, dt)

    # ---------- Stage 3: 参数拟合 ----------
    pos_scale = max(1e-3, max(abs(x) for x in y[skip:]))
    vel_scale = max(1e-2, max(abs(x) for x in y_vel_meas[skip:])) if has_vy else 1.0

    def joint_loss(yp, yv):
        rp, _ = mse_and_r2(y, yp, skip)
        if not has_vy:
            return rp
        rv, _ = mse_and_r2(y_vel_meas, yv, skip)
        return rp + 0.5 * (pos_scale / vel_scale) * rv

    # 1) 一阶 + 纯延迟 网格搜索 + 细化
    best1 = (1e9, 0, 0.05)
    for d in range(0, int(0.16 / dt) + 1, 2):
        for tau in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18]:
            yp = sim_first_order(u, dt, d, tau)
            rmse, _ = mse_and_r2(y, yp, skip)
            if rmse < best1[0]:
                best1 = (rmse, d, tau)
    _, d0, tau0 = best1
    for d in range(max(0, d0 - 3), d0 + 4):
        for k in range(-10, 11):
            tau = max(0.001, tau0 * (1.0 + 0.05 * k))
            yp = sim_first_order(u, dt, d, tau)
            rmse, _ = mse_and_r2(y, yp, skip)
            if rmse < best1[0]:
                best1 = (rmse, d, tau)
    rmse1, d1, tau1 = best1
    _, r2_1 = mse_and_r2(y, sim_first_order(u, dt, d1, tau1), skip)

    # 2) 二阶 (+ 速度前馈零点) + 纯延迟 网格搜索 + 坐标细化
    ff_grid = [0.0, 0.3, 0.6, 1.0] if has_uv else [0.0]
    best2 = (1e9, d1, 30.0, 0.8, 0.0)
    for d in range(max(0, d1 - 6), d1 + 7, 2):
        for wn in [12.0, 20.0, 30.0, 45.0, 65.0, 90.0]:
            for zeta in [0.4, 0.6, 0.8, 1.0, 1.3]:
                for ff in ff_grid:
                    yp, yv = sim_second_order_pva(u, u_vel, dt, d, wn, zeta, ff)
                    loss = joint_loss(yp, yv)
                    if loss < best2[0]:
                        best2 = (loss, d, wn, zeta, ff)
    for step_scale in [0.25, 0.08, 0.025]:
        improved = True
        while improved:
            improved = False
            _, cd, cwn, cz, cff = best2
            ff_deltas = (-step_scale, 0.0, step_scale) if has_uv else (0.0,)
            for dd in (-1, 0, 1):
                nd = max(0, cd + dd)
                for dw in (-step_scale, 0.0, step_scale):
                    nwn = min(250.0, max(2.0, cwn * (1.0 + dw)))
                    for dz in (-step_scale, 0.0, step_scale):
                        nz = min(3.0, max(0.15, cz * (1.0 + dz)))
                        for dff in ff_deltas:
                            nff = min(1.5, max(0.0, cff + dff))
                            if dd == 0 and dw == 0 and dz == 0 and dff == 0:
                                continue
                            yp, yv = sim_second_order_pva(u, u_vel, dt, nd, nwn, nz, nff)
                            loss = joint_loss(yp, yv)
                            if loss < best2[0] - 1e-7:
                                best2 = (loss, nd, nwn, nz, nff)
                                improved = True

    _, d2, wn2, zeta2, ff2 = best2
    tau_d2 = d2 * dt
    yp2, yv2 = sim_second_order_pva(u, u_vel, dt, d2, wn2, zeta2, ff2)
    rmse2, r2_2 = mse_and_r2(y, yp2, skip)
    max_vel, max_acc, overshoot_pct = estimate_kinematic_limits(u[skip:], y[skip:], dt)

    # ---------- Stage 3 复频响反查 & 6 项质量门控 ----------
    frf_check = compute_frf_match_error(nonparam, tau_d2, wn2, zeta2, ff2)
    gate = evaluate_quality_gate(
        len(u) - skip, nonparam, r2_2, frf_check, sensor_check, clamped_pct, wn2, zeta2
    )

    if verbose:
        r2d = 180.0 / math.pi
        verdict = "PASS" if gate["valid"] else "REJECT"
        print(
            f"\n=== {name} 三阶段端到端辨识结果 [{verdict}] "
            f"(N={len(sub)} 原始帧, dt_avg={(ts[-1]-ts[0])/max(1,len(ts)-1)*1000:.1f} ms, 限幅饱和={clamped_pct:.2f}%) ==="
        )
        print(
            f"  [Stage 2 非参数自检 | 数据段={np_source}, Welch={nonparam['segments']}段×{nonparam.get('seg_s',0):.2f}s]"
        )
        print(
            f"    平均相干度 gamma^2 = {nonparam['mean_coh']:.4f} | "
            f"脉冲峰值延迟 peak_lag = {peak_lag_ms:.1f} ms (corr={peak_lag_corr:.3f})"
        )
        if sensor_check is not None and sensor_check["valid"]:
            print(
                f"    角度-角速度一致性(40ms窗, K={sensor_check['windows']}): "
                f"alpha = {sensor_check['alpha']:.3f}, corr = {sensor_check['corr']:.4f}"
            )

        print("  [Stage 3 参数拟合]")
        print(
            f"    [一阶+延迟] tau_d = {d1*dt*1000:.1f} ms, T = {tau1*1000:.1f} ms "
            f"(bw={1/(2*math.pi*tau1):.2f} Hz) | RMSE = {rmse1*r2d:.3f} deg, R^2 = {r2_1:.5f}"
        )
        ff_str = f", ff_ratio = {ff2:.3f} (kv={ff2*2*zeta2*wn2:.2f})" if has_uv else ""
        print(
            f"    [二阶+延迟] tau_d = {tau_d2*1000:.1f} ms, wn = {wn2:.2f} rad/s, "
            f"zeta = {zeta2:.3f}{ff_str} | 角度 RMSE = {rmse2*r2d:.3f} deg, R^2 = {r2_2:.5f}"
        )
        if has_vy:
            rmse_v, r2_v = mse_and_r2(y_vel_meas, yv2, skip)
            print(
                f"    [角速度拟合] 实测角速度 RMSE = {rmse_v:.3f} rad/s ({rmse_v*r2d:.2f} deg/s), R^2 = {r2_v:.5f}"
            )
        print(
            f"    [惯量/动力学极限] 峰值角速度 = {max_vel:.2f} rad/s, "
            f"有效峰值角加速度 = {max_acc:.1f} rad/s^2, 峰值超调 = {overshoot_pct:.1f}%"
        )

        # 复频响反查表
        fe = frf_check["frf_match_err_pct"]
        fe_str = f"{fe:.2f}%" if fe is not None else "N/A"
        lo_str = f"{frf_check['low_freq_err_pct']:.2f}%" if frf_check["low_freq_err_pct"] is not None else "N/A"
        hi_str = f"{frf_check['high_freq_err_pct']:.2f}%" if frf_check["high_freq_err_pct"] is not None else "N/A"
        print(
            f"  [Stage 3 复频响反查] 整体误差 = {fe_str} (低频<=1.6Hz: {lo_str} | 高频>=2.5Hz: {hi_str}, 有效频点={frf_check['used_points']})"
        )
        if frf_check["table"]:
            print("    Freq(Hz) |  实测增益/相位        |  模型增益/相位        |  相干度  | 复误差")
            for row in frf_check["table"]:
                mark = "*" if row["used"] else " "
                print(
                    f"   {mark}{row['freq']:6.2f}   | {row['meas_db']:+6.2f} dB / {row['meas_deg']:+6.1f}° | "
                    f"{row['param_db']:+6.2f} dB / {row['param_deg']:+6.1f}° |  {row['coh']:.4f}  | {row['err_pct']:5.1f}%"
                )

        if gate["warnings"]:
            print(f"  [质量告警] {', '.join(gate['warnings'])}")
        if not gate["valid"]:
            print(f"  [质量门控 REJECT] 拒收原因: {', '.join(gate['fail_reasons'])}")

    return {
        "name": name,
        "valid": gate["valid"],
        "fail_reasons": gate["fail_reasons"],
        "warnings": gate["warnings"],
        "clamped_pct": clamped_pct,
        "nonparam": nonparam,
        "peak_lag_ms": peak_lag_ms,
        "peak_lag_corr": peak_lag_corr,
        "sensor_check": sensor_check,
        "frf_check": frf_check,
        "tau_d1": d1 * dt,
        "T1": tau1,
        "rmse1": rmse1,
        "r2_1": r2_1,
        "tau_d2": tau_d2,
        "wn": wn2,
        "zeta": zeta2,
        "ff_ratio": ff2,
        "rmse2": rmse2,
        "r2_2": r2_2,
        "max_vel": max_vel,
        "max_acc": max_acc,
        "overshoot_pct": overshoot_pct,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="/tmp/opencode/gimbal_sysid.csv")
    args = ap.parse_args()

    rows = load_csv(args.csv)
    print(f"读取 {args.csv}，共 {len(rows)} 帧，时长 {rows[-1]['t'] - rows[0]['t']:.2f} s")

    ry = fit_axis(
        "YAW",
        rows,
        "uy",
        "yy",
        {"hold", "yaw_step_pos", "yaw_step_neg", "yaw_step_zero", "yaw_chirp", "yaw_prbs", "yaw_prbs_zero"},
        uv_key="uvy",
        vy_key="vy",
        clamp_key="cy",
        prbs_phase="yaw_prbs",
        chirp_phase="yaw_chirp",
    )
    rp = fit_axis(
        "PITCH",
        rows,
        "up",
        "yp",
        {"pitch_step_up", "pitch_step_down", "pitch_step_zero", "pitch_chirp", "pitch_prbs", "pitch_prbs_zero"},
        uv_key="uvp",
        vy_key="vp",
        clamp_key="cp",
        prbs_phase="pitch_prbs",
        chirp_phase="pitch_chirp",
    )

    bs_vals = [r["bs"] for r in rows if r["bs"] is not None and 5.0 < r["bs"] < 35.0]
    if bs_vals:
        mean_bs = sum(bs_vals) / len(bs_vals)
        print(f"\n[弹速统计] 有效样本 {len(bs_vals)} 帧，均值 = {mean_bs:.2f} m/s")

    if ry and rp:
        if not (ry["valid"] and rp["valid"]):
            print("\n=== [REJECT] 本轮辨识未通过质量门控，请先排查上方拒收原因，切勿直接写入 YAML！ ===")
            return
        rec_delay = max(ry["tau_d2"], rp["tau_d2"]) + 0.010  # 纯延迟 + 100Hz 规划周期保持
        rec_yaw_acc = max(15.0, min(120.0, round(ry["max_acc"] * 0.8, 1)))
        rec_pitch_acc = max(20.0, min(150.0, round(rp["max_acc"] * 0.8, 1)))
        print("\n=== [PASS] 建议写入机器人 YAML（如 configs/standard3.yaml）的 MPC 参数 ===")
        print(f"high_speed_delay_time: {rec_delay:.3f}  # s (纯延迟 {max(ry['tau_d2'], rp['tau_d2'])*1000:.0f}ms + 10ms 规划周期)")
        print(f"low_speed_delay_time: {rec_delay:.3f}   # s")
        print(f"air_k: 0.02043                # 实车 17mm 空气阻力系数 (仿真无阻力时用 0.0)")
        print(f"max_yaw_acc: {rec_yaw_acc:.1f}            # rad/s^2 (实测 80% 安全裕度)")
        print(f"max_pitch_acc: {rec_pitch_acc:.1f}          # rad/s^2 (实测 80% 安全裕度)")
        print(f"# 注：若下位机已带速度/加速度前馈，gimbal_yaw_wn / gimbal_pitch_wn 保持 0.0（平滑 MPC 方案 A）")
        print(f"# 仅纯位置环方案 B 才写入以下二阶模型参数：")
        print(f"# gimbal_yaw_wn: {ry['wn']:.2f}          # rad/s (R^2={ry['r2_2']:.4f}, FRF_err={ry['frf_check']['frf_match_err_pct'] or 0:.1f}%)")
        print(f"# gimbal_yaw_zeta: {ry['zeta']:.3f}")
        print(f"# gimbal_pitch_wn: {rp['wn']:.2f}        # rad/s (R^2={rp['r2_2']:.4f}, FRF_err={rp['frf_check']['frf_match_err_pct'] or 0:.1f}%)")
        print(f"# gimbal_pitch_zeta: {rp['zeta']:.3f}")


if __name__ == "__main__":
    main()
