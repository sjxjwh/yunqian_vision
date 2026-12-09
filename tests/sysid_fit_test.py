#!/usr/bin/env python3
"""
三阶段端到端云台系统辨识离线单元测试（借鉴 Reborn host_id_check 正反例验证）。
不依赖实车硬件、串口或仿真器，纯 Python 标准库即可运行：
  1. 正常工况（零直流反码重复 PRBS，二阶+延迟+轻噪声）：验证 PASS、参数精度、相干度、传感器自检与复频响误差；
  2. 反例 1：角速度正方向反接 → 必须触发 SENSOR_SIGN_FLIP 拒收；
  3. 反例 2：角速度通道被严重衰减（0.5x）→ 必须触发 SENSOR_MISMATCH 拒收；
  4. 反例 3：高强度干扰/噪声 → 必须触发 LOW_COHERENCE 拒收；
  5. 反例 4：限幅饱和超 5% → 必须触发 HIGH_SATURATION 拒收；
  6. 反例 5：非线性死区/库仑摩擦畸变 → 验证低频复频响误差显著上升，不会被时域 R^2 掩盖。
"""

import math
import os
import random
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "tools"))

import fit_gimbal_tf as sysid  # noqa: E402


def generate_prbs7_chips():
    """与 real_gimbal_sysid.cpp 完全一致的 7 级反码重复 PRBS（254 拍零直流）。"""
    lfsr = 0x7F
    half = []
    for _ in range(127):
        bit = ((lfsr >> 6) ^ (lfsr >> 5)) & 1
        half.append(1.0 if (lfsr & 1) else -1.0)
        lfsr = ((lfsr << 1) | bit) & 0x7F
        if lfsr == 0:
            lfsr = 0x7F
    chips = half + [-x for x in half]
    assert abs(sum(chips)) < 1e-12, "PRBS 必须严格零直流"
    return chips


def build_prbs_rows(
    wn=36.0,
    zeta=0.72,
    tau_d=0.020,
    amp_deg=4.0,
    noise_std_deg=0.02,
    vel_scale=1.0,
    clamp_ratio=0.0,
    deadzone_deg=0.0,
    seed=42,
):
    rng = random.Random(seed)
    chips = generate_prbs7_chips()
    periods = 2
    total_chips = periods * len(chips)
    chip_s = 0.04
    edge_s = 0.015
    ramp_chips = 10
    sim_dt = 0.005  # 200 Hz 物理仿真，再按 100 Hz (10 ms) 采样
    total_s = total_chips * chip_s
    n_sim = int(round(total_s / sim_dt))
    amp = math.radians(amp_deg)

    ts_sim = [i * sim_dt for i in range(n_sim)]
    u_sim = []
    for t in ts_sim:
        idx = min(total_chips - 1, int(t / chip_s))
        local_t = t - idx * chip_s
        cur = chips[idx % len(chips)]
        prev = 0.0 if idx == 0 else chips[(idx - 1) % len(chips)]
        env = 1.0
        if idx < ramp_chips:
            env = (idx + 1) / ramp_chips
        elif idx >= total_chips - ramp_chips:
            env = (total_chips - idx) / ramp_chips
        if local_t < edge_s and cur != prev:
            s = 0.5 * (1.0 - math.cos(math.pi * local_t / edge_s))
            val = env * (prev + (cur - prev) * s)
        else:
            val = env * cur
        u_sim.append(amp * val)

    delay_steps = int(round(tau_d / sim_dt))
    y_sim, v_sim = sysid.sim_second_order_pva(u_sim, None, sim_dt, delay_steps, wn, zeta, 0.0)

    # 降采样到 100 Hz (每 2 步采 1 帧)
    ts = ts_sim[::2]
    u_pos = u_sim[::2]
    y_true = y_sim[::2]
    v_true = v_sim[::2]
    n = len(ts)

    noise_std = math.radians(noise_std_deg)
    dz = math.radians(deadzone_deg)
    rows = []
    clamp_count = int(round(n * clamp_ratio))
    for i in range(n):
        yi = y_true[i]
        if dz > 0.0:
            # 模拟低频非线性死区/库仑摩擦滞后畸变
            if abs(yi) < dz:
                yi = 0.0
            else:
                yi = math.copysign(abs(yi) - dz, yi)
        yi += rng.gauss(0.0, noise_std)
        vi = vel_scale * v_true[i] + rng.gauss(0.0, noise_std * 5.0)
        rows.append({
            "t": ts[i],
            "phase": "yaw_prbs",
            "uy": u_pos[i],
            "yy": yi,
            "up": 0.0,
            "yp": 0.0,
            "uvy": None,
            "uvp": None,
            "vy": vi,
            "vp": None,
            "bs": 23.0,
            "cy": 1 if i < clamp_count else 0,
            "cp": 0,
        })
    return rows


def run_fit(rows):
    return sysid.fit_axis(
        "YAW",
        rows,
        "uy",
        "yy",
        {"yaw_prbs"},
        dt=0.005,
        uv_key="uvy",
        vy_key="vy",
        clamp_key="cy",
        prbs_phase="yaw_prbs",
        chirp_phase="yaw_chirp",
        verbose=False,
    )


def test_nominal():
    rows = build_prbs_rows(wn=36.0, zeta=0.72, tau_d=0.020, noise_std_deg=0.02)
    res = run_fit(rows)
    assert res is not None and res["valid"], f"正常工况应 PASS，实际失败: {res['fail_reasons']}"
    assert abs(res["wn"] - 36.0) / 36.0 < 0.06, f"wn 误差过大: {res['wn']:.2f}"
    assert abs(res["zeta"] - 0.72) < 0.06, f"zeta 误差过大: {res['zeta']:.3f}"
    assert abs(res["tau_d2"] - 0.020) <= 0.006, f"tau_d 误差过大: {res['tau_d2']*1000:.1f}ms"
    assert res["nonparam"]["segments"] >= 6, f"Welch 段数应 >=6，实际 {res['nonparam']['segments']}"
    assert res["nonparam"]["mean_coh"] > 0.95, f"正常工况相干度偏低: {res['nonparam']['mean_coh']:.4f}"
    assert res["frf_check"]["frf_match_err_pct"] < 12.0, (
        f"正常工况复频响误差偏高: {res['frf_check']['frf_match_err_pct']:.2f}%"
    )
    assert abs(res["sensor_check"]["alpha"] - 1.0) < 0.05
    assert res["sensor_check"]["corr"] > 0.99
    print(
        f"[PASS] nominal: wn={res['wn']:.2f}, zeta={res['zeta']:.3f}, "
        f"tau_d={res['tau_d2']*1000:.1f}ms, coh={res['nonparam']['mean_coh']:.4f}, "
        f"frf_err={res['frf_check']['frf_match_err_pct']:.2f}%, alpha={res['sensor_check']['alpha']:.3f}"
    )


def test_sign_flip_rejected():
    rows = build_prbs_rows(vel_scale=-1.0)
    res = run_fit(rows)
    assert res is not None and not res["valid"], "角速度符号反接必须 REJECT"
    assert any("SENSOR_SIGN_FLIP" in r for r in res["fail_reasons"]), f"未触发 SENSOR_SIGN_FLIP: {res['fail_reasons']}"
    print(f"[PASS] counterexample_sign_flip: rejected with {res['fail_reasons']}")


def test_attenuated_vel_rejected():
    rows = build_prbs_rows(vel_scale=0.55)
    res = run_fit(rows)
    assert res is not None and not res["valid"], "角速度严重衰减必须 REJECT"
    assert any("SENSOR_MISMATCH" in r for r in res["fail_reasons"]), f"未触发 SENSOR_MISMATCH: {res['fail_reasons']}"
    print(f"[PASS] counterexample_attenuated_vel: rejected with {res['fail_reasons']}")


def test_low_coherence_rejected():
    rows = build_prbs_rows(noise_std_deg=12.0)
    res = run_fit(rows)
    assert res is not None and not res["valid"], "强噪声低相干度必须 REJECT"
    assert any("LOW_COHERENCE" in r for r in res["fail_reasons"]), f"未触发 LOW_COHERENCE: {res['fail_reasons']}"
    print(f"[PASS] counterexample_low_coherence: rejected with {res['fail_reasons']}")


def test_high_saturation_rejected():
    rows = build_prbs_rows(clamp_ratio=0.12)
    res = run_fit(rows)
    assert res is not None and not res["valid"], "限幅饱和超 5% 必须 REJECT"
    assert any("HIGH_SATURATION" in r for r in res["fail_reasons"]), f"未触发 HIGH_SATURATION: {res['fail_reasons']}"
    print(f"[PASS] counterexample_high_saturation: rejected with {res['fail_reasons']}")


def test_nonlinear_deadzone_exposed_by_frf():
    rows = build_prbs_rows(deadzone_deg=2.2, noise_std_deg=0.02)
    res = run_fit(rows)
    assert res is not None
    frf_err = res["frf_check"]["frf_match_err_pct"]
    assert frf_err is not None and frf_err > 20.0, f"死区非线性应拉高复频响误差，实际 {frf_err}"
    print(
        f"[PASS] counterexample_nonlinear_deadzone: R2={res['r2_2']:.4f}, "
        f"frf_err={frf_err:.1f}% (valid={res['valid']}, reasons={res['fail_reasons']}, warnings={res['warnings']})"
    )


def main():
    test_nominal()
    test_sign_flip_rejected()
    test_attenuated_vel_rejected()
    test_low_coherence_rejected()
    test_high_saturation_rejected()
    test_nonlinear_deadzone_exposed_by_frf()
    print("\n全部 6 项三阶段系统辨识离线单测通过！")


if __name__ == "__main__":
    main()
