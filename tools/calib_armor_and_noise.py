#!/usr/bin/env python3
"""
三号步兵装甲板灯条尺寸复核 + EKF 观测噪声 (ekf_measurement_noise) YAML 生成器（纯 Python 3 标准库）。

子命令：
  1. caliper：输入卡尺实测灯条中心距 small_w / big_w / bar_len（自动识别 m 或 mm）
     及可选卷尺真值 vs PnP 测距列表，计算理论深度缩放偏差 Z_hat/Z - 1，
     并打印可直接粘贴到 configs/standard3.yaml 的 YAML 片段。
  2. noise：基于 --profile {A,B_fix}（可选解析 ekf_consistency_audit 日志或静态 CSV），
     打印可直接粘贴到 configs/standard3.yaml 的 ekf_measurement_noise（含 variance_scale: 1.0）
     与 iae_tau_down_xy / iae_tau_down_w 阶梯 YAML 片段（B_fix 数值与 configs/sim.yaml 严格一致）。

用法示例：
  python3 tools/calib_armor_and_noise.py caliper --small-w 135 --big-w 230 --bar-len 56
  python3 tools/calib_armor_and_noise.py caliper --small-w 0.13035 --big-w 0.230 --bar-len 0.05557 --pair 2.0:2.07 --pair 3.5:3.62 --pair 5.5:5.69
  python3 tools/calib_armor_and_noise.py noise --profile B_fix
  python3 tools/calib_armor_and_noise.py noise --audit-log audit.txt --profile B_fix
  python3 tools/calib_armor_and_noise.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# 联盟赛老装甲板默认灯条中心距 (m)
DEFAULT_SMALL_W_M = 0.135
DEFAULT_BIG_W_M = 0.230
DEFAULT_BAR_LEN_M = 0.056

# 与 tasks/auto_aim/target.hpp & configs/sim.yaml (B_fix) 严格一致的观测噪声 Profile
PROFILES: Dict[str, Dict[str, float]] = {
    "A": {
        "variance_scale": 1.0,
        "uv_floor_px": 3.50,
        "uv_scale": 0.060,
        "length_floor_px": 3.00,
        "length_scale": 0.120,
        "angle_floor_rad": 0.100,
        "angle_endpoint_sigma_px": 3.00,
        "angle_min_rad": 0.050,
        "angle_max_rad": 0.450,
        "angle_min_length_px": 8.0,
        "diff_sigma_m": 0.060,
    },
    "B_fix": {
        "variance_scale": 1.0,
        "uv_floor_px": 2.20,
        "uv_scale": 0.030,
        "length_floor_px": 2.50,
        "length_scale": 0.070,
        "angle_floor_rad": 0.060,
        "angle_endpoint_sigma_px": 2.00,
        "angle_min_rad": 0.020,
        "angle_max_rad": 0.400,
        "angle_min_length_px": 8.0,
        "diff_sigma_m": 0.035,
    },
}

# SOP Stage 2.5 IAE 水平衰减阶梯 (s)
IAE_LADDER: List[Tuple[str, float, float]] = [
    ("conservative", 0.16, 0.32),
    ("mid", 0.12, 0.24),
    ("sim", 0.08, 0.16),
]


# ---------------------------------------------------------------------------
# Subcommand 1: caliper
# ---------------------------------------------------------------------------

def to_meters(val: float, unit: str) -> float:
    if unit == "mm":
        return val * 1e-3
    if unit == "m":
        return val
    # auto: values > 1.0 are unambiguously mm for armor dimensions
    return val * 1e-3 if val > 1.0 else val


def parse_pairs(raw_pairs: Sequence[str], csv_path: str = "") -> List[Tuple[float, float]]:
    pairs: List[Tuple[float, float]] = []
    for item in raw_pairs:
        sep = ":" if ":" in item else ","
        parts = [p.strip() for p in item.split(sep)]
        if len(parts) != 2:
            raise ValueError(f"无法解析 --pair '{item}'，格式应为 TAPE:PNP（例如 3.5:3.57）")
        pairs.append((float(parts[0]), float(parts[1])))
    if csv_path:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        reader = csv.DictReader(lines)
        for r in reader:
            pairs.append((float(r["tape_dist"]), float(r["pnp_dist"])))
    return pairs


def compute_caliper_report(
    small_w_m: float,
    big_w_m: float,
    bar_len_m: float,
    pairs: Sequence[Tuple[float, float]] = (),
) -> Dict[str, object]:
    # 若仍使用默认模型值，而实物为实测值，理论深度偏差 Z_hat/Z - 1 ≈ W_model / W_true - 1
    bias_small = DEFAULT_SMALL_W_M / small_w_m - 1.0
    bias_big = DEFAULT_BIG_W_M / big_w_m - 1.0
    bias_len = DEFAULT_BAR_LEN_M / bar_len_m - 1.0

    dist_stats: Optional[Dict[str, object]] = None
    if pairs:
        rel_errs = [(pnp / tape - 1.0) for tape, pnp in pairs]
        abs_errs = [pnp - tape for tape, pnp in pairs]
        sum_tt = sum(t * t for t, _ in pairs)
        scale = sum(t * p for t, p in pairs) / max(1e-12, sum_tt)
        fit_res = [p - scale * t for t, p in pairs]
        fit_rmse = math.sqrt(sum(e * e for e in fit_res) / len(fit_res))
        mean_rel = sum(rel_errs) / len(rel_errs)
        # Constant-offset test: mean(pnp - tape)
        mean_off = sum(abs_errs) / len(abs_errs)
        const_rmse = math.sqrt(sum((e - mean_off) ** 2 for e in abs_errs) / len(abs_errs))
        dist_stats = {
            "pairs": list(pairs),
            "rel_errs_pct": [e * 100.0 for e in rel_errs],
            "mean_rel_pct": mean_rel * 100.0,
            "scale_bias_pct": (scale - 1.0) * 100.0,
            "scale_rmse_m": fit_rmse,
            "mean_offset_m": mean_off,
            "offset_rmse_m": const_rmse,
            "gate_pass": max(abs(e) for e in rel_errs) <= 0.01,
            "dominant_kind": "比例缩放（优先核查灯条中心距/焦距）" if fit_rmse <= const_rmse else "常数偏移（优先核查 t_camera2gimbal）",
        }

    yaml_text = (
        f"small_armor_width: {small_w_m:.5f}\n"
        f"big_armor_width: {big_w_m:.5f}\n"
        f"lightbar_length: {bar_len_m:.5f}"
    )

    return {
        "small_w_m": small_w_m,
        "big_w_m": big_w_m,
        "bar_len_m": bar_len_m,
        "bias_small_pct": bias_small * 100.0,
        "bias_big_pct": bias_big * 100.0,
        "bias_len_pct": bias_len * 100.0,
        "dist_stats": dist_stats,
        "yaml": yaml_text,
    }


def print_caliper_report(res: Dict[str, object]) -> None:
    print("================ 装甲板灯条尺寸复核与深度缩放分析 ================")
    print(
        f"[提示] 联盟赛老装甲板默认灯条中心距: small={DEFAULT_SMALL_W_M:.3f} m / "
        f"big={DEFAULT_BIG_W_M:.3f} m / bar_len={DEFAULT_BAR_LEN_M:.3f} m（非塑料外壳外廓！）"
    )
    print(
        f"实测输入 (m): small_w={res['small_w_m']:.5f}, big_w={res['big_w_m']:.5f}, bar_len={res['bar_len_m']:.5f}"
    )
    print(
        f"若保持默认模型值，理论测距缩放偏差 Z_hat/Z - 1:\n"
        f"  - 小装甲宽: {res['bias_small_pct']:+.2f}%  |  大装甲宽: {res['bias_big_pct']:+.2f}%  |  灯条长: {res['bias_len_pct']:+.2f}%"
    )
    if res["dist_stats"] is not None:
        ds = res["dist_stats"]
        print("\n[实测卷尺 vs PnP 测距比对]")
        for (tape, pnp), re_pct in zip(ds["pairs"], ds["rel_errs_pct"]):
            print(f"  - tape={tape:.3f} m | pnp={pnp:.3f} m | 误差={pnp - tape:+.4f} m ({re_pct:+.2f}%)")
        gate = "PASS" if ds["gate_pass"] else "FAIL"
        print(
            f"  比例拟合: Z_hat/Z - 1 = {ds['scale_bias_pct']:+.2f}% (残差 RMSE={ds['scale_rmse_m']:.4f} m) "
            f"| 常数偏置: {ds['mean_offset_m']:+.4f} m (RMSE={ds['offset_rmse_m']:.4f} m)"
        )
        print(f"  主导特征: {ds['dominant_kind']} | SOP Stage 1 深度门控 (<=1%): {gate}")

    print("\n--- 可直接粘贴到 configs/standard3.yaml ---")
    print(res["yaml"])


# ---------------------------------------------------------------------------
# Subcommand 2: noise
# ---------------------------------------------------------------------------

AUDIT_ROW_RE = re.compile(
    r"^\|\s*(?P<sc>[^|]+?)\s*\|\s*(?P<prof>[^|]+?)\s*\|\s*(?P<nis>[0-9.]+)\s*\|\s*(?P<rej>[0-9.]+)%\s*\|"
    r"\s*(?P<neesp>[0-9.]+)\s*\|\s*(?P<covp>[0-9.]+)%\s*\|\s*(?P<neesw>[0-9.]+)\s*\|\s*(?P<covw>[0-9.]+)%\s*\|"
    r"\s*(?P<rmsep>[0-9.]+)\s*\|\s*(?P<rphi>[0-9.]+)\s*\|\s*(?P<rw>[0-9.]+)\s*\|"
    r"\s*(?P<ac1>[+-]?[0-9.]+)\s*/\s*(?P<ac2>[+-]?[0-9.]+)\s*\|\s*(?P<divg>\d+)\s*/\s*(?P<npd>\d+)\s*/\s*(?P<slp>\d+)"
)


def parse_audit_log(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = AUDIT_ROW_RE.match(line.strip())
            if m:
                rows.append({
                    "scenario": m.group("sc"),
                    "profile": m.group("prof"),
                    "nis_m": float(m.group("nis")),
                    "gate_rej_pct": float(m.group("rej")),
                    "nees_p": float(m.group("neesp")),
                    "cov_p": float(m.group("covp")),
                    "nees_w": float(m.group("neesw")),
                    "cov_w": float(m.group("covw")),
                    "ac1": float(m.group("ac1")),
                    "ac2": float(m.group("ac2")),
                    "diverged": int(m.group("divg")),
                    "non_pd": int(m.group("npd")),
                    "slip": int(m.group("slp")),
                })
    return rows


def analyze_static_csv(path: str) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError(f"静态 CSV 为空: {path}")
    lmap = {k.strip().lower(): k for k in reader.fieldnames}
    rows = list(reader)

    def col_std(cands: Sequence[str]) -> Optional[float]:
        for c in cands:
            if c in lmap:
                vals = [float(r[lmap[c]]) for r in rows if r.get(lmap[c], "").strip() != ""]
                if len(vals) >= 2:
                    return statistics.stdev(vals)
        return None

    out: Dict[str, float] = {}
    for key, cands in (
        ("u_std_px", ("u", "u_px", "cx")),
        ("v_std_px", ("v", "v_px", "cy")),
        ("length_std_px", ("l", "len", "length_px", "l_px")),
        ("angle_std_rad", ("angle", "angle_rad", "theta_rad")),
        ("diff_std_m", ("diff", "diff_m", "z_diff_m")),
    ):
        s = col_std(cands)
        if s is not None:
            out[key] = s
    return out


def format_noise_yaml(profile: str, tau_level: str = "sim") -> str:
    if profile not in PROFILES:
        raise ValueError(f"未知 profile '{profile}'，可选: {list(PROFILES.keys())}")
    p = PROFILES[profile]
    tau_xy, tau_w = 0.08, 0.16
    for name, tx, tw in IAE_LADDER:
        if name == tau_level:
            tau_xy, tau_w = tx, tw
            break
    lines = [
        f"# EKF UVL 观测噪声配置（Profile {profile}；variance_scale 乘方差而非标准差，严禁与旧 0.5* 语义混用）",
        "ekf_measurement_noise:",
        "  enabled: true",
        f"  variance_scale: {p['variance_scale']:.1f}",
        f"  uv_floor_px: {p['uv_floor_px']:.2f}",
        f"  uv_scale: {p['uv_scale']:.3f}",
        f"  length_floor_px: {p['length_floor_px']:.2f}",
        f"  length_scale: {p['length_scale']:.3f}",
        f"  angle_floor_rad: {p['angle_floor_rad']:.3f}",
        f"  angle_endpoint_sigma_px: {p['angle_endpoint_sigma_px']:.2f}",
        f"  angle_min_rad: {p['angle_min_rad']:.3f}",
        f"  angle_max_rad: {p['angle_max_rad']:.3f}",
        f"  angle_min_length_px: {p['angle_min_length_px']:.1f}",
        f"  diff_sigma_m: {p['diff_sigma_m']:.3f}",
        f"# IAE 水平衰减阶梯 (s): 保守 0.16/0.32 -> 中间 0.12/0.24 -> 仿真候选 0.08/0.16（勿与 Profile 同时改）",
        f"iae_tau_down_xy: {tau_xy:.2f}",
        f"iae_tau_down_w: {tau_w:.2f}",
    ]
    return "\n".join(lines)


def recommend_from_audit(rows: Sequence[Dict[str, object]]) -> Tuple[str, str]:
    by_prof: Dict[str, List[Dict[str, object]]] = {}
    for r in rows:
        by_prof.setdefault(str(r["profile"]), []).append(r)

    summaries = {}
    for prof, lst in by_prof.items():
        nis_ok = all(0.8 <= float(x["nis_m"]) <= 1.2 for x in lst)
        zero_err = all(int(x["diverged"]) == 0 and int(x["non_pd"]) == 0 for x in lst)
        mean_nis = sum(float(x["nis_m"]) for x in lst) / len(lst)
        summaries[prof] = (nis_ok and zero_err, mean_nis, zero_err)

    if "B_fix" in summaries and summaries["B_fix"][0]:
        return "B_fix", f"B_fix 所有场景 NIS/m∈[0.8,1.2] 且零发散/零非正定（均值 {summaries['B_fix'][1]:.3f}）。"
    if "A" in summaries and summaries["A"][0]:
        return "A", f"建议先采用保守 Profile A（均值 NIS/m={summaries['A'][1]:.3f}，零发散/零非正定）。"
    return "A", "未见完全满足 NIS/m∈[0.8,1.2] 的候选行，保守回退 Profile A 并复查 Stage 1/2 几何与延迟。"


def run_noise(args: argparse.Namespace) -> int:
    profile = args.profile
    tau_level = args.tau_level
    print("================ EKF 观测噪声与 IAE 衰减配置生成 ================")
    if args.audit_log:
        rows = parse_audit_log(args.audit_log)
        print(f"[审计日志解析] 文件: {args.audit_log} | 匹配行数: {len(rows)}")
        if rows:
            for r in rows:
                ok = 0.8 <= float(r["nis_m"]) <= 1.2 and int(r["diverged"]) == 0 and int(r["non_pd"]) == 0
                print(
                    f"  - {r['scenario']:<22} {r['profile']:<6} NIS/m={r['nis_m']:.3f} "
                    f"GateRej={r['gate_rej_pct']:.1f}% d/nPD={r['diverged']}/{r['non_pd']} "
                    f"[{'PASS' if ok else 'WARN'}]"
                )
            rec_p, reason = recommend_from_audit(rows)
            print(f"[推荐] {rec_p} — {reason}")
            if not args.profile_explicit:
                profile = rec_p
    if args.static_csv:
        st = analyze_static_csv(args.static_csv)
        print(f"[静态 CSV 观测噪声统计] {args.static_csv}")
        for k, v in st.items():
            print(f"  - {k}: {v:.4f}")
        if st:
            uv_max = max(st.get("u_std_px", 0.0), st.get("v_std_px", 0.0))
            if uv_max > 2.5 or st.get("diff_std_m", 0.0) > 0.045:
                print("[提示] 静态噪声偏大，建议先从保守 Profile A（iae_tau_down=0.16/0.32）起步。")
    if profile == "A" and not args.tau_explicit:
        tau_level = "conservative"

    print("\n--- IAE 水平衰减时间常数阶梯（SOP Stage 2.5）---")
    for idx, (lvl, tx, tw) in enumerate(IAE_LADDER, 1):
        mark = " <- 当前输出" if lvl == tau_level else ""
        print(f"  Step {idx} ({lvl:<12}): iae_tau_down_xy: {tx:.2f}, iae_tau_down_w: {tw:.2f}{mark}")

    print("\n--- 可直接粘贴到 configs/standard3.yaml ---")
    print(format_noise_yaml(profile, tau_level=tau_level))
    return 0


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    # 1. Caliper test against known sim.yaml geometry (0.13035 / 0.135 -> -3.44%, 0.05557 / 0.056 -> -0.77%)
    c_res = compute_caliper_report(
        small_w_m=to_meters(130.35, "auto"),
        big_w_m=to_meters(230.0, "auto"),
        bar_len_m=to_meters(55.57, "auto"),
        pairs=[(2.0, 2.07), (3.5, 3.62), (5.5, 5.69)],
    )
    print_caliper_report(c_res)
    # 0.135 / 0.13035 - 1 = +3.567%
    expected_bias = (0.135 / 0.13035 - 1.0) * 100.0
    ok_cal = (
        abs(c_res["bias_small_pct"] - expected_bias) < 0.02
        and abs(c_res["bias_len_pct"] - (0.056 / 0.05557 - 1.0) * 100.0) < 0.02
        and c_res["dist_stats"]["gate_pass"] is False  # ~3.5% > 1%
        and "small_armor_width: 0.13035" in c_res["yaml"]
        and "big_armor_width: 0.23000" in c_res["yaml"]
        and "lightbar_length: 0.05557" in c_res["yaml"]
    )

    # 2. Noise test: verify B_fix matches configs/sim.yaml values strictly
    yaml_b = format_noise_yaml("B_fix", tau_level="sim")
    yaml_a = format_noise_yaml("A", tau_level="conservative")
    print("\n--- --self-test Noise B_fix 输出 ---")
    print(yaml_b)

    required_b_tokens = [
        "enabled: true",
        "variance_scale: 1.0",
        "uv_floor_px: 2.20",
        "uv_scale: 0.030",
        "length_floor_px: 2.50",
        "length_scale: 0.070",
        "angle_floor_rad: 0.060",
        "angle_endpoint_sigma_px: 2.00",
        "angle_min_rad: 0.020",
        "angle_max_rad: 0.400",
        "angle_min_length_px: 8.0",
        "diff_sigma_m: 0.035",
        "iae_tau_down_xy: 0.08",
        "iae_tau_down_w: 0.16",
    ]
    ok_b = all(tok in yaml_b for tok in required_b_tokens)
    ok_a = ("variance_scale: 1.0" in yaml_a and "uv_floor_px: 3.50" in yaml_a and "iae_tau_down_xy: 0.16" in yaml_a)

    # Audit line regex check
    sample_line = "| S2_3.5m_VarSpin        | B_fix   | 1.012 |    5.2% |   1.04 |  94.6% |   0.98 |  95.1% | 0.0210 |  1.23 | 0.456 | +0.02/-0.01 |  0/ 0/0   |  12.3 |  45.6 |"
    m = AUDIT_ROW_RE.match(sample_line)
    ok_re = m is not None and m.group("prof") == "B_fix" and float(m.group("nis")) == 1.012

    ok = ok_cal and ok_b and ok_a and ok_re
    print("\n================ --self-test 校验 ================")
    print(f"caliper={ok_cal} | noise_B_fix={ok_b} | noise_A={ok_a} | audit_regex={ok_re}")
    print(f"结果: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="三号步兵装甲板灯条尺寸复核 + EKF 观测噪声 YAML 生成器（纯 Python 标准库）")
    ap.add_argument("--self-test", action="store_true", help="运行内置自测")
    sub = ap.add_subparsers(dest="cmd")

    p_cal = sub.add_parser("caliper", help="卡尺实测灯条中心距复核与 YAML 生成")
    p_cal.add_argument("--small-w", type=float, default=DEFAULT_SMALL_W_M, help="小装甲灯条中心距（m 或 mm，默认 0.135）")
    p_cal.add_argument("--big-w", type=float, default=DEFAULT_BIG_W_M, help="大装甲灯条中心距（m 或 mm，默认 0.230）")
    p_cal.add_argument("--bar-len", type=float, default=DEFAULT_BAR_LEN_M, help="灯条长度（m 或 mm，默认 0.056）")
    p_cal.add_argument("--unit", choices=["auto", "m", "mm"], default="auto", help="输入尺寸单位（默认 auto: >1 视为 mm）")
    p_cal.add_argument("--pair", action="append", default=[], help="可选：实测卷尺:PnP 距离对，如 --pair 3.5:3.57（可重复）")
    p_cal.add_argument("--dist-csv", default="", help="可选：含 tape_dist,pnp_dist 列的 CSV 文件")

    p_noi = sub.add_parser("noise", help="生成 ekf_measurement_noise 与 iae_tau_down YAML 片段")
    p_noi.add_argument("--profile", choices=["A", "B_fix"], default=None, help="观测噪声 Profile（默认 B_fix）")
    p_noi.add_argument("--tau-level", choices=["conservative", "mid", "sim"], default=None, help="IAE 衰减阶梯档位")
    p_noi.add_argument("--audit-log", default="", help="可选：ekf_consistency_audit 输出日志文件路径")
    p_noi.add_argument("--static-csv", default="", help="可选：静态观测 CSV（分析经验像素/长度/角度噪声）")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "caliper":
        pairs = parse_pairs(args.pair, args.dist_csv)
        res = compute_caliper_report(
            to_meters(args.small_w, args.unit),
            to_meters(args.big_w, args.unit),
            to_meters(args.bar_len, args.unit),
            pairs=pairs,
        )
        print_caliper_report(res)
        return 0
    if args.cmd == "noise":
        args.profile_explicit = args.profile is not None
        args.tau_explicit = args.tau_level is not None
        args.profile = args.profile or "B_fix"
        args.tau_level = args.tau_level or "sim"
        return run_noise(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
