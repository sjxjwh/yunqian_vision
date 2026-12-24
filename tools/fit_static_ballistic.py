#!/usr/bin/env python3
"""
Offline multi-distance static ballistic & offset decoupling fitter.

Matches yunqian_vision (configs/standard4.yaml & tasks/auto_aim/planner/planner.cpp):
  - World/Gimbal ENU frame: +X forward, +Y left, +Z up.
  - Angles: pitch_up > 0 is up, yaw > 0 is left.
  - Planner offsets:
      yaw_cmd      = yaw_traj      + yaw_offset
      pitch_cmd_up = pitch_traj_up + pitch_offset
  - Hit residual convention:
      hit_err_z_cm > 0 -> shot landed HIGH
      hit_err_y_cm > 0 -> shot landed LEFT
    Required offset to hit center:
      req_pitch = pitch_offset - hit_err_z_m / J_z_theta
      req_yaw   = yaw_offset   - hit_err_y_m / d

Dependencies: Python 3 standard library only (PyYAML optional for --yaml).
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
  import yaml  # type: ignore
except ImportError:
  yaml = None

G_DEFAULT = 9.8
AIR_K_DEFAULT = 0.02043
R_IDEAL = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

Vec = List[float]
Mat = List[List[float]]


@dataclass
class Observation:
  distance_m: float
  target_z_m: float
  v_cfg_mps: float
  yaw_offset_deg: float
  pitch_offset_deg: float
  hit_err_y_cm: float
  hit_err_z_cm: float
  shots: int


# ---------- Minimal pure-stdlib linear algebra (small dense matrices) ----------


def mat_mul(a: Mat, b: Mat) -> Mat:
  m, k, n = len(a), len(a[0]), len(b[0])
  return [
    [sum(a[i][p] * b[p][j] for p in range(k)) for j in range(n)]
    for i in range(m)
  ]


def mat_t(a: Mat) -> Mat:
  return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def mat_vec(a: Mat, x: Vec) -> Vec:
  return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def eye(n: int) -> Mat:
  return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def mat_det3(a: Mat) -> float:
  return (
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
    - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
    + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
  )


def fro_norm_eye_diff(a: Mat) -> float:
  ata = mat_mul(mat_t(a), a)
  s = 0.0
  for i in range(len(a)):
    for j in range(len(a)):
      d = ata[i][j] - (1.0 if i == j else 0.0)
      s += d * d
  return math.sqrt(s)


def mat_inv(a: Mat) -> Mat:
  n = len(a)
  aug = [a[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
  for col in range(n):
    piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
    if abs(aug[piv][col]) < 1e-14:
      raise RuntimeError("Singular matrix in inversion")
    aug[col], aug[piv] = aug[piv], aug[col]
    pv = aug[col][col]
    aug[col] = [v / pv for v in aug[col]]
    for r in range(n):
      if r != col and aug[r][col] != 0.0:
        f = aug[r][col]
        aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
  return [row[n:] for row in aug]


def jacobi_eigvals_sym(a: Mat, max_iter: int = 100) -> List[float]:
  """Eigenvalues of a small real symmetric matrix via Jacobi rotations."""
  n = len(a)
  m = [row[:] for row in a]
  for _ in range(max_iter):
    p, q, max_val = 0, 1, 0.0
    for i in range(n):
      for j in range(i + 1, n):
        if abs(m[i][j]) > max_val:
          max_val = abs(m[i][j])
          p, q = i, j
    if max_val < 1e-14:
      break
    diff = m[q][q] - m[p][p]
    if abs(diff) < 1e-15:
      theta = math.pi / 4.0
    else:
      theta = 0.5 * math.atan2(2.0 * m[p][q], diff)
    c, s = math.cos(theta), math.sin(theta)
    app, aqq, apq = m[p][p], m[q][q], m[p][q]
    m[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
    m[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
    m[p][q] = m[q][p] = 0.0
    for i in range(n):
      if i != p and i != q:
        aip, aiq = m[i][p], m[i][q]
        m[i][p] = m[p][i] = c * aip - s * aiq
        m[i][q] = m[q][i] = s * aip + c * aiq
  return sorted((m[i][i] for i in range(n)), reverse=True)


def qr_solve_ls(h: Mat, y: Vec) -> Tuple[Optional[Vec], Optional[Mat], float]:
  """
  Column-normalized Householder QR least squares for h (m x n, m >= n).
  Returns (params, (H^T H)^-1, condition_number_of_scaled_H).
  """
  m = len(h)
  n = len(h[0])
  if m < n:
    return None, None, float("inf")

  col_scale = [
    math.sqrt(sum(h[i][j] * h[i][j] for i in range(m))) for j in range(n)
  ]
  if any(s < 1e-12 for s in col_scale):
    return None, None, float("inf")

  # Scaled working copy
  a = [[h[i][j] / col_scale[j] for j in range(n)] for i in range(m)]
  b = y[:]

  # Householder QR
  for k in range(n):
    norm_x = math.sqrt(sum(a[i][k] * a[i][k] for i in range(k, m)))
    if norm_x < 1e-14:
      return None, None, float("inf")
    sign = 1.0 if a[k][k] >= 0.0 else -1.0
    v = [a[i][k] for i in range(k, m)]
    v[0] += sign * norm_x
    v_norm2 = sum(val * val for val in v)
    if v_norm2 < 1e-30:
      continue
    beta = 2.0 / v_norm2
    for j in range(k, n):
      dot = sum(v[i - k] * a[i][j] for i in range(k, m))
      for i in range(k, m):
        a[i][j] -= beta * v[i - k] * dot
    dot_b = sum(v[i - k] * b[i] for i in range(k, m))
    for i in range(k, m):
      b[i] -= beta * v[i - k] * dot_b

  # Upper-triangular R (n x n)
  r = [[a[i][j] if j >= i else 0.0 for j in range(n)] for i in range(n)]
  if any(abs(r[i][i]) < 1e-12 for i in range(n)):
    return None, None, float("inf")

  # Back-substitution for scaled params
  xs = [0.0] * n
  for i in range(n - 1, -1, -1):
    s = b[i] - sum(r[i][j] * xs[j] for j in range(i + 1, n))
    xs[i] = s / r[i][i]
  params = [xs[j] / col_scale[j] for j in range(n)]

  # Condition number & covariance from R^T R
  rtr = mat_mul(mat_t(r), r)
  eigs = jacobi_eigvals_sym(rtr)
  if eigs[-1] <= 1e-15:
    return None, None, float("inf")
  cond = math.sqrt(eigs[0] / eigs[-1])

  r_inv = mat_inv(r)
  cov_scaled = mat_mul(r_inv, mat_t(r_inv))
  cov = [
    [cov_scaled[i][j] / (col_scale[i] * col_scale[j]) for j in range(n)]
    for i in range(n)
  ]
  return params, cov, cond


# ---------- 2D coupled quadratic-drag ballistic solver ----------


def rk4_step(
  vx: float, vz: float, k: float, g: float, dt: float
) -> Tuple[float, float, float, float]:
  """One RK4 step returning (dx, dz, new_vx, new_vz)."""

  def acc(ux: float, uz: float) -> Tuple[float, float]:
    speed = math.hypot(ux, uz)
    return -k * speed * ux, -k * speed * uz - g

  ax1, az1 = acc(vx, vz)
  vx2, vz2 = vx + 0.5 * dt * ax1, vz + 0.5 * dt * az1
  ax2, az2 = acc(vx2, vz2)
  vx3, vz3 = vx + 0.5 * dt * ax2, vz + 0.5 * dt * az2
  ax3, az3 = acc(vx3, vz3)
  vx4, vz4 = vx + dt * ax3, vz + dt * az3
  ax4, az4 = acc(vx4, vz4)

  dx = (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
  dz = (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
  nvx = vx + (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
  nvz = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
  return dx, dz, nvx, nvz


def forward_z_at_d(
  theta_rad: float,
  d: float,
  v0: float,
  k: float = AIR_K_DEFAULT,
  g: float = G_DEFAULT,
  dt: float = 0.001,
  max_time: float = 5.0,
) -> Optional[float]:
  """Integrate 2D quadratic-drag trajectory until x = d and return z(d)."""
  if (
    d <= 0.0
    or v0 <= 0.0
    or dt <= 0.0
    or max_time <= 0.0
    or k < 0.0
    or not all(math.isfinite(val) for val in (theta_rad, d, v0, k, g, dt, max_time))
  ):
    return None
  vx = v0 * math.cos(theta_rad)
  vz = v0 * math.sin(theta_rad)
  if vx <= 1e-6:
    return None

  x = 0.0
  z = 0.0
  t = 0.0
  while t < max_time:
    step_dt = min(dt, max_time - t)
    dx, dz, nvx, nvz = rk4_step(vx, vz, k, g, step_dt)
    if x + dx >= d:
      if dx <= 1e-12:
        return None
      frac = (d - x) / dx
      _, fdz, _, _ = rk4_step(vx, vz, k, g, step_dt * frac)
      return z + fdz
    x += dx
    z += dz
    vx, vz = nvx, nvz
    t += step_dt
    if vx <= 1e-6:
      return None
  return None


def solve_ballistic_pitch(
  d: float,
  target_z: float,
  v0: float,
  k: float = AIR_K_DEFAULT,
  muzzle_z_offset: float = 0.0,
  g: float = G_DEFAULT,
  dt: float = 0.001,
) -> float:
  """Solve low-trajectory launch elevation angle theta (rad) to hit (d, target_z)."""
  rel_z = target_z - muzzle_z_offset
  los = math.atan2(rel_z, d)
  lo = max(los - 0.1, -0.7)
  hi = min(los + 0.55, 1.1)

  z_lo = forward_z_at_d(lo, d, v0, k, g, dt)
  z_hi = forward_z_at_d(hi, d, v0, k, g, dt)
  if z_lo is None or z_hi is None:
    raise RuntimeError(f"Trajectory integration failed for d={d}, v0={v0}")

  f_lo = z_lo - rel_z
  f_hi = z_hi - rel_z
  # Only commit expanded endpoints when integration succeeds and stay clamped.
  while f_lo > 0.0 and lo > -1.3:
    cand_lo = max(lo - 0.15, -1.3)
    z_cand = forward_z_at_d(cand_lo, d, v0, k, g, dt)
    if z_cand is None:
      break
    lo = cand_lo
    f_lo = z_cand - rel_z
  while f_hi < 0.0 and hi < 1.35:
    cand_hi = min(hi + 0.1, 1.35)
    z_cand = forward_z_at_d(cand_hi, d, v0, k, g, dt)
    if z_cand is None:
      break
    hi = cand_hi
    f_hi = z_cand - rel_z

  # Enforce strict directed bracket F(lo) <= 0 <= F(hi) for low-trajectory root.
  if not (lo < hi and f_lo <= 0.0 <= f_hi):
    raise RuntimeError(
      f"No valid low-trajectory bracket for d={d}, z={target_z}, v0={v0} "
      f"(lo={lo:.3f}, f_lo={f_lo:.3f}, hi={hi:.3f}, f_hi={f_hi:.3f})"
    )

  for _ in range(52):
    mid = 0.5 * (lo + hi)
    z_mid = forward_z_at_d(mid, d, v0, k, g, dt)
    if z_mid is None:
      raise RuntimeError(f"Trajectory integration failed at midpoint theta={mid:.4f} rad")
    f_mid = z_mid - rel_z
    if abs(f_mid) < 1e-10 or (hi - lo) < 1e-11:
      return mid
    if f_mid > 0.0:
      hi = mid
    else:
      lo = mid

  sol = 0.5 * (lo + hi)
  z_sol = forward_z_at_d(sol, d, v0, k, g, dt)
  if z_sol is None or abs(z_sol - rel_z) > 1e-4:
    raise RuntimeError(f"Ballistic root failed residual check for d={d}, v0={v0}")
  return sol


def compute_jz_theta(
  theta_rad: float,
  d: float,
  v0: float,
  k: float = AIR_K_DEFAULT,
  g: float = G_DEFAULT,
  h: float = 1e-4,
) -> float:
  """Central-difference sensitivity dz/dtheta (m/rad)."""
  zp = forward_z_at_d(theta_rad + h, d, v0, k, g)
  zm = forward_z_at_d(theta_rad - h, d, v0, k, g)
  if zp is None or zm is None:
    return d
  return (zp - zm) / (2.0 * h)


def rodrigues(axis_angle: Vec) -> Mat:
  """SO(3) exponential map exp([w]_x)."""
  theta = math.sqrt(sum(v * v for v in axis_angle))
  if theta < 1e-12:
    return eye(3)
  u = [v / theta for v in axis_angle]
  k = [
    [0.0, -u[2], u[1]],
    [u[2], 0.0, -u[0]],
    [-u[1], u[0], 0.0],
  ]
  k2 = mat_mul(k, k)
  st = math.sin(theta)
  omc = 1.0 - math.cos(theta)
  return [
    [(1.0 if i == j else 0.0) + st * k[i][j] + omc * k2[i][j] for j in range(3)]
    for i in range(3)
  ]


def update_r_camera2gimbal(
  r_old: Mat, c0_yaw_rad: float, c0_pitch_rad: float
) -> Mat:
  """
  Absorb constant camera mounting residuals (c0_yaw, c0_pitch) into R_camera2gimbal.
  epsilon = [0, -c0_pitch, c0_yaw] matches ENU (+X fwd, +Y left, +Z up).
  """
  r_new = mat_mul(rodrigues([0.0, -c0_pitch_rad, c0_yaw_rad]), r_old)
  ortho_err = fro_norm_eye_diff(r_new)
  det = mat_det3(r_new)
  if ortho_err > 1e-12 or abs(det - 1.0) > 1e-12:
    raise RuntimeError(f"Invalid rotation matrix: ortho_err={ortho_err}, det={det}")
  return r_new


# ---------- Fitting routines ----------


def fit_mode_a(
  obs: List[Observation],
  req_pitch_rad: Vec,
  req_yaw_rad: Vec,
  muzzle_z: float,
  air_k: float,
  v_min: float = 15.0,
  v_max: float = 30.0,
) -> dict:
  """
  Mode A (2-parameter exact nonlinear fit with CAD-fixed muzzle_z_offset):
    req_pitch_i = c0_pitch + (theta(v_eff) - theta(v_cfg_i))
  """
  weights = [float(max(1, o.shots)) for o in obs]
  w_sum = sum(weights)
  theta_cfg = [
    solve_ballistic_pitch(o.distance_m, o.target_z_m, o.v_cfg_mps, air_k, muzzle_z)
    for o in obs
  ]

  def eval_v(v_eff: float) -> Tuple[float, float, Vec]:
    deltas = [
      solve_ballistic_pitch(o.distance_m, o.target_z_m, v_eff, air_k, muzzle_z)
      - theta_cfg[i]
      for i, o in enumerate(obs)
    ]
    c0 = sum(w * (rp - dl) for w, rp, dl in zip(weights, req_pitch_rad, deltas)) / w_sum
    res = [rp - (c0 + dl) for rp, dl in zip(req_pitch_rad, deltas)]
    rss = sum(w * r * r for w, r in zip(weights, res))
    return rss, c0, res

  # Coarse grid search (0.1 m/s)
  best_v = v_min
  best_rss = float("inf")
  steps = int(round((v_max - v_min) / 0.1))
  for idx in range(steps + 1):
    v = v_min + idx * 0.1
    rss, _, _ = eval_v(v)
    if rss < best_rss:
      best_rss = rss
      best_v = v

  # Golden-section refinement
  a = max(v_min, best_v - 0.15)
  b = min(v_max, best_v + 0.15)
  phi = 0.5 * (math.sqrt(5.0) - 1.0)
  c = b - phi * (b - a)
  d = a + phi * (b - a)
  fc = eval_v(c)[0]
  fd = eval_v(d)[0]
  for _ in range(45):
    if fc < fd:
      b, d, fd = d, c, fc
      c = b - phi * (b - a)
      fc = eval_v(c)[0]
    else:
      a, c, fc = c, d, fd
      d = a + phi * (b - a)
      fd = eval_v(d)[0]

  v_eff = 0.5 * (a + b)
  at_boundary = (v_eff <= v_min + 1e-4) or (v_eff >= v_max - 1e-4)
  rss_p, c0_pitch, res_p = eval_v(v_eff)

  # 1-sigma covariance via linearized Jacobian [1, dtheta/dv_eff]
  dv = 1e-3
  j_rows: Mat = []
  for i, o in enumerate(obs):
    tp = solve_ballistic_pitch(o.distance_m, o.target_z_m, v_eff + dv, air_k, muzzle_z)
    tm = solve_ballistic_pitch(o.distance_m, o.target_z_m, v_eff - dv, air_k, muzzle_z)
    sw = math.sqrt(weights[i])
    j_rows.append([sw, sw * (tp - tm) / (2.0 * dv)])

  c0_pitch_std: Optional[float] = None
  v_eff_std: Optional[float] = None
  if len(obs) > 2 and not at_boundary:
    jtj = mat_mul(mat_t(j_rows), j_rows)
    try:
      cov_unit = mat_inv(jtj)
      sigma2_p = rss_p / (len(obs) - 2)
      c0_pitch_std = math.sqrt(max(0.0, cov_unit[0][0] * sigma2_p))
      v_eff_std = math.sqrt(max(0.0, cov_unit[1][1] * sigma2_p))
    except RuntimeError:
      pass

  c0_yaw = sum(w * ry for w, ry in zip(weights, req_yaw_rad)) / w_sum
  res_y = [ry - c0_yaw for ry in req_yaw_rad]
  rss_y = sum(w * r * r for w, r in zip(weights, res_y))
  c0_yaw_std = math.sqrt(rss_y / max(1, len(obs) - 1) / w_sum) if len(obs) > 1 else 0.0

  return {
    "v_eff": v_eff,
    "v_eff_std": v_eff_std,
    "at_boundary": at_boundary,
    "c0_pitch_rad": c0_pitch,
    "c0_pitch_std_rad": c0_pitch_std,
    "res_pitch_rad": res_p,
    "rms_pitch_deg": math.sqrt(sum((r * RAD2DEG) ** 2 for r in res_p) / len(res_p)),
    "c0_yaw_rad": c0_yaw,
    "c0_yaw_std_rad": c0_yaw_std,
    "res_yaw_rad": res_y,
    "rms_yaw_deg": math.sqrt(sum((r * RAD2DEG) ** 2 for r in res_y) / len(res_y)),
    "dof_p": len(obs) - 2,
  }


def fit_mode_b_axis(d_arr: Vec, y_rad: Vec, weights: Vec) -> dict:
  """
  Mode B (3-parameter free column-normalized QR decoupling):
    y(d) = c0 + c_inv / d + c_lin * d
  """
  n = len(d_arr)
  if n < 3:
    return {"valid": False}

  h: Mat = []
  yw: Vec = []
  for i in range(n):
    sw = math.sqrt(weights[i])
    h.append([sw, sw / d_arr[i], sw * d_arr[i]])
    yw.append(sw * y_rad[i])

  params, cov_unit, cond = qr_solve_ls(h, yw)
  if params is None or cov_unit is None:
    return {"valid": False}

  res = [
    y_rad[i] - (params[0] + params[1] / d_arr[i] + params[2] * d_arr[i])
    for i in range(n)
  ]
  rss = sum(weights[i] * res[i] * res[i] for i in range(n))
  dof = n - 3
  sigma2 = rss / dof if dof > 0 else None
  std: List[Optional[float]] = (
    [math.sqrt(max(0.0, cov_unit[j][j] * sigma2)) for j in range(3)]
    if sigma2 is not None
    else [None, None, None]
  )

  loocv_rms_deg: Optional[float] = None
  if n >= 4:
    loo_sq: List[float] = []
    for i in range(n):
      hi = [h[r] for r in range(n) if r != i]
      yi = [yw[r] for r in range(n) if r != i]
      pi, _, _ = qr_solve_ls(hi, yi)
      if pi is None:
        loo_sq = []
        break
      pred_i = pi[0] + pi[1] / d_arr[i] + pi[2] * d_arr[i]
      loo_sq.append(((y_rad[i] - pred_i) * RAD2DEG) ** 2)
    if loo_sq:
      loocv_rms_deg = math.sqrt(sum(loo_sq) / len(loo_sq))

  return {
    "valid": True,
    "c0_deg": params[0] * RAD2DEG,
    "c0_std_deg": std[0] * RAD2DEG if std[0] is not None else None,
    "c_inv_cm": params[1] * 100.0,
    "c_inv_std_cm": std[1] * 100.0 if std[1] is not None else None,
    "c_lin_deg_per_m": params[2] * RAD2DEG,
    "c_lin_std_deg_per_m": std[2] * RAD2DEG if std[2] is not None else None,
    "cond": cond,
    "dof": dof,
    "rms_deg": math.sqrt(sum((r * RAD2DEG) ** 2 for r in res) / n),
    "loocv_rms_deg": loocv_rms_deg,
  }


# ---------- IO & CLI ----------


def load_csv(path: pathlib.Path) -> List[Observation]:
  obs: List[Observation] = []
  with path.open("r", encoding="utf-8") as f:
    lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
  reader = csv.DictReader(lines)
  for row in reader:
    d = float(row["distance_m"])
    tz = float(row["target_z_m"]) if row.get("target_z_m", "").strip() else 0.0
    vc = float(row["v_cfg_mps"])
    yo = float(row["yaw_offset_deg"])
    po = float(row["pitch_offset_deg"])
    ey = float(row["hit_err_y_cm"]) if row.get("hit_err_y_cm", "").strip() else 0.0
    ez = float(row["hit_err_z_cm"]) if row.get("hit_err_z_cm", "").strip() else 0.0
    shots = int(row["shots"]) if row.get("shots", "").strip() else 5
    obs.append(Observation(d, tz, vc, yo, po, ey, ez, shots))
  return obs


def write_template(path: pathlib.Path) -> None:
  content = """# 四号步兵多距离静止靶标定采集表（ENU: +X前 +Y左 +Z上, pitch抬头为正, yaw左转为正）
# 字段说明:
#   distance_m       : 相机 PnP 测得的水平距离 (m)
#   target_z_m       : 目标相对云台 pitch 轴高度 (m，留空默认 0.0)
#   v_cfg_mps        : 当前配置弹速 (m/s，标定全程建议固定不动，明天初始值 19.3)
#   yaw_offset_deg   : 当前设置的 yaw_offset (deg)
#   pitch_offset_deg : 当前设置的 pitch_offset (deg)
#   hit_err_y_cm     : 平均落点偏左为正/偏右为负 (cm，已打中中心则填 0 或留空)
#   hit_err_z_cm     : 平均落点偏上为正/偏下为负 (cm，已打中中心则填 0 或留空)
#   shots            : 该距离有效样本发数 (默认 5，用作加权最小二乘权重)
distance_m,target_z_m,v_cfg_mps,yaw_offset_deg,pitch_offset_deg,hit_err_y_cm,hit_err_z_cm,shots
# 1.8,0.0,19.3,0.0,0.0,0.0,0.0,5
# 3.0,0.0,19.3,0.0,0.0,0.0,0.0,5
# 4.0,0.0,19.3,0.0,0.0,0.0,0.0,5
# 6.0,0.0,19.3,0.0,0.0,0.0,0.0,5
"""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(content, encoding="utf-8")
  print(f"已生成采集模板: {path}")


def load_r_camera2gimbal(yaml_path: Optional[pathlib.Path]) -> Mat:
  if yaml_path is None or not yaml_path.exists():
    return [row[:] for row in R_IDEAL]
  if yaml is None:
    print("[提示] 未安装 PyYAML，使用默认理想 R_camera2gimbal。", file=sys.stderr)
    return [row[:] for row in R_IDEAL]
  data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
  arr = data.get("R_camera2gimbal")
  if not arr or len(arr) != 9:
    return [row[:] for row in R_IDEAL]
  return [
    [float(arr[0]), float(arr[1]), float(arr[2])],
    [float(arr[3]), float(arr[4]), float(arr[5])],
    [float(arr[6]), float(arr[7]), float(arr[8])],
  ]


def format_r_yaml(r: Mat) -> str:
  vals = [f"{float(r[i][j]):.8f}" for i in range(3) for j in range(3)]
  return "R_camera2gimbal: [" + ", ".join(vals) + "]"


def run_report(
  obs: List[Observation],
  muzzle_z: float,
  air_k: float,
  yaml_path: Optional[pathlib.Path],
) -> None:
  if not obs:
    raise RuntimeError("CSV 中没有有效数据行。")

  d_arr = [o.distance_m for o in obs]
  weights = [float(max(1, o.shots)) for o in obs]
  req_pitch: Vec = []
  req_yaw: Vec = []

  print(f"=== 静止靶多距离拟合 (N={len(obs)}, muzzle_z_offset={muzzle_z:.4f} m, air_k={air_k:.5f}) ===")
  for o in obs:
    th = solve_ballistic_pitch(o.distance_m, o.target_z_m, o.v_cfg_mps, air_k, muzzle_z)
    jz = compute_jz_theta(th, o.distance_m, o.v_cfg_mps, air_k)
    rp = o.pitch_offset_deg * DEG2RAD - (o.hit_err_z_cm * 0.01) / jz
    ry = o.yaw_offset_deg * DEG2RAD - (o.hit_err_y_cm * 0.01) / o.distance_m
    req_pitch.append(rp)
    req_yaw.append(ry)
    print(
      f"  d={o.distance_m:4.2f}m  z={o.target_z_m:+5.2f}m  v_cfg={o.v_cfg_mps:4.1f}  "
      f"shots={o.shots:2d}  req_yaw={ry*RAD2DEG:+6.3f}°  req_pitch={rp*RAD2DEG:+6.3f}°"
    )

  ma = fit_mode_a(obs, req_pitch, req_yaw, muzzle_z, air_k)
  print("\n--- 模式 A：2 参数精确非线性拟合（CAD 锁死 muzzle_z_offset 后主用）---")
  if ma["at_boundary"]:
    print("  [警告] v_eff 贴近搜索边界 [15.0, 30.0] m/s，结果可能不可信，不输出对称 1σ。")
  if ma["v_eff_std"] is not None and ma["c0_pitch_std_rad"] is not None:
    dof_note = " (仅 dof=1，置信度偏低)" if ma["dof_p"] == 1 else ""
    print(f"  有效弹速 v_eff   = {ma['v_eff']:.3f} ± {ma['v_eff_std']:.3f} m/s{dof_note}")
    print(
      f"  常数 c0_pitch    = {ma['c0_pitch_rad']*RAD2DEG:+.4f}° ± {ma['c0_pitch_std_rad']*RAD2DEG:.4f}°"
    )
  else:
    print(f"  有效弹速 v_eff   = {ma['v_eff']:.3f} m/s (N/A σ)")
    print(f"  常数 c0_pitch    = {ma['c0_pitch_rad']*RAD2DEG:+.4f}°")
  print(
    f"  常数 c0_yaw      = {ma['c0_yaw_rad']*RAD2DEG:+.4f}° ± {ma['c0_yaw_std_rad']*RAD2DEG:.4f}°"
  )
  print(
    f"  残差 RMS         : yaw={ma['rms_yaw_deg']:.4f}°, pitch={ma['rms_pitch_deg']:.4f}°"
  )
  print("  各点残差 (实测 - 模型):")
  for i, o in enumerate(obs):
    ry_deg = ma["res_yaw_rad"][i] * RAD2DEG
    rp_deg = ma["res_pitch_rad"][i] * RAD2DEG
    ry_cm = ma["res_yaw_rad"][i] * o.distance_m * 100.0
    rp_cm = ma["res_pitch_rad"][i] * o.distance_m * 100.0
    print(
      f"    d={o.distance_m:4.2f}m : yaw={ry_deg:+.3f}° ({ry_cm:+.2f}cm)  "
      f"pitch={rp_deg:+.3f}° ({rp_cm:+.2f}cm)"
    )

  print("\n--- 模式 B：3 参数 QR 自由解耦检验 req(d) = c0 + c_inv/d + c_lin*d ---")
  if len(obs) >= 3:
    for name, arr in [("Yaw", req_yaw), ("Pitch", req_pitch)]:
      mb = fit_mode_b_axis(d_arr, arr, weights)
      if not mb["valid"]:
        print(f"  [{name}] 设计矩阵奇异，跳过。")
        continue
      loo = (
        f"{mb['loocv_rms_deg']:.4f}°" if mb["loocv_rms_deg"] is not None else "N/A (需>=4个不同距离)"
      )
      c0_s = f"±{mb['c0_std_deg']:.4f}°" if mb["c0_std_deg"] is not None else "dof=0"
      ci_s = f"±{mb['c_inv_std_cm']:.2f}" if mb["c_inv_std_cm"] is not None else "dof=0"
      cl_s = f"±{mb['c_lin_std_deg_per_m']:.4f}" if mb["c_lin_std_deg_per_m"] is not None else "dof=0"
      print(
        f"  [{name}] c0={mb['c0_deg']:+.4f}°({c0_s}), "
        f"c_inv={mb['c_inv_cm']:+.2f}cm({ci_s}, 等效偏心={-mb['c_inv_cm']:+.2f}cm), "
        f"c_lin={mb['c_lin_deg_per_m']:+.4f}°/m({cl_s})"
      )
      print(f"         cond={mb['cond']:.2f}, RMS={mb['rms_deg']:.4f}°, LOOCV_RMS={loo}")
      if name == "Yaw" and abs(mb["c_inv_cm"]) > 1.5:
        print(
          "  [诊断提示] Yaw 存在显著 1/d 偏心项 (|c_inv| > 1.5 cm)，"
          "建议检查 CAD 横向坐标或 t_camera2gimbal.y 正负号！"
        )
      if name == "Pitch" and abs(mb["c_inv_cm"]) > 1.5:
        print(
          "  [诊断提示] Pitch 仍存在显著 1/d 偏心项 (|c_inv| > 1.5 cm)，"
          "建议复核 muzzle_z_offset 或 t_camera2gimbal.z。"
        )
  else:
    print("  样本数 < 3，跳过 3 参数自由解耦。")

  r_old = load_r_camera2gimbal(yaml_path)
  r_new = update_r_camera2gimbal(r_old, ma["c0_yaw_rad"], ma["c0_pitch_rad"])
  ortho_err = fro_norm_eye_diff(r_new)
  det = mat_det3(r_new)
  print("\n--- 候选 R_camera2gimbal 修正（仅在确认几何平移已扣完、残差确属安装角时写入）---")
  print("  " + format_r_yaml(r_new))
  print(f"  校验: ||R^T R - I||_F = {ortho_err:.2e}, det(R) = {det:.12f}")
  print("  应用后建议将 yaw_offset / pitch_offset 重置为 0.0 复测。")


def self_test() -> None:
  print("运行内置合成数据自测...")
  muzzle_z = 0.03
  v_cfg = 22.0
  v_true = 20.3
  c0_p_true = 0.55 * DEG2RAD
  c0_y_true = 0.40 * DEG2RAD
  ds = [1.5, 2.5, 4.0, 6.0]

  obs_a: List[Observation] = []
  req_p: Vec = []
  req_y: Vec = []
  for d in ds:
    th_true = solve_ballistic_pitch(d, 0.0, v_true, AIR_K_DEFAULT, muzzle_z)
    th_cfg = solve_ballistic_pitch(d, 0.0, v_cfg, AIR_K_DEFAULT, muzzle_z)
    p_off = c0_p_true + (th_true - th_cfg)
    y_off = c0_y_true
    obs_a.append(Observation(d, 0.0, v_cfg, y_off * RAD2DEG, p_off * RAD2DEG, 0.0, 0.0, 5))
    req_p.append(p_off)
    req_y.append(y_off)

  ma = fit_mode_a(obs_a, req_p, req_y, muzzle_z, AIR_K_DEFAULT)
  assert abs(ma["v_eff"] - v_true) < 0.05, f"v_eff error: {ma['v_eff']} vs {v_true}"
  assert abs(ma["c0_pitch_rad"] * RAD2DEG - 0.55) < 0.02, f"c0_p error: {ma['c0_pitch_rad']*RAD2DEG}"
  assert abs(ma["c0_yaw_rad"] * RAD2DEG - 0.40) < 0.02, f"c0_y error: {ma['c0_yaw_rad']*RAD2DEG}"
  print(
    f"  [PASS] 模式 A: v_eff={ma['v_eff']:.4f} (真值 20.3), "
    f"c0_p={ma['c0_pitch_rad']*RAD2DEG:+.4f}° (真值 +0.55°), "
    f"c0_y={ma['c0_yaw_rad']*RAD2DEG:+.4f}° (真值 +0.40°)"
  )

  z_exit_unmodeled = -0.03
  c0_b = 0.25 * DEG2RAD
  c_lin_b = 0.04 * DEG2RAD
  d_b = [1.5, 2.5, 4.0, 6.0]
  y_b = [c0_b + (-z_exit_unmodeled) / d + c_lin_b * d for d in d_b]
  mb = fit_mode_b_axis(d_b, y_b, [1.0] * len(d_b))
  assert mb["valid"], "Mode B failed"
  assert abs(mb["c_inv_cm"] - 3.0) < 1e-6, f"c_inv error: {mb['c_inv_cm']}"
  assert abs(mb["c0_deg"] - 0.25) < 1e-6, f"c0 error: {mb['c0_deg']}"
  print(
    f"  [PASS] 模式 B: c_inv={mb['c_inv_cm']:+.4f} cm (真值 +3.0 cm), "
    f"c0={mb['c0_deg']:+.4f}°, c_lin={mb['c_lin_deg_per_m']:+.4f}°/m"
  )

  r_new = update_r_camera2gimbal(R_IDEAL, c0_y_true, c0_p_true)
  optical_axis_g = mat_vec(r_new, [0.0, 0.0, 1.0])
  pitch_deg = math.asin(optical_axis_g[2]) * RAD2DEG
  yaw_deg = math.atan2(optical_axis_g[1], optical_axis_g[0]) * RAD2DEG
  assert abs(pitch_deg - 0.55) < 1e-4, f"R_new pitch sign error: {pitch_deg}"
  assert abs(yaw_deg - 0.40) < 1e-4, f"R_new yaw sign error: {yaw_deg}"
  ortho_err = fro_norm_eye_diff(r_new)
  assert ortho_err < 1e-12, f"R_new orthogonality error: {ortho_err}"
  print(
    f"  [PASS] R_new: 光轴 yaw={yaw_deg:+.4f}° (+0.40°), "
    f"pitch={pitch_deg:+.4f}° (+0.55°), ortho_err={ortho_err:.2e}"
  )
  print("全部自测通过！")


def main() -> None:
  parser = argparse.ArgumentParser(
    description="多距离静止靶弹道与偏置解耦离线拟合工具 (yunqian_vision)"
  )
  parser.add_argument("--csv", type=pathlib.Path, help="实测 CSV 文件路径")
  parser.add_argument("--template", type=pathlib.Path, help="生成空白采集模板 CSV")
  parser.add_argument("--muzzle-z", type=float, default=0.0, help="CAD muzzle_z_offset (m)")
  parser.add_argument("--air-k", type=float, default=AIR_K_DEFAULT, help="二次空气阻力系数 (m^-1)")
  parser.add_argument(
    "--yaml",
    type=pathlib.Path,
    default=pathlib.Path("configs/standard4.yaml"),
    help="用于读取原 R_camera2gimbal 的 YAML 配置",
  )
  parser.add_argument("--self-test", action="store_true", help="运行内置合成数据自测")
  args = parser.parse_args()

  if args.self_test:
    self_test()
    return
  if args.template:
    write_template(args.template)
    return
  if not args.csv:
    parser.error("请指定 --csv、--template 或 --self-test。")
  obs = load_csv(args.csv)
  run_report(obs, args.muzzle_z, args.air_k, args.yaml)


if __name__ == "__main__":
  main()
