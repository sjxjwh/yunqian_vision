#!/usr/bin/env python3
"""仿真 WebViewer 多模态探针：抓取一段时间的 JSON 遥测 + JPEG 关键帧，生成 Agent 可读摘要与标注图。

用法示例:
  python3 tools/sim_agent_probe.py --duration 6 --out /tmp/opencode/sim_eval
  python3 tools/sim_agent_probe.py --wait --wait-timeout 25 --duration 8 --out /tmp/opencode/sim_eval
"""
import argparse
import base64
import io
import json
import math
import os
import socket
import statistics
import sys
import time
from pathlib import Path

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def wait_for_ws(host: str, port: int, timeout: float) -> socket.socket:
    deadline = time.time() + timeout
    last_err = None
    while True:
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            req = (
                f"GET /ws HTTP/1.1\r\nHost: {host}:{port}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            sock = socket.create_connection((host, port), timeout=3.0)
            sock.sendall(req.encode())
            resp = sock.recv(4096)
            if b"101" in resp.split(b"\r\n")[0]:
                return sock
            sock.close()
            last_err = RuntimeError(f"Unexpected HTTP response: {resp[:120]!r}")
        except OSError as e:
            last_err = e
        if time.time() >= deadline:
            raise TimeoutError(f"WebViewer {host}:{port} not ready within {timeout}s: {last_err}")
        time.sleep(0.4)


def annotate_jpeg(jpeg_bytes: bytes, state: dict | None, out_path: Path) -> None:
    if not HAS_PIL:
        out_path.write_bytes(jpeg_bytes)
        return
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    if state:
        src_w = state.get("img_w") or w
        src_h = state.get("img_h") or h
        sx = w / src_w if src_w else 1.0
        sy = h / src_h if src_h else 1.0

        # 原始 YOLO 检测框（青色）
        for det in state.get("detections") or []:
            if len(det) >= 8:
                pts = [(det[i] * sx, det[i + 1] * sy) for i in range(0, 8, 2)]
                draw.polygon(pts, outline=(0, 220, 255), width=2)

        # EKF 预测装甲板投影（绿色；当前目标板用黄色加粗）
        cur_idx = state.get("current_armor", -1)
        for idx, ap in enumerate(state.get("armor_pixels") or []):
            if len(ap) >= 8:
                pts = [(ap[i] * sx, ap[i + 1] * sy) for i in range(0, 8, 2)]
                color = (255, 220, 0) if idx == cur_idx else (60, 230, 100)
                draw.polygon(pts, outline=color, width=3 if idx == cur_idx else 2)

        # 顶部精简 HUD 信息条
        tracked = state.get("tracked", False)
        fps = state.get("vision_fps", 0.0)
        tw = state.get("target_w", 0.0)
        metrics = state.get("metrics") or {}
        yaw_rms_deg = math.degrees(float(metrics.get("yaw_err_rms", 0.0)))
        sim_hr = metrics.get("sim_hit_rate", metrics.get("hit_rate", 0.0))
        cmd = state.get("command") or [False, 0.0, 0.0, False]
        hud = (
            f"tracked={tracked} fps={fps:.1f} w={tw:.2f}rad/s "
            f"yaw_rms={yaw_rms_deg:.2f}deg hit={sim_hr*100:.1f}% shoot={bool(cmd[3])}"
        )
        draw.rectangle([(0, 0), (w, 22)], fill=(0, 0, 0))
        draw.text((6, 4), hud, fill=(255, 255, 255))

    img.save(out_path, format="JPEG", quality=85)


def render_recon_panel(states: list[dict], out_path: Path) -> None:
    """绘制 2D 俯视数字孪生重建图 + 最近 3s 跟踪/角速度时序波形。"""
    if not HAS_PIL or not states:
        return
    W, H = 900, 760
    img = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(img)

    # 选取最后一帧作为俯视重建快照
    st = next((s for s in reversed(states) if s.get("tracked")), states[-1])
    top_h = 400
    draw.rectangle([(10, 10), (W - 10, top_h - 6)], outline=(50, 62, 80), fill=(20, 25, 34))

    tc = st.get("target_center") or [3.0, 0.0, 0.0]
    cx0, cy0 = float(tc[0]), float(tc[1])
    span_m = 0.75  # 俯视半宽 (m)
    px_center_x, px_center_y = W * 0.5, (10 + top_h - 6) * 0.5
    scale = (top_h - 60) / (2.0 * span_m)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        # ROS 世界系: +X 向前(画布向上), +Y 向左(画布向左)
        return px_center_x - (wy - cy0) * scale, px_center_y - (wx - cx0) * scale

    # 参考圆（按当前重建装甲板到 target_center 的实际平均半径绘制，兼容不同半径车型）
    rx, ry = to_px(cx0, cy0)
    radii = [
        math.hypot(float(a[0]) - cx0, float(a[1]) - cy0)
        for a in (st.get("armors") or [])
        if len(a) >= 2
    ]
    r_est = statistics.mean(radii) if radii else 0.214
    r_px = r_est * scale
    draw.ellipse([(rx - r_px, ry - r_px), (rx + r_px, ry + r_px)], outline=(45, 55, 72), width=1)
    draw.ellipse([(rx - 4, ry - 4), (rx + 4, ry + 4)], fill=(250, 204, 21))

    # 仿真物理真值（若存在）：浅青色细线装甲板 + 白色十字中心
    gt_center = st.get("gt_center")
    gt_half_len = 0.0675
    for ga in st.get("gt_armors") or []:
        if len(ga) >= 4:
            gx, gy, gyaw = float(ga[0]), float(ga[1]), float(ga[3])
            tx, ty = -math.sin(gyaw) * gt_half_len, math.cos(gyaw) * gt_half_len
            draw.line([to_px(gx - tx, gy - ty), to_px(gx + tx, gy + ty)], fill=(148, 163, 184), width=1)
    if gt_center and len(gt_center) >= 2:
        gx0, gy0 = to_px(float(gt_center[0]), float(gt_center[1]))
        draw.line([(gx0 - 5, gy0), (gx0 + 5, gy0)], fill=(248, 250, 252), width=1)
        draw.line([(gx0, gy0 - 5), (gx0, gy0 + 5)], fill=(248, 250, 252), width=1)

    # 炮口实际射线 (亮绿) 与 规划参考射线 (紫红)
    dist_est = max(0.5, math.hypot(cx0, cy0))
    muzzle = st.get("muzzle") or [0.0, 0.0]
    ref = st.get("ref") or [0.0, 0.0]
    for yaw_rad, col, w_line in [(float(ref[0]), (192, 132, 252), 2), (float(muzzle[0]), (52, 211, 153), 2)]:
        sx_start, sy_start = to_px((dist_est - span_m) * math.cos(yaw_rad), (dist_est - span_m) * math.sin(yaw_rad))
        sx_end, sy_end = to_px((dist_est + span_m) * math.cos(yaw_rad), (dist_est + span_m) * math.sin(yaw_rad))
        sy_start = max(12.0, min(float(top_h - 8), sy_start))
        sy_end = max(12.0, min(float(top_h - 8), sy_end))
        draw.line([(sx_start, sy_start), (sx_end, sy_end)], fill=col, width=w_line)

    # 重建装甲板（长度约 0.135m，垂直于板朝向 yaw）
    cur_id = st.get("current_armor", -1)
    half_len = 0.0675
    for idx, a in enumerate(st.get("armors") or []):
        if len(a) < 4:
            continue
        ax, ay, ayaw = float(a[0]), float(a[1]), float(a[3])
        tx, ty = -math.sin(ayaw) * half_len, math.cos(ayaw) * half_len
        p1 = to_px(ax - tx, ay - ty)
        p2 = to_px(ax + tx, ay + ty)
        col = (255, 220, 0) if idx == cur_id else (74, 222, 128)
        draw.line([p1, p2], fill=col, width=4 if idx == cur_id else 2)
        # 法线小段
        pc = to_px(ax, ay)
        pn = to_px(ax + math.cos(ayaw) * 0.07, ay + math.sin(ayaw) * 0.07)
        draw.line([pc, pn], fill=col, width=2)

    # 敌方中心线速度箭头
    tvel = st.get("target_vel") or [0.0, 0.0, 0.0]
    vx, vy = float(tvel[0]), float(tvel[1])
    if math.hypot(vx, vy) > 0.05:
        draw.line([(rx, ry), to_px(cx0 + vx * 0.25, cy0 + vy * 0.25)], fill=(56, 189, 248), width=2)

    # 瞄准点 aim (红色十字)
    aim = st.get("aim") or [False, 0.0, 0.0, 0.0]
    if aim[0]:
        axp, ayp = to_px(float(aim[1]), float(aim[2]))
        draw.line([(axp - 6, ayp), (axp + 6, ayp)], fill=(248, 113, 113), width=2)
        draw.line([(axp, ayp - 6), (axp, ayp + 6)], fill=(248, 113, 113), width=2)

    # 飞行弹丸 (荧光绿点)
    for b in st.get("bullets") or []:
        if len(b) >= 2:
            bx, by = to_px(float(b[0]), float(b[1]))
            if 15 <= bx <= W - 15 and 15 <= by <= top_h - 10:
                draw.ellipse([(bx - 3, by - 3), (bx + 3, by + 3)], fill=(134, 239, 172))

    gt_err_str = ""
    if gt_center and len(gt_center) >= 2:
        gt_err = math.hypot(cx0 - float(gt_center[0]), cy0 - float(gt_center[1]))
        gt_err_str = f" gt_err={gt_err*100:.1f}cm"
    m = st.get("metrics") or {}
    title = (
        f"Top-Down Recon (dist={dist_est:.2f}m r={r_est:.3f}m w={st.get('target_w', 0.0):.2f}rad/s{gt_err_str}) | "
        f"Green=Muzzle Purple=Ref Yellow=CurArmor Gray=GT | "
        f"recon_hit={m.get('hit_rate', 0.0)*100:.1f}% sim_hit={m.get('sim_hit_rate', 0.0)*100:.1f}%"
    )
    draw.text((18, 16), title, fill=(226, 232, 240))

    # 下半部分：最近 300 帧 (~3s) 时序波形
    win = states[-300:]
    if len(win) >= 5:
        def draw_wave_box(y0: int, y1: int, label: str, series_list: list[tuple[list[float], tuple[int, int, int]]], shoots: list[bool]):
            draw.rectangle([(10, y0), (W - 10, y1)], outline=(50, 62, 80), fill=(20, 25, 34))
            all_vals = [v for vals, _ in series_list for v in vals]
            vmin, vmax = min(all_vals), max(all_vals)
            if vmax - vmin < 1e-3:
                vmin -= 0.5
                vmax += 0.5
            pad = (vmax - vmin) * 0.12
            vmin -= pad
            vmax += pad
            x_left, x_right = 20, W - 20
            y_top, y_bot = y0 + 24, y1 - 10
            n_pts = len(win)
            # 开火区间背景条
            for i, sh in enumerate(shoots):
                if sh:
                    px = x_left + i * (x_right - x_left) / max(1, n_pts - 1)
                    draw.line([(px, y_top), (px, y_bot)], fill=(45, 38, 28), width=2)
            for vals, col in series_list:
                pts = [
                    (
                        x_left + i * (x_right - x_left) / max(1, n_pts - 1),
                        y_bot - (v - vmin) / (vmax - vmin) * (y_bot - y_top),
                    )
                    for i, v in enumerate(vals)
                ]
                draw.line(pts, fill=col, width=2)
            draw.text((18, y0 + 5), f"{label} [{vmin:.2f}, {vmax:.2f}]", fill=(203, 213, 225))

        def unwrap_deg(vals: list[float]) -> list[float]:
            if not vals:
                return vals
            out = [vals[0]]
            for v in vals[1:]:
                dv = (v - out[-1] + 180.0) % 360.0 - 180.0
                out.append(out[-1] + dv)
            return out

        ref_deg = unwrap_deg([math.degrees(float((s.get("ref") or [0.0])[0])) for s in win])
        muz_deg = unwrap_deg([math.degrees(float((s.get("muzzle") or [0.0])[0])) for s in win])
        cmd_deg = unwrap_deg([math.degrees(float((s.get("command") or [False, 0.0])[1])) for s in win])
        w_vals = [float(s.get("target_w", 0.0)) for s in win]
        shoots = [bool((s.get("command") or [False, 0, 0, False])[3]) for s in win]

        draw_wave_box(
            top_h + 6,
            top_h + 178,
            "Yaw Tracking (deg) | Purple=Ref Green=Muzzle Cyan=Cmd (shaded=shoot)",
            [(cmd_deg, (56, 189, 248)), (ref_deg, (192, 132, 252)), (muz_deg, (52, 211, 153))],
            shoots,
        )
        draw_wave_box(
            top_h + 186,
            H - 10,
            "Target Spin Speed w (rad/s)",
            [(w_vals, (251, 191, 36))],
            shoots,
        )

    img.save(out_path, format="JPEG", quality=88)


def collect(sock: socket.socket, duration: float) -> tuple[list[dict], list[tuple[float, bytes, dict | None]]]:
    buf = b""
    sock.settimeout(0.5)

    def read_exact(n: int) -> bytes:
        nonlocal buf
        while len(buf) < n:
            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionError("WebSocket closed")
            buf += chunk
        out, buf = buf[:n], buf[n:]
        return out

    states: list[dict] = []
    frames: list[tuple[float, bytes, dict | None]] = []
    last_state: dict | None = None
    t_start = time.time()
    t_end = t_start + duration

    while time.time() < t_end:
        try:
            hdr = read_exact(2)
        except (socket.timeout, TimeoutError):
            continue
        except ConnectionError:
            break

        opcode = hdr[0] & 0x0F
        ln = hdr[1] & 0x7F
        if ln == 126:
            ln = int.from_bytes(read_exact(2), "big")
        elif ln == 127:
            ln = int.from_bytes(read_exact(8), "big")
        payload = read_exact(ln)

        if opcode == 0x8:  # close
            break
        elif opcode == 0x9:  # ping -> pong
            continue
        elif opcode == 0x1:
            try:
                st = json.loads(payload)
                states.append(st)
                last_state = st
            except Exception:
                pass
        elif opcode == 0x2 and len(payload) > 4:
            jpeg_bytes = payload[4:]
            ts = time.time() - t_start
            if not frames or (ts - frames[-1][0]) >= 0.5:
                frames.append((ts, jpeg_bytes, last_state))

    return states, frames


def build_summary(states: list[dict], duration: float) -> dict:
    if not states:
        return {"ok": False, "error": "No telemetry states received", "frames": 0}

    n = len(states)
    tracked_cnt = sum(1 for s in states if s.get("tracked"))
    ctrl_cnt = sum(1 for s in states if (s.get("command") or [False])[0])
    shoot_cnt = sum(1 for s in states if (s.get("command") or [False, 0, 0, False])[3])
    det_cnt = sum(1 for s in states if s.get("detections"))

    fps_vals = [float(s["vision_fps"]) for s in states if s.get("vision_fps", 0) > 0]
    w_vals = [float(s["target_w"]) for s in states if s.get("tracked")]
    dists = []
    for s in states:
        tc = s.get("target_center")
        sp = s.get("self_pos")
        if s.get("tracked") and tc and sp and len(tc) == 3 and len(sp) == 3:
            dists.append(math.dist(tc, sp))

    gt_errs = []
    for s in states:
        tc = s.get("target_center")
        gc = s.get("gt_center")
        if s.get("tracked") and tc and gc and len(tc) >= 2 and len(gc) >= 2:
            gt_errs.append(math.hypot(float(tc[0]) - float(gc[0]), float(tc[1]) - float(gc[1])))

    last = states[-1]
    metrics = last.get("metrics") or {}

    anomalies = []
    tracked_ratio = tracked_cnt / n
    det_ratio = det_cnt / n
    fps_mean = statistics.mean(fps_vals) if fps_vals else 0.0
    yaw_err_rms_deg = math.degrees(float(metrics.get("yaw_err_rms", 0.0)))
    sim_resolved = int(metrics.get("sim_resolved", 0))
    sim_hit_rate = float(metrics.get("sim_hit_rate", 0.0))

    if det_ratio < 0.5:
        anomalies.append(f"LOW_DETECTION_RATIO ({det_ratio:.2f})")
    if tracked_ratio < 0.7:
        anomalies.append(f"LOW_TRACKED_RATIO ({tracked_ratio:.2f})")
    if fps_vals and fps_mean < 60.0:
        anomalies.append(f"LOW_VISION_FPS ({fps_mean:.1f})")
    if yaw_err_rms_deg > 2.5:
        anomalies.append(f"HIGH_YAW_ERR_RMS ({yaw_err_rms_deg:.2f} deg)")
    if sim_resolved >= 10 and sim_hit_rate < 0.35:
        anomalies.append(f"LOW_SIM_HIT_RATE ({sim_hit_rate*100:.1f}%)")

    return {
        "ok": True,
        "duration_s": round(duration, 2),
        "states_received": n,
        "target_name": last.get("target", ""),
        "detection_ratio": round(det_ratio, 3),
        "tracked_ratio": round(tracked_ratio, 3),
        "control_ratio": round(ctrl_cnt / n, 3),
        "shoot_ratio": round(shoot_cnt / n, 3),
        "vision_fps_mean": round(fps_mean, 1),
        "vision_fps_min": round(min(fps_vals), 1) if fps_vals else 0.0,
        "target_dist_m_mean": round(statistics.mean(dists), 3) if dists else None,
        "target_w_radps_mean": round(statistics.mean(w_vals), 3) if w_vals else None,
        "gt_center_err_m_mean": round(statistics.mean(gt_errs), 4) if gt_errs else None,
        "yaw_err_rms_deg": round(yaw_err_rms_deg, 3),
        "metrics": metrics,
        "anomalies": anomalies,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture WebViewer telemetry & keyframes for AI debugging")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--duration", type=float, default=6.0, help="Capture window in seconds")
    ap.add_argument("--wait", action="store_true", help="Wait for WebViewer port to become ready")
    ap.add_argument("--wait-timeout", type=float, default=25.0)
    ap.add_argument("--out", default="/tmp/opencode/sim_probe", help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sock = wait_for_ws(args.host, args.port, args.wait_timeout if args.wait else 3.0)
    try:
        states, frames = collect(sock, args.duration)
    finally:
        sock.close()

    summary = build_summary(states, args.duration)
    saved_images = []
    if frames:
        # 保存首帧、中帧、末帧（带标注）和末帧原图
        picks = sorted(set([0, len(frames) // 2, len(frames) - 1]))
        for idx in picks:
            ts, jpeg_bytes, st = frames[idx]
            tag = "first" if idx == 0 else ("latest" if idx == len(frames) - 1 else "mid")
            ann_path = out_dir / f"frame_{tag}_annotated.jpg"
            annotate_jpeg(jpeg_bytes, st, ann_path)
            saved_images.append(str(ann_path))
        raw_latest = out_dir / "frame_latest_raw.jpg"
        raw_latest.write_bytes(frames[-1][1])
        saved_images.append(str(raw_latest))
    if states:
        recon_path = out_dir / "recon_topdown.jpg"
        render_recon_panel(states, recon_path)
        if recon_path.exists():
            saved_images.append(str(recon_path))

    summary["images"] = saved_images
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not summary.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
