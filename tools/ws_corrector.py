#!/usr/bin/env python3
"""极简 WebSocket 客户端：连 sim_standard WebViewer :8090/ws，抓 N 秒 corrector JSON 状态。"""
import base64
import json
import os
import socket
import sys
import time


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    host, port = "127.0.0.1", 8090

    key = base64.b64encode(os.urandom(16)).decode()
    req = (
        f"GET /ws HTTP/1.1\r\nHost: {host}:{port}\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    s = socket.create_connection((host, port), timeout=5)
    s.sendall(req.encode())
    resp = s.recv(4096)
    if b"101" not in resp.split(b"\r\n")[0]:
        print("握手失败:", resp[:200])
        sys.exit(1)

    buf = b""
    last_corrector = None
    corrector_history = []
    t_end = time.time() + seconds
    s.settimeout(0.5)

    def read_exact(n):
        nonlocal buf
        while len(buf) < n:
            chunk = s.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        out, buf = buf[:n], buf[n:]
        return out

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
        if opcode != 0x1:  # 只看文本帧（JSON 状态）
            continue
        try:
            st = json.loads(payload)
        except Exception:
            continue
        c = st.get("corrector")
        if c:
            last_corrector = c
            est = c.get("est", {})
            corrector_history.append(
                (time.time(), c.get("shots", 0), c.get("matched", 0),
                 est.get("ey", 0), est.get("ep", 0), est.get("sy", 0), est.get("sp", 0),
                 est.get("n", 0), c.get("live", 0), c.get("blobs", 0)))

    print(f"=== {seconds}s 内抓到 {len(corrector_history)} 条 corrector 状态 ===")
    if not corrector_history:
        print("没有 corrector 数据（可能 sim_standard 没带 --corrector 或没有弹丸）")
        return
    # 去重：corrector JSON 只在内容变化时才有意义，但 ws 每 10ms 推一次；只看最后 20 条不同的
    seen = set()
    rows = []
    for r in reversed(corrector_history):
        sig = (r[1], r[2], round(r[3], 3), round(r[4], 3), r[7])
        if sig in seen:
            continue
        seen.add(sig)
        rows.append(r)
        if len(rows) >= 20:
            break
    rows.reverse()
    print(f"{'shots':>5} {'matched':>7} {'ey(deg)':>8} {'ep(deg)':>8} {'sy':>6} {'sp':>6} {'n':>4} {'live':>4} {'blobs':>5}")
    for r in rows:
        _, shots, matched, ey, ep, sy, sp, n, live, blobs = r
        print(f"{shots:>5} {matched:>7} {ey:>8.3f} {ep:>8.3f} {sy:>6.3f} {sp:>6.3f} {n:>4} {live:>4} {blobs:>5}")

    if last_corrector:
        print("\n=== 最近一次完整 corrector 状态 ===")
        print(json.dumps({k: v for k, v in last_corrector.items() if k != "results"},
                         ensure_ascii=False, indent=1))
        res = last_corrector.get("results", [])
        if res:
            print(f"\n=== 最近 {len(res)} 发逐发误差 (id, ey, ep, n, range) ===")
            for r in res[-12:]:
                print(f"  id={r.get('id'):>4} ey={r.get('ey', 0):+.3f}° ep={r.get('ep', 0):+.3f}° "
                      f"n={r.get('n')} range={r.get('range', 0):.2f}m")


if __name__ == "__main__":
    main()
