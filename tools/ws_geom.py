#!/usr/bin/env python3
"""抓一次 WebViewer 状态，打印 geom（camera/muzzle in gimbal）与 muzzle/gimbal 姿态。"""
import base64, json, os, socket, sys, time

host, port = "127.0.0.1", 8090
key = base64.b64encode(os.urandom(16)).decode()
req = (f"GET /ws HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
       f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
s = socket.create_connection((host, port), timeout=5)
s.sendall(req.encode())
s.recv(4096)
buf = b""
def read_exact(n):
    global buf
    while len(buf) < n:
        c = s.recv(65536)
        if not c: raise ConnectionError
        buf += c
    o, buf = buf[:n], buf[n:]
    return o
s.settimeout(2.0)
t_end = time.time() + 4
last = None
while time.time() < t_end:
    try: hdr = read_exact(2)
    except Exception: break
    op = hdr[0] & 0x0F; ln = hdr[1] & 0x7F
    if ln == 126: ln = int.from_bytes(read_exact(2), "big")
    elif ln == 127: ln = int.from_bytes(read_exact(8), "big")
    pl = read_exact(ln)
    if op != 1: continue
    try: last = json.loads(pl)
    except Exception: pass
if last:
    print("geom:", json.dumps(last.get("geom"), ensure_ascii=False))
    print("gimbal(yaw,pitch) rad:", last.get("gimbal"))
    print("muzzle(yaw,pitch) rad:", last.get("muzzle"))
    print("self_pos:", last.get("self_pos"))
else:
    print("无数据")
