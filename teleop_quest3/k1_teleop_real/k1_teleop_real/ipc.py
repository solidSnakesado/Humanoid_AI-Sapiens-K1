"""프런트엔드(A, py3.11) ↔ 안전 브리지(B, py3.12) 로컬 UDP. 관절은 항상 "이름"으로만 주고받는다.
B 는 A 를 신뢰하지 않는다: 스키마·유한성·허용 이름·출발지(루프백)를 모두 검사한다.
"""
import json
import math
import socket
import time

MAX_BYTES = 8192
PORT_A_TO_B, PORT_B_TO_A = 17001, 17002   # 8012(Vuer)/7447(zenoh) 와 겹치지 않는 로컬 포트
LOOPBACK = "127.0.0.1"


class IpcError(Exception):
    pass


def encode(msg):
    raw = json.dumps(msg, separators=(",", ":")).encode()
    if len(raw) > MAX_BYTES:
        raise IpcError("메시지가 너무 큼")
    return raw


def decode_target(raw, allowed_names):
    """A→B 'target' 메시지 검증. 위반 시 IpcError."""
    if len(raw) > MAX_BYTES:
        raise IpcError("too_big")
    try:
        msg = json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError) as ex:
        raise IpcError(f"json:{ex}")
    if not isinstance(msg, dict) or msg.get("v") != 1 or msg.get("type") != "target":
        raise IpcError("schema")
    joints = msg.get("joints")
    if not isinstance(joints, dict) or not joints:
        raise IpcError("joints")
    for n, q in joints.items():
        if n not in allowed_names:
            raise IpcError(f"unknown_joint:{n}")
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or abs(q) > 10.0:
            raise IpcError(f"bad_value:{n}")
    grip, epoch = msg.get("grip"), msg.get("epoch", {})
    if not isinstance(grip, dict) or set(grip) != {"left", "right"} or not all(isinstance(v, bool) for v in grip.values()):
        raise IpcError("grip")
    if not isinstance(epoch, dict) or not all(isinstance(v, int) and not isinstance(v, bool) for v in epoch.values()):
        raise IpcError("epoch")
    if not isinstance(msg.get("seq"), int):
        raise IpcError("seq")
    return {"joints": {n: float(q) for n, q in joints.items()}, "grip": grip, "epoch": epoch, "seq": msg["seq"]}


class UdpLink:
    """논블로킹 루프백 UDP 한 방향 수신 + 반대 방향 송신"""

    def __init__(self, listen_port, send_port):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind((LOOPBACK, listen_port))
        self.rx.setblocking(False)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.send_addr = (LOOPBACK, send_port)

    def send(self, msg):
        try:
            self.tx.sendto(encode(msg), self.send_addr)
        except OSError:
            pass

    def recv_all(self):
        """도착한 모든 데이터그램 [(도착 시각, bytes)] (loopback 이외 출발지는 버린다)"""
        out = []
        while True:
            try:
                raw, addr = self.rx.recvfrom(MAX_BYTES + 1)
            except BlockingIOError:
                return out
            if addr[0] == LOOPBACK:
                out.append((time.monotonic(), raw))

    def close(self):
        self.rx.close()
        self.tx.close()
