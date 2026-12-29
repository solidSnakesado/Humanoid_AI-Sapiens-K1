#!/usr/bin/env python3
"""Quest 3 프런트엔드 (Python 3.11 시뮬 venv). ROS 없음. 03_quest3_k1_sim.py / k1_ik.py 를 '수정 없이 import' 해서 재사용하고
관절 목표를 "이름" 기반 UDP 로 안전 브리지에 보낸다.

  05_k1_frontend.py              # Quest 3 실입력 (Vuer, https://<PC_IP>:8012)
  05_k1_frontend.py --selftest 12  # 합성 입력으로 12초 점검 (Quest/뷰어 불필요)
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # 기존 시뮬 폴더에 __pycache__ 를 만들지 않는다
SIM_SRC = Path.home() / "k1_teleop_ws/src"
PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SIM_SRC))
sys.path.insert(0, str(PKG))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from k1_teleop_real import ipc  # noqa: E402  (표준 라이브러리만 사용하는 모듈)

DT = 0.02
WINDUP_RAD = 0.15


def load_quest_module():
    spec = importlib.util.spec_from_file_location("quest3_sim", SIM_SRC / "03_quest3_k1_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Frontend:
    def __init__(self, quest):
        self.quest = quest
        self.ik = quest.ArmIK()
        data_dir = Path.home() / "k1_real_ws/data/episodes"
        data_dir.mkdir(parents=True, exist_ok=True)
        self.teleop = quest.Teleop(self.ik, data_dir=data_dir)   # 녹화 파일은 신규 작업 폴더에만 저장
        upper = yaml.safe_load((PKG / "config/upper_body_joints.yaml").read_text())
        self.names = {s: list(upper[s]) for s in ("left", "right")}
        self.adr = {n: int(self.ik.model.joint(n).qposadr[0]) for s in self.names for n in self.names[s]}
        self.link = ipc.UdpLink(ipc.PORT_B_TO_A, ipc.PORT_A_TO_B)
        self.epoch, self.seq, self.status = {"left": 0, "right": 0}, 0, None

    def reseed(self, side, q_by_name):
        """IK 내부 상태를 이름 기반으로 재시드 (스냅 방지). 시뮬 코드는 수정하지 않고 공개 속성만 조작."""
        for n in self.names[side]:
            self.ik.q_cmd[self.adr[n]] = float(q_by_name[n])
        self.ik.config.update(self.ik.q_cmd.copy())
        self.ik.tasks[-1].set_target(self.ik.q_cmd.copy())
        self.teleop.goal.pop(side, None)
        self.teleop.caught.discard(side)

    def read_status(self):
        for _, raw in self.link.recv_all():
            try:
                st = json.loads(raw.decode())
            except ValueError:
                continue
            if st.get("type") == "status":
                self.status = st
        st = self.status
        if not st:
            return
        for side in ("left", "right"):
            ep = st["epoch"].get(side, 0)
            meas, acc = st["measured"], st["accepted"]
            if ep != self.epoch[side] and all(n in meas for n in self.names[side]):
                self.epoch[side] = ep
                self.reseed(side, meas)
            elif st["engaged"].get(side) and all(n in acc for n in self.names[side]):
                drift = max(abs(self.ik.q_cmd[self.adr[n]] - acc[n]) for n in self.names[side])
                if drift > WINDUP_RAD:   # 브리지가 목표를 막고 있으면 IK 와인드업 방지: 수락값으로 재시드
                    self.reseed(side, acc)

    def tick(self):
        self.read_status()
        q, targets = self.teleop.step()
        msg = {"v": 1, "type": "target", "seq": self.seq, "t": time.monotonic(),
               "joints": {n: float(q[self.adr[n]]) for s in self.names for n in self.names[s]},
               "grip": {s: s in targets for s in ("left", "right")}, "epoch": dict(self.epoch)}
        self.seq += 1
        self.link.send(msg)
        return msg


def synth_quest(quest, t):
    """합성 Quest 입력: T자 보정 + 왼손 Grip 으로 작은 원운동 (WebXR 좌표)"""
    L, Rr = np.array([-0.6, 1.4, -0.2]), np.array([0.6, 1.4, -0.2])
    now = time.monotonic()
    if t < 0.5:   # 양손 트리거로 보정
        quest.latest["left"], quest.latest["right"] = (L, False, now, True, None), (Rr, False, now, True, None)
    else:
        wob = 0.06 * np.array([0.0, np.sin(1.5 * t), np.cos(1.5 * t) - 1.0])
        quest.latest["left"] = (L + wob + np.array([0.0, 0.0, -0.05]), t > 1.0, now, False, None)
        quest.latest["right"] = (Rr, False, now, False, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", type=float, default=0.0, help="합성 입력 점검 시간(초)")
    args = ap.parse_args()
    quest = load_quest_module()
    fe = Frontend(quest)
    if args.selftest > 0:
        t0, next_t, sent, bad, grips = time.monotonic(), time.monotonic(), 0, 0, 0
        names = set(sum(fe.names.values(), []))
        while time.monotonic() - t0 < args.selftest:
            synth_quest(quest, time.monotonic() - t0)
            msg = fe.tick()
            sent += 1
            bad += set(msg["joints"]) != names or not all(np.isfinite(list(msg["joints"].values())))
            grips += msg["grip"]["left"]
            next_t += DT
            time.sleep(max(0.0, next_t - time.monotonic()))
        print(json.dumps({"selftest": "done", "sent": sent, "bad_messages": int(bad), "grip_left_ticks": int(grips),
                          "epoch": fe.epoch, "status_state": (fe.status or {}).get("state")}))
        return
    from vuer import Vuer, VuerSession
    from vuer.schemas import MotionControllers
    certs = Path.home() / "k1_teleop_ws/certs"
    app = Vuer(host="0.0.0.0", port=8012, cert=str(certs / "cert.pem"), key=str(certs / "key.pem"),
               queries=dict(grid=False), workspace=str(SIM_SRC))
    app.add_handler("CONTROLLER_MOVE")(quest.on_move)

    async def session_main(session: VuerSession):
        session.upsert(MotionControllers(stream=True, left=True, right=True, key="mc"), to="bgChildren")
        print("Quest 3 연결됨", flush=True)
        import asyncio
        while True:
            await asyncio.sleep(1)

    import threading

    def loop():
        next_t = time.monotonic()
        while True:
            fe.tick()
            next_t += DT
            time.sleep(max(0.0, next_t - time.monotonic()))

    threading.Thread(target=loop, daemon=True).start()
    app.spawn(start=True)(session_main)


if __name__ == "__main__":
    main()
