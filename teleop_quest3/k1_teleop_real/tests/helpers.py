"""시험 공용: 코어 구성, 가상 로봇 폐루프, 장애 주입."""
from dataclasses import replace

from k1_teleop_real.bridge_app import build_core, healthy_rc
from k1_teleop_real.joint_registry import load_controller_joints_yaml
from k1_teleop_real.paths import CONTROLLERS_YAML
from k1_teleop_real.sim_plant import SimPlant

DT = 0.01
_CORES = {}


def make_core(level="L1", arm="left", lower_mode="hold"):
    joints = load_controller_joints_yaml(CONTROLLERS_YAML)
    core, reg, cfg = build_core(joints, level, arm, lower_mode)
    return core, reg, cfg


class Loop:
    """100 Hz 폐루프: 가상 로봇 + 코어. 시간은 가짜(결정적)."""

    def __init__(self, level="L1", arm="left", q_start=None, sag=0.0, **kw):
        self.core, self.reg, self.cfg = make_core(level, arm, **kw)
        q0 = dict(self.core.ready_target) if q_start is None else dict(q_start)
        self.plant = SimPlant(self.reg.controller_joints, q0, sag=sag)
        self.t, self.n, self.frames = 0.0, 0, []
        self.rc_ok, self.js_ok, self.rc_override = True, True, None
        self.fe_msg = None

    def tick(self, n=1):
        for _ in range(n):
            core = self.core
            if self.js_ok:
                q, v, e = self.plant.q_v_e()
                core.feed_joint_state(self.t, q, v, e)
            if self.rc_ok:
                snap = self.rc_override or healthy_rc()
                core.feed_rc(self.t, replace(snap, realtime_tick=self.n % 32768))
            if self.fe_msg is not None:
                core.feed_frontend(self.t, self.fe_msg())
            frame = core.step(self.t)
            self.frames.append(frame)
            self.plant.step(frame, DT)
            self.t += DT
            self.n += 1
        return self.frames[-1]

    def run_until(self, state, max_s=20.0):
        end = self.t + max_s
        while self.t < end and self.core.sm.state.value != state:
            self.tick()
        return self.core.sm.state.value == state

    def arm_up(self):
        assert self.run_until("IDLE_HOLD", 15.0), self.core.sm.state


def target_msg(loop, side, delta, grip=True, epoch=None, base=None):
    """프런트엔드 메시지 생성기: 해당 팔 모든 관절을 base(없으면 측정) + delta 로"""
    reg = loop.reg

    def make():
        q = loop.plant.q
        b = base or q
        joints = {n: (b[n] + delta if reg.side_of[n] == side else q[n]) for n in reg.upper_all}
        ep = {"left": loop.core.epoch["left"], "right": loop.core.epoch["right"]} if epoch is None else epoch
        return {"joints": joints, "grip": {"left": grip and side == "left", "right": grip and side == "right"},
                "epoch": ep, "seq": 0}
    return make
