"""안전 코어: 입력 검증 → 상태기계 → 팔 필터 → 충돌/작업공간 게이트 → 23배열 프레임 → 최종 안전 검증.

* 시간은 호출자가 주입(now, monotonic 초) → 장애 주입·재생 시험이 결정적이다.
* 이 모듈은 ROS 를 모르며, 어떤 것도 '발행'하지 않는다. 결과는 CommandFrame 객체일 뿐이다.
* 로봇 쪽 컨트롤러에는 워치독이 없으므로 모든 프레임은 그 자체로 안전해야 한다 (assert_frame_safe).
"""
import math
from dataclasses import dataclass, field

from .arm_filter import ArmFilter
from .limits import clamp
from .lower_body import CaptureBuffer, LowerBodyHold
from .rc_status import RcMonitor
from .state_machine import State, StateMachine


@dataclass
class CommandFrame:
    positions: dict
    kp: dict
    kd: dict
    ff: dict
    state: str = ""


class FrameUnsafe(Exception):
    pass


class SafetyCore:
    def __init__(self, registry, limits, level, common, guard, tables, allowed_arms=("left", "right"),
                 lower_mode="hold", ready_q=None, require_damping_mode=False):
        self.reg, self.lim, self.lv, self.c, self.guard = registry, limits, level, common, guard
        self.kp_final, self.kd_final, self.ready_target = tables
        self.dt = 1.0 / common["control_rate_hz"]
        self.allowed = tuple(allowed_arms)
        self.sm, self.rc = StateMachine(), RcMonitor(common)
        self.cap = CaptureBuffer(**common["capture"])
        self.lower = LowerBodyHold(registry.lower, self.kp_final, self.kd_final, common["damping_kd"], lower_mode)
        self.filt = {s: ArmFilter(registry.upper[s], level.v_max, level.a_max, self.dt, level.delta_cmd)
                     for s in ("left", "right")}
        self.require_damping_mode = require_damping_mode
        self.js = None            # (q, v, e, t_arrive)
        self.js_seq = 0
        self.js_consec = 0
        self.fe, self.fe_seen = None, False
        self.mode_active = None
        self.q0, self.env, self.escape = None, {}, {}
        self.engaged = {"left": False, "right": False}
        self.epoch = {"left": 0, "right": 0}
        self.prev_grip = {"left": False, "right": False}
        self.block_since = {"left": None, "right": None}
        self.pending_fault = None
        self.events = []
        self.counters = {}
        self.last_step, self.last_pos = None, None
        self.track_since, self.vtrip_n, self.vtrip_seq = None, 0, -1
        self.release_since = None
        self.ready_hand = None
        if ready_q is not None:
            self.guard.set_baseline(ready_q)
            self.ready_hand = self.guard.evaluate(ready_q)[2]
        self.box = self._make_box(level.workspace_box)
        self.last_dmin = None

    # ---- 보조 ----------------------------------------------------------------
    def _ev(self, now, kind, detail=""):
        self.events.append((now, kind, detail))
        self.counters[kind] = self.counters.get(kind, 0) + 1

    def _make_box(self, spec):
        """작업 공간 박스(골반 기준). ready_hand: ReadyPose 손 위치 ± 반경 / sim_limits: 시뮬 LIMITS 를 골반 기준으로 변환."""
        box = {}
        for s in ("left", "right"):
            if spec["mode"] == "ready_hand" and self.ready_hand is not None:
                c, r = self.ready_hand[s], spec["radius"]
                box[s] = ([x - r for x in c], [x + r for x in c])
            elif spec["mode"] == "sim_limits":
                w, z0 = self.c["sim_workspace_world"][s], self.c["sim_pelvis_z0"]
                box[s] = ([w["min"][0], w["min"][1], w["min"][2] - z0], [w["max"][0], w["max"][1], w["max"][2] - z0])
        return box

    @staticmethod
    def _box_violation(p, box):
        lo, hi = box
        return math.sqrt(sum(max(l - x, 0.0, x - h) ** 2 for x, l, h in zip(p, lo, hi)))

    # ---- 입력 ----------------------------------------------------------------
    def feed_joint_state(self, now, q, v, e):
        """이미 이름으로 매핑된 dict 3개. 비유한/불완전 값은 결함으로 기록."""
        names = self.reg.controller_joints
        if any((n not in q or n not in v) or not (math.isfinite(q[n]) and math.isfinite(v[n])) for n in names):
            self.pending_fault = "joint_states_invalid"
            self.js_consec = 0
            return False
        if self.js is not None and now - self.js[3] > self.c["joint_states"]["freeze_s"]:
            self.js_consec = 0
        self.js, self.js_seq, self.js_consec = (q, v, e, now), self.js_seq + 1, self.js_consec + 1
        return True

    def feed_rc(self, now, snap):
        self.rc.update(snap, now)

    def feed_mode(self, now, active_mode):
        self.mode_active = active_mode

    def feed_frontend(self, now, msg):
        self.fe, self.fe_seen = (msg, now), True

    def report_fault(self, reason):
        """어댑터(이름 불일치 등) 에서 올라오는 치명 결함"""
        self.pending_fault = reason

    # ---- 프레임 ----------------------------------------------------------------
    def damping_frame(self, label=""):
        q = self.js[0] if self.js else {n: 0.0 for n in self.reg.controller_joints}
        z = {n: 0.0 for n in self.reg.controller_joints}
        return CommandFrame({n: q[n] for n in self.reg.controller_joints}, dict(z),
                            {n: self.c["damping_kd"] for n in self.reg.controller_joints}, dict(z), label)

    def assert_frame_safe(self, f):
        """최종 단계: 어떤 경우에도 불안전한 프레임은 나가지 않는다."""
        names = self.reg.controller_joints
        for d in (f.positions, f.kp, f.kd, f.ff):
            if set(d) != set(names) or any(not math.isfinite(d[n]) for n in names):
                raise FrameUnsafe("names/finite")
        q = self.js[0] if self.js else None
        for n in names:
            if f.ff[n] != 0.0:
                raise FrameUnsafe(f"ff!=0 {n}")
            if not (0.0 <= f.kp[n] <= self.kp_final[n] + 1e-9):
                raise FrameUnsafe(f"kp {n}={f.kp[n]}")
            if f.kd[n] < self.c["kd_min"] - 1e-9 or f.kd[n] > max(self.kd_final[n], self.c["damping_kd"]) + 1e-9:
                raise FrameUnsafe(f"kd {n}={f.kd[n]}")
            if q is not None and abs(f.positions[n] - q[n]) > 2.0 * self.lv.delta_fault and f.kp[n] > 0.0:
                raise FrameUnsafe(f"pos-meas {n}")
            if n in self.env and f.kp[n] > 0.0 and not (self.env[n][0] - 1e-9 <= f.positions[n] <= self.env[n][1] + 1e-9):
                raise FrameUnsafe(f"envelope {n}")

    # ---- 메인 스텝 ---------------------------------------------------------------
    def step(self, now):
        """한 제어 주기. 반환 CommandFrame (항상 유효한 프레임)."""
        sm = self.sm
        if sm.state == State.BOOT:
            sm.to(State.WAIT_INPUTS, now, "start")
        self._check_overrun(now)
        if not sm.damped:
            self._check_damp(now)
        if sm.damped:
            return self._finish(self.damping_frame("damp"), now)
        st = sm.state
        if st == State.WAIT_INPUTS:
            self._wait_inputs(now)
            frame = self.damping_frame("wait")
        elif st == State.CAPTURE:
            frame = self._capture(now)
        elif st == State.HANDOVER:
            frame = self._handover(now)
        elif st == State.RAMP_GAINS:
            frame = self._ramp(now)
        else:
            frame = self._run(now)
        return self._finish(frame, now)

    def _finish(self, frame, now):
        frame.state = self.sm.state.value
        try:
            self.assert_frame_safe(frame)
        except FrameUnsafe as ex:
            self._ev(now, "frame_unsafe", str(ex))
            self.sm.latch_damp(now, f"frame_unsafe:{ex}")
            frame = self.damping_frame("damp")
            frame.state = self.sm.state.value
        self.last_step, self.last_pos = now, dict(frame.positions)
        return frame

    def _check_overrun(self, now):
        if self.last_step is not None and self.sm.armed and now - self.last_step > self.c["loop_overrun_factor"] * self.dt:
            self._ev(now, "loop_overrun", f"{now - self.last_step:.3f}s")
            self.sm.latch_damp(now, "loop_overrun")

    def _check_damp(self, now):
        sm, c = self.sm, self.c
        if self.pending_fault:
            reason, self.pending_fault = self.pending_fault, None
            if sm.armed or reason.startswith("joint_names"):
                self._ev(now, "damp_latch", reason)
                sm.latch_damp(now, reason)
                return
            self._ev(now, "input_reset", reason)
            sm.to(State.WAIT_INPUTS, now, reason)
            return
        verdict, why = self.rc.evaluate(now, sm.armed)
        if sm.armed:
            if self.js is None or now - self.js[3] > c["joint_states"]["damp_s"]:
                self._latch(now, "joint_states_stale")
            elif verdict == "damp":
                self._latch(now, "rc:" + ",".join(why))
            else:
                q = self.js[0]
                bad = [n for n in q if not self.lim.in_soft(n, q[n], c["soft_exceed_margin"]) and n in self.lim.soft]
                if bad:
                    self._latch(now, f"soft_limit_exceeded:{bad[0]}")
                elif sm.state in (State.IDLE_HOLD, State.ACTIVE, State.HOLD_LATCH):
                    self._check_trips(now)
        elif sm.state != State.WAIT_INPUTS and (verdict in ("wait", "damp") or self.js_consec == 0 or
                                                 self.js is None or now - self.js[3] > c["joint_states"]["freeze_s"]):
            self._ev(now, "input_lost", "prearm")
            sm.to(State.WAIT_INPUTS, now, "inputs_lost")

    def _latch(self, now, reason):
        self._ev(now, "damp_latch", reason)
        self.sm.latch_damp(now, reason)

    def force_damp(self, now, reason):
        """외부(실기 발행자 거부, 이중 발행자 감지 등)에서 DAMP_LATCH 를 강제"""
        self._latch(now, reason)

    def _check_trips(self, now):
        """추적 오류(0.40 rad 0.2 s) / 속도 초과(1.5×v_max) → DAMP 래치"""
        q, v = self.js[0], self.js[1]
        if self.last_pos is not None:
            err = max(abs(self.last_pos[n] - q[n]) for n in self.reg.controller_joints)
            if err > self.lv.delta_fault:
                self.track_since = self.track_since if self.track_since is not None else now
                if now - self.track_since >= self.c["trip"]["tracking_hold_s"]:
                    self._latch(now, f"tracking_error:{err:.3f}")
                    return
            else:
                self.track_since = None
        if self.js_seq != self.vtrip_seq:
            self.vtrip_seq = self.js_seq
            lim = self.c["trip"]["velocity_factor"] * self.lv.v_max
            if max(abs(v[n]) for n in self.reg.upper_all) > lim:
                self.vtrip_n += 1
                if self.vtrip_n >= self.c["trip"]["velocity_samples"]:
                    self._latch(now, "velocity_trip")
            else:
                self.vtrip_n = 0

    # ---- 단계별 ----------------------------------------------------------------
    def _wait_inputs(self, now):
        verdict, _ = self.rc.evaluate(now, False)
        fresh = self.js is not None and now - self.js[3] <= self.c["joint_states"]["freeze_s"]
        if fresh and self.js_consec >= self.c["joint_states"]["min_consecutive"] and verdict == "ok":
            self.cap.reset()
            self.sm.to(State.CAPTURE, now, "inputs_ready")

    def _capture(self, now):
        fresh = self.js is not None and now - self.js[3] <= self.c["joint_states"]["freeze_s"]
        if not fresh:
            self.sm.to(State.WAIT_INPUTS, now, "capture_stale")
            return self.damping_frame("wait")
        if self.js_seq != getattr(self, "_cap_seq", -1):
            self._cap_seq = self.js_seq
            self.cap.add(now, self.js[0], self.js[1])
        if self.cap.ready(now):
            q0, why = self.cap.result()
            if q0 is None:
                self._ev(now, "capture_rejected", why)
                self.sm.to(State.WAIT_INPUTS, now, why)
            else:
                bad = [n for n in q0 if not self.lim.in_soft(n, q0[n])]
                if bad:
                    self._ev(now, "capture_rejected", f"outside_soft:{bad[0]}")
                    self.sm.to(State.WAIT_INPUTS, now, "capture_outside_soft")
                else:
                    self._set_start(q0)
                    self._ev(now, "captured", "q0 ok")
                    self.sm.to(State.HANDOVER, now, "captured")
        return self.damping_frame("capture")

    def _set_start(self, q0):
        self.q0 = q0
        self.env = {n: self.lim.envelope(n, q0[n], self.lv, "wrist_roll" in n) for n in self.reg.upper_all}
        # 늘어짐 탈출 목표: 바깥으로 target 까지 (이미 더 벌어져 있으면 q0 유지). 램프 중 가동범위는 그 목표를 포함.
        self.escape = {n: (max if t > 0.0 else min)(q0[n], t) for n, t in self.lim.rest.items()}
        for n, q1 in self.escape.items():
            self.env[n] = (min(self.env[n][0], q1), max(self.env[n][1], q1))
        for s in ("left", "right"):
            self.filt[s].reset(q0)

    def _handover(self, now):
        """Damping 동일 프레임(pos=측정, kp=0, kd=3, ff=0)으로 무충격 인수. 3단계에서는 sim2real=Damping 확인 필수."""
        if now - self.sm.since >= self.c["handover_seconds"]:
            if self.mode_active is not None and self.mode_active != "Damping":
                self._ev(now, "handover_mode_warn", str(self.mode_active))
                if self.require_damping_mode:
                    self._latch(now, "sim2real_not_damping")
                    return self.damping_frame("damp")
            self.sm.to(State.RAMP_GAINS, now, "handover_done")
        return self.damping_frame("handover")

    def _ramp(self, now):
        s = min(1.0, (now - self.sm.since) / self.c["ramp_seconds"])
        q = self.js[0]
        pos, kp, kd = self.lower.frame(s, q)
        tol = self.lim.rest_tol
        for n in self.reg.upper_all:
            lo, hi = self.env[n]
            # 경계의 센서 떨림만 흡수. 그보다 큰 이탈은 그대로 두어 assert_frame_safe 가 DAMP 래치한다.
            pos[n] = clamp(q[n], lo, hi) if lo - tol <= q[n] <= hi + tol else q[n]
            if n in self.escape:
                pos[n] = self.q0[n] + s * (self.escape[n] - self.q0[n])
            kp[n] = self.kp_final[n] * s
            kd[n] = self.c["damping_kd"] + s * (self.kd_final[n] - self.c["damping_kd"])
        if s >= 1.0:
            for n, q1 in self.escape.items():   # 이후 L1 가동범위의 기준은 벌린 자세
                self.env[n] = self.lim.envelope(n, q1, self.lv, "wrist_roll" in n)
            for side in ("left", "right"):
                self.filt[side].reset({n: self.escape.get(n, clamp(q[n], *self.env[n])) for n in self.reg.upper[side]})
            self.sm.to(State.IDLE_HOLD, now, "ramp_done")
        return CommandFrame(pos, kp, kd, {n: 0.0 for n in self.reg.controller_joints})

    def _run(self, now):
        q = self.js[0]
        frozen = self.js is None or now - self.js[3] > self.c["joint_states"]["freeze_s"] \
            or self.rc.evaluate(now, True)[0] == "freeze"
        if frozen and not getattr(self, "_was_frozen", False):
            self._ev(now, "freeze", "inputs_slow")
        self._was_frozen = frozen
        d_meas = self.guard.evaluate(q)[0]
        self.last_dmin = d_meas
        if d_meas <= 0.0 and self.sm.state != State.HOLD_LATCH:
            self._ev(now, "measured_contact", f"{d_meas:.4f}")
            self._hold_latch(now, "measured_contact")
        self._frontend(now, q, frozen)
        pos, kp, kd = self.lower.frame(1.0, q)
        for side in ("left", "right"):
            pos.update(self.filt[side].q)
        for n in self.reg.upper_all:
            kp[n], kd[n] = self.kp_final[n], self.kd_final[n]
        return CommandFrame(pos, kp, kd, {n: 0.0 for n in self.reg.controller_joints})

    def _hold_latch(self, now, reason):
        for s in self.engaged:
            self.engaged[s] = False
            self.filt[s].freeze()
        self.release_since = None
        self.sm.to(State.HOLD_LATCH, now, reason)

    def _frontend(self, now, q, frozen):
        sm, c = self.sm, self.c
        msg, age = (self.fe[0], now - self.fe[1]) if self.fe else (None, None)
        if self.fe_seen and age is not None and age > c["frontend"]["heartbeat_hold_s"] and sm.state != State.HOLD_LATCH \
                and any(self.engaged.values()):
            self._ev(now, "frontend_lost", f"{age:.2f}s")
            self._hold_latch(now, "frontend_lost")
        fresh = msg is not None and age <= c["frontend"]["freeze_s"]
        # 프런트엔드가 잠깐(≤0.5 s) 끊기면 동결만 하고 Grip 상태는 유지(지터로 인한 재Grip 방지), 0.5 s 초과는 HOLD_LATCH
        grips = msg["grip"] if fresh else dict(self.prev_grip)
        slow = msg is not None and not fresh and any(self.engaged.values())
        if slow and not getattr(self, "_fe_slow", False):
            self._ev(now, "freeze", f"frontend_slow:{age:.2f}s")
        self._fe_slow = slow
        if sm.state == State.HOLD_LATCH:
            if fresh and not any(grips.values()):
                self.release_since = self.release_since if self.release_since is not None else now
                if now - self.release_since >= 0.2:
                    sm.to(State.IDLE_HOLD, now, "hold_released")
            else:
                self.release_since = None
            self.prev_grip = dict(grips)
            return
        for side in ("left", "right"):
            edge = grips[side] and not self.prev_grip[side]
            if self.engaged[side] and not grips[side]:
                self.engaged[side] = False
                self.filt[side].freeze()
                self._ev(now, "release", side)
            if edge and not frozen and fresh:
                if side not in self.allowed or sum(self.engaged.values()) >= self.lv.max_active_arms:
                    self._ev(now, "engage_rejected", side)
                else:
                    self.engaged[side] = True
                    self.epoch[side] += 1
                    self.filt[side].freeze()
                    self._ev(now, "engage", f"{side} epoch={self.epoch[side]}")
            if self.engaged[side] and not frozen and fresh and msg.get("epoch", {}).get(side) == self.epoch[side]:
                self._arm_update(now, side, q, {n: msg["joints"][n] for n in self.reg.upper[side] if n in msg["joints"]})
            elif self.engaged[side]:
                self.filt[side].freeze()
            if not self.engaged[side]:
                self.block_since[side] = None
        self.prev_grip = dict(grips)
        sm_state = State.ACTIVE if any(self.engaged.values()) else State.IDLE_HOLD
        if sm.state in (State.IDLE_HOLD, State.ACTIVE):
            sm.to(sm_state, now, "grip")

    def _arm_update(self, now, side, q, target):
        """충돌·작업공간 게이트를 통과한 후보만 수락. 차단 시 직전 안전 목표 유지 + 경고."""
        if len(target) != len(self.reg.upper[side]):
            self.filt[side].freeze()
            return
        f, c = self.filt[side], self.c["collision"]
        cand, vel = f.step(target, q, self.env)
        full_acc = dict(q)
        full_acc.update(f.q)
        d_acc, _, hands_acc = self.guard.evaluate(full_acc)
        full_cand = dict(q)
        full_cand.update(cand)
        d_end, pair_end, hands = self.guard.evaluate(full_cand)
        d_sw, pair_sw = self.guard.swept_min(q, full_cand, c["sweep_points"])
        block, why = None, ""
        if d_sw < c["d_block"] and d_end < d_acc:
            block, why = "collision", f"{d_sw:.3f}m {pair_sw}"
        elif self.box.get(side) is not None and self._box_violation(hands[side], self.box[side]) > \
                max(self._box_violation(hands_acc[side], self.box[side]), 0.0) + 1e-9:
            block, why = "workspace", f"hand={[round(x, 3) for x in hands[side]]}"
        if block:
            f.freeze()
            self._ev(now, f"{block}_block", f"{side} {why}")
            self.block_since[side] = self.block_since[side] if self.block_since[side] is not None else now
            if now - self.block_since[side] >= c["block_hold_latch_s"]:
                self._ev(now, "block_persist", side)
                self._hold_latch(now, "block_persist")
            return
        self.block_since[side] = None
        if d_sw < c["d_slow"] and d_end < d_acc:   # 근접 구간 감속
            scale = max(0.0, (d_sw - c["d_block"]) / (c["d_slow"] - c["d_block"]))
            cand, vel = f.step(target, q, self.env, scale=scale)
            self._ev(now, "collision_slow", f"{side} scale={scale:.2f}")
        f.commit(cand, vel)

    # ---- 프런트엔드로 되돌리는 상태 -------------------------------------------------
    def status(self, now):
        q = self.js[0] if self.js else {}
        return {"v": 1, "type": "status", "t": now, "state": self.sm.state.value, "reason": self.sm.reason,
                "epoch": dict(self.epoch), "engaged": dict(self.engaged),
                "accepted": {n: self.filt[s].q[n] for s in ("left", "right") for n in self.reg.upper[s]},
                "measured": {n: q[n] for n in self.reg.upper_all if n in q},
                "d_min": self.last_dmin}
