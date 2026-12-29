"""RcStatus 해석: E-Stop, CH7 Damping 스위치, 링크 불량, 신선도(도착 시각 기준; PC/Jetson 시계는 신뢰하지 않음)."""
from dataclasses import dataclass, field


@dataclass
class RcSnapshot:
    estop_active: bool = True            # 기본값은 정지 쪽 (메시지 두절 = 정지)
    estop_released: bool = False
    rc_link_ok: bool = False
    is_control_input_safe: bool = False
    status_data_valid: bool = False
    realtime_tick: int = 0
    crsf_failsafe: int = 1
    crsf_link_quality: int = 0
    hardware_error_status: int = 0
    channels: dict = field(default_factory=dict)  # {rc_channel(int): rc_us(int)}
    channel_valid: dict = field(default_factory=dict)


def snapshot_from_msg(msg):
    """ai_sapiens_interfaces/msg/RcStatus (또는 같은 속성을 가진 객체) -> RcSnapshot"""
    ch = {int(c.rc_channel): int(c.rc_us) for c in msg.channels}
    cv = {int(c.rc_channel): bool(c.valid) for c in msg.channels}
    return RcSnapshot(
        estop_active=bool(msg.estop_active), estop_released=bool(msg.estop_released),
        rc_link_ok=bool(msg.rc_link_ok), is_control_input_safe=bool(msg.is_control_input_safe),
        status_data_valid=bool(msg.status_data_valid), realtime_tick=int(msg.realtime_tick),
        crsf_failsafe=int(msg.crsf_failsafe), crsf_link_quality=int(msg.crsf_link_quality),
        hardware_error_status=int(msg.hardware_error_status), channels=ch, channel_valid=cv)


class RcMonitor:
    """판정: 'wait'(아직 데이터/무장 전 불량) | 'ok' | 'freeze' | 'damp'"""

    def __init__(self, common):
        rc = common["rc"]
        self.freeze_s, self.damp_s, self.tick_freeze_s = rc["freeze_s"], rc["damp_s"], rc["tick_freeze_s"]
        sw = common["damping_switch"]
        self.sw_ch, self.sw_us, self.sw_tol = sw["channel"], sw["rc_us"], sw["tolerance"]
        self.snap, self.t_arrive, self.t_tick, self.last_tick = None, None, None, None

    def update(self, snap, now):
        if self.last_tick is None or snap.realtime_tick != self.last_tick:
            self.last_tick, self.t_tick = snap.realtime_tick, now
        self.snap, self.t_arrive = snap, now

    def damping_switch_on(self):
        us = None if self.snap is None else self.snap.channels.get(self.sw_ch)
        return us is not None and abs(us - self.sw_us) <= self.sw_tol

    def critical_reasons(self):
        s = self.snap
        r = []
        if not s.status_data_valid:
            r.append("rc_status_invalid")
        if s.estop_active or not s.estop_released:
            r.append("estop")
        if not s.rc_link_ok:
            r.append("rc_link_bad")
        if not s.is_control_input_safe:
            r.append("rc_input_unsafe")
        if self.damping_switch_on():
            r.append("rc_damping_switch")
        return r

    def evaluate(self, now, armed):
        """armed=True(무장 이후)면 불량이 곧 damp, 아니면 wait."""
        if self.snap is None:
            return "wait", ["rc_no_data"]
        age, tick_age = now - self.t_arrive, now - self.t_tick
        if age > self.damp_s or tick_age > self.damp_s:
            return ("damp" if armed else "wait"), [f"rc_stale:{max(age, tick_age):.2f}s"]
        crit = self.critical_reasons()
        if crit:
            return ("damp" if armed else "wait"), crit
        if age > self.freeze_s or tick_age > self.tick_freeze_s:
            return "freeze", [f"rc_slow:{max(age, tick_age):.2f}s"]
        return "ok", []
