"""안전 상태기계. DAMP_LATCH 는 한 번 들어가면 프로세스 재시작(재무장) 전까지 해제할 수 없다."""
from enum import Enum


class State(str, Enum):
    BOOT = "BOOT"
    WAIT_INPUTS = "WAIT_INPUTS"
    CAPTURE = "CAPTURE"
    HANDOVER = "HANDOVER"        # Damping 동일 프레임(무충격 인수) 구간
    RAMP_GAINS = "RAMP_GAINS"
    IDLE_HOLD = "IDLE_HOLD"
    ACTIVE = "ACTIVE"
    HOLD_LATCH = "HOLD_LATCH"    # 전 팔 동결, 프런트엔드 정상 + Grip 해제 후 복귀
    DAMP_LATCH = "DAMP_LATCH"    # 영구 래치


ARMED_STATES = (State.RAMP_GAINS, State.IDLE_HOLD, State.ACTIVE, State.HOLD_LATCH)


class StateMachine:
    def __init__(self):
        self.state, self.since, self.reason = State.BOOT, 0.0, ""
        self.history = []

    def to(self, new, now, reason=""):
        if self.state == State.DAMP_LATCH and new != State.DAMP_LATCH:
            raise RuntimeError("DAMP_LATCH 는 해제 불가: 프로세스 재시작(재무장) 필요")
        if new != self.state:
            self.history.append((now, self.state.value, new.value, reason))
            self.state, self.since, self.reason = new, now, reason

    def latch_damp(self, now, reason):
        if self.state != State.DAMP_LATCH:
            self.to(State.DAMP_LATCH, now, reason)

    @property
    def armed(self):
        return self.state in ARMED_STATES

    @property
    def damped(self):
        return self.state == State.DAMP_LATCH
