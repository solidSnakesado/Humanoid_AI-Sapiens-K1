"""3단계 전용 실기 명령 발행자: /joint_group_impedance_controller/commands (JointImpedanceCommand).

* QoS: RELIABLE, VOLATILE, KEEP_LAST depth 10.
* 모든 publish() 직전에 최종 안전 불변을 '실제 발행할 배열'에 대해 다시 검증한다 (길이 23, 유한값, ff==0,
  0<=kp<=kp_max, kd>=kd_min, 상체 |pos-meas|<=delta_cmd). 위반 시 발행 거부 + Damping 10프레임 발행 + 래치 + 예외.
* 컨트롤러는 마지막 명령(active_command_)을 영구 재적용하므로, 종료/래치/예외 시 마지막으로 남는 명령은
  반드시 안전한 Damping(pos=측정값, kp=0, kd=3, ff=0)이어야 한다 → publish_emergency_damping().
이 모듈은 --mode real 에서만, 6중 인터락(real_interlock.py) 통과 후에 import/생성된다.
"""
import math
import time

from .joint_registry import JointMismatch
from .paths import COMMAND_TOPIC_FORBIDDEN as COMMAND_TOPIC

EXPECTED_JOINTS = 23
EMERGENCY_COUNT, EMERGENCY_PERIOD_S = 10, 0.01
WATCH_PERIOD_S = 0.5        # 중복 발행자 감시 주기
POS_TOL = 1e-6              # |pos-meas| 비교의 부동소수 허용오차


class FrameRejected(Exception):
    """최종 안전 불변 위반 또는 래치 이후 발행 시도."""


def command_qos():
    """RELIABLE / VOLATILE / KEEP_LAST depth 10"""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)


def verify_arrays(joints, upper, pos, ff, kp, kd, meas, kp_max, kd_min, delta_cmd):
    """발행 직전 최종 검증. 위반 시 FrameRejected. 모든 접근은 관절 '이름'으로만 한다."""
    if len(joints) != EXPECTED_JOINTS:
        raise FrameRejected(f"컨트롤러 관절 수 {len(joints)} != {EXPECTED_JOINTS}")
    for label, arr in (("positions", pos), ("feedforward", ff), ("kp", kp), ("kd", kd)):
        if len(arr) != EXPECTED_JOINTS or len(arr) != len(joints):
            raise FrameRejected(f"{label} 길이 {len(arr)} != {EXPECTED_JOINTS}")
        if not all(isinstance(x, float) and math.isfinite(x) for x in arr):
            raise FrameRejected(f"{label} 에 비유한/비실수 값")
    if meas is None or any(n not in meas or not math.isfinite(meas[n]) for n in joints):
        raise FrameRejected("측정값(joint_states) 불완전: 검증 불가")
    for n, p, f, a, d in zip(joints, pos, ff, kp, kd):
        if f != 0.0:
            raise FrameRejected(f"ff != 0: {n}={f}")
        if not 0.0 <= a <= kp_max[n] + 1e-9:
            raise FrameRejected(f"kp 범위 위반: {n}={a} (최대 {kp_max[n]})")
        if d < kd_min - 1e-9:
            raise FrameRejected(f"kd 하한 위반: {n}={d} (최소 {kd_min})")
        if n in upper and abs(p - meas[n]) > delta_cmd + POS_TOL:
            raise FrameRejected(f"상체 |pos-meas| 초과: {n} {abs(p - meas[n]):.4f} > {delta_cmd}")


class RealCommandPublisher:
    def __init__(self, node, registry, kp_max, kd_min, delta_cmd, damping_kd=3.0, msg_type=None, qos=None,
                 sleep=time.sleep):
        if msg_type is None:
            from ai_sapiens_interfaces.msg import JointImpedanceCommand as msg_type
        self.node, self.reg, self.msg_type, self._sleep = node, registry, msg_type, sleep
        self.kp_max, self.kd_min, self.delta_cmd, self.damping_kd = dict(kp_max), kd_min, delta_cmd, damping_kd
        self.upper = set(registry.upper_all)
        self.halted, self.latch_reason, self.sent, self.errors = False, None, 0, []
        self._pub = node.create_publisher(msg_type, COMMAND_TOPIC, qos or command_qos())

    # ---- 저수준 발행 (검증을 통과한 배열만 여기로 온다) ----
    def _send(self, pos, ff, kp, kd):
        msg = self.msg_type()
        try:
            msg.header.stamp = self.node.get_clock().now().to_msg()
        except Exception:   # 스탬프는 선택 사항(컨트롤러는 사용하지 않음)
            pass
        msg.positions, msg.feedforward, msg.kp, msg.kd = pos, ff, kp, kd
        self._pub.publish(msg)
        self.sent += 1

    def publish(self, frame, meas):
        """frame: CommandFrame(이름 dict 4개), meas: 이름->측정 위치. 불안전하면 발행 거부 + Damping + 예외."""
        if self.halted:
            raise FrameRejected(f"발행자 래치됨: {self.latch_reason}")
        try:
            pos, ff, kp, kd = self.reg.build_arrays(frame.positions, frame.ff, frame.kp, frame.kd)
            verify_arrays(self.reg.controller_joints, self.upper, pos, ff, kp, kd, meas, self.kp_max, self.kd_min,
                          self.delta_cmd)
        except (FrameRejected, JointMismatch, KeyError, TypeError, ValueError) as ex:
            self.latch_reason = f"frame_rejected:{ex}"
            self.publish_emergency_damping(meas)
            raise FrameRejected(str(ex)) from ex
        self._send(pos, ff, kp, kd)

    def damping_arrays(self, last_meas_by_name):
        """pos=측정값(없거나 비유한이면 0; kp=0 이라 영향 없음), kp=0, kd=3, ff=0 (컨트롤러 순서 배열)"""
        m, names = last_meas_by_name or {}, self.reg.controller_joints
        pos = [float(m[n]) if n in m and math.isfinite(m[n]) else 0.0 for n in names]
        zeros = [0.0 for _ in names]
        return pos, list(zeros), list(zeros), [float(self.damping_kd) for _ in names]

    def publish_emergency_damping(self, last_meas_by_name, count=EMERGENCY_COUNT, period_s=EMERGENCY_PERIOD_S):
        """Damping 프레임을 count 회 연속 발행(영구 재적용 명령을 Damping 으로 확정). 호출 후 발행자는 래치된다.
        개별 발행 실패(컨텍스트 종료 등)는 기록만 하고 계속 시도한다. 실제 발행 성공 횟수를 반환."""
        pos, ff, kp, kd = self.damping_arrays(last_meas_by_name)
        ok = 0
        for i in range(count):
            try:
                self._send(list(pos), list(ff), list(kp), list(kd))
                ok += 1
            except Exception as ex:   # 비상 경로: 예외로 중단하지 않는다
                self.errors.append(repr(ex))
            if i + 1 < count:
                self._sleep(period_s)
        self.halted = True
        self.latch_reason = self.latch_reason or "emergency_damping"
        return ok

    def watch(self, publisher_count, meas):
        """0.5 s 마다 호출: 명령 토픽 발행자 수가 1(자신) 초과면 즉시 Damping + 래치. 사유 문자열 또는 None."""
        n = publisher_count()
        if n > 1:
            self.latch_reason = f"dual_publisher:{n}"
            self.publish_emergency_damping(meas)
            return self.latch_reason
        return None
