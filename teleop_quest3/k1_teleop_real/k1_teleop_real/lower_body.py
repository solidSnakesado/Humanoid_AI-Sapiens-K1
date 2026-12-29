"""하체 12 + 허리 1 처리 (사용자 확정 D1): 시작 시 측정 각도 캡처 → 공식 ReadyPose 게인으로 홀드.

게인표는 k1_config.yaml 의 ready_pose 를 robot_joint_order "이름"에 대응시켜 읽는다(인덱스 슬라이스 금지).
"""
from pathlib import Path
from statistics import median

import yaml


def load_ready_tables(k1_config_path):
    """공식 ReadyPose 의 kp/kd/target 을 {이름: 값} 3개로 반환."""
    cfg = yaml.safe_load(Path(k1_config_path).read_text())
    order = list(cfg["robot_joint_order"])
    ready = cfg["state_behaviors"]["ready_pose"]
    out = {}
    for key in ("stiffness", "damping", "target_position"):
        flat = [v for group in ready[key]["values"] for v in group]
        if len(flat) != len(order):
            raise ValueError(f"ready_pose.{key} 길이 {len(flat)} != robot_joint_order {len(order)}")
        out[key] = dict(zip(order, (float(v) for v in flat)))
    return out["stiffness"], out["damping"], out["target_position"]


class CaptureBuffer:
    """시작 각도 캡처: 구간 중앙값 + 속도 ≈ 0 검증. 오염된 캡처(튐/움직임)는 거부한다."""

    def __init__(self, duration_s, min_samples, max_abs_velocity):
        self.duration, self.min_samples, self.max_v = duration_s, min_samples, max_abs_velocity
        self.t0, self.q, self.v = None, [], []

    def reset(self):
        self.t0, self.q, self.v = None, [], []

    def add(self, now, q, v):
        if self.t0 is None:
            self.t0 = now
        self.q.append(q)
        self.v.append(v)

    def ready(self, now):
        return self.t0 is not None and now - self.t0 >= self.duration and len(self.q) >= self.min_samples

    def result(self):
        """(q0 dict, None) 또는 (None, 거부 사유)"""
        names = list(next(iter(self.q)))
        q0 = {n: median(s[n] for s in self.q) for n in names}
        v_med = {n: median(abs(s[n]) for s in self.v) for n in names}
        worst = max(v_med, key=v_med.get)
        if v_med[worst] > self.max_v:
            return None, f"capture_moving:{worst}={v_med[worst]:.3f}rad/s"
        spread = max(max(s[n] for s in self.q) - min(s[n] for s in self.q) for n in names)
        if spread > 0.05:
            return None, f"capture_spread:{spread:.3f}rad"
        return q0, None


class LowerBodyHold:
    """kp 램프(0→공식) 동안 목표=측정 추종, 램프 종료 시 목표를 측정값으로 고정."""

    def __init__(self, names, kp_final, kd_final, damping_kd, mode="hold"):
        self.names = list(names)
        self.kp_final = {n: kp_final[n] for n in self.names}
        self.kd_final = {n: kd_final[n] for n in self.names}
        self.damping_kd = damping_kd
        self.mode = mode  # "hold"(권고, D1) | "damping"(폴백 A)
        self.q_hold = None

    def frame(self, s, q_meas):
        """s∈[0,1]: 램프 진행률. 반환 (positions, kp, kd). s<1 이면 목표=측정 추종, s==1 이면 고정."""
        if self.mode == "damping":
            return ({n: q_meas[n] for n in self.names}, {n: 0.0 for n in self.names},
                    {n: self.damping_kd for n in self.names})
        if s < 1.0 or self.q_hold is None:
            self.q_hold = {n: q_meas[n] for n in self.names}
        kp = {n: self.kp_final[n] * s for n in self.names}
        kd = {n: self.damping_kd + s * (self.kd_final[n] - self.damping_kd) for n in self.names}
        return dict(self.q_hold), kp, kd
