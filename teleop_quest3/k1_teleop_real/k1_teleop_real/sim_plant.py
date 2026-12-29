"""오프라인 시험용 가상 로봇(1차 지연). 실기 없이 안전 코어/브리지를 폐루프로 돌릴 때만 사용한다."""
import math


class SimPlant:
    def __init__(self, names, q0, sag=0.0):
        self.names = list(names)
        self.q = {n: float(q0[n]) for n in self.names}
        self.v = {n: 0.0 for n in self.names}
        self.e = {n: 0.0 for n in self.names}
        self.sag = sag  # 중력 처짐(rad) — kp>0 일 때 목표 아래로 일정 오프셋

    def q_v_e(self):
        return dict(self.q), dict(self.v), dict(self.e)

    def step(self, frame, dt):
        for n in self.names:
            kp, kd = frame.kp[n], frame.kd[n]
            old = self.q[n]
            if kp > 0.0 and kd > 0.0:
                tgt = frame.positions[n] - self.sag
                new = old + (tgt - old) * (1.0 - math.exp(-kp / kd * dt))
            else:
                new = old
            self.q[n] = new
            self.v[n] = (new - old) / dt
            self.e[n] = kp * (frame.positions[n] - new) - kd * self.v[n]
        return dict(self.q), dict(self.v), dict(self.e)
