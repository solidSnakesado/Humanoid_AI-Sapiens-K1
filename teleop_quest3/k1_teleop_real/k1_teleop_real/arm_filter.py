"""팔 관절 목표 필터: 가동범위 → 속도·가속 제한(정지거리 고려) → 측정값 대비 오차 캡. 이름 기반."""
import math

from .limits import clamp


class ArmFilter:
    def __init__(self, names, v_max, a_max, dt, delta_cmd):
        self.names, self.v_max, self.a_max, self.dt, self.delta_cmd = list(names), v_max, a_max, dt, delta_cmd
        self.q = {n: 0.0 for n in self.names}   # 마지막 수락 목표
        self.v = {n: 0.0 for n in self.names}   # 마지막 목표 속도 (rad/s)

    def reset(self, q):
        self.q = {n: float(q[n]) for n in self.names}
        self.v = {n: 0.0 for n in self.names}

    def freeze(self):
        self.v = {n: 0.0 for n in self.names}

    def step(self, q_in, q_meas, envelope, scale=1.0):
        """후보 목표 dict 계산 (상태는 commit() 으로 확정). scale<1 은 충돌 근접 감속."""
        out, vel = {}, {}
        dt, a = self.dt, self.a_max
        for n in self.names:
            lo, hi = envelope[n]
            tgt = clamp(q_in[n], lo, hi)
            cur = self.q[n]
            err = tgt - cur
            # 목표 정지거리를 고려한 허용 속도 (이산 시간 제동거리 v^2/2a + v*dt/2 = err 의 해)
            v_brake = a * (math.sqrt(dt * dt / 4.0 + 2.0 * abs(err) / a) - dt / 2.0)
            v_des = math.copysign(min(self.v_max * scale, v_brake, abs(err) / dt), err)
            v_new = clamp(v_des, self.v[n] - a * dt, self.v[n] + a * dt)
            new = cur + v_new * dt
            if (new - tgt) * (cur - tgt) < 0.0:   # 목표를 지나치면 목표에서 정지
                new, v_new = tgt, 0.0
            # 측정값 대비 오차 캡: 오차를 키우는 방향으로만 제한 (이미 큰 오차는 줄이는 이동만 허용)
            lim = max(self.delta_cmd, abs(cur - q_meas[n]))
            capped = clamp(new, q_meas[n] - lim, q_meas[n] + lim)
            if capped != new:
                new, v_new = capped, (capped - cur) / dt
            out[n], vel[n] = clamp(new, lo, hi), v_new
        return out, vel

    def commit(self, q, v):
        self.q, self.v = dict(q), dict(v)
