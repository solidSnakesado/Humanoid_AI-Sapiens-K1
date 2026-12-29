"""MuJoCo 기반 자기충돌 감시. 모든 관절 접근은 model.joint(name).qposadr (이름) 만 사용한다.

설계 요점 (설계안 §4):
- 구조적 인접쌍(shoulder_roll-torso 등: 사이 링크에 지오 없음)은 항상 접촉으로 잡히므로 제외.
- 모니터 쌍 = {shoulder_yaw, elbow, forearm, hand} × {몸통·머리·골반·다리·반대팔 전체}, 같은 팔 내부 제외.
- 거리는 mj_geomDistance (쌍별). 볼록 껍질 기반이라 보수적이다. 주변 물체/사람은 모델에 없다(한계).
"""
import mujoco
import numpy as np

ARM_KEYS = ("shoulder", "elbow", "forearm", "rubber_hand")
LEG_KEYS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle")
HAND_OFFSET = np.array([0.1525, 0.0, 0.0])  # k1_ik.py 가 추가하는 hand_site 위치 (손목 롤 body 기준)


def _side(name):
    return "left" if name.startswith("left") else ("right" if name.startswith("right") else "")


class CollisionGuard:
    def __init__(self, xml_path, joint_names):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.names = list(joint_names)
        missing = [n for n in self.names if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) < 0]
        if missing:
            raise KeyError(f"MJCF 에 없는 관절: {missing}")
        self.adr = np.array([int(self.model.joint(n).qposadr[0]) for n in self.names])
        self.pos_in_names = {n: i for i, n in enumerate(self.names)}
        self.base_qpos = self.model.qpos0.copy()
        self.pelvis_pos = self.base_qpos[:3].copy()  # 접기 관절 포함 free joint 의 기본 위치 (골반 기준 변환용)
        gname = lambda g: mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        col = [g for g in range(self.model.ngeom)
               if (self.model.geom_contype[g] or self.model.geom_conaffinity[g]) and gname(g) != "floor"]
        self.geom_names = {g: gname(g) for g in col}
        is_arm = lambda g: bool(_side(self.geom_names[g])) and any(k in self.geom_names[g] for k in ARM_KEYS)
        mon = lambda g: is_arm(g) and "shoulder_roll" not in self.geom_names[g]
        pairs, seen = [], set()
        for a in col:
            if not mon(a):
                continue
            for b in col:
                if a == b or (is_arm(b) and _side(self.geom_names[a]) == _side(self.geom_names[b])):
                    continue
                key = frozenset((a, b))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((a, b))
        self.pairs = pairs
        self.col_geoms = col
        self.hand_body = {s: self.model.body(f"{s}_wrist_roll_rubber_hand").id for s in ("left", "right")}
        self._ft = np.zeros(6)
        self.baseline = {}

    # ---- 상태 설정 -------------------------------------------------------------
    def _apply(self, q_by_name):
        miss = [n for n in self.names if n not in q_by_name]
        if miss:
            raise KeyError(f"충돌 검사 입력에 관절 누락: {miss}")
        self.data.qpos[:] = self.base_qpos
        self.data.qpos[self.adr] = [q_by_name[n] for n in self.names]
        mujoco.mj_kinematics(self.model, self.data)

    def hand_positions(self):
        """골반 기준 손 위치 (현재 설정된 kinematics 기준)"""
        out = {}
        for s, b in self.hand_body.items():
            p = self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ HAND_OFFSET
            out[s] = p - self.pelvis_pos
        return out

    def evaluate(self, q_by_name, distmax=0.2):
        """(최소 이격 거리, 해당 쌍 이름, 골반 기준 손 위치). 접촉/관통이면 거리 ≤ 0."""
        self._apply(q_by_name)
        best, best_pair = distmax, None
        for a, b in self.pairs:
            d = mujoco.mj_geomDistance(self.model, self.data, a, b, distmax, self._ft)
            if d < best:
                best, best_pair = d, (a, b)
        pair = None if best_pair is None else (self.geom_names[best_pair[0]], self.geom_names[best_pair[1]])
        return best, pair, self.hand_positions()

    def swept_min(self, q_from, q_to, n=5, distmax=0.2):
        """q_from→q_to 를 n 구간 선형 보간해 최소 이격을 구한다 (n+1 점)."""
        best, best_pair = distmax, None
        for k in range(n + 1):
            t = k / n
            q = {nm: q_from[nm] + t * (q_to[nm] - q_from[nm]) for nm in self.names}
            d, pair, _ = self.evaluate(q, distmax)
            if d < best:
                best, best_pair = d, pair
        return best, best_pair

    def set_baseline(self, q_by_name):
        """기준 자세(ReadyPose)에서 쌍별 이격 기록 (진단용)"""
        self._apply(q_by_name)
        self.baseline = {}
        for a, b in self.pairs:
            d = mujoco.mj_geomDistance(self.model, self.data, a, b, 0.5, self._ft)
            self.baseline[(self.geom_names[a], self.geom_names[b])] = d
        return min(self.baseline.values())

    # ---- T6 진실값: 전체 mj_collision ----------------------------------------------
    def truth_contacts(self, q_by_name, margin=0.0):
        """전체 mj_collision 접촉 쌍 이름 집합 (margin=0: 실제 관통)"""
        self.model.geom_margin[:] = margin
        self._apply(q_by_name)
        mujoco.mj_collision(self.model, self.data)
        out = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            out.add(frozenset((self.geom_names.get(c.geom1, ""), self.geom_names.get(c.geom2, ""))))
        return out

    def monitored_pair_names(self):
        return {frozenset((self.geom_names[a], self.geom_names[b])) for a, b in self.pairs}
