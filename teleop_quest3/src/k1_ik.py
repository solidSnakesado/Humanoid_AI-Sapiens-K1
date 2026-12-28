"""K1 양팔 IK (시뮬레이션 전용). 실행: python k1_ik.py  |  자체 점검: python k1_ik.py --test"""
import sys
import time
from pathlib import Path

import mink
import mujoco
import mujoco.viewer
import numpy as np
import yaml

ROOT = Path.home() / "k1_teleop_ws/ai_sapiens"
SCENE = ROOT / "ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml"
CONFIG = ROOT / "ai_sapiens_sim2real/config/k1_config.yaml"
SIDES = ("left", "right")
ARM = {"left": slice(20, 25), "right": slice(25, 30)}  # qpos 인덱스
# 월드 좌표 작업 공간 (m): [최소, 최대]
LIMITS = {
    "left": np.array([[0.10, 0.08, 0.70], [0.42, 0.55, 1.50]]),
    "right": np.array([[0.10, -0.55, 0.70], [0.42, -0.08, 1.50]]),
}
DT, EMA, MAX_STEP = 0.02, 0.25, 0.06  # 50Hz, rad/step (3.0 rad/s)
ELBOW_HINT_COST = 0.25  # 손 위치(1.0) 대비 보조 가중치: 전완 방향에 맞춰 팔꿈치 위치 유도
# T자 자세 기준 손바닥 아래(엄지 앞 +X, 전완 바깥 ±Y)의 hand_site 목표 회전 행렬
R_HAND_T = {
    "left": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "right": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
}


def find_key(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for child in node.values():
            found = find_key(child, key)
            if found is not None:
                return found


class ArmIK:
    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(SCENE))
        for side in SIDES:  # 공식 모델에 손 site가 없어 손바닥 중심에 추가
            spec.body(f"{side}_wrist_roll_rubber_hand").add_site(name=f"{side}_hand_site", pos=[0.1525, 0, 0])
        self.model = spec.compile()
        # 상완 뒤집힘(|roll|→π)과 팔꿈치 역꺾임을 막으면서, 가슴 앞 내회전(전완 수평·안쪽 내리기)을 허용 (rad)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            self.model.joint(f"{side}_shoulder_pitch_joint").range[:] = [-3.0, 0.6]  # 앞·위로 자연스럽게 들기 허용
            self.model.joint(f"{side}_shoulder_roll_joint").range[:] = sorted([0.0, sign * 1.50])  # <π/2 유지 → 상완 뒤집힘 방지
            self.model.joint(f"{side}_shoulder_yaw_joint").range[:] = sorted([-sign * 1.80, sign * 0.35])  # 내회전 1.80, 외회전 0.35
            self.model.joint(f"{side}_elbow_joint").range[1] = 1.45  # 1.48에서 곧게 펴짐, 넘으면 반대로 꺾임

        ready = find_key(yaml.safe_load(CONFIG.read_text()), "ready_pose")["target_position"]["values"]
        q = self.model.qpos0.copy()
        q[7:] = np.concatenate(ready)
        self.config = mink.Configuration(self.model, q)
        self.q_cmd = q.copy()

        data = mujoco.MjData(self.model)
        data.qpos[:] = q
        mujoco.mj_forward(self.model, data)
        self.shoulder_pos = {
            s: data.xanchor[self.model.joint(f"{s}_shoulder_roll_joint").id].copy() for s in SIDES
        }
        self.forearm_len = {
            s: float(np.linalg.norm(data.site(f"{s}_hand_site").xpos - data.xpos[self.model.body(f"{s}_elbow_link").id]))
            for s in SIDES
        }
        self.arm_reach = {}
        for s in SIDES:
            dists = []
            for elbow in np.linspace(*self.model.joint(f"{s}_elbow_joint").range, 40):
                data.qpos[ARM[s]] = [0, 0, 0, elbow, 0]
                mujoco.mj_forward(self.model, data)
                dists.append(np.linalg.norm(data.site(f"{s}_hand_site").xpos - self.shoulder_pos[s]))
            self.arm_reach[s] = float(max(dists))

        self.hands = {s: mink.FrameTask(f"{s}_hand_site", "site", position_cost=1.0,
                                        orientation_cost=0.0, lm_damping=1.0) for s in SIDES}
        self.elbows = {s: mink.FrameTask(f"{s}_elbow_link", "body", position_cost=ELBOW_HINT_COST,
                                         orientation_cost=0.0, lm_damping=1.0) for s in SIDES}
        posture = mink.PostureTask(self.model, cost=1e-2)
        posture.set_target(q)
        self.tasks = [*self.hands.values(), *self.elbows.values(), posture]
        hinges = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        self.limits = [mink.ConfigurationLimit(self.model),
                       mink.VelocityLimit(self.model, {n: MAX_STEP / DT for n in hinges})]
        self.freeze = [mink.DofFreezingTask(self.model, list(range(19)))]  # 베이스+하체+허리 고정

    def hand_pos(self, side):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.q_cmd
        mujoco.mj_forward(self.model, data)
        return data.site(f"{side}_hand_site").xpos.copy()

    def hand_rot(self, side):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.q_cmd
        mujoco.mj_forward(self.model, data)
        return data.site(f"{side}_hand_site").xmat.reshape(3, 3).copy()

    def elbow_pos(self, side):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.q_cmd
        mujoco.mj_forward(self.model, data)
        return data.xanchor[self.model.joint(f"{side}_elbow_joint").id].copy()

    def step(self, targets):
        """targets: {"left": xyz 또는 (xyz, rot3x3), ...} (월드, m). 목표가 없는 팔은 그대로 정지."""
        active, rots = [], {}
        for side in SIDES:
            raw = targets.get(side)
            if isinstance(raw, tuple) and len(raw) == 2:
                pos_raw, rot_raw = raw
            else:
                pos_raw, rot_raw = raw, None
            pos = np.asarray([np.nan] * 3 if pos_raw is None else pos_raw, dtype=float)
            if pos.shape == (3,) and np.isfinite(pos).all():
                clipped = np.clip(pos, *LIMITS[side])
                self.hands[side].set_target(mink.SE3.from_translation(clipped))
                if rot_raw is not None:
                    rot = np.asarray(rot_raw, dtype=float)
                    if rot.shape == (3, 3) and np.isfinite(rot).all():
                        # 팔을 거의 다 뻗은 구간(신전률 0.80~0.96)에서는 팔꿈치 힌트를 0으로 감쇠해 손목 흔들림이 팔꿈치 펴짐을 방해하지 않게 함
                        ext = float(np.linalg.norm(clipped - self.shoulder_pos[side])) / max(self.arm_reach[side], 1e-6)
                        hint_w = ELBOW_HINT_COST * float(np.clip((0.96 - ext) / (0.96 - 0.80), 0.0, 1.0))
                        self.elbows[side].set_position_cost(hint_w)
                        el_hint = clipped - self.forearm_len[side] * rot[:, 0]
                        self.elbows[side].set_target(mink.SE3.from_translation(el_hint))
                        rots[side] = rot
                    else:
                        self.elbows[side].set_position_cost(ELBOW_HINT_COST)
                        self.elbows[side].set_target_from_configuration(self.config)
                else:
                    self.elbows[side].set_position_cost(ELBOW_HINT_COST)
                    self.elbows[side].set_target_from_configuration(self.config)
                active.append(side)
            else:
                self.hands[side].set_target_from_configuration(self.config)
                self.elbows[side].set_position_cost(ELBOW_HINT_COST)
                self.elbows[side].set_target_from_configuration(self.config)
        vel = mink.solve_ik(self.config, self.tasks, DT, "daqp", damping=1e-3,
                            limits=self.limits, constraints=self.freeze)
        self.config.integrate_inplace(vel, DT)
        q = self.config.q.copy()
        for side in SIDES:
            if side not in active:
                q[ARM[side]] = self.q_cmd[ARM[side]]
        if rots:
            # wrist_roll은 어깨/팔꿈치와 분리해 전완축(site_X) 기준 손바닥 롤만 직접 추종
            data = mujoco.MjData(self.model)
            data.qpos[:] = q
            mujoco.mj_forward(self.model, data)
            for side, r_des in rots.items():
                r_cur = data.site(f"{side}_hand_site").xmat.reshape(3, 3)
                x_c = r_cur[:, 0]
                y_d = r_des[:, 1] - np.dot(r_des[:, 1], x_c) * x_c
                norm = np.linalg.norm(y_d)
                if norm > 1e-3:
                    y_d /= norm
                    roll_err = np.arctan2(np.dot(np.cross(r_cur[:, 1], y_d), x_c), np.dot(r_cur[:, 1], y_d))
                    w_idx = ARM[side].stop - 1
                    lo, hi = self.model.joint(f"{side}_wrist_roll_joint").range
                    q[w_idx] = np.clip((q[w_idx] + roll_err + np.pi) % (2 * np.pi) - np.pi, lo, hi)
        self.config.update(q)
        self.q_cmd[7:] += np.clip(EMA * (q[7:] - self.q_cmd[7:]), -MAX_STEP, MAX_STEP)
        return self.q_cmd


def circle(start, t):
    """준비 자세 손 위치에서 앞-위로 옮긴 뒤 반지름 8cm 원"""
    out = {}
    for side, sign in zip(SIDES, (1, -1)):
        center = np.clip(start[side], *LIMITS[side]) + [0.05, 0.03 * sign, 0.08]
        out[side] = center + 0.08 * np.array([0, sign * np.cos(t), np.sin(t)])
    return out


def test():
    ik = ArmIK()
    q0 = ik.q_cmd.copy()
    goal = {"left": [0.3, 0.25, 1.0], "right": [0.3, -0.25, 1.0]}
    prev = q0.copy()
    for _ in range(400):
        q = ik.step(goal)
        assert np.isfinite(q).all() and np.abs(q - prev).max() <= MAX_STEP + 1e-9
        prev = q.copy()
    for s in SIDES:
        err = np.linalg.norm(ik.hand_pos(s) - goal[s])
        assert err < 0.03, (s, err)
        print(f"{s} 목표 오차 {err * 100:.1f} cm")
    assert np.allclose(q[:20], q0[:20]), "하체/허리가 움직임"
    for _ in range(400):
        ik.step({"left": [2, 2, 2], "right": [np.nan, 0, 0]})
    assert (ik.hand_pos("left") <= LIMITS["left"][1] + 0.03).all(), "작업 공간 이탈"

    # T자 -> 가슴 앞 팔꿈치 접어 수직 모으기(비대칭 경유 포함) -> T자 대칭성 & 팔꿈치 하방 유지 검증 (위치 전용)
    ik2 = ArmIK()
    t_pose = {"left": np.array([0.10, 0.55, 1.114]), "right": np.array([0.10, -0.55, 1.114])}
    asym_hi = {"left": np.array([0.15, 0.14, 1.32]), "right": np.array([0.15, -0.14, 1.22])}
    fold_pose = {"left": np.array([0.16, 0.12, 1.18]), "right": np.array([0.16, -0.12, 1.18])}
    for tag, wp in (("T1", t_pose), ("asym", asym_hi), ("fold", fold_pose), ("T2", t_pose)):
        for _ in range(300):
            ik2.step(wp)
        for s in SIDES:
            el, hd = ik2.elbow_pos(s), ik2.hand_pos(s)
            err = np.linalg.norm(hd - wp[s])
            assert err < 0.03, (tag, s, err)
            assert el[2] < hd[2], f"{tag} {s} 팔꿈치 뒤집힘: elbow_z={el[2]:.3f} >= hand_z={hd[2]:.3f}"
        if tag in ("fold", "T2"):
            ql, qr = ik2.q_cmd[ARM["left"]], ik2.q_cmd[ARM["right"]]
            sym = max(abs(ql[0] - qr[0]), abs(ql[1] + qr[1]), abs(ql[2] + qr[2]), abs(ql[3] - qr[3]))
            assert sym < 0.05, f"{tag} 좌우 비대칭: {sym:.3f} (L={ql[:4].round(2)}, R={qr[:4].round(2)})"
            print(f"{tag} 대칭 오차 {sym:.4f} rad, 팔꿈치z={ik2.elbow_pos('left')[2]:.3f} < 손z={ik2.hand_pos('left')[2]:.3f}")

    # 6DoF(팔꿈치 방향 + 손바닥 롤) 검증: 수직 접기 -> 안쪽 내리기, 전완 수평(좌/우/양팔), 랜덤 스트레스 후 복귀
    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def make_rot(side, forearm_dir):
        x = np.asarray(forearm_dir, dtype=float)
        x /= np.linalg.norm(x)
        y = np.array([0.0, 0.0, 1.0]) if side == "left" else np.array([0.0, 0.0, -1.0])
        y = y - np.dot(y, x) * x
        y /= np.linalg.norm(y)
        return np.column_stack([x, y, np.cross(x, y)])

    v_fold = {
        "left": (np.array([0.16, 0.15, 1.22]), rot_y(-np.pi / 2) @ rot_z(-np.pi / 2) @ R_HAND_T["left"]),
        "right": (np.array([0.16, -0.15, 1.22]), rot_y(-np.pi / 2) @ rot_z(np.pi / 2) @ R_HAND_T["right"]),
    }
    inward_down = {
        "left": (np.array([0.18, 0.09, 0.96]), make_rot("left", [0.25, -0.80, -0.55])),
        "right": (np.array([0.18, -0.09, 0.96]), make_rot("right", [0.25, 0.80, -0.55])),
    }
    horiz_chest = {
        "left": (np.array([0.17, 0.09, 1.10]), make_rot("left", [0.25, -0.97, 0.0])),
        "right": (np.array([0.17, -0.09, 1.10]), make_rot("right", [0.25, 0.97, 0.0])),
    }
    t_6d = {s: (t_pose[s], R_HAND_T[s]) for s in SIDES}
    horiz_tilt = {s: (horiz_chest[s][0], rot_x((1 if s == "left" else -1) * np.radians(30)) @ horiz_chest[s][1]) for s in SIDES}
    t_tilt = {s: (t_pose[s], rot_z((1 if s == "left" else -1) * np.radians(30)) @ R_HAND_T[s]) for s in SIDES}

    ik3 = ArmIK()
    # 좌/우 단독 + 양팔 동시 전완 수평 자세 검증
    for tag, wp in (("horiz_L", {"left": horiz_chest["left"]}),
                    ("horiz_R", {"right": horiz_chest["right"]}),
                    ("horiz_both", horiz_chest)):
        for _ in range(250):
            ik3.step(wp)
        for s in wp:
            hd, el, r_cur = ik3.hand_pos(s), ik3.elbow_pos(s), ik3.hand_rot(s)
            err = np.linalg.norm(hd - wp[s][0])
            palm_dot = float(np.dot(r_cur[:, 1], wp[s][1][:, 1]))
            assert err < 0.03, (tag, s, err)
            assert el[2] >= 1.03, f"{tag} {s} 팔꿈치가 어깨 높이보다 너무 낮음: {el[2]:.3f}"
            assert palm_dot > 0.9, f"{tag} {s} 손바닥 방향 불일치: dot={palm_dot:.2f}"
            print(f"{tag:10s} {s:5s} 오차={err * 100:.1f}cm 팔꿈치={el.round(3)} 손={hd.round(3)} palm_dot={palm_dot:+.2f}")

    # 수직 접기 -> 안쪽 내리기(상완 내회전) -> 수직 접기 -> 180° 급전환 검증
    for tag, wp in (("V_fold", v_fold), ("inward_dn", inward_down), ("V_fold2", v_fold),
                    ("horiz_t30", horiz_tilt), ("T_t30", t_tilt)):
        for _ in range(250):
            ik3.step(wp)
        for s in SIDES:
            hd, el = ik3.hand_pos(s), ik3.elbow_pos(s)
            err = np.linalg.norm(hd - wp[s][0])
            assert err < 0.03, (tag, s, err)
            if tag.startswith("V_fold"):
                assert el[2] < hd[2] - 0.15, f"{tag} {s} 팔꿈치 뒤집힘"
            if tag == "inward_dn":
                fdir = (hd - el) / np.linalg.norm(hd - el)
                ang = float(np.degrees(np.arccos(np.clip(np.dot(fdir, wp[s][1][:, 0]), -1, 1))))
                assert ang < 20.0, f"{tag} {s} 전완 안쪽 내리기 각도 오차 과대: {ang:.1f}deg"
                print(f"{tag:10s} {s:5s} 오차={err * 100:.1f}cm 전완각도오차={ang:.1f}° 팔꿈치={el.round(3)} q_yaw={ik3.q_cmd[ARM[s]][2]:+.2f}")

    # 좌/우 단독 + 양팔 동시 앞으로 나란히(손목 ±30° 흔들림 포함) 팔꿈치 펴짐 검증
    fwd_base = {
        "left": (np.array([0.42, 0.147, 1.114]), rot_z(-np.pi / 2) @ R_HAND_T["left"]),
        "right": (np.array([0.42, -0.147, 1.114]), rot_z(np.pi / 2) @ R_HAND_T["right"]),
    }
    for tilt_deg in (0, -30, 30):
        fwd_wobble = {
            s: (fwd_base[s][0], rot_y(np.radians(tilt_deg)) @ fwd_base[s][1]) for s in SIDES
        }
        for tag, wp in ((f"fwd_L_{tilt_deg:+d}", {"left": fwd_wobble["left"]}),
                        (f"fwd_R_{tilt_deg:+d}", {"right": fwd_wobble["right"]}),
                        (f"fwd_B_{tilt_deg:+d}", fwd_wobble)):
            ik_f = ArmIK()
            for _ in range(250):
                ik_f.step(wp)
            for s in wp:
                el_q = float(ik_f.q_cmd[ARM[s]][3])
                hd = ik_f.hand_pos(s)
                assert el_q >= 1.30, f"{tag} {s} 팔꿈치 미펴짐: elbow={el_q:.2f}, hand={hd.round(3)}"
                assert hd[0] >= 0.40, f"{tag} {s} 전방 도달 부족: x={hd[0]:.3f}"
    print("앞으로 나란히(좌/우/양팔, 손목 ±30° 흔들림) 팔꿈치 펴짐 검증 통과")

    # 20회 무작위 비대칭 6DoF 스트레스 테스트 후 복귀(뒤집힘·고착·비대칭 없음)
    rng = np.random.default_rng(3)
    for _ in range(20):
        rand_wp = {}
        for s in SIDES:
            p = rng.uniform(LIMITS[s][0], LIMITS[s][1])
            qv = rng.normal(size=4)
            qv /= np.linalg.norm(qv)
            rand_wp[s] = (p, mink.SO3(qv).as_matrix())
        for _ in range(50):
            ik3.step(rand_wp)
    for tag, wp in (("stress_V", v_fold), ("stress_H", horiz_chest), ("stress_In", inward_down), ("stress_T", t_6d)):
        for _ in range(250):
            ik3.step(wp)
        ql, qr = ik3.q_cmd[ARM["left"]], ik3.q_cmd[ARM["right"]]
        sym = max(abs(ql[0] - qr[0]), abs(ql[1] + qr[1]), abs(ql[2] + qr[2]), abs(ql[3] - qr[3]))
        assert sym < 0.05, f"{tag} 스트레스 후 비대칭: {sym:.3f}"
        for s in SIDES:
            err = np.linalg.norm(ik3.hand_pos(s) - wp[s][0])
            assert err < 0.03, (tag, s, err)
            if tag == "stress_V":
                assert ik3.elbow_pos(s)[2] < ik3.hand_pos(s)[2] - 0.15
            if tag == "stress_H":
                assert ik3.elbow_pos(s)[2] >= 1.03
    print("OK")


def demo():
    ik = ArmIK()
    data = mujoco.MjData(ik.model)
    start = {s: ik.hand_pos(s) for s in SIDES}
    with mujoco.viewer.launch_passive(ik.model, data) as viewer:
        t0 = time.time()
        while viewer.is_running():
            data.qpos[:] = ik.step(circle(start, time.time() - t0))
            mujoco.mj_forward(ik.model, data)  # 키네마틱 모드 (토크 제어 없음)
            viewer.sync()
            time.sleep(DT)


if __name__ == "__main__":
    test() if "--test" in sys.argv else demo()
