"""Quest 3 컨트롤러 -> K1 MuJoCo (시뮬레이션 전용). Grip을 누르는 동안만 팔이 움직임.
T자 자세에서 양쪽 검지 트리거를 함께 눌러 보정(Grip은 뗀 상태).
녹화: 오른손 A 버튼 시작·종료(저장), 오른손 B 버튼 방금 녹화 취소·삭제.
실행: python 03_quest3_k1_sim.py  |  자체 점검: python 03_quest3_k1_sim.py --test"""
import atexit
import signal
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from vuer import Vuer, VuerSession
from vuer.schemas import MotionControllers

from k1_ik import ARM, DT, LIMITS, MAX_STEP, R_HAND_T, SIDES, ArmIK
from k1_recorder import DATA_DIR, EpisodeRecorder

HUMAN_HALF_SHOULDER = 0.19  # m, shortcut: 평균 어깨 반너비 고정값, 자세가 어긋나면 측정값으로 바꿀 것
T_FORWARD_RATIO = 0.32  # T자 보정 시 양손이 해부학적 어깨보다 앞(견갑면·Quest 3 시야, 약 18.5°)에 놓이는 비율(팔길이 대비)
MIN_HALF_XY = 0.35  # m, 양손 수평 간격 최소 0.70m (어깨폭 0.38m보다 넓고, 팔을 약간 굽히거나 앞으로 둬도 허용)
MAX_HALF_XY = 1.20  # m, 양손 수평 간격 최대 2.40m (추적 튀는 값 차단)
MAX_DZ = 0.35  # m, 양손 높이차 최대 0.35m (VR 착용 시 보이지 않는 양손의 자연스러운 비대칭 허용)
MAX_TILT_RATIO = 0.45  # 높이차/수평간격 <= 0.45 (약 24° 이내, 한 손만 올린 비정상 자세 차단)
WARN_INTERVAL = 2.0  # 초, 미보정 Grip / 한 손 미추적 안내 출력 최소 간격 (스팸 방지)
SLEW = 0.01  # Grip 직후 목표가 내 팔 위치까지 가는 속도 (m/step = 0.5 m/s)
STALE = 0.2  # 이 시간(초) 동안 새 데이터가 없으면 Grip 해제로 간주
# WebXR(x 오른쪽, y 위, -z 앞) -> 로봇(x 앞, y 왼쪽, z 위)
R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
latest = {s: (None, False, 0.0, False, None, False, False) for s in SIDES}  # (위치, grip, 시각, trigger, 회전, A, B)


def orthonormal(rot):
    """3x3 행렬을 가장 가까운 SO(3) 회전 행렬로 정규직교화"""
    u, _, vt = np.linalg.svd(np.asarray(rot, dtype=float))
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out


async def on_move(event, session):
    v = event.value or {}
    for side in SIDES:
        mat, state = v.get(side), v.get(side + "State")
        tracked = isinstance(mat, (list, np.ndarray)) and len(mat) == 16
        m4 = np.array(mat, dtype=float).reshape(4, 4, order="F") if tracked else None
        valid = m4 is not None and np.isfinite(m4).all()
        pos = m4[:3, 3] if valid else None
        rot_xr = orthonormal(m4[:3, :3]) if valid else None
        is_dict = valid and isinstance(state, dict)
        grip = is_dict and bool(state.get("squeeze"))
        trigger = is_dict and bool(state.get("trigger"))
        a_btn = is_dict and bool(state.get("aButton"))
        b_btn = is_dict and bool(state.get("bButton"))
        latest[side] = (pos, grip, time.monotonic(), trigger, rot_xr, a_btn, b_btn)


class ShoulderMap:
    """사람 어깨 기준의 손 위치·방향을 로봇 어깨 기준으로 옮김"""

    def __init__(self, ik):
        data = mujoco.MjData(ik.model)
        data.qpos[:] = ik.q_cmd
        self.shoulder, self.reach, self.human = {}, {}, None
        for side in SIDES:
            joint = ik.model.joint(f"{side}_shoulder_roll_joint").id
            dists = []
            for elbow in np.linspace(*ik.model.joint(f"{side}_elbow_joint").range, 60):
                data.qpos[ARM[side]] = [0, 0, 0, elbow, 0]
                mujoco.mj_forward(ik.model, data)
                dists.append(np.linalg.norm(data.site(f"{side}_hand_site").xpos - data.xanchor[joint]))
            self.shoulder[side], self.reach[side] = data.xanchor[joint].copy(), max(dists)

    def calibrate(self, left, right, left_rot=None, right_rot=None):
        """T자 자세의 양손 위치·회전(WebXR). (성공 여부, 상세 사유/측정치) 반환. 실패 시 이전 보정 유지."""
        if left is None or right is None:
            missing = [s for s, p in (("left", left), ("right", right)) if p is None]
            return False, f"컨트롤러 위치 누락 ({', '.join(missing)})"
        left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
        if left.shape != (3,) or right.shape != (3,) or not (np.isfinite(left).all() and np.isfinite(right).all()):
            return False, "컨트롤러 좌표가 비정상(NaN/Inf)"

        l, r = R @ left, R @ right
        diff = l - r
        span_xy = float(np.linalg.norm(diff[:2]))
        half_xy = span_xy / 2.0
        half_3d = float(np.linalg.norm(diff)) / 2.0
        dz = float(abs(l[2] - r[2]))
        tilt_deg = float(np.degrees(np.arctan2(dz, max(span_xy, 1e-6))))
        coords = f"L={l.round(2).tolist()}, R={r.round(2).tolist()}"

        if half_xy < MIN_HALF_XY:
            return False, f"양손 수평 간격이 너무 좁음 ({span_xy:.2f}m < {2 * MIN_HALF_XY:.2f}m, 높이차 {dz:.2f}m, {coords})"
        if half_xy > MAX_HALF_XY:
            return False, f"양손 수평 간격이 너무 넓음 ({span_xy:.2f}m > {2 * MAX_HALF_XY:.2f}m, 높이차 {dz:.2f}m, {coords})"
        if dz > MAX_DZ or dz > MAX_TILT_RATIO * span_xy:
            max_deg = float(np.degrees(np.arctan(MAX_TILT_RATIO)))
            return (
                False,
                f"양손 높이차/기울기 과대 (높이차 {dz:.2f}m, 기울기 {tilt_deg:.0f}°, 수평간격 {span_xy:.2f}m, "
                f"허용 ≤{MAX_DZ:.2f}m 및 ≤{max_deg:.0f}°, {coords})",
            )

        y = np.array([diff[0], diff[1], 0.0]) / span_xy  # 사람의 왼쪽 방향 (수평 투영, yaw 자동 보정)
        x = np.cross(y, [0.0, 0.0, 1.0])  # 사람의 정면 방향
        rot = np.array([x, y, [0.0, 0.0, 1.0]])  # 사람 좌표 -> 로봇 좌표
        mid = (l + r) / 2.0
        arm = half_3d - HUMAN_HALF_SHOULDER
        # T자 자세에서 손이 어깨보다 약간 앞에 놓이는 오프셋을 보정해 앞으로 나란히 시 팔꿈치가 완전히 펴지게 함
        sh_center = mid - (T_FORWARD_RATIO * arm) * x
        shoulders = {"left": sh_center + HUMAN_HALF_SHOULDER * y, "right": sh_center - HUMAN_HALF_SHOULDER * y}
        r_offset = {}
        for side, r_xr in (("left", left_rot), ("right", right_rot)):
            if r_xr is not None:
                r_arr = np.asarray(r_xr, dtype=float)
                if r_arr.shape == (3, 3) and np.isfinite(r_arr).all():
                    r_ctrl_bot = rot @ R @ orthonormal(r_arr)
                    r_offset[side] = r_ctrl_bot.T @ R_HAND_T[side]
        self.human = (rot, shoulders, arm, r_offset)
        yaw_deg = float(np.degrees(np.arctan2(x[1], x[0])))
        return True, f"수평간격 {span_xy:.2f}m, 높이차 {dz:.2f}m, 추정 팔길이 {arm:.2f}m, 정면각 {yaw_deg:+.0f}°"

    def target(self, side, pos):
        rot, shoulders, arm, _ = self.human
        return self.shoulder[side] + self.reach[side] / arm * rot @ (R @ pos - shoulders[side])

    def target_rot(self, side, rot_xr):
        rot, _, _, r_offset = self.human
        if rot_xr is None or side not in r_offset:
            return None
        return rot @ R @ rot_xr @ r_offset[side]


class Teleop:
    def __init__(self, ik, data_dir=DATA_DIR):
        self.ik, self.map = ik, ShoulderMap(ik)
        self.recorder = EpisodeRecorder(ik, data_dir=data_dir, half_shoulder=HUMAN_HALF_SHOULDER)
        self.goal, self.caught, self.pressed = {}, set(), False
        self.prev_a, self.prev_b = False, False
        self.last_uncal_warn = -WARN_INTERVAL
        self.last_untracked_warn = -WARN_INTERVAL

    def step(self):
        now = time.monotonic()
        snap = {s: latest[s] for s in SIDES}
        fresh = {s: snap[s][0] is not None and now - snap[s][2] < STALE for s in SIDES}
        grips = {s: fresh[s] and snap[s][1] for s in SIDES}
        triggers = {s: fresh[s] and snap[s][3] for s in SIDES}
        both = all(triggers.values()) and not any(grips.values())
        if both and not self.pressed:
            l_rot = snap["left"][4] if len(snap["left"]) > 4 else None
            r_rot = snap["right"][4] if len(snap["right"]) > 4 else None
            ok, info = self.map.calibrate(snap["left"][0], snap["right"][0], l_rot, r_rot)
            if ok:
                print(f"보정 완료 ({info})", flush=True)
            else:
                print(f"보정 실패: {info} — 양팔을 좌우로 벌린 T자 자세로 다시 시도해 주세요", flush=True)
        elif self.map.human is None and any(triggers.values()) and not all(fresh.values()) and not any(grips.values()):
            if now - self.last_untracked_warn >= WARN_INTERVAL:
                self.last_untracked_warn = now
                missing = ", ".join(s for s in SIDES if not fresh[s])
                print(f"보정 대기: {missing} 컨트롤러 추적이 끊겨 있습니다 (양손이 시야에 들어오게 살짝 앞으로)", flush=True)
        self.pressed = both

        # 오른손 A 버튼: 녹화 시작/종료(눌림 에지), 오른손 B 버튼: 진행 중 또는 방금 저장한 녹화 폐기
        a_now = fresh["right"] and len(snap["right"]) > 5 and bool(snap["right"][5])
        b_now = fresh["right"] and len(snap["right"]) > 6 and bool(snap["right"][6])
        if a_now and not self.prev_a:
            if not self.recorder.recording:
                self.recorder.start(now, self.map.human)
            else:
                self.recorder.stop_and_save(sync=False)
        if b_now and not self.prev_b:
            self.recorder.discard()
        self.prev_a, self.prev_b = a_now, b_now

        if self.map.human is None and any(grips.values()) and now - self.last_uncal_warn >= WARN_INTERVAL:
            self.last_uncal_warn = now
            print("미보정 상태라 팔이 움직이지 않습니다. Grip을 뗀 뒤 T자 자세로 양손 검지 트리거를 함께 당겨 보정하세요.", flush=True)

        targets = {}
        for side in SIDES:
            if not grips[side] or self.map.human is None:
                self.goal.pop(side, None)
                self.caught.discard(side)
                continue
            want = np.clip(self.map.target(side, snap[side][0]), *LIMITS[side])
            if side not in self.goal:
                self.goal[side] = np.clip(self.ik.hand_pos(side), *LIMITS[side])
            delta = want - self.goal[side]
            dist = np.linalg.norm(delta)
            if dist <= 0.02:
                self.caught.add(side)
            if side not in self.caught:
                delta *= min(1.0, SLEW / dist)
            self.goal[side] = self.goal[side] + delta
            rot_xr = snap[side][4] if len(snap[side]) > 4 else None
            rot_tgt = self.map.target_rot(side, rot_xr)
            targets[side] = (self.goal[side], rot_tgt) if rot_tgt is not None else self.goal[side]

        state_arm = np.concatenate([self.ik.q_cmd[ARM["left"]], self.ik.q_cmd[ARM["right"]]]).copy()
        q = self.ik.step(targets)
        if self.recorder.recording:
            action_arm = np.concatenate([q[ARM["left"]], q[ARM["right"]]]).copy()
            self.recorder.record_step(now, snap, fresh, grips, targets, state_arm, action_arm)
        return q, targets


def control_loop(teleop):
    data = mujoco.MjData(teleop.ik.model)
    was = []
    try:
        with mujoco.viewer.launch_passive(teleop.ik.model, data) as viewer:
            next_t = time.monotonic()
            while viewer.is_running():
                data.qpos[:], targets = teleop.step()
                mujoco.mj_forward(teleop.ik.model, data)  # 키네마틱 모드 (토크 제어 없음)
                viewer.sync()
                if list(targets) != was:
                    was = list(targets)
                    print("움직이는 팔:", was or "없음 (정지)", flush=True)
                next_t += DT
                now = time.monotonic()
                if next_t > now:
                    time.sleep(next_t - now)
                elif now - next_t > DT:
                    next_t = now
    finally:
        teleop.recorder.flush_on_exit()
    print("뷰어가 닫혔습니다. Ctrl+C로 서버를 종료하세요.", flush=True)


def test():
    ik = ArmIK()
    teleop = Teleop(ik)
    q0 = ik.q_cmd.copy()
    print("로봇 팔 길이", {s: round(float(v), 3) for s, v in teleop.map.reach.items()})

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

    def make_poses(yaw_deg):
        yaw = np.radians(yaw_deg)
        turn = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        # 로봇 프레임 목표 회전 -> WebXR 컨트롤러 회전 (사람이 yaw 회전 + 임의 손목 그립 오프셋 포함)
        grip_off = rot_y(np.radians(20))
        def xr_rot(side, r_bot):
            return turn @ R.T @ r_bot @ grip_off

        rots = {
            "T": {s: xr_rot(s, R_HAND_T[s]) for s in SIDES},
            "T_relaxed": {s: xr_rot(s, R_HAND_T[s]) for s in SIDES},
            "fold": {
                "left": xr_rot("left", rot_y(-np.pi / 2) @ rot_z(-np.pi / 2) @ R_HAND_T["left"]),
                "right": xr_rot("right", rot_y(-np.pi / 2) @ rot_z(np.pi / 2) @ R_HAND_T["right"]),
            },
            "fold_asym": {
                "left": xr_rot("left", rot_y(-np.pi / 2) @ rot_z(-np.pi / 2) @ R_HAND_T["left"]),
                "right": xr_rot("right", rot_y(-np.pi / 2) @ rot_z(np.pi / 2) @ R_HAND_T["right"]),
            },
            "inward_down": {
                "left": xr_rot("left", make_rot("left", [0.25, -0.80, -0.55])),
                "right": xr_rot("right", make_rot("right", [0.25, 0.80, -0.55])),
            },
            "horiz_chest": {
                "left": xr_rot("left", make_rot("left", [0.25, -0.97, 0.0])),
                "right": xr_rot("right", make_rot("right", [0.25, 0.97, 0.0])),
            },
            "up": {
                "left": xr_rot("left", rot_x(np.pi / 2) @ R_HAND_T["left"]),
                "right": xr_rot("right", rot_x(-np.pi / 2) @ R_HAND_T["right"]),
            },
            "fwd": {
                "left": xr_rot("left", rot_y(np.radians(-25)) @ rot_z(-np.pi / 2) @ R_HAND_T["left"]),
                "right": xr_rot("right", rot_y(np.radians(25)) @ rot_z(np.pi / 2) @ R_HAND_T["right"]),
            },
            "extreme": {s: xr_rot(s, R_HAND_T[s]) for s in SIDES},
        }
        pts = {
            "T": {"left": turn @ [-0.79, 1.40, 0.0], "right": turn @ [0.79, 1.40, 0.0]},
            "T_relaxed": {"left": turn @ [-0.46, 1.48, -0.15], "right": turn @ [0.46, 1.28, -0.15]},
            "fold": {"left": turn @ [-0.19, 1.55, -0.05], "right": turn @ [0.19, 1.55, -0.05]},
            "fold_asym": {"left": turn @ [-0.16, 1.68, -0.03], "right": turn @ [0.16, 1.54, -0.03]},
            "inward_down": {"left": turn @ [-0.10, 1.17, -0.08], "right": turn @ [0.10, 1.17, -0.08]},
            "horiz_chest": {"left": turn @ [-0.10, 1.38, -0.07], "right": turn @ [0.10, 1.38, -0.07]},
            "up": {"left": turn @ [-0.19, 2.00, 0.0], "right": turn @ [0.19, 2.00, 0.0]},
            "fwd": {"left": turn @ [-0.19, 1.40, -0.43], "right": turn @ [0.19, 1.40, -0.43]},
            "close": {"left": turn @ [-0.08, 1.30, -0.25], "right": turn @ [0.08, 1.30, -0.25]},
            "tilted_bad": {"left": turn @ [-0.55, 1.75, 0.0], "right": turn @ [0.55, 1.15, 0.0]},
            "extreme": {"left": turn @ [-2.0, 3.0, -2.0], "right": turn @ [2.0, 3.0, -2.0]},
        }
        return pts, rots

    def feed(pts, rots=None, grip=False, trigger=False, age=0.0, n=300):
        prev = ik.q_cmd.copy()
        grip_map = grip if isinstance(grip, dict) else {s: grip for s in SIDES}
        for _ in range(n):
            for s in SIDES:
                r_xr = None if rots is None else rots[s]
                latest[s] = (pts[s], grip_map[s], time.monotonic() - age, trigger, r_xr)
            q, _ = teleop.step()
            assert np.abs(q - prev).max() <= MAX_STEP + 1e-9, "관절 속도 제한 초과"
            prev = q.copy()
        return q.copy()

    p0, _ = make_poses(0)
    # 1. 보정 전 Grip 차단 + 스팸 없는 안내
    assert np.allclose(feed(p0["T"], grip=True, n=5), q0), "보정 전에 움직임"

    # 2. 비정상 자세 거부 (양손 붙임, 만세, 과도한 높이차, 한 손 누락, NaN)
    for bad_name in ("close", "up", "tilted_bad"):
        ok, reason = teleop.map.calibrate(p0[bad_name]["left"], p0[bad_name]["right"])
        assert not ok and reason, f"{bad_name} 자세가 거부되지 않음"
        print(f"거부 확인 [{bad_name}]: {reason}")
    ok, reason = teleop.map.calibrate(p0["T"]["left"], None)
    assert not ok and "right" in reason, "한 손 누락이 거부되지 않음"
    print(f"거부 확인 [missing_right]: {reason}")
    ok, reason = teleop.map.calibrate([np.nan, 1.4, 0.0], p0["T"]["right"])
    assert not ok, "NaN 좌표가 거부되지 않음"
    assert teleop.map.human is None, "실패 후 보정 상태가 오염됨"

    # 3. 정상 T자, 약간 기울고 앞으로 나온 T자, 비스듬히 선(yaw 회전) T자 보정 성공
    for yaw_deg in (0, 30, 110, -145):
        p, r = make_poses(yaw_deg)
        for key in ("T", "T_relaxed"):
            ok, info = teleop.map.calibrate(p[key]["left"], p[key]["right"], r[key]["left"], r[key]["right"])
            assert ok, f"yaw={yaw_deg}° {key} 보정 실패: {info}"
            print(f"보정 확인 [yaw={yaw_deg:+}° {key}]: {info}")

    # 4. 30° 비스듬히 선 상태에서 트리거 보정 + 안전/6DoF 추종 검증
    p30, r30 = make_poses(30)
    teleop.map.human = None
    feed(p30["T"], r30["T"], n=1)
    feed(p30["T"], r30["T"], trigger=True, n=2)
    assert teleop.map.human is not None, "트리거 보정 실패"
    assert np.allclose(feed(p30["T"], r30["T"], n=50), q0), "Grip 없이 움직임"
    assert np.allclose(feed(p30["T"], r30["T"], grip=True, age=1.0, n=50), q0), "오래된 데이터로 움직임"
    start = ik.hand_pos("left")
    feed(p30["T"], r30["T"], grip=True, n=1)
    assert np.linalg.norm(ik.hand_pos("left") - start) < 0.05, "Grip 순간 손이 튐"

    for name in ("T", "fwd", "up", "T", "fold", "inward_down", "fold", "horiz_chest", "fold_asym", "fold", "T"):
        q = feed(p30[name], r30[name], grip=True, n=300)
        for s in SIDES:
            want = np.clip(teleop.map.target(s, p30[name][s]), *LIMITS[s])
            got = ik.hand_pos(s)
            el = ik.elbow_pos(s)
            err = np.linalg.norm(got - want)
            print(f"{name:11s} {s:5s} 손={got.round(3)} 팔꿈치={el.round(3)} 목표={want.round(3)} 오차={err * 100:.1f}cm")
            assert err < 0.04, f"{name} {s} 목표 오차 과대: {err:.3f}m"
            if name == "fwd":
                assert q[ARM[s]][3] >= 1.25, f"fwd {s} 팔꿈치 미펴짐: elbow={q[ARM[s]][3]:.2f}"
            if name in ("T", "fwd", "up", "fold", "fold_asym"):
                assert el[2] < got[2], f"{name} {s} 팔꿈치 뒤집힘: elbow_z={el[2]:.3f} >= hand_z={got[2]:.3f}"
            if name == "horiz_chest":
                assert el[2] >= 1.03, f"horiz_chest {s} 팔꿈치 높이 부족: {el[2]:.3f}"
                palm_dot = float(np.dot(ik.hand_rot(s)[:, 1], teleop.map.target_rot(s, r30[name][s])[:, 1]))
                assert palm_dot > 0.9, f"horiz_chest {s} 손바닥 방향 불일치: {palm_dot:.2f}"
            if name == "inward_down":
                fdir = (got - el) / np.linalg.norm(got - el)
                want_x = teleop.map.target_rot(s, r30[name][s])[:, 0]
                ang = float(np.degrees(np.arccos(np.clip(np.dot(fdir, want_x), -1, 1))))
                assert ang < 20.0, f"inward_down {s} 전완 회전 추종 부족: {ang:.1f}deg"
        if name in ("fold", "inward_down", "horiz_chest", "T"):
            ql, qr = q[ARM["left"]], q[ARM["right"]]
            sym = max(abs(ql[0] - qr[0]), abs(ql[1] + qr[1]), abs(ql[2] + qr[2]), abs(ql[3] - qr[3]))
            assert sym < 0.05, f"{name} 좌우 비대칭: {sym:.3f}"

    # 5. 한쪽 팔만 Grip으로 전완 수평 및 앞으로 나란히 자세 (반대쪽 팔 정지 유지 확인)
    q_before = ik.q_cmd.copy()
    q_l = feed(p30["horiz_chest"], r30["horiz_chest"], grip={"left": True, "right": False}, n=250)
    assert np.allclose(q_l[ARM["right"]], q_before[ARM["right"]]), "왼팔 Grip 중 오른팔이 움직임"
    assert ik.elbow_pos("left")[2] >= 1.03, "왼팔 단독 전완 수평 팔꿈치 높이 부족"
    q_r = feed(p30["horiz_chest"], r30["horiz_chest"], grip={"left": False, "right": True}, n=250)
    assert np.allclose(q_r[ARM["left"]], q_l[ARM["left"]]), "오른팔 Grip 중 왼팔이 움직임"
    assert ik.elbow_pos("right")[2] >= 1.03, "오른팔 단독 전완 수평 팔꿈치 높이 부족"
    q_fl = feed(p30["fwd"], r30["fwd"], grip={"left": True, "right": False}, n=250)
    assert np.allclose(q_fl[ARM["right"]], q_r[ARM["right"]]), "왼팔 fwd 중 오른팔이 움직임"
    assert q_fl[ARM["left"]][3] >= 1.25, f"왼팔 단독 fwd 팔꿈치 미펴짐: {q_fl[ARM['left']][3]:.2f}"
    q_fr = feed(p30["fwd"], r30["fwd"], grip={"left": False, "right": True}, n=250)
    assert np.allclose(q_fr[ARM["left"]], q_fl[ARM["left"]]), "오른팔 fwd 중 왼팔이 움직임"
    assert q_fr[ARM["right"]][3] >= 1.25, f"오른팔 단독 fwd 팔꿈치 미펴짐: {q_fr[ARM['right']][3]:.2f}"

    # 6. 작업 공간 클램핑 + Grip 해제 정지 + 하체/허리 고정
    q_ext = feed(p30["extreme"], r30["extreme"], grip=True, n=200)
    for s in SIDES:
        pos = ik.hand_pos(s)
        assert (pos >= LIMITS[s][0] - 0.03).all() and (pos <= LIMITS[s][1] + 0.03).all(), f"{s} 작업 공간 이탈: {pos}"
    assert np.allclose(feed(p30["T"], r30["T"], grip=False, n=50), q_ext), "Grip 해제 후 움직임"
    assert np.allclose(q_ext[:20], q0[:20]), "하체/허리가 움직임"
    print("OK")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        certs = Path.home() / "k1_teleop_ws/certs"
        app = Vuer(host="0.0.0.0", port=8012, cert=str(certs / "cert.pem"),
                   key=str(certs / "key.pem"), queries=dict(grid=False),
                   workspace=str(Path(__file__).parent))  # 이 폴더만 공개
        app.add_handler("CONTROLLER_MOVE")(on_move)

        async def session_main(session: VuerSession):
            session.upsert(MotionControllers(stream=True, left=True, right=True, key="mc"), to="bgChildren")
            print("Quest 3 연결됨")
            while True:
                await asyncio.sleep(1)

        import asyncio
        teleop = Teleop(ArmIK())
        atexit.register(teleop.recorder.flush_on_exit)

        def _handle_signal(signum, _frame):
            teleop.recorder.flush_on_exit()
            raise SystemExit(0)

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, _handle_signal)

        threading.Thread(target=control_loop, args=(teleop,), daemon=True).start()
        try:
            app.spawn(start=True)(session_main)
        finally:
            teleop.recorder.flush_on_exit()
