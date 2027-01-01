"""온보드 D436 RGB+Depth로 큐브·초록 구역의 3D 좌표를 찾고, 실측 자세 위에서 50 Hz SE(3) 역기구학으로 큐브를 밀어 넣는다 (순수 NumPy).
  CPU 점검: python3 src/desk_push.py --self-check
바닥 좌표계는 desk_gaze.py와 같다: 원점 = 양발 발목 중앙 접지면, +x 전방, +y 왼쪽, +z 위.
"""
import json, math, signal, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import desk_gaze as D

KO, BORDER = {"red": "빨간", "blue": "파란"}, {"green": (0, 255, 0), "red": (255, 0, 0), "blue": (80, 200, 255)}  # 작업 지시 Stage 3-C 2.1 진단 십자선 색
AREA_X, AREA_Y = (0.28, 0.75), 0.36  # [m] 작업 테이블 영역 (작업 지시 Stage 3-C 2.1)
BLOCK = 0.06  # [m] 큐브 한 변 (k1_vla_env.py BLOCK)
PROTRUDE_M, CLUSTER_M, FRONT_BIAS_M = (0.015, 0.14), 0.08, 0.012  # [m] 상판 위 돌출 높이, 군집 반경, 전면 가시면 → 중심 보정 (작업 지시 2.1)
MIN_GREEN, MIN_DEPTH_PTS, MIN_COLOR_PX = 20, 8, 12  # 초록 평면점·돌출 깊이점·컬러 화소 하한 (작업 지시 2.1)
PUSH_X_RANGE, PUSH_Y_MAX = (0.33, 0.57), 0.28  # [m] bow≈53° 팔 도달 검증 범위 (작업 지시 2.1, real_desk_gaze 최대 손바닥 0.594 m 대비 여유)
GOAL_DONE_M, PATH_CLEAR_M = 0.05, 0.055  # [m] 이미 목표 안 판정, 밀기 경로와 다른 큐브 최소 거리 (작업 지시 2.1)
CONTACT_LOCAL = lambda s: np.array([0.195, -0.0433 * s, -0.028])  # [m] k1.urdf 고무손 충돌 STL 실측: x 중앙부, 안쪽 손바닥 y=∓0.0433, 최하단 -0.0439보다 1.59 cm 위
HAND_BOTTOM_Z, HAND_PROBE_X = -0.044, (0.24, 0.13)  # [m] 고무손 충돌 STL 최하단 로컬 z, 하한 검사 x (작업 지시 2.2)
Z_PUSH_ABOVE = 0.025  # [m] 접촉점 목표 높이: 5자유도 팔에 손목 pitch가 없어 자세-높이가 결합되는 것 보정 (MuJoCo+v1 24배치 24/24, 조정자 승인 2026-12-31)
MIN_TABLE_CLEAR_M = 0.012  # [m] 매 스텝 FK 안전 하한: 고무손 최하단이 이보다 낮으면 목표 z를 올려 다시 푼다 (작업 지시 2.2)
W_ROT = np.array([0.35, 0.15, 0.03])  # roll 수평(√HAND_LEVEL_COST), pitch 완화(0.35면 접촉점이 2.9 cm 떠서 큐브를 스침), yaw 자유도 (조정자 승인 2026-12-31)
W_POST = 0.02  # 자세 항 비중 (작업 지시 2.2)
ARM_RATE_AIR = 1.50  # [rad/s] safety_levels.yaml L3 v_max = 1.50 rad/s, 공중 구간(들기·접근·상승·복귀) 속도 상한, 조정자 24/24 MuJoCo 검증 및 사용자 승인 2026-12-31
ARM_RATE_PUSH = 0.65  # [rad/s] 탁자 근접 구간(WP2 하강·WP3 수평 밀기) 속도 상한: 팔 PD 시정수 kd/kp=10/40=0.25 s로 0.85 이상에서 탁자 스침, 0.65에서 24/24 무충돌, 조정자 검증 2026-12-31
IK_ITERS = 5  # warm-start 5회: 8회 대비 Jetson ARM CPU 부하 절감, 24/24 MuJoCo 검증 2026-12-31
IK_DAMPING = 0.3  # 감쇠 λ는 작업 지시에 없음: 24배치 MuJoCo 비교에서 0.1 이하는 해가 튀어 탁자 충돌, 0.3에서 0건
PUSH_DT, SETTLE_S = 0.02, 1.0  # [s] 50 Hz 밀기 주기, HOLD_DESK 수렴 뒤 자동 스캔 대기 (작업 지시 2.2·3)


def decode_rgb(encoding, width, height, step, data):  # rgb8·bgr8 → (H, W, 3) uint8 RGB. 형식 이상은 None
    if encoding not in ("rgb8", "bgr8") or width <= 0 or height <= 0 or step < width * 3 or len(data) < height * step: return None
    rgb = np.frombuffer(data, np.uint8)[:height * step].reshape(height, step)[:, :width * 3].reshape(height, width, 3)
    return (rgb[..., ::-1] if encoding == "bgr8" else rgb).copy()


def color_masks(rgb):  # HSV 색 분할 (작업 지시 2.1): 흰 책상·회색 그림자·검은 조종기는 채도·명도 하한으로 배제
    r, g, b = (rgb[..., i].astype(np.float32) / 255 for i in range(3))
    v = np.maximum(np.maximum(r, g), b); c = v - np.minimum(np.minimum(r, g), b); safe = np.where(c > 0, c, 1)
    h = 60 * np.where(v == r, ((g - b) / safe) % 6, np.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)); s = c / np.where(v > 0, v, 1)
    return dict(green=(h >= 72) & (h <= 168) & (s >= 0.28) & (v >= 0.18), red=((h <= 22) | (h >= 338)) & (s >= 0.38) & (v >= 0.20),
                blue=(h >= 190) & (h <= 260) & (s >= 0.38) & (v >= 0.20))


def in_area(p): return (p[:, 0] >= AREA_X[0]) & (p[:, 0] <= AREA_X[1]) & (np.abs(p[:, 1]) <= AREA_Y)


def cluster(p):  # 중앙값 주변 ±8 cm 인라이어
    return p[(np.abs(p[:, :2] - np.median(p[:, :2], axis=0)) <= CLUSTER_M).all(1)]


def detect_objects(rgb, depth_mm, z_desk, p_cam, r_cam, color_intr, depth_intr):
    """green=(x, y)|None, red·blue=(x, y, 윗면 z)|None. 컬러는 화소 비율로 깊이에 대응시킨다."""
    step, found = D.COLOR_STRIDE, {}
    masks = color_masks(rgb[step // 2::step, step // 2::step])

    def rays(u, v, intr):
        fx, fy, cx, cy = intr[:4]; return np.stack([np.ones(len(u)), -(u - cx) / fx, -(v - cy) / fy], -1) @ r_cam.T

    def on_plane(u, v, z):  # 광선과 수평면 z의 교차점 (작업 영역 안)
        ray = rays(u, v, color_intr); ray = ray[ray[:, 2] < -1e-3]; p = p_cam + ((z - p_cam[2]) / ray[:, 2])[:, None] * ray
        return p[in_area(p)]

    for name, mask in masks.items():
        rows, cols = np.nonzero(mask); u, v = step // 2 + step * cols, step // 2 + step * rows; found[name] = None
        if name == "green":  # 평면 테이프: 깊이 구멍·반사와 무관하게 상판 평면 교차
            p = on_plane(u, v, z_desk)
            if len(p) >= MIN_GREEN: found[name] = [float(x) for x in np.median(p[:, :2], axis=0)]
            continue
        du, dv = u * depth_mm.shape[1] // rgb.shape[1], v * depth_mm.shape[0] // rgb.shape[0]; d = depth_mm[dv, du] * 1e-3
        p = p_cam + d[:, None] * rays(du, dv, depth_intr); height = p[:, 2] - z_desk
        p = p[(d >= D.DEPTH_RANGE_M[0]) & (d <= D.DEPTH_RANGE_M[1]) & in_area(p) & (height >= PROTRUDE_M[0]) & (height <= PROTRUDE_M[1])]
        if len(near := cluster(p) if len(p) else p) >= MIN_DEPTH_PTS:  # 1순위: 돌출 점군
            found[name] = [float(np.median(near[:, 0])) + FRONT_BIAS_M, float(np.median(near[:, 1])), float(np.percentile(near[:, 2], 85))]
        elif len(u) >= MIN_COLOR_PX:  # 2순위: 큐브 반높이 평면과 광선 교차
            p = on_plane(u, v, z_desk + BLOCK / 2)
            if len(near := cluster(p) if len(p) else p): found[name] = [float(np.median(near[:, 0])), float(np.median(near[:, 1])), z_desk + BLOCK]
    return found


def write_push_png(path, rgb, found, z_desk, p_cam, r_cam, color_intr):  # 320×180 축소 영상 + 검출 중심 십자선
    fx, fy, cx, cy = color_intr[:4]; step = D.COLOR_STRIDE; img = rgb[step // 2::step, step // 2::step].copy()
    for name, border in BORDER.items():
        if not found.get(name): continue
        c = (np.array([*found[name][:2], z_desk if name == "green" else z_desk + BLOCK / 2]) - p_cam) @ r_cam
        if c[0] <= 0: continue
        u, v = int((cx - fx * c[1] / c[0]) / step), int((cy - fy * c[2] / c[0]) / step)
        for half, color in ((1, border), (0, (255, 255, 255))):  # 색 테두리 위에 흰 중심선
            img[max(v - half, 0):max(v + half + 1, 0), max(u - 6, 0):max(u + 7, 0)] = color
            img[max(v - 6, 0):max(v + 7, 0), max(u - half, 0):max(u + half + 1, 0)] = color
    D.write_png(path, img)


def scan_scene(kin, rgb, depth_mm, depth_info, color_info, pose, max_bow_rad, log_dir):
    """카메라 프로세스의 1회 스캔: 상판 높이 → 색 물체 3D → 진단 PNG. 회신 dict를 돌려준다."""
    p_cam, r_cam, arm_pts = D.cam_pose_ground(kin, pose["q"], pose["grav"])
    d_intr = D.intrinsics_of(depth_mm.shape[1], depth_mm.shape[0], depth_info)
    c_intr = D.intrinsics_of(rgb.shape[1], rgb.shape[0], color_info, (D.COLOR_FOV_X, D.COLOR_FOV_Y))
    desk = D.detect_desk(depth_mm, d_intr, p_cam, r_cam, arm_pts, max_bow_rad, pose["x_edge"])
    z = desk and desk["z_m"]
    found = detect_objects(rgb, depth_mm, z, p_cam, r_cam, c_intr, d_intr) if desk else dict(green=None, red=None, blue=None)
    out = dict(error=None if desk else "테이블 상판 미감지", z_desk=z, png=None, **found)
    path = Path(log_dir) / f"push_scan_{time.strftime('%Y%m%d_%H%M%S')}.png"
    try:
        path.parent.mkdir(parents=True, exist_ok=True); write_push_png(path, rgb, found, z, p_cam, r_cam, c_intr); out["png"] = str(path)
    except OSError as ex: print(f"[경고] 스캔 영상 저장 실패: {ex!r}", file=sys.stderr)
    return out


def validate_push(scan, color):  # (실행 가능, 한글 사유). 거부면 팔을 움직이지 않는다
    if scan.get("error"): return False, f"[거부] {scan['error']}"
    cube, goal, other = scan[color], scan["green"], scan["blue" if color == "red" else "red"]
    items = ((f"{KO[color]} 큐브", cube), ("초록 구역", goal))
    for name, p in items:
        if not p: return False, f"[거부] {name} 미검출"
    for name, p in items:
        if not PUSH_X_RANGE[0] <= p[0] <= PUSH_X_RANGE[1]: return False, f"[거부] {name} 거리 초과: x={p[0]:.2f}m (가능 범위 {PUSH_X_RANGE[0]}~{PUSH_X_RANGE[1]}m)"
        if abs(p[1]) > PUSH_Y_MAX: return False, f"[거부] {name} 좌우 초과: y={p[1]:+.2f}m (가능 범위 ±{PUSH_Y_MAX}m)"
    a, b = np.array(cube[:2]), np.array(goal[:2])
    if np.abs(a - b).max() <= GOAL_DONE_M: return False, "[완료] 이미 초록 구역 안"
    if other:
        o, u = np.array(other[:2]), b - a
        if np.linalg.norm(o - a - np.clip((o - a) @ u / (u @ u), 0, 1) * u) < PATH_CLEAR_M: return False, "[거부] 경로에 다른 색 큐브 간섭"
    return True, "가능"


def describe(scan):  # 사람이 읽는 스캔 결과
    xy = lambda p: f"x={p[0]:.3f} y={p[1]:+.3f}" if p else "미검출"
    lines = [f"[스캔] z_desk={scan['z_desk'] if scan['z_desk'] is None else round(scan['z_desk'], 3)} m, 초록 구역 {xy(scan['green'])}"]
    lines += [f"[스캔] {KO[c]} 큐브 {xy(scan[c])} → {validate_push(scan, c)[1]}" for c in KO]
    return "\n".join(lines + [f"[스캔] 진단 영상 {scan['png'] or '저장 안 됨'}" + (f" ({scan['error']})" if scan.get("error") else "")])


def rodrigues(axis, angle):  # I + sin·K + (1-cos)·K²의 3×3 원소식 (axis는 URDF 단위 벡터)
    (x, y, z), c, s = axis, math.cos(angle), math.sin(angle); v = 1 - c
    return np.array([[c + x * x * v, x * y * v - z * s, x * z * v + y * s], [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
                     [z * x * v - y * s, z * y * v + x * s, c + z * z * v]])


def arm_chain(kin, side):  # (어깨 pitch 부모 링크, 고무손까지의 관절 목록)
    by_child = {j[2]: j for j in kin.joints}; link, chain = f"{side}_wrist_roll_rubber_hand", []
    while True:
        chain.append(by_child[link]); link = chain[-1][1]
        if chain[-1][0] == f"{side}_shoulder_pitch_joint": return link, chain[::-1]


def hand_pose(base, chain, angles):  # 고무손 자세 (r, p)와 가동 관절 축·기준점
    (r, p), axes, anchors = base, [], []
    for _, _, _, xyz, rpy, axis in chain:
        p, r = p + r @ xyz, r @ rpy
        if axis is not None: axes.append(r @ axis); anchors.append(p); r = r @ rodrigues(axis, angles[len(axes) - 1])
    return r, p, np.array(axes), np.array(anchors)


def lite_kin(kin):  # kin별 캐시: 발목·어깨 부모의 조상 관절만 도는 FK(전체 링크·CoM 합 생략)와 양팔 사슬. D.ground_frames에 kin 대신 넘긴다
    if (lite := getattr(kin, "_push_lite", None)) is None:
        by_child, chains, need = {j[2]: j for j in kin.joints}, {s: arm_chain(kin, s) for s in ("left", "right")}, set()
        for link in [f"{s}_ankle_roll_link" for s in chains] + [root for root, _ in chains.values()]:
            while link in by_child: need.add(link); link = by_child[link][1]
        joints = [(j, None if j[5] is None else kin.names.index(j[0])) for j in kin.joints if j[2] in need]  # kin.joints는 부모가 먼저

        def fk(q, base):
            frames = {kin.root: (base, np.zeros(3))}
            for (_, parent, child, xyz, rpy, axis), i in joints:
                r, p = frames[parent]; r_child = r @ rpy
                frames[child] = (r_child if axis is None else r_child @ rodrigues(axis, q[i]), p + r @ xyz)
            return (frames,)

        lite = kin._push_lite = NS(fk=fk, chains=chains)
    return lite


def ik_step_5dof(kin, q, grav, side, target, r_des, seed, posture, z_floor):
    """실측 (q, grav)의 몸통 위에서 한 팔 5관절을 감쇠 최소제곱으로 푼다. target·z_floor는 바닥 좌표."""
    lite = lite_kin(kin); frames, origin = D.ground_frames(lite, q, grav)
    root, chain = lite.chains[side]; s = 1.0 if side == "left" else -1.0; idx = kin.arm[:5] if s > 0 else kin.arm[5:]
    local, tgt, floor, lo, hi = CONTACT_LOCAL(s), np.asarray(target, float) + origin, z_floor + origin[2], kin.lo[idx], kin.hi[idx]
    jac, err, diag, wp2 = np.empty((6, 5)), np.empty(6), np.diag_indices(5), W_POST ** 2  # 자세 항은 정규방정식 대각에 직접 더한다
    for _ in range(3):  # 손 최저점이 하한 아래면 목표 z를 올려 다시 푼다
        a = np.array(seed, float)
        for _ in range(IK_ITERS):
            r, p, axes, anchors = hand_pose(frames[root], chain, a); point = p + r @ local
            (ax, ay, az), (dx, dy, dz), m = axes.T, (point - anchors).T, r_des @ r.T
            jac[0], jac[1], jac[2], jac[3:] = ay * dz - az * dy, az * dx - ax * dz, ax * dy - ay * dx, W_ROT[:, None] * axes.T  # 위치 행 = 축 × 지렛대
            err[:3], err[3:] = tgt - point, 0.5 * W_ROT * (m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1])
            h = jac.T @ jac; h[diag] += IK_DAMPING ** 2 + wp2
            a = np.clip(a + np.linalg.solve(h, jac.T @ err + wp2 * (posture - a)), lo, hi)
        r, p = hand_pose(frames[root], chain, a)[:2]
        low = min((p + r @ [x, 0, HAND_BOTTOM_Z])[2] for x in HAND_PROBE_X)
        if low >= floor - 1e-4: break
        tgt[2] += floor - low
    return a


class PushController:  # PUSH_LIFT → PUSH_MOVE → PUSH_RETURN. step()을 50 Hz로 부르면 팔 10관절 명령을 돌려준다
    def __init__(self, kin, cube_xy, green_xy, z_desk, bow_meas):
        c, g = np.array(cube_xy[:2]), np.array(green_xy[:2]); self.kin, self.side = kin, "left" if c[1] >= g[1] else "right"
        s = self.s = 1.0 if self.side == "left" else -1.0; self.part = slice(0, 5) if s > 0 else slice(5, 10); idx = kin.arm[self.part]
        self.arm, self.ready5 = kin.ready[kin.arm].copy(), kin.ready[idx].copy()
        lift = self.lift = self.ready5.copy()  # 팔꿈치는 ready(+0.96 rad) 유지: 안쪽 스윕 지렛대
        lift[0], lift[1] = np.clip([lift[0] - bow_meas - 0.25, s * 1.45], kin.lo[idx][:2], kin.hi[idx][:2])
        self.r_des, self.z_desk, self.target, self.t = rodrigues((0, 0, 1), -s * math.radians(10)) @ D.rot_y(-math.radians(4)), z_desk, None, 0.0
        u, z = (g - c) / max(np.linalg.norm(g - c), 1e-4), z_desk + Z_PUSH_ABOVE
        pre = np.array([*(c - u * 0.085), z]); end = np.array([g[0] + 0.018 + u[0] * 0.028, g[1] + u[1] * 0.028, z])
        hover = np.array([max(0.30, min(c[0], g[0]) - 0.10), pre[1] + s * 0.04, z_desk + 0.22])
        air, near = ARM_RATE_AIR, ARM_RATE_PUSH  # (목표, 시간 [s], 관절 속도 상한). 시간은 L3 표준 고속화 작업 지시 2.1 (24/24 MuJoCo 검증 2026-12-31)
        path = ((hover, 0.46, air), (pre + [0, 0, 0.12], 0.34, air), (pre, 0.64, near), (end, 1.30, near), (end + [0, s * 0.07, 0.14], 0.34, air), (hover, 0.38, air))
        self.queue = [("PUSH_LIFT", "joint", lift, 0.0, air), *(("PUSH_MOVE", "cart", *point) for point in path),
                      ("PUSH_RETURN", "joint", lift, 0.53, air), ("PUSH_RETURN", "joint", self.ready5, 1.05, air)]

    stage = property(lambda self: self.queue[0][0] if self.queue else None)

    def contact(self, q, grav):  # 현재 팔 명령의 접촉점 (바닥 좌표)
        lite = lite_kin(self.kin); frames, origin = D.ground_frames(lite, q, grav); root, chain = lite.chains[self.side]
        r, p = hand_pose(frames[root], chain, self.arm[self.part])[:2]; return p + r @ CONTACT_LOCAL(self.s) - origin

    def abort(self, q, grav):  # 직립 요청: 위로 든 뒤 lift → ready. 들기 중이면 왔던 관절 경로로 되돌아간다
        stage, home = self.stage, ("PUSH_RETURN", "joint", self.ready5, 1.05, ARM_RATE_AIR)
        if stage == "PUSH_LIFT": self.queue, self.t = [home], 0.0
        elif stage == "PUSH_MOVE":
            up = self.contact(q, grav) + [0, self.s * 0.04, 0.14]
            self.queue, self.t, self.target = [("PUSH_RETURN", "cart", up, 0.34, ARM_RATE_AIR), ("PUSH_RETURN", "joint", self.lift, 0.53, ARM_RATE_AIR), home], 0.0, None

    def step(self, q, grav):
        if not self.queue: return self.arm
        _, kind, goal, duration, vmax = self.queue[0]; now = self.arm[self.part].copy()
        if self.t == 0.0: self.start = now if kind == "joint" else self.contact(q, grav) if self.target is None else self.target
        if kind == "joint": duration = max(duration, float(np.abs(goal - self.start).max()) / vmax, PUSH_DT)
        frac, dt = min(1.0, (self.t + PUSH_DT) / duration), PUSH_DT
        if kind == "joint": self.arm[self.part] = self.start + (goal - self.start) * frac
        else:
            self.target = self.start + (goal - self.start) * frac
            move = ik_step_5dof(self.kin, q, grav, self.side, self.target, self.r_des, now, self.lift, self.z_desk + MIN_TABLE_CLEAR_M) - now
            k = min(1.0, vmax * PUSH_DT / max(float(np.abs(move).max()), 1e-9))  # 속도 한계에 걸리면 관절 방향을 지키고 경로 시계를 늦춘다 (조정자 승인 2026-12-31)
            self.arm[self.part], dt = now + move * k, PUSH_DT * k
        self.t += dt
        if self.t >= duration - 1e-9: self.queue.pop(0); self.t = 0.0
        return self.arm


def scan_msg(desk, q, grav, what, number):  # 카메라 프로세스에 보내는 스캔 요청 (자세 포함)
    return dict(q=np.round(q, 5).tolist(), grav=np.round(grav, 5).tolist(), x_edge=round(desk.x_edge, 4), epoch=desk.epoch, save=None, scan=what, scan_id=number)


class PushSession:  # HOLD_DESK의 스캔·밀기 진행. tick()은 100 Hz 제어 루프에서 매번 부른다
    def __init__(self, kin, say, auto=None):  # auto = 실기에서 수렴 뒤 1회 실행할 "red"|"blue"|"all"
        self.kin, self.say, self.auto = kin, say, auto
        self.scan, self.push, self.stand, self.since, self.number, self.q, self.grav = None, None, False, None, 0, None, None

    def request(self, what):
        if self.scan or self.push: return self.say("[거부] 이미 스캔·밀기 중입니다")
        self.number += 1; self.scan = [self.number, what, None]; self.say(f"[스캔] 요청 ({'좌표만' if what == 'all' else KO[what] + ' 큐브 밀기'})")

    def command(self, line, machine):  # 터미널 입력 중 밀기 관련만 처리하고 True
        word = line.removeprefix("push ").strip()
        if line == "scan" or word in KO:
            if machine.desk and machine.phase == "HOLD_DESK": self.request("all" if line == "scan" else word)
            else: self.say("[거부] scan·push는 --auto-desk 의 HOLD_DESK에서만 됩니다")
            return True
        if not self.push:
            if self.scan: self.scan = None; self.say("[스캔] 취소")
            return False
        if line in ("0", "stand"): self.stand = True; self.push.abort(self.q, self.grav); self.say("[밀기] 중단: 팔을 먼저 회수한 뒤 직립 복귀")
        else: self.say("[거부] 밀기 중에는 0 또는 stand만 받습니다")
        return True

    def tick(self, machine, link, now, q, grav):
        self.q, self.grav, holding = q, grav, machine.phase == "HOLD_DESK"
        if self.auto:
            settled = holding and abs(math.atan2(grav[0], -grav[2]) - machine.bow_cmd) <= D.CONVERGED_RAD and abs(machine.goal - machine.bow_cmd) <= 1e-6
            self.since = (now if self.since is None else self.since) if settled else None
            if self.since is not None and now - self.since >= SETTLE_S: what, self.auto = self.auto, None; self.request(what)
        if self.scan:
            number, what, sent = self.scan
            if not holding: self.scan = None; self.say("[스캔] 취소: HOLD_DESK를 벗어남")
            elif sent is None:
                if link.send(scan_msg(machine.desk, q, grav, what, number)): self.scan[2] = now
            elif link.scan and link.scan["id"] == number: self.scan = None; self.start(machine, link.scan, what, grav)
            elif now - sent > D.SCAN_TIMEOUT_S + 1.0: self.scan = None; self.say("[거부] 스캔 응답 없음 (카메라 프로세스 확인)")
        if not self.push: return
        machine.goal = machine.bow_cmd  # 밀기 중 숙임각 잠금
        if machine.ctrl.since < PUSH_DT - 1e-9: machine.arm = self.push.step(q, grav)  # 직후 machine.step()이 RL 추론을 하지 않는 틱에만 IK (50 Hz 교차)
        if self.push.stage is None:
            self.push, machine.arm, machine.desk.lost_from = None, self.kin.ready[self.kin.arm], None
            self.say("[밀기] 팔 ready 복귀 완료")
            if self.stand: self.stand, machine.goal, machine.phase, machine.t = False, 0.0, "BOW_UP", 0.0

    def start(self, machine, scan, what, grav):
        self.say(describe(scan))
        if what == "all": return
        ok, why = validate_push(scan, what)
        if not ok: return self.say(why)
        self.push = PushController(self.kin, scan[what], scan["green"], scan["z_desk"], math.atan2(grav[0], -grav[2]))
        self.say(f"[밀기] {KO[what]} 큐브 → 초록 구역, {'왼' if self.push.side == 'left' else '오른'}팔")


def dryrun_scan(io, desk, say):  # 드라이런: 모터 명령 없이 'all' 스캔 1회
    s, cam = io.sensors, io.sensors.cam
    msg, sent, end = scan_msg(desk, s.js[1], s.imu[2], "all", -1), False, io.now() + D.SCAN_TIMEOUT_S + 1.0
    while not (cam.scan and cam.scan["id"] == -1) and io.now() < end: sent = sent or cam.send(msg); io.sleep(0.01)
    say(describe(cam.scan) if cam.scan and cam.scan["id"] == -1 else "[드라이런] 스캔 응답 없음")


def env_scene(env):  # 점검용: MuJoCo 진실 기하 → 합성 RGB·깊이 상자와 색 (검출에는 영상만 들어간다)
    shift = np.array([env.ankle_x, 0.0, 0.0])
    return [((env.d.geom(n).xpos - shift, env.m.geom(n).size.copy(), env.d.geom(n).xmat.reshape(3, 3).copy()), D.SYNTH_RGB[c])
            for n, c in (("green_zone", "green"), ("table", "desk"), ("red_block", "red"), ("blue_block", "blue"))]


def push_check(attempt, B, tmp, end=55.0):  # 점검 9: MuJoCo 물리 + v1 RL + 합성 RGB·깊이 → 인식 → 밀기 → 팔 복귀 폐루프, 밀기 중 stand 중단 2건
    cases = ((0.66, "red", "left"), (0.66, "blue", "right"), (0.71, "red", "right"), (0.71, "blue", "left"), (0.78, "red", "left"), (0.78, "blue", "right"))
    aborts = (("PUSH_LIFT", 9, 0.71, "red", "left"), ("PUSH_MOVE", 5, 0.71, "blue", "right"))  # (중단 시점의 단계, 남은 구간 수: 5 = 수평 밀기)
    failed, tick = [], PushSession.tick
    for k, (stop, left, z, color, side) in enumerate([(None, 0, *case) for case in cases] + list(aborts)):
        (env := B.V.K1VLAEnv("push")).reset(z, (color == "red") == (side == "left"), np.random.default_rng(k if stop is None else 2))

        def hooked(session, machine, *rest, stop=stop, left=left):  # 터미널 입력 대신 지정 구간에서 stand를 넣는다
            tick(session, machine, *rest)
            push = session.push
            if stop and push and not session.stand and push.stage == stop and len(push.queue) == left and push.t > (0.5 if left == 5 else 0.3): session.command("stand", machine)

        inject = lambda io, t: signal.raise_signal(signal.SIGINT) if abs(t - end) < 0.005 else None
        PushSession.tick = hooked
        try: result, io = attempt(["--auto-desk", "--push", color, "--log-dir", str(tmp / f"push{k}")], inject, env=env, desk=env_scene)
        finally: PushSession.tick = tick
        assert not isinstance(result, str), result
        rows = [json.loads(line) for line in Path(result.log).read_text().splitlines()]
        arm = float(np.abs(np.array(rows[-1]["q"])[io.kin.arm] - io.kin.ready[io.kin.arm]).max()); xy = env.d.body(f"{color}_block").xpos[:2]
        other = "blue" if color == "red" else "red"; stages = {r.get("push") for r in rows}; busy = [r["t"] for r in rows if r.get("push")]
        safe = env.reason is None and result.why is None and other not in env.robot_touched and arm < 0.05 and not rows[-1].get("push")
        if stop: ok = safe and result.phase == "HOLD_STAND" and abs(rows[-1]["bow_cmd"]) < 1e-9 and "PUSH_RETURN" in stages and (stop == "PUSH_MOVE") == ("PUSH_MOVE" in stages)
        else: ok = safe and env.in_goal(color) and result.phase == "HOLD_DESK" and {"PUSH_LIFT", "PUSH_MOVE", "PUSH_RETURN"} <= stages
        print(f"[점검 9] z={z:.2f} {KO[color]} {side}{f' {stop} 중 stand' if stop else ''}: {'성공' if ok else '실패'} (큐브 x={xy[0]:.3f} y={xy[1]:+.3f}, "
              f"사유 {env.reason or result.why or '없음'}, 타색 접촉 {'있음' if other in env.robot_touched else '없음'}, 소요 {busy[-1] - busy[0] if busy else 0:.2f} s, 팔 오차 {arm:.3f} rad, 끝 {result.phase})", flush=True)
        if not ok: failed.append((z, color, side, stop))
    assert not failed, f"밀기 실패 {len(failed)}/{len(cases) + len(aborts)}: {failed}"


def self_check():
    from real_k1_bow import FILES, Kin, find_official
    kin = Kin(*(find_official(key) for key in FILES)); bow = math.radians(50)
    q, grav = D.balanced_q(kin, bow), np.array([math.sin(bow), 0, -math.cos(bow)])
    p_cam, r_cam, _ = D.cam_pose_ground(kin, q, grav); z = 0.72

    def scene(red=(0.45, 0.14), blue=(0.42, -0.13), goal=(0.45, 0.0)):
        cube = lambda xy, c: ((np.array([*xy, z + BLOCK / 2]), np.full(3, BLOCK / 2), None), D.SYNTH_RGB[c])
        tape = ((np.array([*goal, z + 0.0005]), np.array([0.06, 0.06, 0.0005]), None), D.SYNTH_RGB["green"])
        return [tape, ((np.array([0.55, 0.0, z - 0.015]), np.array([0.21, 0.40, 0.015]), None), D.SYNTH_RGB["desk"]), cube(red, "red"), cube(blue, "blue")]

    pose, spent = dict(q=q, grav=grav, x_edge=D.TABLE_NEAR_M), []
    with tempfile.TemporaryDirectory() as name:
        def scan(items, encoding="rgb8", hole=False):
            rgb, depth = D.synth_rgb(p_cam, r_cam, items), D.synth_depth(p_cam, r_cam, [box for box, _ in items])
            if hole:  # 큐브 자리의 깊이를 지워 2순위(광선-평면) 경로를 지난다
                flat = D.synth_depth(p_cam, r_cam, [box for box, _ in items[:2]]); depth = np.where(depth != flat, 0, depth).astype(np.uint16)
            raw = rgb[..., ::-1] if encoding == "bgr8" else rgb
            data = b"".join(row.tobytes() + b"\xee" * 5 for row in raw)  # step 패딩
            decoded = decode_rgb(encoding, D.COLOR_W, D.COLOR_H, 3 * D.COLOR_W + 5, data)
            assert np.array_equal(decoded, rgb) and decode_rgb(encoding, D.COLOR_W, D.COLOR_H, 3 * D.COLOR_W - 1, data) is None
            return scan_scene(kin, decoded, depth, None, None, pose, math.radians(D.BOW_MAX_DEG), name)

        errors = {}
        for label, kwargs in (("rgb8", {}), ("bgr8", dict(encoding="bgr8")), ("깊이 구멍", dict(hole=True))):
            out = scan(scene(), **kwargs)
            errors[label] = max(math.dist(out[c][:2], t) for c, t in (("green", (0.45, 0.0)), ("red", (0.45, 0.14)), ("blue", (0.42, -0.13))))
            assert errors[label] < 0.015 and abs(out["z_desk"] - z) < 0.01 and Path(out["png"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", (label, errors[label], out)
        assert validate_push(out, "red")[0] and validate_push(out, "blue")[0], describe(out)
        for want, items, color in (("거리 초과", scene(red=(0.70, 0.14)), "red"), ("다른 색 큐브 간섭", scene(red=(0.45, 0.16), blue=(0.45, 0.08)), "red"),
                                   ("이미 초록 구역 안", scene(red=(0.46, 0.02)), "red")):
            ok, why = validate_push(scan(items), color); assert not ok and want in why, (want, why)
        assert validate_push(dict(out, green=None), "red") == (False, "[거부] 초록 구역 미검출")
    push = PushController(kin, (0.45, 0.14), (0.45, 0.0), z, bow); goal = np.array([0.45, 0.085, z + Z_PUSH_ABOVE])
    for _ in range(100):
        start = time.perf_counter(); sol = ik_step_5dof(kin, q, grav, "left", goal, push.r_des, push.lift, push.lift, z + MIN_TABLE_CLEAR_M); spent.append(time.perf_counter() - start)
    push.arm[push.part] = sol
    reach, ms = float(np.linalg.norm(push.contact(q, grav) - goal)), float(np.median(spent) * 1e3)
    assert ms < 1.0 and reach < 0.05, (ms, reach)
    full, part = D.ground_frames(kin, q, grav)[0], D.ground_frames(lite_kin(kin), q, grav)[0]
    assert len(part) < len(full) and all(np.abs(full[n][i] - part[n][i]).max() < 1e-12 for n in part for i in (0, 1))

    def ref8(seed, tgt):  # 대조 기준: 경량화 전 식 그대로 (전체 FK, vstack 최소제곱 8회)
        frames, origin = D.ground_frames(kin, q, grav); root, chain = arm_chain(kin, "left"); a, idx = seed.copy(), kin.arm[:5]
        for _ in range(8):
            r, p, axes, anchors = hand_pose(frames[root], chain, a); point = p + r @ CONTACT_LOCAL(1.0)
            jac = np.vstack([np.cross(axes, point - anchors).T, W_ROT[:, None] * axes.T, W_POST * np.eye(5)])
            err = np.concatenate([tgt + origin - point, W_ROT * 0.5 * np.cross(r.T, push.r_des.T).sum(0), W_POST * (push.lift - a)])
            a = np.clip(a + np.linalg.solve(jac.T @ jac + IK_DAMPING ** 2 * np.eye(5), jac.T @ err), kin.lo[idx], kin.hi[idx])
        return a

    a, gap = ref8(ref8(sol, goal), goal), 0.0
    for n in range(1, 21):  # 밀기 경로처럼 50 Hz마다 5 mm씩 움직이는 목표를 직전 해에서 이어 푼다
        tgt = goal + [0, -0.005 * n, 0]; new = ik_step_5dof(kin, q, grav, "left", tgt, push.r_des, a, push.lift, 0.0)
        gap, a = max(gap, float(np.abs(new - ref8(a, tgt)).max())), new
    assert gap < 0.01, gap
    print(f"[desk_push 점검] 통과: 3D 오차 " + ", ".join(f"{k} {v * 100:.1f} cm" for k, v in errors.items()) + f", 거부·완료 사유 4종, PNG, IK 1스텝 {ms:.2f} ms (목표 오차 {reach * 100:.1f} cm), 전체 FK 8회 해와 최대 차 {gap:.4f} rad")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-check"]: self_check()
    else: raise SystemExit("사용법: python3 desk_push.py --self-check")
