"""K1 Phase 2 상자 들기 상수·손바닥 기구학·참조 상자/손 궤적·PPO 설정 (순수 PyTorch/NumPy/URDF, isaaclab 비의존)."""

import math

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import k1_cam_cfg as K
import k1_nav_cfg as N
import k1_squat_cfg as S
import k1_vision_detect as V
import k1_walk_cfg as W

# 환경 수·합격 대수·학습 반복 (소유자 확정, 2026-12-26)
LIFT_NUM_ENVS, EVAL_NUM_ENVS, EVAL_PASS_ENVS = N.NAV_NUM_ENVS, 1000, 950  # 학습 2,048대, 정식 평가 1,000대 중 950대 합격
LIFT_MAX_ITERATIONS = 1500  # PPO 기본 반복 수
TRAIN_MASS_RANGE_KG = (0.2, 1.0)  # KIT(arXiv:2612.37691) 0.2~1.0 kg, HOI2ROI(arXiv:2612.26246) 0.3~0.75 kg, K1에서 미검증
EVAL_MASS_KG = 1.0  # KIT 상한 1.0 kg, Playing to Their Strengths(arXiv:2612.22832) 1.0 kg, K1에서 미검증
TRAIN_BOX_FRICTION = (0.6, 1.0)  # KIT(arXiv:2612.37691) 객체 마찰 0.6~1.0, K1에서 미검증
EVAL_BOX_FRICTION = S.TERRAIN_FRICTION  # K1 공식 마찰계수 1.0 (cyclo_lab)
OBS_BOX_POS_NOISE_M = 0.0269  # Phase 1-B 0.6~1.0 m 숙여 재확인 GPU 실측 최대 3D 오차 2.69 cm (학습에서만 사용)
HOLD_STEPS = 100  # Playing to Their Strengths(arXiv:2612.22832) 100연속 스텝, K1에서 미검증
HOLD_TIME_S = HOLD_STEPS * S.SIM2REAL["step_dt"]  # 2.0초
PRESS_FORCE_REF_N, REW_PRESS_W = 10.0, 0.5  # HOI2ROI(arXiv:2612.26246) 원문 보상식 계수, K1에서 미검증
REW_BOX_W = 2.5  # 상자 위치(0.15m)·수평(15°) 정규화 추적 초당 가중치 (소유자 확정 2026-12-27)
REW_BOX_HIT_PEN = -5.0  # 손 외 신체-상자 접촉(>1.0 N) 초당 벌점 (전신 추적 상한 +5.0 상쇄, 소유자 확정 2026-12-27)
REW_LEVEL_W = 2.5  # 들기·유지 구간 15°(KIT)·1.5 rad/s(WBD) 정규화 수평·무진동 초당 보상 (소유자 확정 2026-12-27)
REW_OVERPRESS_W = -0.25  # 들기·유지 구간 30 N 초과 과압착 제곱 감점 가중치 (소유자 확정 2026-12-27)
OVERPRESS_REF_N = 3.0 * PRESS_FORCE_REF_N  # 과압착 감점 시작 기준 30.0 N (1.0 kg 가속 지지·HOI2ROI 10 N의 3배, 소유자 확정 2026-12-27)
DROP_HEIGHT_M, DROP_CONSEC_STEPS = 0.05, 10  # Playing to Their Strengths(arXiv:2612.22832) 낙하 판정, K1에서 미검증
PASS_CONTACT_N = 1.0  # HOI2ROI(arXiv:2612.26246) > 1 N, ReGATE(arXiv:2611.02871) >= 1 N, K1에서 미검증
PASS_LIFT_M = 0.15  # Playing to Their Strengths(arXiv:2612.22832), VIRAL(arXiv:2511.15200), K1에서 미검증
PASS_TILT_RAD = math.radians(15.0)  # KIT(arXiv:2612.37691), K1에서 미검증
PASS_PELVIS_Z_M = 0.70  # ReGATE(arXiv:2611.02871), K1에서 미검증
PASS_BOX_LIN_VEL, PASS_BOX_ANG_VEL = 0.12, 1.5  # Whole-Body Dexterity(arXiv:2610.22184) [m/s, rad/s], K1에서 미검증

HAND_BODIES = ("left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand")  # 상자 접촉이 허용된 양손 링크 (URDF)
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")  # 발 링크 (URDF)
_SOLE = torch.tensor(K.load_robot_collision_aabbs()[FOOT_BODIES[0]])  # 발 충돌상자 (최소, 최대) 꼭짓점 (좌우 동일)
FOOT_CORNERS = _SOLE.mean(0) + N.UNIT_CUBE * (_SOLE[1] - _SOLE[0])  # 발 링크 좌표의 충돌상자 꼭짓점 8개 [m]
ARM_WORDS = ("shoulder", "elbow", "wrist")  # 팔 관절·링크 이름 단어 (URDF)
LIFT_BODY_NAMES = (S.ROOT_BODY, S.ANCHOR_BODY, *FOOT_BODIES, *HAND_BODIES)  # 추적 링크 6개: 무릎·허벅지는 상자를 피하도록 풀어 둔다 (소유자 확정 2026-12-27)
REF_IDS, HAND_IDS, FOOT_IDS = ([names.index(b) for b in picks] for names, picks in (
    (S.TRACKED_BODY_NAMES, LIFT_BODY_NAMES), (LIFT_BODY_NAMES, HAND_BODIES), (LIFT_BODY_NAMES, FOOT_BODIES)))
LOWER_JOINTS = tuple(j for j in S.ROBOT_JOINT_ORDER if not any(w in j for w in ARM_WORDS))  # 하체 12 + 허리 1
NONHAND_LINKS = tuple(b for b in K.load_robot_collision_aabbs() if b not in HAND_BODIES)  # 손 외 충돌 링크 (상자 접촉 센서 순서, 구간 1에서는 모두 접촉 금지)
LOWER_HIT_IDS = tuple(i for i, b in enumerate(NONHAND_LINKS) if not any(w in b for w in (*ARM_WORDS, "torso", "head")))  # 들기 중 상자 접촉 금지 하체 링크 번호, 팔·몸통 받침은 허용 (WBD·ResMimic·HDMI, 소유자 확정 2026-12-27)
# 정책 관측 115 = 참조 관절 26 + 시각 1 + 유지 1 + 몸통 자세 6 + 각속도 3 + 중력 3 + 관절·액션 69 + 상자 위치 3 + 요 2 + 크기 1
POLICY_OBS_DIM = 2 * len(LOWER_JOINTS) + 2 + S.ROT6D_DIM + 2 * S.VEC3_DIM + 3 * S.N_DOF + S.VEC3_DIM + 2 + 1
# 정책 관측과 같은 순서의 학습용 균일 노이즈 크기 (K1 공식 값, 상자 위치 노이즈는 리셋 때 따로 넣는다)
OBS_NOISE = ([0.0] * (2 * len(LOWER_JOINTS) + 2) + [S.OBS_NOISE_ANCHOR_ORI] * S.ROT6D_DIM + [S.OBS_NOISE_ANG_VEL] * S.VEC3_DIM
             + [W.WALK_OBS_NOISE["projected_gravity"]] * S.VEC3_DIM + [S.OBS_NOISE_JOINT_POS] * S.N_DOF + [S.OBS_NOISE_JOINT_VEL] * S.N_DOF)
OBS_NOISE += [0.0] * (POLICY_OBS_DIM - len(OBS_NOISE))
# 크리틱 추가 = 추적 링크 위치·6D 자세 + 상자 위치 3·자세 6·속도 6 + 질량 1 + 마찰 1 + 양손 압착력 2·접촉력 6
CRITIC_OBS_DIM = POLICY_OBS_DIM + (len(LIFT_BODY_NAMES) + 1) * (S.VEC3_DIM + S.ROT6D_DIM) + 2 * S.VEC3_DIM + 2 + 2 + 2 * S.VEC3_DIM


def load_palm_geometry() -> dict[str, torch.Tensor | float]:
    """손목 링크 좌표의 양손 접촉점 [2, 3], 내향 법선 [2, 3]과 손 최대 폭 [m]를 URDF 충돌 형상에서 구한다.

    팔을 앞으로 뻗으면 손 로컬 +X는 손끝, 왼손 -Y와 오른손 +Y는 상자를 향한다(손바닥 면).
    상자 옆면과 평행할 때 먼저 닿는 곳은 팔뚝보다 안쪽으로 튀어나온 손끝 면이므로 그 중심을 접촉점으로 쓴다.
    """
    aabbs, points, normals, widths = K.load_robot_collision_aabbs(), [], [], []
    for link, inward in zip(HAND_BODIES, (-1.0, 1.0)):
        (lo, hi), shapes = aabbs[link], N.link_vertices(link)
        depth = [(inward * v[:, 1]).max() for v in shapes]  # 형상별(손, 팔뚝) 안쪽 돌출량
        tip = shapes[int(np.argmax(depth))]
        tip = tip[inward * tip[:, 1] > min(depth)]  # 팔뚝보다 안쪽에 있는 손끝 꼭짓점
        mid = 0.5 * (tip.min(0) + tip.max(0))
        points.append((mid[0], inward * max(depth), mid[2]))
        normals.append((0.0, inward, 0.0))
        widths += [hi[1] - lo[1], hi[2] - lo[2]]
    return {"contact": torch.tensor(points).float(), "normal": torch.tensor(normals), "width": float(max(widths))}


def compute_reference_tables() -> dict[str, torch.Tensor | float]:
    """squat.csv 전 프레임을 URDF로 풀어 참조 궤적 표를 만든다 (좌표: 로봇 정면 +x, 0프레임 양 발목 중점 원점, 바닥 z=0)."""
    csv = np.loadtxt(S.SQUAT_CSV, delimiter=",")
    low, frames = int(csv[:, S.Z_AXIS].argmin()), [N.urdf_link_frames(dict(zip(S.ROBOT_JOINT_ORDER, q[S.CSV_ROOT_COLS:]))) for q in csv]
    root = Rotation.from_quat(csv[:, S.VEC3_DIM:S.CSV_ROOT_COLS]).as_matrix()  # squat.csv 쿼터니언은 xyzw
    yaw0 = math.atan2(root[0, 1, 0], root[0, 0, 0])
    level = Rotation.from_euler("z", -yaw0).as_matrix()
    rot = lambda link: level @ root @ np.stack([f[link][0].as_matrix() for f in frames])
    pos = lambda link: (csv[:, None, :S.VEC3_DIM] + np.stack([f[link][1] for f in frames])[:, None] @ root.transpose(0, 2, 1))[:, 0] @ level.T
    feet = np.mean([pos(b)[0] for b in FOOT_BODIES], 0) * (1.0, 1.0, 0.0)
    shoulder = np.mean([pos(f"{s}_shoulder_pitch_link") for s in ("left", "right")], 0) - feet
    disp = shoulder - shoulder[low]  # 상자가 어깨 중점과 같은 높이 변위로 올라가 팔 도달 거리가 일정하다
    disp[:low], disp[:, 1] = 0.0, 0.0
    # 프레임별로 상승 중인 상자의 높이 구간과 겹치는 팔 외 링크 충돌 볼록껍질 표면의 최대 전방 거리 (좌우 배치 오차를 덮도록 전체 폭)
    grid = N._GRID[:N.SURFACE_GRID_N**2].numpy() + 0.5
    bary = np.array([(a, b, 1 - a - b) for a, b in grid if a + b <= 1])  # 삼각형 표면 표본의 무게중심 좌표
    front = np.zeros((len(csv), len(K.DEFAULT_BOX_SIZES_M)))
    for link in (b for b in NONHAND_LINKS if not any(w in b for w in ARM_WORDS)):  # 팔은 squat.csv가 아니라 상자를 따라간다
        local = np.concatenate([(bary @ v[ConvexHull(v).simplices]).reshape(-1, S.VEC3_DIM) for v in N.link_vertices(link)])
        pts = local @ rot(link).transpose(0, 2, 1) + (pos(link) - feet - disp * (0.0, 0.0, 1.0))[:, None]
        for i, size in enumerate(K.DEFAULT_BOX_SIZES_M):
            inside = (pts[..., 2] > 0.0) & (pts[..., 2] < size)
            front[:, i] = np.maximum(front[:, i], np.where(inside, pts[..., 0], 0.0).max(1))
    z, joint = csv[:, S.Z_AXIS], N.urdf_link_frames({})
    span = lambda a, b: float(np.linalg.norm((joint[a][1] - joint[b][1])[[0, 2]]))  # 시상면 링크 길이
    t32 = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    return {
        "yaw0": yaw0, "feet0": t32(level.T @ feet), "low_t": low * S.SIM2REAL["step_dt"],
        "start_t": int(np.flatnonzero(z[:low] >= z[0])[-1]) * S.SIM2REAL["step_dt"],  # 골반이 내려가기 직전 시각
        "duration": (len(csv) - 1) * S.SIM2REAL["step_dt"], "shoulder": t32(shoulder), "disp": t32(disp),
        "ankle_x": float(np.mean([N.urdf_link_frames(W.WALK_DEFAULT_JOINT_POS)[b][1][0] for b in FOOT_BODIES])),  # 보행 기립 골반 기준 발목 중점
        "arm_root": t32(np.stack([pos(f"{s}_shoulder_roll_link") - feet for s in ("left", "right")], 1)),  # 좌우 팔 도달 거리의 기준점
        "descent": t32(np.where(np.arange(len(csv)) < low, np.clip((z[0] - z) / (z[0] - z[low]), 0, 1), 1)),
        "front": t32(front), "upper_arm": span("left_elbow_link", "left_shoulder_pitch_link"),
        "forearm": span(HAND_BODIES[0], "left_elbow_link") + PALM["contact"][0, 0].item(),
    }


PALM = load_palm_geometry()
REF = compute_reference_tables()
LIFT_EPISODE_LENGTH_S = REF["duration"] + HOLD_TIME_S  # 스쿼트 1사이클 5.96 s + 유지 2.00 s


def _at(table: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """프레임 표 [T, ...]를 시각 t [N] [s]에서 선형 보간한다 (양 끝 프레임에서 멈춤)."""
    cursor = (t / S.SIM2REAL["step_dt"]).clamp(0, len(table) - 1)
    i = cursor.long()
    return torch.lerp(table[i], table[(i + 1).clamp(max=len(table) - 1)], (cursor - i).reshape(-1, *[1] * (table.dim() - 1)))


def size_index(box_size: torch.Tensor) -> torch.Tensor:
    """상자 한 변 [N] [m]에 해당하는 크기 3종의 번호 [N]."""
    return (box_size[:, None] - box_size.new_tensor(K.DEFAULT_BOX_SIZES_M)).abs().argmin(-1)


def _reference_at(t: torch.Tensor, box_pos0: torch.Tensor, box_yaw: torch.Tensor, box_size: torch.Tensor, start: dict[str, torch.Tensor]) -> dict:
    """시각 t [N]의 참조 상자 중심, 양손 손목 링크 위치·자세를 구한다."""
    dev, half, z = t.device, 0.5 * box_size, S.Z_AXIS
    tab = {k: REF[k].to(dev) for k in ("descent", "disp", "shoulder", "arm_root", "front")}
    contact, side = PALM["contact"].to(dev), -PALM["normal"].to(dev)[:, 1]  # 왼손 +1(상자 +Y 면), 오른손 -1
    zero = torch.zeros_like(t)
    head = torch.stack([start["yaw"].cos(), start["yaw"].sin(), zero], -1)  # 로봇 정면 수평 방향
    disp, p = _at(tab["disp"], t), _at(tab["descent"], t)
    # 상자 수평 경로: 신체 앞면 밖(우선)과 팔이 닿는 거리 안에서 몸 앞 0.10 m로 당기고 좌우는 정중앙으로 모은다. 상승 비율로 섞어 들기 시작 때 튀지 않는다
    rel, c, s = box_pos0 - start["feet"], (box_yaw - start["yaw"]).cos(), (box_yaw - start["yaw"]).sin()
    left, u = torch.stack([-head[:, 1], head[:, 0], zero], -1), disp[:, z] / tab["disp"][:, z].max()  # 로봇 왼쪽 방향, 상승 비율 0~1
    x0, y0 = (rel * head).sum(-1), (rel * left).sum(-1)
    clear = _at(tab["front"], t).gather(1, size_index(box_size)[:, None])[:, 0] + half * (c.abs() + s.abs())
    root = _at(tab["arm_root"], t)
    dy, dz = (y0 * (1.0 - u))[:, None] + side * (half * c)[:, None] - root[..., 1], (half + disp[:, z])[:, None] - root[..., z]
    reach = (root[..., 0] + ((REF["upper_arm"] + REF["forearm"])**2 - dy**2 - dz**2).clamp(min=0.0).sqrt() + side * (half * s)[:, None]).amin(-1)
    grip_x = N.target_pelvis_dist_for_size(box_size) - REF["ankle_x"] + disp[:, 0]  # 정면 배치에서 잡은 어깨-상자 거리를 넘지 않는다 (소유자 확정 2026-12-27)
    goal = torch.maximum(clear, torch.minimum(clear + N.PASS_POS_TOL_M, torch.minimum(reach, grip_x)))  # 몸 앞 비접촉 여유는 기존 위치 허용 오차 0.10 m
    box = box_pos0 + ((goal - x0) * u)[:, None] * head - (y0 * u)[:, None] * left
    box[:, z] += disp[:, z]
    # 손끝 기울기: 어깨-접촉점 거리와 URDF 위팔·아래팔 길이의 시상면 2링크 역기구학 (하강 중에는 최저점 어깨 기준)
    sh = _at(tab["shoulder"], t.clamp(min=REF["low_t"]))
    dx, dz = ((box - start["feet"]) * head).sum(-1) - sh[:, 0], sh[:, z] - (box - start["feet"])[:, z]
    dist, upper, fore = torch.hypot(dx, dz), REF["upper_arm"], REF["forearm"]
    pitch = torch.atan2(dz, dx) - torch.acos(((fore**2 + dist**2 - upper**2) / (2 * fore * dist)).clamp(-1.0, 1.0))
    cy, sy, cp, sp = (0.5 * box_yaw).cos(), (0.5 * box_yaw).sin(), (0.5 * pitch).cos(), (0.5 * pitch).sin()
    grip = torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], -1)[:, None]  # 상자 요 x 손끝 숙임 (양손 공통)
    grip = torch.where((grip * start["hand_quat"]).sum(-1, keepdim=True) < 0, -grip, grip)
    quat = torch.lerp(start["hand_quat"], grip.expand(-1, 2, -1), p[:, None, None])
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(S.NORM_EPS)
    # 접촉점 경로(상자 좌표): 선 자세에서 옆으로 벌림 -> 골반과 함께 앞·아래로 내림 -> 윗면보다 낮아지면 옆면 중심으로 밀착
    yaw_rot = V.quat_to_mat(torch.stack([cy, zero, zero, sy], -1))
    rel = (start["hand_pos"] + (V.quat_to_mat(start["hand_quat"]) @ contact[..., None])[..., 0] - box_pos0[:, None]) @ yaw_rot
    path, ease = rel * (1.0 - p)[:, None, None], lambda x: 0.5 - 0.5 * torch.cos(math.pi * x.clamp(0.0, 1.0))  # 양 끝 속도가 0인 보간
    opened = torch.lerp(rel[..., 1] * side, (half + PALM["width"])[:, None], ease(t / REF["start_t"])[:, None])
    path[..., 1] = side * torch.lerp(opened, half[:, None], ease(1.0 - path[..., z] / half[:, None]))
    tip = box[:, None] + path @ yaw_rot.mT
    return {"box_pos": box, "palm_pos": tip - (V.quat_to_mat(quat) @ contact[..., None])[..., 0], "palm_quat": quat}


def reference_box_and_palms(t: torch.Tensor, box_pos0: torch.Tensor, box_yaw: torch.Tensor, box_size: torch.Tensor, start: dict[str, torch.Tensor]) -> dict:
    """참조 상자와 양손(손목 링크)의 월드 위치·자세·선속도를 구한다. 상자는 롤·피치 0과 초기 요를 유지한다.

    start는 리셋 순간의 로봇 상태 yaw [N], feet [N, 3](양 발목 중점의 바닥 투영), hand_pos [N, 2, 3], hand_quat [N, 2, 4]이다.
    duration 이후에는 최고점에 멈춘다.
    """
    dt, t = S.SIM2REAL["step_dt"], t.clamp(max=REF["duration"])
    now, prev = _reference_at(t, box_pos0, box_yaw, box_size, start), _reference_at(t - dt, box_pos0, box_yaw, box_size, start)
    moving, zero = (t < REF["duration"])[:, None], torch.zeros_like(box_yaw)
    now["box_quat"] = torch.stack([(0.5 * box_yaw).cos(), zero, zero, (0.5 * box_yaw).sin()], -1)
    now["palm_lin_vel"] = (now["palm_pos"] - prev["palm_pos"]) / dt * moving[..., None]
    return now


def box_tilt_rad(box_quat_w: torch.Tensor) -> torch.Tensor:
    """상자 로컬 +Z와 월드 +Z 사이 각도(롤·피치 합성 기울기) [N] [rad]."""
    return torch.acos(V.quat_to_mat(box_quat_w)[..., 2, 2].clamp(-1.0, 1.0))


def inward_palm_forces(f_box_to_l_w: torch.Tensor, f_box_to_r_w: torch.Tensor, box_quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """상자가 손에 준 힘 [N, 3]의 반작용을 상자 옆면 내향 법선에 투영해 (왼손, 오른손) 압착력 [N]을 구한다."""
    y_box = V.quat_to_mat(box_quat_w)[..., 1]  # 왼손은 +Y 면(내향 -Y), 오른손은 -Y 면(내향 +Y)을 누른다
    return (f_box_to_l_w * y_box).sum(-1), -(f_box_to_r_w * y_box).sum(-1)


def build_lift_ppo_runner_dict(max_iterations: int = LIFT_MAX_ITERATIONS) -> dict:
    """K1 공식 BeyondMimic PPO 설정에서 반복 수·저장 간격·실험 이름만 바꾼 설정을 반환한다."""
    return S.build_ppo_runner_dict(max_iterations) | {"save_interval": 100, "experiment_name": "k1_rev3_lift"}
