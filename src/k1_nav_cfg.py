"""K1 Phase 1-C 상위 내비게이션 강화학습 상수·행동 매핑·수식 카메라·충돌 판정·PPO 설정 (순수 PyTorch, CPU/GPU 공용).
공식 참조: Isaac Lab NavigationEnvCfg / NavigationEnvPPORunnerCfg (navigation/config/anymal_c), K1 URDF·squat.csv, D435i 화각 (isaaclab 비의존)."""

import itertools
import math
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import k1_cam_cfg as K
import k1_squat_cfg as S
import k1_vision_detect as V
import k1_walk_cfg as W

# 주기·환경·PPO
NAV_NUM_ENVS = 2048  # RTX 5070 Ti 12GB 병렬 환경 수 (Phase 1-A 실측 검증값)
EVAL_NUM_ENVS, EVAL_PASS_ENVS = 1000, 950  # 정식 평가 대수와 합격 대수 (소유자 확정, 2026-12-26)
NAV_LOW_DECIMATION = 10  # 상위 1스텝당 하위 정책 스텝 수 (공식 NavigationEnvCfg decimation x 10)
NAV_DECIMATION = W.WALK_DECIMATION * NAV_LOW_DECIMATION  # 상위 1스텝 = 40 물리 스텝
NAV_STEP_DT = S.SIM_DT * NAV_DECIMATION  # 상위 제어 주기 0.20 s (5 Hz)
NAV_EPISODE_LENGTH_S = 60.0  # Forget-Me-Not(arXiv:2612.12774) 장기 시각 메모리 평가 60.0초, K1에서 미검증, 소유자 확정 2026-12-26
NAV_MAX_ITERATIONS = 1600  # LP-NavOA(arXiv:2606.23249) Table IV 1,600회 (K1에서 미검증), 공식 NavigationEnv 1,500회
NAV_ACTION_DIM = 4  # vx, vy, wz, 숙임 트리거
NAV_OBS_DIM = 21  # 선속도 3 + 각속도 3 + 중력 3 + 기억 목표점 2 + 기억 방위 sin·cos 2 + 기억 거리 1 + 탐색 상태 5 + 숙임 가능 1 + 사각지대 탈출 잔여 비율 1 (소유자 확정 2026-12-27)
NAV_CRITIC_DIM = NAV_OBS_DIM + 6  # + 실제 목표점 2 + 실제 상자 거리 1 + 실제 방위 sin·cos 2 + 상자 크기 1
NAV_INIT_NOISE_STD = 0.2  # 행동 노이즈 초기값·상한 0.2 (y2 3시드 96.5~99.2% 수렴 확인, 소유자 확정 2026-12-27)
GAIT_CYCLE_S = 0.6  # 공식 보행 주기 [s] = 정책 전환 혼합 시간 (cyclo_mjlab k1_rev1/env_cfgs.py L115-126)

# 초기 배치·허용 오차
SPAWN_DIST_RANGE_M = (0.75, 3.00)  # Dream2Act 근거리 0.75 m, GenHOI 0.5~3.0 m (K1에서 미검증), D435i 공식 상한 3.0 m
SPAWN_YAW_RANGE_RAD = (-math.pi, math.pi)  # 전방위 (공식 NavigationEnvCfg, LP-NavOA)
PASS_POS_TOL_M = 0.10  # 목표 위치 허용 오차 (HOI2ROI arXiv:2612.26246, KIT arXiv:2612.37691, K1에서 미검증)
PASS_YAW_TOL_RAD = math.radians(15.0)  # 정렬 방위 허용 오차 (KIT arXiv:2612.37691, K1에서 미검증)

# 보상 (초당 항은 x NAV_STEP_DT, 일회성·진행 항은 그대로 더한다)
REW_TERMINATION = -400.0  # 넘어짐·충돌 종료 벌점 (공식 NavigationEnvCfg termination_penalty)
REW_POS_COARSE_W, REW_POS_COARSE_STD = 0.5, 2.0  # 공식 NavigationEnvCfg position_tracking
REW_POS_FINE_W, REW_POS_FINE_STD = 0.5, 0.2  # 공식 NavigationEnvCfg position_tracking_fine_grained
REW_HEADING_W = -0.2  # 공식 NavigationEnvCfg orientation_tracking
REW_FIRST_FIND = 4.0  # 상자 최초 발견 1회 (소유자 확정, 2026-12-26)
REW_BLIND_RECHECK = 8.0  # 사각지대 숙여 재확인 1회 (소유자 확정, 2026-12-26)
REW_UNSEEN_RATE = -0.3  # 재확인 후 앉기 준비를 마칠 때까지의 초당 시간 비용 (소유자 확정, 2026-12-26)
REW_BAD_SQUAT = 0.0  # 무효 숙임은 제동 이득이 없으므로 초반 숙임 탐색 억제를 막기 위해 0.0 적용 (소유자 확정, 2026-12-27)
REW_PROGRESS_W = 4.0  # 발견 후 목표 오차 1 m 감소당 (HLO-AMP arXiv:2611.05113, LP-NavOA arXiv:2606.23249, K1에서 미검증, 소유자 확정 2026-12-27)
REW_SCAN_W = 2.0  # 미발견 상태에서 360도 탐색 회전을 채울 때까지의 진행 보상 (소유자 확정, 2026-12-27)
REW_READY_RATE = 4.0  # 재확인 후 앉기 준비 상태를 유지하는 초당 보상 (소유자 확정, 2026-12-27)
FULL_SCAN_RAD = 2.0 * math.pi  # 360도 탐색 기준 회전각 [rad]
SURFACE_GRID_N = 5  # 수식 카메라의 상자 면당 격자 한 변 점 수 (소유자 확정, 2026-12-26)
UNIT_CUBE = torch.tensor(list(itertools.product((-0.5, 0.5), repeat=S.VEC3_DIM)))  # 한 변 1인 정육면체의 꼭짓점 8개


def urdf_link_frames(joint_pos: dict[str, float]) -> dict[str, tuple[Rotation, np.ndarray]]:
    """K1 공식 URDF 순기구학으로 골반 기준 링크별 (회전, 위치 [m])를 구한다 (미지정 관절은 0 rad)."""
    joints = list(ET.parse(S.K1_URDF_PATH).getroot().findall("joint"))
    frames = {S.ROOT_BODY: (Rotation.identity(), np.zeros(S.VEC3_DIM))}
    vec = lambda node, key: np.array([float(v) for v in node.get(key, "0 0 0").split()])
    while joints:
        ready = [j for j in joints if j.find("parent").get("link") in frames]
        if not ready:
            raise ValueError("URDF 관절 트리가 루트 링크에서 끊어져 있습니다.")
        for j in ready:
            rot, pos = frames[j.find("parent").get("link")]
            origin = j.find("origin")
            pos, rot = pos + rot.apply(vec(origin, "xyz")), rot * Rotation.from_euler("xyz", vec(origin, "rpy"))
            if j.get("type") != "fixed":
                rot = rot * Rotation.from_rotvec(vec(j.find("axis"), "xyz") * joint_pos.get(j.get("name"), 0.0))
            frames[j.find("child").get("link")] = (rot, pos)
            joints.remove(j)
    return frames


def link_vertices(link: str) -> list[np.ndarray]:
    """URDF 링크의 충돌 형상별 꼭짓점 [V, 3]을 링크 좌표로 읽는다 (K1 Rev.3 충돌 원점은 회전이 없다)."""
    cols = next(n for n in ET.parse(S.K1_URDF_PATH).getroot().findall("link") if n.get("name") == link).findall("collision")
    read = lambda geo: (K._load_stl_vertices((S.K1_URDF_PATH.parent / geo[0].get("filename")).resolve()) if geo[0].tag == "mesh"
                        else UNIT_CUBE.numpy() * K._vec3(geo[0].get("size")))
    return [read(c.find("geometry")) + K._vec3(c.find("origin").get("xyz")) for c in cols]


def compute_k1_clearance_geometry() -> tuple[float, float, float, float, float, float]:
    """공식 URDF·squat.csv에서 (발끝 돌출, 동체·팔 반폭, 발끝 앞 손목 원점 도달, 스쿼트 최대 전방 도달, 상자 높이 이하 전방 도달, 팔·머리 외 신체 앞면) [m]를 구한다."""
    aabbs, neutral = K.load_robot_collision_aabbs(), urdf_link_frames({})
    toe_front, corners = aabbs["left_ankle_roll_link"][1][0], {n: np.array(np.meshgrid(*zip(lo, hi))).reshape(S.VEC3_DIM, -1).T for n, (lo, hi) in aabbs.items()}
    place = lambda frames, n: frames[n][0].apply(corners[n]) + frames[n][1]  # 골반 좌표의 링크 충돌상자 꼭짓점
    half_width = max(np.abs(place(neutral, n)[:, 1]).max() for n in corners)
    csv = np.loadtxt(S.SQUAT_CSV, delimiter=",")
    poses = [(Rotation.from_quat(q[S.VEC3_DIM:S.CSV_ROOT_COLS]), urdf_link_frames(dict(zip(S.ROBOT_JOINT_ORDER, q[S.CSV_ROOT_COLS:])))) for q in csv]  # squat.csv 쿼터니언은 xyzw
    forward = lambda root: root.as_matrix()[:2, 0] / np.linalg.norm(root.as_matrix()[:2, 0])  # 골반 정면의 수평 방향
    root, frames = poses[np.argmin(csv[:, S.Z_AXIS])]  # 스쿼트 최저점 프레임
    x_of = lambda link: float(root.apply(frames[link][1])[:2] @ forward(root))  # 요 정렬 전방 좌표 [m]
    palm_ahead = x_of("left_wrist_roll_rubber_hand") - (x_of("left_ankle_roll_link") + toe_front)
    pts = np.concatenate([rt.apply(place(fr, n)) + q[:S.VEC3_DIM] for q, (rt, fr) in zip(csv, poses) for n in corners])  # 전 프레임 월드 꼭짓점
    front = (pts[:, :2] - csv[0, :2]) @ forward(poses[0][0])
    # squat.csv와 보행 기립은 골반 위치가 다르므로, 바닥에 고정된 발목 중점을 맞춰 보행 기립 골반 기준으로 옮긴다
    ahead = lambda q, rt, pts: (rt.apply(pts) + q[:S.VEC3_DIM])[:, :2] @ forward(poses[0][0])
    feet = lambda fr: np.array([fr[f"{side}_ankle_roll_link"][1] for side in ("left", "right")])
    to_walk = lambda x: x - ahead(csv[0], poses[0][0], feet(poses[0][1])).mean() + feet(urdf_link_frames(W.WALK_DEFAULT_JOINT_POS))[:, 0].mean()
    low_front = to_walk((pts[pts[:, 2] <= max(K.DEFAULT_BOX_SIZES_M), :2] @ forward(poses[0][0])).max())  # 가장 높은 상자 윗면 이하의 무릎·정강이 돌출
    hulls = {n: (v := np.concatenate(link_vertices(n)))[ConvexHull(v).vertices] for n in corners if not any(w in n for w in ("shoulder", "elbow", "wrist", "head"))}
    body_front = to_walk(max(ahead(q, rt, fr[n][0].apply(v) + fr[n][1]).max() for q, (rt, fr) in zip(csv, poses) for n, v in hulls.items()))  # 머리는 늘 상자 윗면보다 높아 뺀다
    return float(toe_front), float(half_width), palm_ahead, float(front.max()), float(low_front), float(body_front)


(TOE_FRONT_X_M, ROBOT_HALF_WIDTH_M, PALM_AHEAD_OF_TOE_M, SQUAT_MAX_FRONT_X_M, SQUAT_LOW_FRONT_X_M,
 SQUAT_BODY_FRONT_X_M) = compute_k1_clearance_geometry()  # 마지막 값: 보행 기립 골반에서 스쿼트 무릎·허벅지 앞면까지 (URDF·squat.csv, 소유자 확정 2026-12-27)


def target_pelvis_dist_for_size(box_sizes: torch.Tensor, standoff_m: float | None = None) -> torch.Tensor:
    """상자 한 변 [N]에서 정렬 완료 시 골반-상자 중심 목표 거리 [N] [m]를 구한다 (기본값은 발끝·손목 도달과 스쿼트 무릎 앞면 중 먼 쪽)."""
    half = 0.5 * box_sizes
    standoff = (PALM_AHEAD_OF_TOE_M - half).clamp(min=SQUAT_BODY_FRONT_X_M - TOE_FRONT_X_M) if standoff_m is None else standoff_m
    return TOE_FRONT_X_M + half + standoff


def target_features(pos_w: torch.Tensor, goal_dist: torch.Tensor, *root: torch.Tensor) -> torch.Tensor:
    """월드 상자 중심 [N, 3]을 로봇 요 좌표의 (목표점 오차 x·y, 방위 sin·cos, 거리) [N, 5]로 바꾼다."""
    x, y = V.world_to_yaw_ground(pos_w[:, None], *root)[:, 0, :2].unbind(-1)
    bearing = torch.atan2(y, x)
    return torch.stack([x - goal_dist, y, bearing.sin(), bearing.cos(), torch.hypot(x, y)], -1)


def motion_level(lin: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """움직임 크기 [N] = 수평 속력 + 요 각속력 (공식 정지 임계 W.STAND_THRESHOLD와 비교하는 양)."""
    return lin[:, :2].norm(dim=-1) + ang[:, 2].abs()


CMD_LO, CMD_HI = torch.tensor([W.WALK_EVAL_CMD_RANGES[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]).unbind(-1)  # 속도 명령 한계


def map_nav_actions(raw_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """정책 출력 [N, 4]를 (속도 명령 [N, 3], 숙임 요청 [N])으로 바꾼다 (공식 PreTrainedPolicyAction처럼 속도 단위 그대로, 한계만 적용)."""
    raw = torch.nan_to_num(raw_actions)
    cmd = (raw[:, :3] * CMD_HI.to(raw.device)).clamp(CMD_LO.to(raw.device), CMD_HI.to(raw.device))
    return torch.where(motion_level(cmd, cmd)[:, None] <= W.STAND_THRESHOLD, 0.0, cmd), raw[:, 3] > 0.0  # 공식 cyclo_lab 정지 불감대


# 한 변 1인 정육면체의 윗면·네 옆면 외향 법선과 격자점 (면당 5x5, 합계 125개)
BOX_NORMALS = torch.tensor([(0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]).float().repeat_interleave(SURFACE_GRID_N**2, 0)
_GRID = torch.cartesian_prod(*[torch.linspace(-0.5, 0.5, SURFACE_GRID_N)] * 2).repeat(5, 1)  # 면 안의 두 좌표
BOX_POINTS = 0.5 * BOX_NORMALS  # 법선 축은 +-0.5, 나머지 두 축은 격자 좌표
BOX_POINTS[BOX_NORMALS == 0] = _GRID.flatten()
CAM_HFOV_RAD = 2.0 * math.atan(K.DEFAULT_CAM_WIDTH / sum(K.compute_pinhole_intrinsics()[:2]))  # 정사각 픽셀 실제 수평 화각 = 숙임 탐색 구역 폭
_CAM = (lambda rot, pos: pos + rot.apply(K.VISOR_OFFSET_POS))(*urdf_link_frames(W.WALK_DEFAULT_JOINT_POS)[K.VISOR_PARENT_BODY])  # 기립 골반 기준 바이저 위치
MIN_STAND_VIS_M = float((W.WALK_INIT_ROOT_Z + _CAM[2] - min(K.DEFAULT_BOX_SIZES_M)) * sum(K.compute_pinhole_intrinsics()[:2]) / K.DEFAULT_CAM_HEIGHT + _CAM[0] - min(K.DEFAULT_BOX_SIZES_M))  # 서서 가장 작은 상자 윗면이 화면 아래 끝에 들어오는 골반-상자 앞면 거리
BLIND_ESCAPE_DIST_M = K.D435I_DEPTH_RANGE_M[1] - MIN_STAND_VIS_M  # 사각지대 탈출 이동 거리: 깊이 한계 - 최소 기립 가시 거리 (광학 산출, 소유자 확정 2026-12-27)


def simulate_visor_box_obs(box_pos_w: torch.Tensor, box_sizes: torch.Tensor, head_pos_w: torch.Tensor, head_quat_w: torch.Tensor, root_pos_w: torch.Tensor,
                           root_quat_w: torch.Tensor, env_origins: torch.Tensor, width: int = K.DEFAULT_CAM_WIDTH, height: int = K.DEFAULT_CAM_HEIGHT) -> dict[str, torch.Tensor]:
    """렌더링 없이 상자 표면점을 바이저 카메라에 투영해 estimate_box_3d와 같은 관측을 만든다 (자기 신체 가림은 제외)."""
    f_sq = 0.5 * sum(K.compute_pinhole_intrinsics(width, height)[:2])  # Omniverse 정사각 픽셀의 실제 초점거리 [px]
    unit, normals = BOX_POINTS.to(box_pos_w.device), BOX_NORMALS.to(box_pos_w.device)
    pts_w, cam_w = box_pos_w[:, None] + unit * box_sizes[:, None, None], V.camera_pos_w(head_pos_w, head_quat_w)[:, None]
    front = ((cam_w - pts_w) * normals).sum(-1) > 0  # 카메라를 등진 면은 보이지 않는다
    x, y, z = ((pts_w - cam_w) @ V.quat_to_mat(head_quat_w)).unbind(-1)  # 카메라 축: +X 정면, +Y 좌측, +Z 상단
    near, far = K.D435I_DEPTH_RANGE_M
    in_view = (x >= near) & (x <= far) & (y.abs() <= 0.5 * width / f_sq * x) & (z.abs() <= 0.5 * height / f_sq * x)
    pts_g = V.world_to_yaw_ground(pts_w, root_pos_w, root_quat_w, env_origins)
    return V.estimate_box_3d(pts_g, front & in_view & (pts_g[..., 2] > 0.5 * x / f_sq))  # 바닥 제거: 광학 반픽셀 두께


def camera_box_obs(cam_data, head: tuple, root: tuple, bodies: tuple, fresh: torch.Tensor) -> dict[str, torch.Tensor]:
    """실제 바이저 깊이 카메라로 같은 관측을 만든다. fresh가 거짓인 환경은 리셋 전 화면이므로 버린다."""
    depth, k = cam_data.output["distance_to_image_plane"], cam_data.intrinsic_matrices[0]
    intr = tuple(k[r, c].item() for r, c in ((0, 0), (1, 1), (0, 2), (1, 2)))  # 실제 렌더 (fx, fy, cx, cy)
    pts_g, pts_w, valid = V.depth_to_yaw_ground_points(depth, *head, *root, intr)
    fg = V.filter_self_and_ground(pts_g, pts_w, valid, intr, depth.reshape(len(depth), -1), *bodies)
    return V.estimate_box_3d(pts_g, fg & fresh[:, None])


def nav_reward_rate(pos_err: torch.Tensor, yaw_err: torch.Tensor, has_mem: torch.Tensor, rechecked: torch.Tensor,
                    ready_done: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
    """초당 연속 보상 [N]: 발견 후 방향 정렬, 재확인 후 위치 추종·준비 유지, 미완료 시간 비용, 종료 벌점 (재확인 전에는 서 있어도 득점이 없다)."""
    near = lambda std: 1.0 - torch.tanh(pos_err / std)
    return (has_mem * REW_HEADING_W * yaw_err + rechecked * (REW_POS_COARSE_W * near(REW_POS_COARSE_STD) + REW_POS_FINE_W * near(REW_POS_FINE_STD))
            + torch.where(ready_done, REW_READY_RATE, REW_UNSEEN_RATE) + terminated * REW_TERMINATION)


def boxes_touching_obb(body_pos_w: torch.Tensor, body_quat_w: torch.Tensor, corners_local: torch.Tensor, lo_hi: tuple[torch.Tensor, torch.Tensor],
                       box_pos_w: torch.Tensor, box_sizes: torch.Tensor) -> torch.Tensor:
    """링크 충돌상자가 환경별 상자와 겹친 환경 [N] (상자 월드 3축 + 링크 로컬 3축 분리축 검사)."""
    pos, rot = body_pos_w[:, :, None], V.quat_to_mat(body_quat_w)
    pts, center, half = pos + corners_local @ rot.mT, box_pos_w[:, None], 0.5 * box_sizes[:, None, None]
    local = (center[:, None] + UNIT_CUBE.to(pos.device) * box_sizes[:, None, None, None] - pos) @ rot  # 링크 좌표의 상자 꼭짓점
    world_hit = (pts.amin(2) < center + half) & (pts.amax(2) > center - half)
    return (world_hit & (local.amin(2) < lo_hi[1]) & (local.amax(2) > lo_hi[0])).all(-1).any(-1)


def build_nav_ppo_runner_dict(max_iterations: int = NAV_MAX_ITERATIONS) -> dict:
    """공식 Isaac Lab NavigationEnvPPORunnerCfg 하이퍼파라미터의 rsl_rl PPO 설정을 반환한다."""
    return {
        "seed": S.PPO_SEED, "num_steps_per_env": 24, "max_iterations": max_iterations, "save_interval": 100, "experiment_name": "k1_rev3_nav",
        "run_name": "", "logger": "tensorboard", "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "policy": {"class_name": "ActorCritic", "init_noise_std": NAV_INIT_NOISE_STD, "noise_std_type": "log", "actor_obs_normalization": False,
                   "critic_obs_normalization": False, "actor_hidden_dims": [128, 128], "critic_hidden_dims": [128, 128], "activation": "elu"},
        "algorithm": {"class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2, "entropy_coef": 0.0,
                      "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1.0e-3, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0},
    }
