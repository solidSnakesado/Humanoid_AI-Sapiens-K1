"""AI Sapiens K1 Rev.3 공식 스쿼트 모방학습 상수·동적 자산 파서 및 안전 한계 설정."""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent  # 현재 저장소 루트 경로
SIM2REAL_YAML = REPO_ROOT / "assets/k1/mimic/squat/params/sim2real.yaml"  # K1 공식 스쿼트 sim2real.yaml
SQUAT_CSV = REPO_ROOT / "assets/k1/mimic/squat/params/squat.csv"  # K1 공식 스쿼트 궤적 CSV

# K1 읽기 전용 참조 자산 루트 (환경변수 K1_STAND_SQUAT_DIR 우선, 기본 ~/isaac/k1_stand_squat)
K1_REF_DIR = Path(os.environ.get("K1_STAND_SQUAT_DIR", Path.home() / "isaac/k1_stand_squat"))
K1_USD_PATH = K1_REF_DIR / "k1.usd"  # K1 공식 USD 자산 (읽기 전용 참조)
AI_SAPIENS_DIR = K1_REF_DIR / "ai_sapiens"  # K1 공식 ai_sapiens 패키지 루트 (읽기 전용 참조)
K1_CONFIG_YAML = AI_SAPIENS_DIR / "ai_sapiens_sim2real/config/k1_config.yaml"  # K1 공식 실물 제어 설정
K1_URDF_PATH = AI_SAPIENS_DIR / "ai_sapiens_description/urdf/k1_rev3/k1.urdf"  # K1 공식 Rev.3 URDF
K1_MJCF_PATH = AI_SAPIENS_DIR / "ai_sapiens_description/mujoco/k1_rev3/k1.xml"  # K1 공식 Rev.3 MJCF


def load_sim2real_params() -> dict:
    """공식 sim2real.yaml에서 관절 속성, 액션 스케일·오프셋, 관측 차원·배율을 동적 로드한다."""
    raw = yaml.safe_load(SIM2REAL_YAML.read_text(encoding="utf-8"))
    joints, props, act = raw["policy_joints"], raw["joint_properties"], raw["actions"]["joint_pos"]
    obs_cfg = raw["observations"]
    return {
        "policy_joints": list(joints),
        "step_dt": float(raw["step_dt"]),
        "default_pos": {j: float(props[j]["default_position"]) for j in joints},
        "stiffness": {j: float(props[j]["stiffness"]) for j in joints},
        "damping": {j: float(props[j]["damping"]) for j in joints},
        "action_scale": {j: float(s) for j, s in zip(joints, act["scale"])},
        "action_offset": {j: float(o) for j, o in zip(joints, act["offset"])},
        "obs_scales": {k: [float(v) for v in c["scale"]] for k, c in obs_cfg.items()},
        "policy_obs_dim": sum(len(c["scale"]) * int(c["history_length"]) for c in obs_cfg.values()),
    }


def _parse_robot_descriptions() -> tuple[tuple[str, ...], str, tuple[str, ...], tuple[str, ...], dict, dict]:
    """공식 k1_config.yaml, k1.urdf, k1.xml에서 관절 순서·루트·무릎·발목·모터·관성을 동적 파싱한다."""
    k1_cfg = yaml.safe_load(K1_CONFIG_YAML.read_text(encoding="utf-8"))
    joint_order = tuple(k1_cfg["robot_joint_order"])
    urdf_root = ET.parse(K1_URDF_PATH).getroot()
    links = {n.get("name") for n in urdf_root.findall("link")}
    children = {j.find("child").get("link") for j in urdf_root.findall("joint")}
    roots = links - children
    if len(roots) != 1:
        raise ValueError(f"URDF 루트 링크가 유일하지 않습니다: {roots}")
    knees = tuple(j.get("name") for j in urdf_root.findall("joint") if "knee" in j.get("name", ""))
    ankle_pitches = tuple(j.get("name") for j in urdf_root.findall("joint") if "ankle_pitch" in j.get("name", ""))
    mj_root = ET.parse(K1_MJCF_PATH).getroot()
    motor_by_joint = {j.get("name"): j.get("class") for j in mj_root.iter("joint") if j.get("name") and j.get("class")}
    armature_by_class = {
        d.get("class"): float(d.find("joint").get("armature"))
        for d in mj_root.findall("./default/default")
        if d.find("joint") is not None and d.find("joint").get("armature") is not None
    }
    return joint_order, next(iter(roots)), knees, ankle_pitches, motor_by_joint, armature_by_class


SIM2REAL = load_sim2real_params()  # K1 공식 sim2real.yaml 파싱 결과
ROBOT_JOINT_ORDER, ROOT_BODY, KNEE_JOINTS, ANKLE_PITCH_JOINTS, JOINT_MOTORS, CLASS_ARMATURE = _parse_robot_descriptions()

# 공간·회전·CSV 구조 상수 (ai_sapiens motion_reference.cpp 및 cyclo_lab observations.py 규격)
VEC3_DIM = 3  # 3차원 공간 벡터(x, y, z) 차원
Z_AXIS = 2  # 3차원 직교좌표 수직(z) 축 인덱스
ROT6D_COLS = 2  # 회전행렬 앞 2열 추출 열 수 (cyclo_lab observations.py mat[..., :2])
ROT6D_DIM = VEC3_DIM * ROT6D_COLS  # 6D 연속 회전 표현 차원 (3 x 2 = 6)
CSV_POS_SLICE = slice(0, 3)  # squat.csv 루트 위치 열 0..2 (motion_reference.cpp)
CSV_QUAT_WXYZ_COLS = (6, 3, 4, 5)  # squat.csv 루트 쿼터니언 xyzw(3..6) -> wxyz 변환 인덱스 (motion_reference.cpp)
CSV_ROOT_COLS = 7  # squat.csv 루트 상태 총 열 수 (위치 3 + 쿼터니언 4, motion_reference.cpp)

SIM_DT = 0.005  # K1 공식 물리 시뮬레이션 간격 200Hz (cyclo_lab tracking_env_cfg.py sim.dt)
DECIMATION = round(SIM2REAL["step_dt"] / SIM_DT)  # 공식 sim2real.yaml step_dt(0.02s) ÷ sim.dt(0.005s) 동적 계산
EPISODE_LENGTH_S = 30.0  # K1 공식 모방 에피소드 길이 30초 (cyclo_lab base_env_cfg.py episode_length_s)
ENV_SPACING = 2.5  # K1 공식 환경 간격 [m] (cyclo_lab tracking_env_cfg.py env_spacing)
DEFAULT_NUM_ENVS = 4096  # K1 공식 기본 병렬 환경 수 (cyclo_lab tracking_env_cfg.py scene.num_envs)
PLAY_NUM_ENVS = 1  # K1 공식 플레이 환경 수 (cyclo_lab base_env_cfg.py play_mode num_envs)
GPU_MAX_RIGID_PATCH_COUNT = 10 * 2**15  # K1 공식 PhysX GPU 패치 수 (cyclo_lab tracking_env_cfg.py)
LIGHT_INTENSITY = 3000.0  # K1 공식 직사광 세기 (cyclo_lab tracking_env_cfg.py light)
SKY_LIGHT_INTENSITY = 1000.0  # K1 공식 하늘광 세기 (cyclo_lab tracking_env_cfg.py sky_light)
CONTACT_HISTORY_LEN = 3  # K1 공식 접촉 센서 이력 길이 (cyclo_lab tracking_env_cfg.py contact_forces)
CONTACT_FORCE_THRESHOLD = 10.0  # K1 공식 접촉 센서 체공 판정 힘 [N] (cyclo_lab tracking_env_cfg.py)
TERRAIN_FRICTION = 1.0  # K1 공식 바닥 마찰계수 (cyclo_lab k1_physics.py isaacsim_physx)
SOLVER_POS_ITERS = 8  # K1 공식 PhysX 위치 솔버 반복 (cyclo_lab K1_rev1.py solver_position_iteration_count)
SOLVER_VEL_ITERS = 4  # K1 공식 PhysX 속도 솔버 반복 (cyclo_lab K1_rev1.py solver_velocity_iteration_count)
MAX_LIN_VEL = 100.0  # K1 공식 강체 선속도 상한 [m/s] (cyclo_lab K1_rev1.py INERTIA_TUNED)
MAX_ANG_VEL = 200.0  # K1 공식 강체 각속도 상한 [rad/s] (cyclo_lab K1_rev1.py INERTIA_TUNED)
MAX_DEPENETRATION_VEL = 1.0  # K1 공식 관통 해소 속도 상한 [m/s] (cyclo_lab K1_rev1.py INERTIA_TUNED)

# K1 공식 모방 추적 링크 14개 및 앵커·말단 링크 (cyclo_lab base_env_cfg.py)
ANCHOR_BODY = "torso_link"  # K1 공식 기준 앵커 링크 (cyclo_lab base_env_cfg.py anchor_body_name)
TRACKED_BODY_NAMES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_rubber_hand",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_rubber_hand",
)
END_BODY_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand",
)

N_DOF = len(SIM2REAL["policy_joints"])  # sim2real.yaml 공식 제어 자유도 (23 DOF)
POLICY_OBS_DIM = SIM2REAL["policy_obs_dim"]  # sim2real.yaml 관측 배율 길이 총합 (124)
CRITIC_OBS_DIM = POLICY_OBS_DIM + 2 * VEC3_DIM + len(TRACKED_BODY_NAMES) * (VEC3_DIM + ROT6D_DIM)  # 크리틱 차원 (tracking_env_cfg.py)

# K1 공식 모터 등급별 토크·속도 한계 및 k1.xml 기반 관절별 매핑 (K1 공식 하드웨어 문서 및 cyclo_lab K1_rev1.py)
MOTOR_TORQUE_LIMITS = {
    "QC080-240-R020-RE": 72.6,  # K1 공식 하드웨어 문서 QC080 토크 한계 [N·m]
    "QC060-200-R020-RE": 30.0,  # K1 공식 하드웨어 문서 QC060 토크 한계 [N·m]
}
MOTOR_VEL_LIMITS = {
    "QC080-240-R020-RE": 110.0 * 2.0 * math.pi / 60.0,  # K1 공식 QC080 최대 속도 110 rpm (cyclo_lab K1_rev1.py)
    "QC060-200-R020-RE": 200.0 * 2.0 * math.pi / 60.0,  # K1 공식 QC060 최대 속도 200 rpm (cyclo_lab K1_rev1.py)
}
JOINT_EFFORT_LIMIT_SIM = {j: MOTOR_TORQUE_LIMITS[m] for j, m in JOINT_MOTORS.items()}  # 관절별 시뮬레이션 토크 한계
JOINT_VEL_LIMIT_SIM = {j: MOTOR_VEL_LIMITS[m] for j, m in JOINT_MOTORS.items()}  # 관절별 시뮬레이션 속도 한계
JOINT_ARMATURE_SIM = {j: CLASS_ARMATURE[m] for j, m in JOINT_MOTORS.items()}  # k1.xml 동적 파싱 로터 관성
TORQUE_LIMIT_QC080 = MOTOR_TORQUE_LIMITS["QC080-240-R020-RE"]  # 발목 피치 상한 클램핑용 QC080 정격 한계
SOFT_JOINT_POS_LIMIT_FACTOR = 0.9  # K1 공식 소프트 관절 각도 한계 비율 (cyclo_lab K1_rev1.py / K1_rev3.py)

# K1 공식 발목 피치 각도별 항복 토크 [N·m] (-47도~+46도 1도 간격 94구간, ai_sapiens_safety_controller/config/k1_rev3.yaml)
ANKLE_YIELD_FIRST_DEG = -47.0  # K1 공식 k1_rev3.yaml first_bin_deg
ANKLE_YIELD_BIN_DEG = 1.0  # K1 공식 k1_rev3.yaml bin_width_deg
ANKLE_YIELD_LIMITS_NM = (
    59.6, 60.4, 61.2, 62.0, 62.8, 63.7, 64.5, 65.4, 66.2, 67.1,
    68.0, 68.9, 69.8, 70.8, 71.7, 72.7, 73.7, 74.7, 75.8, 76.8,
    77.9, 79.0, 80.2, 81.3, 82.5, 83.8, 85.0, 84.9, 84.6, 84.3,
    84.0, 83.3, 82.3, 81.3, 80.3, 79.4, 78.5, 77.6, 76.8, 76.0,
    75.2, 74.4, 73.7, 72.9, 72.2, 71.4, 70.2, 68.8, 67.5, 66.2,
    64.9, 63.7, 62.4, 61.2, 60.0, 58.8, 57.6, 56.4, 55.3, 54.1,
    53.0, 51.8, 50.7, 49.5, 48.0, 46.6, 45.2, 43.8, 42.5, 41.1,
    39.8, 38.5, 37.3, 36.0, 34.8, 33.6, 32.4, 31.2, 30.0, 28.8,
    27.7, 26.5, 25.4, 24.3, 23.2, 22.0, 20.9, 19.8, 18.8, 17.7,
    16.6, 15.5, 14.4, 13.3,
)  # K1 공식 k1_rev3.yaml yield_limits_nm

# K1 공식 BeyondMimic 보상·종료·노이즈·DR 설정 (cyclo_lab tracking_env_cfg.py / base_env_cfg.py)
REW_ANCHOR_POS, REW_ANCHOR_ORI = (0.5, 0.3), (0.5, 0.4)  # 앵커 위치(w=0.5,std=0.3)·자세(w=0.5,std=0.4)
REW_BODY_POS, REW_BODY_ORI = (1.0, 0.3), (1.0, 0.4)  # 링크 위치(w=1.0,std=0.3)·자세(w=1.0,std=0.4)
REW_BODY_LIN_VEL, REW_BODY_ANG_VEL = (1.0, 1.0), (1.0, 3.14)  # 링크 선속도(std=1.0)·각속도(std=3.14)
REW_JOINT_ACC, REW_JOINT_TORQUE = -2.5e-7, -1.0e-5  # 관절 가속도(-2.5e-7)·토크(-1e-5) L2 가중치
REW_ACTION_RATE, REW_JOINT_LIMIT = -0.1, -10.0  # 액션 변화율(-0.1)·관절 한계 초과(-10.0) 가중치
REW_UNDESIRED_CONTACT, UNDESIRED_CONTACT_THRESH = -0.1, 1.0  # 비허용 접촉 벌점(-0.1) 및 임계 힘(1.0 N)
TERM_ANCHOR_HEIGHT, TERM_ANCHOR_GRAVITY = 0.25, 0.8  # 종료: 앵커 높이(0.25m)·중력 투영(|Δg_z|>0.8)
TERM_END_BODY_POS, TERM_JOINT_VEL = 0.25, 100.0  # 종료: 말단 높이(0.25m)·관절 속도 폭주(100.0 rad/s)
OBS_NOISE_ANCHOR_ORI, OBS_NOISE_ANG_VEL = 0.05, 0.2  # 관측 노이즈: 앵커 자세(0.05)·각속도(0.2 rad/s)
OBS_NOISE_JOINT_POS, OBS_NOISE_JOINT_VEL = 0.01, 0.5  # 관측 노이즈: 관절각(0.01 rad)·관절속도(0.5 rad/s)
STATIC_FRICTION_RANGE, DYNAMIC_FRICTION_RANGE = (0.3, 1.6), (0.3, 1.2)  # 정지·동적 마찰계수 DR
RESTITUTION_RANGE, FRICTION_BUCKETS = (0.0, 0.5), 64  # 반발계수 DR 및 버킷 수(64)
JOINT_HOME_OFFSET_RANGE = (-0.01, 0.01)  # 관절 원점 오프셋 DR [rad]
TORSO_COM_RANGE = {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}  # 상체 무게중심 DR [m]
PUSH_INTERVAL_S = (1.0, 3.0)  # 외란 밀기 주기 [s]
VELOCITY_NOISE_RANGE = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78),
}  # K1 공식 외란·리셋 속도 노이즈 범위 (tracking_env_cfg.py VELOCITY_RANGE)
RESET_POSE_NOISE = {
    "x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01),
    "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2),
}  # K1 공식 리셋 자세 노이즈 (tracking_env_cfg.py reset_pose_noise)
POSE_AXES = tuple(RESET_POSE_NOISE.keys())  # 6자유도 자세·속도 축 키 튜플
RESET_JOINT_POS_NOISE = (-0.1, 0.1)  # K1 공식 리셋 관절각 노이즈 [rad]

# K1 공식 BeyondMimic PPO 하이퍼파라미터 (cyclo_lab beyondmimic/config/k1_rev1/agents/rsl_rl_ppo_cfg.py)
PPO_SEED = 42  # Isaac Lab 공식 기본 시드 (isaaclab_rl rl_cfg.py RslRlBaseRunnerCfg.seed)
PPO_MAX_ITERATIONS = 30000  # 공식 최대 반복 수 (rsl_rl_ppo_cfg.py)
PPO_CLIP_ACTIONS = 10.0  # 액션 클리핑 한계 (rsl_rl_ppo_cfg.py)
NORM_EPS = 1.0e-6  # K1 공식 쿼터니언·벡터 노름 하한 (ai_sapiens motion_reference.cpp 1.0e-6f)


def build_ppo_runner_dict(max_iterations: int = PPO_MAX_ITERATIONS) -> dict:
    """K1 공식 BeyondMimic rsl_rl 3.1.2 PPO 설정 딕셔너리를 반환한다 (cyclo_lab rsl_rl_ppo_cfg.py)."""
    return {
        "seed": PPO_SEED, "num_steps_per_env": 24, "max_iterations": max_iterations, "save_interval": 500,
        "clip_actions": PPO_CLIP_ACTIONS, "experiment_name": "k1_squat", "run_name": "", "logger": "tensorboard",
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "policy": {
            "class_name": "ActorCritic", "init_noise_std": 1.0, "noise_std_type": "log",
            "actor_obs_normalization": False, "critic_obs_normalization": False,
            "actor_hidden_dims": [512, 256, 128], "critic_hidden_dims": [512, 256, 128], "activation": "elu",
        },  # 은닉층 [512,256,128], ELU, init_std=1.0, log std (rsl_rl_ppo_cfg.py)
        "algorithm": {
            "class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
            "entropy_coef": 0.005, "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1.0e-3,
            "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0,
        },  # 공식 PPO 학습률 1e-3 적응형, kl=0.01, ent=0.005, gamma=0.99, lam=0.95, clip=0.2 (rsl_rl_ppo_cfg.py)
    }
