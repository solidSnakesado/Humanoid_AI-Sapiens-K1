"""AI Sapiens K1 Rev.3 공식 ROBOTIS-GIT/cyclo_lab 평지 보행 설정·구동기·명령·DR 및 PPO 하이퍼파라미터.

공식 참조 출처:
- https://docs.robotis.com/docs/systems/aisapiens/reinforcement_learning/cyclo_lab/locomotion/
- https://github.com/ROBOTIS-GIT/cyclo_lab (K1_rev1.py, k1_rev3/flat_env_cfg.py, velocity_env_cfg.py, rsl_rl_ppo_cfg.py)
- https://github.com/ROBOTIS-GIT/cyclo_mjlab (velocity_env_cfg.py, k1_rev1/env_cfgs.py, velocity/mdp/rewards.py)
"""

import math
import k1_squat_cfg as S

# 공식 평지 보행 환경·물리 기본값 (ROBOTIS-GIT/cyclo_lab velocity_env_cfg.py / K1_rev1.py / k1_rev3/flat_env_cfg.py)
WALK_NUM_ENVS = 4096  # 공식 평지 보행 병렬 환경 수 (ROBOTIS-GIT/cyclo_lab velocity_env_cfg.py scene.num_envs)
WALK_DECIMATION = 4  # 공식 제어 배율 4 (200Hz 물리 -> 50Hz 제어, ROBOTIS-GIT/cyclo_lab velocity_env_cfg.py)
WALK_STEP_DT = S.SIM_DT * WALK_DECIMATION  # 공식 제어 주기 0.02초 (sim.dt 0.005 * decimation 4, velocity_env_cfg.py)
WALK_EPISODE_LENGTH_S = 20.0  # 공식 평지 보행 에피소드 길이 20.0초 (velocity_env_cfg.py)
WALK_INIT_ROOT_Z = 0.8  # 공식 K1_REV1_CFG 초기 골반 높이 [m] (cyclo_lab K1_rev1.py)
WALK_SOFT_JOINT_POS_LIMIT_FACTOR = 0.9  # 공식 소프트 관절 한계 계수 (cyclo_lab K1_rev1.py)
WALK_MAX_LIN_VEL = 1000.0  # 공식 강체 선속도 상한 [m/s] (cyclo_lab K1_rev1.py K1_REV1_CFG)
WALK_MAX_ANG_VEL = 1000.0  # 공식 강체 각속도 상한 [rad/s] (cyclo_lab K1_rev1.py K1_REV1_CFG)
WALK_MAX_DEPENETRATION_VEL = 1.0  # 공식 관통 해소 속도 상한 [m/s] (cyclo_lab K1_rev1.py K1_REV1_CFG)
BASE_CONTACT_BODIES = (S.ROOT_BODY, S.ANCHOR_BODY)  # 공식 base_contact 종료 링크 (flat_env_cfg.py)
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")  # 공식 양발 링크 (flat_env_cfg.py)

# 공식 K1_REV1_CFG 기본 관절 자세 [rad] (ROBOTIS-GIT/cyclo_lab assets/robots/K1_rev1.py init_state.joint_pos)
WALK_DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint": -0.18, "right_hip_pitch_joint": -0.18,  # 공식 K1_rev1.py .*-hip_pitch_joint
    "left_knee_joint": 0.36, "right_knee_joint": 0.36,  # 공식 K1_rev1.py .*_knee_joint
    "left_ankle_pitch_joint": -0.18, "right_ankle_pitch_joint": -0.18,  # 공식 K1_rev1.py .*_ankle_pitch_joint
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,  # 공식 K1_rev1.py .*_shoulder_pitch_joint
    "left_shoulder_roll_joint": 0.25, "right_shoulder_roll_joint": -0.25,  # 공식 K1_rev1.py shoulder_roll_joint
    "left_elbow_joint": 0.95, "right_elbow_joint": 0.95,  # 공식 K1_rev1.py .*_elbow_joint
    "left_wrist_roll_joint": 0.15, "right_wrist_roll_joint": -0.15,  # 공식 K1_rev1.py wrist_roll_joint
}

# 공식 K1_REV1_CFG 모터 한계·PD 게인·관성 (cyclo_lab K1_rev1.py)
MAX_TORQUE_QC060 = 47.277  # QC060 공식 최대 토크 [N·m] (K1_rev1.py)
MAX_TORQUE_QC080 = 96.864  # QC080 공식 최대 토크 [N·m] (K1_rev1.py)
MAX_SPEED_QC060 = 200.0 * 2.0 * math.pi / 60.0  # QC060 공식 최대 속도 [rad/s] (K1_rev1.py)
MAX_SPEED_QC080 = 110.0 * 2.0 * math.pi / 60.0  # QC080 공식 최대 속도 [rad/s] (K1_rev1.py)
WALK_ARMATURE = 0.01  # 공식 K1_REV1_CFG 전 관절 armature (K1_rev1.py)
WALK_ACTION_SCALE = 0.25  # 공식 액션 스케일 (flat_env_cfg.py K1Rev1ActionsCfg)

# 공식 속도 명령·관측 노이즈·히스토리 (cyclo_lab flat_env_cfg.py)
CMD_RESAMPLE_TIME_S = 10.0  # 속도 명령 재샘플링 주기 10.0초 (flat_env_cfg.py)
REL_STANDING_ENVS = 0.2  # 정지 명령 환경 비율 20% (flat_env_cfg.py)
HEADING_CONTROL_STIFFNESS = 0.5  # 목표 방향 오차 -> wz 비례 게인 (flat_env_cfg.py)
STAND_THRESHOLD = 0.1  # 공식 정지 판정 임계값 (flat_env_cfg.py feet_air_time / feet_single_contact)
WALK_CMD_RANGES = {
    "lin_vel_x": (-0.5, 1.0),
    "lin_vel_y": (-0.5, 0.5),  # 공식 옆걸음 학습 범위 (ROBOTIS-GIT/cyclo_mjlab source/tasks/velocity/velocity_env_cfg.py L107)
    "ang_vel_z": (-1.0, 1.0), "heading": (-math.pi, math.pi),
}  # 공식 학습 명령 범위 [m/s, m/s, rad/s, rad] (옆걸음 외 항목은 ROBOTIS-GIT/cyclo_lab flat_env_cfg.py)
WALK_EVAL_CMD_RANGES = {
    "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.3, 0.3), "ang_vel_z": (-1.0, 1.0),
}  # 동일 비교용 공식 기본 평가 명령 범위 (ROBOTIS-GIT/cyclo_lab flat_env_cfg.py / walk_default sim2real.yaml)
OBS_HIST_LEN = 5  # 공식 정책·크리틱 관측 히스토리 길이 5 (flat_env_cfg.py)
WALK_OBS_NOISE = {
    "base_ang_vel": 0.2, "projected_gravity": 0.05,
    "joint_pos_rel": 0.01, "joint_vel_rel": 1.5,
}  # 공식 정책 관측 균일 노이즈 (flat_env_cfg.py PolicyCfg)
NUM_JOINTS = len(S.ROBOT_JOINT_ORDER)  # K1 23 DOF
POLICY_OBS_DIM = (S.VEC3_DIM * 3 + NUM_JOINTS * 3) * OBS_HIST_LEN  # (3+3+3+23+23+23)*5 = 390
CRITIC_OBS_DIM = (S.VEC3_DIM * 4 + NUM_JOINTS * 3) * OBS_HIST_LEN  # (3+3+3+3+23+23+23)*5 = 405

# 공식 도메인 랜덤화·리셋 노이즈 (cyclo_lab velocity_env_cfg.py / flat_env_cfg.py)
WALK_STATIC_FRICTION = (0.8, 0.8)  # 정지 마찰계수 (flat_env_cfg.py)
WALK_DYNAMIC_FRICTION = (0.6, 0.6)  # 동적 마찰계수 (flat_env_cfg.py)
WALK_RESTITUTION = (0.0, 0.0)  # 반발계수 (velocity_env_cfg.py)
WALK_MASS_ADD_RANGE = (-5.0, 5.0)  # torso_link 추가 질량 [kg] (flat_env_cfg.py)
WALK_COM_RANGE = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)}  # torso_link CoM [m]
WALK_PUSH_INTERVAL_S = (10.0, 15.0)  # 외란 푸시 주기 [s] (flat_env_cfg.py)
WALK_PUSH_VEL_RANGE = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}  # 외란 푸시 속도 [m/s] (velocity_env_cfg.py)
WALK_RESET_POSE_XY = (-0.5, 0.5)  # 리셋 루트 x/y 위치 [m] (velocity_env_cfg.py)
WALK_RESET_POSE_YAW = (-3.14, 3.14)  # 리셋 루트 요 각도 [rad] (velocity_env_cfg.py)
WALK_RESET_VEL_RANGE = (-0.5, 0.5)  # 리셋 루트 6자유도 속도 (velocity_env_cfg.py)
WALK_RESET_JOINT_SCALE = (0.5, 1.5)  # 리셋 관절각 배율 (velocity_env_cfg.py reset_joints_by_scale)
ROOT_VEL_DIM = len(S.POSE_AXES)  # 루트 6자유도 선·각속도 차원
ROOT_QUAT_SLICE = slice(S.VEC3_DIM, S.CSV_ROOT_COLS)  # 루트 쿼터니언 슬라이스 (3:7)
ROOT_VEL_SLICE = slice(S.CSV_ROOT_COLS, S.CSV_ROOT_COLS + ROOT_VEL_DIM)  # 루트 속도 슬라이스 (7:13)

# 공식 평지 보행 PPO 설정 상수 (cyclo_lab k1_rev3/agents/rsl_rl_ppo_cfg.py -> k1_rev1/agents/rsl_rl_ppo_cfg.py)
WALK_PPO_MAX_ITERATIONS = 10000  # 공식 최대 반복 수 10,000회
WALK_PPO_CLIP_ACTIONS = None  # 공식 RslRlOnPolicyRunnerCfg 기본값


def build_walk_ppo_runner_dict(max_iterations: int = WALK_PPO_MAX_ITERATIONS) -> dict:
    """K1 공식 평지 보행 rsl_rl PPO 설정 딕셔너리를 반환한다 (cyclo_lab k1_rev3/agents/rsl_rl_ppo_cfg.py)."""
    return {
        "seed": S.PPO_SEED, "num_steps_per_env": 24, "max_iterations": max_iterations, "save_interval": 100,
        "experiment_name": "k1_rev3_velocity", "run_name": "", "logger": "tensorboard",
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "policy": {
            "class_name": "ActorCritic", "init_noise_std": 1.0, "noise_std_type": "scalar",
            "actor_obs_normalization": False, "critic_obs_normalization": False,
            "actor_hidden_dims": [256, 128, 128], "critic_hidden_dims": [256, 128, 128], "activation": "elu",
        },  # 공식 ROBOTIS-GIT/cyclo_lab k1_rev1/agents/rsl_rl_ppo_cfg.py (은닉층 [256,128,128], ELU, init_std=1.0)
        "algorithm": {
            "class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
            "entropy_coef": 0.008, "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1.0e-3,
            "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0,
        },  # 공식 ROBOTIS-GIT/cyclo_lab k1_rev1/agents/rsl_rl_ppo_cfg.py (PPO 하이퍼파라미터 원문)
    }
