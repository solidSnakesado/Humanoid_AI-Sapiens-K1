"""K1 Rev.3 공식 cyclo_lab 평지 보행 씬·구동기·도메인 랜덤화 및 DirectRLEnv 설정."""

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import k1_squat_cfg as S
import k1_walk_cfg as W
from k1_walk_selfcontact import add_self_contact_sensors


@configclass
class K1WalkSceneCfg(InteractiveSceneCfg):
    """K1 Rev.3 공식 평지 보행 씬 설정 (cyclo_lab flat_env_cfg.py / velocity_env_cfg.py)."""
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", static_friction=S.TERRAIN_FRICTION, dynamic_friction=S.TERRAIN_FRICTION)))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(intensity=S.LIGHT_INTENSITY))
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=S.SKY_LIGHT_INTENSITY))
    robot: ArticulationCfg = ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=S.CONTACT_HISTORY_LEN,
        track_air_time=True, force_threshold=S.UNDESIRED_CONTACT_THRESH)


@configclass
class K1WalkEvalEventsCfg:
    """평가용 이벤트: 바닥 마찰을 학습과 같게 유지하는 재질 설정만 남긴다 (flat_env_cfg.py)."""
    physics_material = EventTermCfg(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"), "num_buckets": S.FRICTION_BUCKETS,
        "static_friction_range": W.WALK_STATIC_FRICTION, "dynamic_friction_range": W.WALK_DYNAMIC_FRICTION,
        "restitution_range": W.WALK_RESTITUTION})


@configclass
class K1WalkEventsCfg(K1WalkEvalEventsCfg):
    """학습용 이벤트: 재질·질량·무게중심·외란 푸시 랜덤화 (cyclo_lab flat_env_cfg.py / velocity_env_cfg.py)."""
    add_base_mass = EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=S.ANCHOR_BODY),
        "mass_distribution_params": W.WALK_MASS_ADD_RANGE, "operation": "add"})
    base_com = EventTermCfg(func=mdp.randomize_rigid_body_com, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=S.ANCHOR_BODY), "com_range": W.WALK_COM_RANGE})
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=W.WALK_PUSH_INTERVAL_S,
        params={"velocity_range": W.WALK_PUSH_VEL_RANGE})


def _sim_cfg() -> sim_utils.SimulationCfg:
    """공식 200Hz PhysX 시뮬레이션 설정을 만든다 (velocity_env_cfg.py)."""
    return sim_utils.SimulationCfg(
        dt=S.SIM_DT, render_interval=W.WALK_DECIMATION,
        physx=sim_utils.PhysxCfg(gpu_max_rigid_patch_count=S.GPU_MAX_RIGID_PATCH_COUNT))


@configclass
class K1WalkEnvCfg(DirectRLEnvCfg):
    """K1 23 DOF 공식 cyclo_lab 평지 보행 DirectRLEnv 설정."""
    eval_mode: bool = False  # 평가 모드 시 질량·CoM·푸시·관측 노이즈·명령 리샘플링 비활성화
    seed: int = S.PPO_SEED
    decimation: int = W.WALK_DECIMATION
    episode_length_s: float = W.WALK_EPISODE_LENGTH_S
    action_space: int = W.NUM_JOINTS
    observation_space: int = W.POLICY_OBS_DIM
    state_space: int = W.CRITIC_OBS_DIM
    sim: sim_utils.SimulationCfg = _sim_cfg()
    scene: K1WalkSceneCfg = K1WalkSceneCfg(num_envs=W.WALK_NUM_ENVS, env_spacing=S.ENV_SPACING)
    events: K1WalkEvalEventsCfg = K1WalkEventsCfg()


def _official_actuators() -> dict:
    """공식 ROBOTIS-GIT/cyclo_lab assets/robots/K1_rev1.py K1_REV1_CFG 구동기 5개 그룹을 원문 그대로 구성한다."""
    a = W.WALK_ARMATURE  # 공식 K1_rev1.py armature=0.01
    return {
        "legs": ImplicitActuatorCfg(  # 공식 ROBOTIS-GIT/cyclo_lab K1_rev1.py actuators['legs']
            joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"],
            effort_limit_sim=W.MAX_TORQUE_QC080, velocity_limit_sim=W.MAX_SPEED_QC080, armature=a,
            stiffness={".*_hip_pitch_joint": 120.0, ".*_hip_roll_joint": 120.0, ".*_hip_yaw_joint": 120.0, ".*_knee_joint": 200.0},  # 공식 K1_rev1.py PD 강성
            damping={".*_hip_pitch_joint": 3.0, ".*_hip_roll_joint": 3.0, ".*_hip_yaw_joint": 3.0, ".*_knee_joint": 5.0}),  # 공식 K1_rev1.py PD 감쇠
        "ankle_pitch": ImplicitActuatorCfg(  # 공식 ROBOTIS-GIT/cyclo_lab K1_rev1.py actuators['ankle_pitch']
            joint_names_expr=[".*_ankle_pitch_joint"],
            effort_limit_sim=W.MAX_TORQUE_QC080, velocity_limit_sim=W.MAX_SPEED_QC080,
            stiffness=20.0, damping=2.0, armature=a),  # 공식 K1_rev1.py PD 게인 (20.0 / 2.0)
        "ankle_roll": ImplicitActuatorCfg(  # 공식 ROBOTIS-GIT/cyclo_lab K1_rev1.py actuators['ankle_roll']
            joint_names_expr=[".*_ankle_roll_joint"],
            effort_limit_sim=W.MAX_TORQUE_QC060, velocity_limit_sim=W.MAX_SPEED_QC060,
            stiffness=20.0, damping=2.0, armature=a),  # 공식 K1_rev1.py PD 게인 (20.0 / 2.0)
        "waist_yaw": ImplicitActuatorCfg(  # 공식 ROBOTIS-GIT/cyclo_lab K1_rev1.py actuators['waist_yaw']
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=W.MAX_TORQUE_QC080, velocity_limit_sim=W.MAX_SPEED_QC080,
            stiffness=120.0, damping=3.0, armature=a),  # 공식 K1_rev1.py PD 게인 (120.0 / 3.0)
        "arms": ImplicitActuatorCfg(  # 공식 ROBOTIS-GIT/cyclo_lab K1_rev1.py actuators['arms']
            joint_names_expr=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint",
                              ".*_elbow_joint", ".*_wrist_roll_joint"],
            effort_limit_sim=W.MAX_TORQUE_QC060, velocity_limit_sim=W.MAX_SPEED_QC060,
            stiffness=40.0, damping=2.0, armature=a),  # 공식 K1_rev1.py PD 게인 (40.0 / 2.0)
    }


def make_walk_env_cfg(num_envs: int = W.WALK_NUM_ENVS, episode_length_s: float = W.WALK_EPISODE_LENGTH_S,
                      eval_mode: bool = False) -> K1WalkEnvCfg:
    """공식 cyclo_lab K1Rev3FlatEnvCfg에 맞춘 학습·평가용 K1WalkEnvCfg를 생성한다."""
    scene = K1WalkSceneCfg(num_envs=num_envs, env_spacing=S.ENV_SPACING)
    scene.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot", soft_joint_pos_limit_factor=W.WALK_SOFT_JOINT_POS_LIMIT_FACTOR,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(S.K1_USD_PATH), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                max_linear_velocity=W.WALK_MAX_LIN_VEL, max_angular_velocity=W.WALK_MAX_ANG_VEL,
                max_depenetration_velocity=W.WALK_MAX_DEPENETRATION_VEL),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=S.SOLVER_POS_ITERS, solver_velocity_iteration_count=S.SOLVER_VEL_ITERS)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, W.WALK_INIT_ROOT_Z), joint_pos=W.WALK_DEFAULT_JOINT_POS),
        actuators=_official_actuators())
    if eval_mode:
        add_self_contact_sensors(scene, W.WALK_DECIMATION)
    return K1WalkEnvCfg(
        eval_mode=eval_mode, decimation=W.WALK_DECIMATION, episode_length_s=episode_length_s,
        action_space=W.NUM_JOINTS, observation_space=W.POLICY_OBS_DIM, state_space=W.CRITIC_OBS_DIM,
        scene=scene, sim=_sim_cfg(), events=K1WalkEvalEventsCfg() if eval_mode else K1WalkEventsCfg())
