"""AI Sapiens K1 Rev.3 23 DOF BeyondMimic 스쿼트 DirectRLEnv 및 하드웨어 안전 가드."""

import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    matrix_from_quat, quat_apply, quat_apply_inverse, quat_error_magnitude, quat_from_euler_xyz, quat_inv, quat_mul, sample_uniform, subtract_frame_transforms, yaw_quat)
import k1_squat_cfg as C
from k1_squat_motion import SquatMotionLibrary


def _build_policy_obs_scale(jnames: list[str], device: torch.device) -> torch.Tensor:
    """sim2real.yaml의 관측 항목별 scale 배열을 현재 시뮬레이터 관절 순서에 맞춰 결합한다."""
    pjoints, osc = C.SIM2REAL["policy_joints"], C.SIM2REAL["obs_scales"]
    pi = [pjoints.index(n) for n in jnames]
    cmd_sc = [osc["motion_command"][i] for i in pi] + [osc["motion_command"][C.N_DOF + i] for i in pi]
    joint_sc = [osc[k][i] for k in ("joint_pos_rel", "joint_vel_rel", "last_action") for i in pi]
    return torch.tensor(cmd_sc + osc["motion_anchor_ori_b"] + osc["base_ang_vel"] + joint_sc, dtype=torch.float32, device=device)


@configclass
class K1SquatSceneCfg(InteractiveSceneCfg):
    """K1 Rev.3 평지 스쿼트 씬 설정 (cyclo_lab tracking_env_cfg.py / K1_rev3.py)."""
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=C.TERRAIN_FRICTION, dynamic_friction=C.TERRAIN_FRICTION)))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(intensity=C.LIGHT_INTENSITY))
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=C.SKY_LIGHT_INTENSITY))
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot", soft_joint_pos_limit_factor=C.SOFT_JOINT_POS_LIMIT_FACTOR,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(C.K1_USD_PATH), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_linear_velocity=C.MAX_LIN_VEL, max_angular_velocity=C.MAX_ANG_VEL, max_depenetration_velocity=C.MAX_DEPENETRATION_VEL),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=C.SOLVER_POS_ITERS, solver_velocity_iteration_count=C.SOLVER_VEL_ITERS)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=C.SIM2REAL["default_pos"]),
        actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=[".*"], stiffness=C.SIM2REAL["stiffness"], damping=C.SIM2REAL["damping"],
            effort_limit_sim=C.JOINT_EFFORT_LIMIT_SIM, velocity_limit_sim=C.JOINT_VEL_LIMIT_SIM, armature=C.JOINT_ARMATURE_SIM)})
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=C.CONTACT_HISTORY_LEN, track_air_time=True, force_threshold=C.CONTACT_FORCE_THRESHOLD)


@configclass
class K1SquatEventsCfg:
    """K1 공식 BeyondMimic 도메인 랜덤화 (cyclo_lab tracking_env_cfg.py)."""
    physics_material = EventTermCfg(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"), "num_buckets": C.FRICTION_BUCKETS,
        "static_friction_range": C.STATIC_FRICTION_RANGE, "dynamic_friction_range": C.DYNAMIC_FRICTION_RANGE, "restitution_range": C.RESTITUTION_RANGE})
    torso_com = EventTermCfg(func=mdp.randomize_rigid_body_com, mode="startup", params={"asset_cfg": SceneEntityCfg("robot", body_names=C.ANCHOR_BODY), "com_range": C.TORSO_COM_RANGE})
    push_robot = EventTermCfg(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=C.PUSH_INTERVAL_S, params={"velocity_range": C.VELOCITY_NOISE_RANGE})


@configclass
class K1SquatEnvCfg(DirectRLEnvCfg):
    """K1 23 DOF BeyondMimic 스쿼트 DirectRLEnv 설정."""
    seed: int = C.PPO_SEED
    decimation: int = C.DECIMATION
    episode_length_s: float = C.EPISODE_LENGTH_S
    action_space: int = C.N_DOF
    observation_space: int = C.POLICY_OBS_DIM
    state_space: int = C.CRITIC_OBS_DIM
    eval_mode: bool = False  # 평가 모드 시 DR·노이즈 비활성화 및 0초 시작
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=C.SIM_DT, render_interval=C.DECIMATION, physx=sim_utils.PhysxCfg(gpu_max_rigid_patch_count=C.GPU_MAX_RIGID_PATCH_COUNT))
    scene: K1SquatSceneCfg = K1SquatSceneCfg(num_envs=C.DEFAULT_NUM_ENVS, env_spacing=C.ENV_SPACING)
    events: K1SquatEventsCfg | None = K1SquatEventsCfg()


class K1SquatEnv(DirectRLEnv):
    """K1 공식 squat.csv 기반 23 DOF BeyondMimic 스쿼트 환경 및 하드웨어 안전 가드."""
    cfg: K1SquatEnvCfg

    def __init__(self, cfg: K1SquatEnvCfg):
        if cfg.eval_mode:
            cfg.events = None  # 평가 시 외란·DR 제거 (cyclo_lab base_env_cfg.py play_mode)
        super().__init__(cfg)
        self.robot, self.contact, dev = self.scene["robot"], self.scene["contact_forces"], self.device
        jn, s2r = self.robot.joint_names, C.SIM2REAL
        self.motion = SquatMotionLibrary(jn, s2r["step_dt"], dev)
        self.tracked_ids = torch.tensor(self.robot.find_bodies(list(C.TRACKED_BODY_NAMES), preserve_order=True)[0], device=dev)
        self.root_idx, self.anchor_idx, self.robot_anchor_id = C.TRACKED_BODY_NAMES.index(C.ROOT_BODY), C.TRACKED_BODY_NAMES.index(C.ANCHOR_BODY), self.robot.body_names.index(C.ANCHOR_BODY)
        self.end_ids, self.bad_contact_ids = torch.tensor([C.TRACKED_BODY_NAMES.index(n) for n in C.END_BODY_NAMES], device=dev), torch.tensor([i for i, n in enumerate(self.contact.body_names) if n not in C.END_BODY_NAMES], device=dev)
        self.ankle_pitch_ids, self.knee_ids = torch.tensor([jn.index(n) for n in C.ANKLE_PITCH_JOINTS], device=dev), torch.tensor([jn.index(n) for n in C.KNEE_JOINTS], device=dev)
        self.default_pos = torch.tensor([s2r["default_pos"][n] for n in jn], device=dev).unsqueeze(0).repeat(self.num_envs, 1)
        self.action_offset = torch.tensor([s2r["action_offset"][n] for n in jn], device=dev).unsqueeze(0).repeat(self.num_envs, 1)
        if not cfg.eval_mode:  # 학습 시작 시 관절 원점 오프셋 DR 적용 (tracking_env_cfg.py ±0.01 rad)
            home_noise = sample_uniform(*C.JOINT_HOME_OFFSET_RANGE, self.default_pos.shape, dev)
            self.default_pos, self.action_offset = self.default_pos + home_noise, self.action_offset + home_noise
        self.action_scale, self.ankle_yield_lut = torch.tensor([s2r["action_scale"][n] for n in jn], device=dev), torch.tensor(C.ANKLE_YIELD_LIMITS_NM, dtype=torch.float32, device=dev)
        self.ankle_kp, self.ankle_kd = torch.tensor([s2r["stiffness"][n] for n in C.ANKLE_PITCH_JOINTS], device=dev), torch.tensor([s2r["damping"][n] for n in C.ANKLE_PITCH_JOINTS], device=dev)
        self.policy_obs_scale = _build_policy_obs_scale(jn, dev)
        self.motion_time, self.actions = torch.zeros(self.num_envs, device=dev), torch.zeros(self.num_envs, cfg.action_space, device=dev)
        self.last_actions, self.raw_target, self.step_metrics = torch.zeros_like(self.actions), self.action_offset.clone(), {}
        self._update_reference()

    def _ankle_yield_limit(self, pitch_rad: torch.Tensor) -> torch.Tensor:
        """발목 피치 각도별 공식 항복 토크 한계를 조회한다 (k1_rev3.yaml / torque_guard.cpp)."""
        idx = torch.floor((torch.rad2deg(pitch_rad) - C.ANKLE_YIELD_FIRST_DEG) / C.ANKLE_YIELD_BIN_DEG).long()
        return self.ankle_yield_lut[idx.clamp(0, len(C.ANKLE_YIELD_LIMITS_NM) - 1)].clamp(max=C.TORQUE_LIMIT_QC080)

    def _update_reference(self) -> None:
        """현재 모션 시각 참조 상태를 보간하고 로봇 앵커 요(yaw)에 정렬한다 (cyclo_lab commands.py)."""
        self.ref = self.motion.sample(self.motion_time)
        ref_pos, ref_quat = self.ref["body_pos_w"] + self.scene.env_origins[:, None, :], self.ref["body_quat_w"]
        a_pos, a_quat = ref_pos[:, self.anchor_idx : self.anchor_idx + 1], ref_quat[:, self.anchor_idx : self.anchor_idx + 1]
        r_pos, r_quat = self.robot.data.body_pos_w[:, self.robot_anchor_id : self.robot_anchor_id + 1], self.robot.data.body_quat_w[:, self.robot_anchor_id : self.robot_anchor_id + 1]
        d_pos = r_pos.clone()
        d_pos[..., C.Z_AXIS] = a_pos[..., C.Z_AXIS]
        d_ori = yaw_quat(quat_mul(r_quat, quat_inv(a_quat))).expand_as(ref_quat)
        self.ref_anchor_pos, self.ref_anchor_quat = a_pos.squeeze(1), a_quat.squeeze(1)
        self.aligned_pos, self.aligned_quat = d_pos + quat_apply(d_ori, ref_pos - a_pos), quat_mul(d_ori, ref_quat)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.last_actions.copy_(self.actions)
        self.actions = actions.clone()  # 필수 버그 방지: 외부 액션 텐서 변조 차단용 clone()
        low, high = self.robot.data.soft_joint_pos_limits.unbind(dim=-1)
        self.raw_target = (self.action_offset + self.action_scale * self.actions).clamp(low, high)

    def _apply_action(self) -> None:
        target = self.raw_target.clone()
        # 발목 피치 각도별 항복 토크 초과 방지: PD 명령 토크가 yield_limits_nm 이하가 되도록 목표각 클램핑
        q_ap, dq_ap = self.robot.data.joint_pos[:, self.ankle_pitch_ids], self.robot.data.joint_vel[:, self.ankle_pitch_ids]
        tau_lim = self._ankle_yield_limit(q_ap)
        target[:, self.ankle_pitch_ids] = target[:, self.ankle_pitch_ids].clamp(q_ap + (-tau_lim + self.ankle_kd * dq_ap) / self.ankle_kp, q_ap + (tau_lim + self.ankle_kd * dq_ap) / self.ankle_kp)
        self.robot.set_joint_position_target(target)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.motion_time += self.step_dt
        self._update_reference()
        d, z = self.robot.data, C.Z_AXIS
        r_pos, r_quat = d.body_pos_w[:, self.robot_anchor_id], d.body_quat_w[:, self.robot_anchor_id]
        bad_h = (self.ref_anchor_pos[:, z] - r_pos[:, z]).abs() > C.TERM_ANCHOR_HEIGHT
        bad_ori = (quat_apply_inverse(self.ref_anchor_quat, d.GRAVITY_VEC_W)[:, z] - quat_apply_inverse(r_quat, d.GRAVITY_VEC_W)[:, z]).abs() > C.TERM_ANCHOR_GRAVITY
        bad_end = ((self.aligned_pos[:, self.end_ids, z] - d.body_pos_w[:, self.tracked_ids[self.end_ids], z]).abs() > C.TERM_END_BODY_POS).any(-1)
        bad_vel = (d.joint_vel.abs() > C.TERM_JOINT_VEL).any(-1)
        bad_nan = ~torch.isfinite(torch.cat([d.joint_pos, d.joint_vel, d.root_pos_w, d.root_quat_w, d.root_lin_vel_w, d.root_ang_vel_w], -1)).all(-1)
        return bad_h | bad_ori | bad_end | bad_vel | bad_nan, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self) -> torch.Tensor:
        d, z = self.robot.data, C.Z_AXIS
        r_apos, r_aquat = d.body_pos_w[:, self.robot_anchor_id], d.body_quat_w[:, self.robot_anchor_id]
        r_bpos, r_bquat = d.body_pos_w[:, self.tracked_ids], d.body_quat_w[:, self.tracked_ids]
        ori_a, ori_b = quat_error_magnitude(self.ref_anchor_quat, r_aquat), quat_error_magnitude(self.aligned_quat, r_bquat)
        rew = (C.REW_ANCHOR_POS[0] * torch.exp(-((self.ref_anchor_pos - r_apos) ** 2).sum(-1) / C.REW_ANCHOR_POS[1] ** 2)
               + C.REW_ANCHOR_ORI[0] * torch.exp(-(ori_a ** 2) / C.REW_ANCHOR_ORI[1] ** 2)
               + C.REW_BODY_POS[0] * torch.exp(-((self.aligned_pos - r_bpos) ** 2).sum(-1).mean(-1) / C.REW_BODY_POS[1] ** 2)
               + C.REW_BODY_ORI[0] * torch.exp(-(ori_b ** 2).mean(-1) / C.REW_BODY_ORI[1] ** 2)
               + C.REW_BODY_LIN_VEL[0] * torch.exp(-((self.ref["body_lin_vel_w"] - d.body_lin_vel_w[:, self.tracked_ids]) ** 2).sum(-1).mean(-1) / C.REW_BODY_LIN_VEL[1] ** 2)
               + C.REW_BODY_ANG_VEL[0] * torch.exp(-((self.ref["body_ang_vel_w"] - d.body_ang_vel_w[:, self.tracked_ids]) ** 2).sum(-1).mean(-1) / C.REW_BODY_ANG_VEL[1] ** 2))
        low, high = d.soft_joint_pos_limits.unbind(dim=-1)
        out_lim = (-(d.joint_pos - low)).clamp(min=0.0) + (d.joint_pos - high).clamp(min=0.0)
        c_force = self.contact.data.net_forces_w_history[:, :, self.bad_contact_ids].norm(dim=-1).clamp_min(C.NORM_EPS).max(dim=1).values
        pen = (C.REW_JOINT_ACC * (d.joint_acc ** 2).sum(-1) + C.REW_JOINT_TORQUE * (d.applied_torque ** 2).sum(-1)
               + C.REW_ACTION_RATE * ((self.actions - self.last_actions) ** 2).sum(-1) + C.REW_JOINT_LIMIT * out_lim.sum(-1)
               + C.REW_UNDESIRED_CONTACT * (c_force > C.UNDESIRED_CONTACT_THRESH).float().sum(-1))
        pelvis_err = (d.root_pos_w[:, z] - (self.ref["body_pos_w"][:, self.root_idx, z] + self.scene.env_origins[:, z])).abs()
        ap_pos, ap_tau = d.joint_pos[:, self.ankle_pitch_ids], d.applied_torque[:, self.ankle_pitch_ids].abs()
        ap_lim = self._ankle_yield_limit(ap_pos).clamp_min(C.NORM_EPS)
        ap_ratio = ap_tau / ap_lim
        self.step_metrics = {
            "pelvis_err": pelvis_err, "ori_err": ori_a, "knees": d.joint_pos[:, self.knee_ids].mean(-1), "phase": torch.remainder(self.motion_time, self.motion.duration),
            "ap_pos_abs": ap_pos.abs(), "ap_ratio": ap_ratio, "ap_viol": ap_tau > ap_lim, "all_tau_ratio": d.applied_torque.abs() / d.joint_effort_limits.clamp_min(C.NORM_EPS)}
        self.extras["log"] = {"pelvis_height_err_m": pelvis_err.mean(), "anchor_ori_err_rad": ori_a.mean(), "ankle_yield_ratio": ap_ratio.max(), "ankle_yield_viol_count": (ap_tau > ap_lim).float().sum()}
        return (rew + pen) * self.step_dt

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        super()._reset_idx(env_ids)
        n, dev, r_i, v3 = len(env_ids), self.device, self.root_idx, C.VEC3_DIM
        self.motion_time[env_ids] = 0.0 if self.cfg.eval_mode else sample_uniform(0.0, self.motion.duration, (n,), dev)
        ref = self.motion.sample(self.motion_time[env_ids])
        r_pos, r_quat = ref["body_pos_w"][:, r_i] + self.scene.env_origins[env_ids], ref["body_quat_w"][:, r_i].clone()
        r_lin, r_ang, jpos, jvel = ref["body_lin_vel_w"][:, r_i].clone(), ref["body_ang_vel_w"][:, r_i].clone(), ref["joint_pos"].clone(), ref["joint_vel"].clone()
        if not self.cfg.eval_mode:
            pr, vr = torch.tensor([C.RESET_POSE_NOISE[k] for k in C.POSE_AXES], device=dev), torch.tensor([C.VELOCITY_NOISE_RANGE[k] for k in C.POSE_AXES], device=dev)
            pn, vn = sample_uniform(pr[:, 0], pr[:, 1], (n, len(C.POSE_AXES)), dev), sample_uniform(vr[:, 0], vr[:, 1], (n, len(C.POSE_AXES)), dev)
            r_pos, r_quat = r_pos + pn[:, :v3], quat_mul(quat_from_euler_xyz(*pn[:, v3:].unbind(-1)), r_quat)
            r_lin, r_ang, jpos = r_lin + vn[:, :v3], r_ang + vn[:, v3:], jpos + sample_uniform(*C.RESET_JOINT_POS_NOISE, jpos.shape, dev)
        low, high = self.robot.data.soft_joint_pos_limits[env_ids].unbind(dim=-1)
        self.robot.write_joint_state_to_sim(jpos.clamp(low, high), jvel, None, env_ids)
        self.robot.write_root_state_to_sim(torch.cat([r_pos, r_quat, r_lin, r_ang], -1), env_ids)
        self.actions[env_ids], self.last_actions[env_ids] = 0.0, 0.0
        self._update_reference()

    def _get_observations(self) -> dict[str, torch.Tensor]:
        d, nb = self.robot.data, len(C.TRACKED_BODY_NAMES)
        r_apos, r_aquat = d.body_pos_w[:, self.robot_anchor_id], d.body_quat_w[:, self.robot_anchor_id]
        cmd = torch.cat([self.ref["joint_pos"], self.ref["joint_vel"]], -1)
        a_pos_b, a_ori_q = subtract_frame_transforms(r_apos, r_aquat, self.ref_anchor_pos, self.ref_anchor_quat)
        a_ori_b = matrix_from_quat(a_ori_q)[..., :C.ROT6D_COLS].reshape(self.num_envs, C.ROT6D_DIM)
        b_pos_b, b_ori_q = subtract_frame_transforms(r_apos[:, None, :].expand(-1, nb, -1), r_aquat[:, None, :].expand(-1, nb, -1), d.body_pos_w[:, self.tracked_ids], d.body_quat_w[:, self.tracked_ids])
        b_ori_b = matrix_from_quat(b_ori_q)[..., :C.ROT6D_COLS].reshape(self.num_envs, nb * C.ROT6D_DIM)
        q_rel, dq_rel, ang_v = d.joint_pos - self.default_pos, d.joint_vel, d.root_ang_vel_b
        critic = torch.cat([cmd, a_pos_b, a_ori_b, b_pos_b.reshape(self.num_envs, -1), b_ori_b, d.root_lin_vel_b, ang_v, q_rel, dq_rel, self.actions], -1)
        if not self.cfg.eval_mode:
            a_ori_b, ang_v, q_rel, dq_rel = (x + sample_uniform(-s, s, x.shape, self.device) for x, s in ((a_ori_b, C.OBS_NOISE_ANCHOR_ORI), (ang_v, C.OBS_NOISE_ANG_VEL), (q_rel, C.OBS_NOISE_JOINT_POS), (dq_rel, C.OBS_NOISE_JOINT_VEL)))
        return {"policy": torch.cat([cmd, a_ori_b, ang_v, q_rel, dq_rel, self.actions], -1) * self.policy_obs_scale, "critic": critic}
