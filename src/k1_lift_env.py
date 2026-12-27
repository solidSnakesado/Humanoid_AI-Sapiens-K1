"""K1 Phase 2 환경: 스쿼트 → 양손 평면 마찰 파지 → 수평 들기 → 완전 기립 (물리 200Hz, 제어 50Hz, K1SquatEnv 안전 가드 상속)."""

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    matrix_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_inv, quat_mul, sample_uniform, subtract_frame_transforms, yaw_quat)
import k1_cam_cfg as K
import k1_lift_cfg as L
import k1_squat_cfg as S
import k1_squat_env as Q
import k1_walk_cfg as W
from k1_lift_rewards import LiftStageJudge, compute_lift_rewards, lift_metrics, sample_box_start
from k1_policy_bridge import YIELD_ROUND_TOL
from k1_walk_selfcontact import add_self_contact_sensors


@configclass
class K1LiftSceneCfg(Q.K1SquatSceneCfg):
    """공식 스쿼트 씬에 크기 3종 상자(환경 번호 순 배정)와 상자-로봇 링크별 접촉 센서를 더한 씬."""
    box = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Box", init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5 * S.ENV_SPACING, 0.0, max(K.DEFAULT_BOX_SIZES_M))),
        spawn=sim_utils.MultiAssetSpawnerCfg(random_choice=False, activate_contact_sensors=True, collision_props=sim_utils.CollisionPropertiesCfg(),
            assets_cfg=[sim_utils.CuboidCfg(size=(s, s, s), physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=L.EVAL_BOX_FRICTION, dynamic_friction=L.EVAL_BOX_FRICTION)) for s in K.DEFAULT_BOX_SIZES_M],
            mass_props=sim_utils.MassPropertiesCfg(mass=L.EVAL_MASS_KG), rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False, disable_gravity=False, max_depenetration_velocity=S.MAX_DEPENETRATION_VEL,
                solver_position_iteration_count=S.SOLVER_POS_ITERS, solver_velocity_iteration_count=S.SOLVER_VEL_ITERS)))
    # 센서 바디가 상자이므로 force_matrix_w는 각 로봇 링크가 상자에 준 힘이다 (ContactSensorData: 센서 바디에 작용하는 법선력)
    box_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Box", history_length=S.DECIMATION,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/" + b for b in L.HAND_BODIES + L.NONHAND_LINKS])


@configclass
class K1LiftEventsCfg(Q.K1SquatEventsCfg):
    """공식 로봇 마찰·무게중심 랜덤화에 상자 질량·마찰을 더한 학습용 이벤트 (파지 중 밀기 외란은 명세에 없어 끈다)."""
    push_robot = None
    box_mass = EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("box"), "mass_distribution_params": L.TRAIN_MASS_RANGE_KG, "operation": "abs"})
    box_material = EventTermCfg(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("box"), "num_buckets": S.FRICTION_BUCKETS, "static_friction_range": L.TRAIN_BOX_FRICTION,
        "dynamic_friction_range": L.TRAIN_BOX_FRICTION, "restitution_range": W.WALK_RESTITUTION, "make_consistent": True})


@configclass
class K1LiftEnvCfg(Q.K1SquatEnvCfg):
    """K1 23 DOF 상자 들기 DirectRLEnv 설정 (환경마다 상자 크기가 달라 물리 복제를 끈다)."""
    episode_length_s: float = L.LIFT_EPISODE_LENGTH_S
    observation_space: int = L.POLICY_OBS_DIM
    state_space: int = L.CRITIC_OBS_DIM
    scene: K1LiftSceneCfg = K1LiftSceneCfg(num_envs=L.LIFT_NUM_ENVS, env_spacing=S.ENV_SPACING, replicate_physics=False)
    events: K1LiftEventsCfg | None = K1LiftEventsCfg()


def make_lift_env_cfg(num_envs: int = L.LIFT_NUM_ENVS, eval_mode: bool = False) -> K1LiftEnvCfg:
    """학습·평가 설정을 만든다. 자기접촉 센서는 정식 평가 대수 이하의 평가에서만 붙인다."""
    cfg = K1LiftEnvCfg(eval_mode=eval_mode)
    cfg.scene.num_envs = num_envs
    cfg.scene.ground.collision_group = -1  # 물리 복제를 끄면 환경 간 충돌 필터가 걸리므로 바닥은 전역 충돌 그룹이어야 한다
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True  # 공식 자기충돌 설정 (cyclo_lab K1_rev1.py)
    if eval_mode and num_envs <= L.EVAL_NUM_ENVS:
        add_self_contact_sensors(cfg.scene, S.DECIMATION)
    return cfg


class K1LiftEnv(Q.K1SquatEnv):
    """공식 스쿼트 참조에 상자·양손 참조를 결합한 들기 환경. 목표각 소프트 한계·200Hz 발목 항복 클램핑은 K1SquatEnv 것을 그대로 쓴다."""

    def __init__(self, cfg: K1LiftEnvCfg):
        n, dev, zeros = cfg.scene.num_envs, cfg.sim.device, lambda *shape: torch.zeros(cfg.scene.num_envs, *shape, device=cfg.sim.device)
        self.start = {"yaw": zeros(), "feet": zeros(3), "hand_pos": zeros(2, 3), "hand_quat": zeros(2, 4)}  # 리셋 순간의 로봇 상태
        self.box_pos0, self.est_box_pos0, self.box_yaw0, self.box_size = zeros(3), zeros(3), zeros(), zeros() + K.DEFAULT_BOX_SIZES_M[0]
        self.drop_cnt, self.sub_viol, self.sub_ratio, self.last_hold = zeros().long(), zeros().long(), zeros(), zeros()
        self.press, self.f_hands, self.log_vals = zeros(2), zeros(2, 3), dict.fromkeys(("press_n", "rise_m", "tilt_deg"), 0.0)
        self.anchor_sel, self.has_self_contact = L.LIFT_BODY_NAMES.index(S.ANCHOR_BODY), cfg.eval_mode and n <= L.EVAL_NUM_ENVS
        super().__init__(cfg)
        self.box, self.box_contact, jn = self.scene["box"], self.scene["box_contact"], self.robot.joint_names
        self.body_ids, self.lower_ids = (torch.tensor([names.index(x) for x in picks], device=dev) for names, picks in (
            (self.robot.body_names, L.LIFT_BODY_NAMES), (jn, L.LOWER_JOINTS)))
        self.stand_pos = torch.tensor([W.WALK_DEFAULT_JOINT_POS.get(j, 0.0) for j in jn], device=dev)  # Phase 1-C가 끝나는 보행 기립 자세
        view, stage = self.box.root_physx_view, sim_utils.get_current_stage()
        self.box_size[:] = torch.tensor([stage.GetPrimAtPath(f"{p}/geometry/mesh").GetAttribute("size").Get() for p in view.prim_paths])  # 실제 배정된 크기
        self.size_idx = L.size_index(self.box_size)
        self.obs_noise = torch.tensor(L.OBS_NOISE, device=dev) * (not cfg.eval_mode)
        self.box_props = torch.stack([view.get_masses()[:, 0], view.get_material_properties()[:, 0, 0]], -1).to(dev)  # 질량 [kg], 마찰
        self.judge, write = LiftStageJudge(self.size_idx), self.scene.write_data_to_sim
        self.scene.write_data_to_sim = lambda: (write(), self._watch_ankle())  # 200Hz 전 서브스텝 발목 항복 토크 감시

    def _watch_ankle(self) -> None:
        """방금 현재 관절각으로 계산된 발목 피치 토크를 물리 진행 전에 항복 한계와 비교해 누적한다."""
        d, ap = self.robot.data, self.ankle_pitch_ids
        ratio = d.applied_torque[:, ap].abs() / self._ankle_yield_limit(d.joint_pos[:, ap])
        self.sub_viol += (ratio > 1.0 + YIELD_ROUND_TOL).sum(-1)
        self.sub_ratio = torch.maximum(self.sub_ratio, ratio.amax(-1))

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        super()._pre_physics_step(torch.nan_to_num(actions))  # 비정상 액션이 실물 목표각이 되지 않게 막는다
        self.sub_viol.zero_(), self.sub_ratio.zero_()

    def _update_reference(self) -> None:
        """스쿼트 참조를 로봇 발·정면에 맞추고, 손 목표를 상자 옆면 손바닥 참조로 바꾼다 (1사이클 뒤에는 최고점에 정지)."""
        d, t, ids, a, z = self.robot.data, self.motion_time, L.REF_IDS, self.anchor_sel, S.Z_AXIS
        sam = self.motion.sample(t.clamp(max=self.motion.duration - S.NORM_EPS))
        moving, zero = (t < self.motion.duration)[:, None], torch.zeros_like(t)
        turn = quat_from_euler_xyz(zero, zero, self.start["yaw"] - L.REF["yaw0"])[:, None].expand(-1, len(ids), -1)
        lift = L.reference_box_and_palms(t, self.box_pos0, self.box_yaw0, self.box_size, self.start)
        pos = quat_apply(turn, sam["body_pos_w"][:, ids] - L.REF["feet0"].to(t.device)) + self.start["feet"][:, None]
        quat = quat_mul(turn, sam["body_quat_w"][:, ids])
        lin, ang = (quat_apply(turn, sam[k][:, ids]) * moving[..., None] for k in ("body_lin_vel_w", "body_ang_vel_w"))
        # 추적 목표는 로봇 몸통의 수평 위치·요에 정렬한다 (cyclo_lab commands.py)
        base = torch.cat([d.body_pos_w[:, self.robot_anchor_id, :z], pos[:, a, z:]], -1)
        d_ori = yaw_quat(quat_mul(d.body_quat_w[:, self.robot_anchor_id], quat_inv(quat[:, a])))[:, None].expand_as(quat)
        body_pos, body_quat = base[:, None] + quat_apply(d_ori, pos - pos[:, a : a + 1]), quat_mul(d_ori, quat)
        for buf, val in ((body_pos, lift["palm_pos"]), (body_quat, lift["palm_quat"]), (lin, lift["palm_lin_vel"]), (ang, 0.0)):
            buf[:, L.HAND_IDS] = val
        self.ref = {"anchor_pos": pos[:, a], "anchor_quat": quat[:, a], "body_pos": body_pos, "body_quat": body_quat, "body_lin_vel": lin, "body_ang_vel": ang,
                    "box_pos": lift["box_pos"], "box_quat": lift["box_quat"], "joint_pos": sam["joint_pos"], "joint_vel": sam["joint_vel"] * moving}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.motion_time += self.step_dt
        self._update_reference()
        d, b, r, z = self.robot.data, self.box.data, self.ref, S.Z_AXIS
        a_pos, a_quat, feet = d.body_pos_w[:, self.robot_anchor_id], d.body_quat_w[:, self.robot_anchor_id], self.body_ids[L.FOOT_IDS]
        bad_h = (r["anchor_pos"][:, z] - a_pos[:, z]).abs() > S.TERM_ANCHOR_HEIGHT
        bad_ori = (quat_apply_inverse(r["anchor_quat"], d.GRAVITY_VEC_W)[:, z] - quat_apply_inverse(a_quat, d.GRAVITY_VEC_W)[:, z]).abs() > S.TERM_ANCHOR_GRAVITY
        bad_foot = ((r["body_pos"][:, L.FOOT_IDS, z] - d.body_pos_w[:, feet, z]).abs() > S.TERM_END_BODY_POS).any(-1)
        rise, ref_rise = (p[:, z] - self.box_pos0[:, z] for p in (b.root_pos_w, r["box_pos"]))
        self.drop_cnt = torch.where((ref_rise >= L.DROP_HEIGHT_M) & (rise < L.DROP_HEIGHT_M), self.drop_cnt + 1, 0)
        bad_drop, bad_vel = self.drop_cnt >= L.DROP_CONSEC_STEPS, (d.joint_vel.abs() > S.TERM_JOINT_VEL).any(-1)
        bad_nan = ~torch.isfinite(torch.cat([d.joint_pos, d.joint_vel, d.root_state_w, b.root_state_w], -1)).all(-1)
        return bad_h | bad_ori | bad_foot | bad_drop | bad_vel | bad_nan, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self) -> torch.Tensor:
        d, b, z, ids = self.robot.data, self.box.data, S.Z_AXIS, self.body_ids
        on_box = self.box_contact.data.force_matrix_w_history[:, :, 0]  # [N, 서브스텝, 링크, 3] 각 링크가 상자에 준 힘, 앞의 두 링크가 왼손·오른손
        self.f_hands = -on_box[:, 0, :2]  # 상자가 손에 준 힘 [N, 2, 3]
        self.press = torch.stack(L.inward_palm_forces(*self.f_hands.unbind(1), b.root_quat_w), -1)
        nonhand, other = (f.norm(dim=-1).amax(1) > S.UNDESIRED_CONTACT_THRESH for f in (on_box[:, :, 2:], self.contact.data.net_forces_w_history[:, :, self.bad_contact_ids]))
        self.step_metrics = sm = lift_metrics(self.press, nonhand, b.root_state_w, self.box_pos0, d.root_pos_w - self.scene.env_origins, self.sub_viol, self.sub_ratio)
        cur = {"anchor_pos": d.body_pos_w[:, self.robot_anchor_id], "anchor_quat": d.body_quat_w[:, self.robot_anchor_id], "body_pos": d.body_pos_w[:, ids],
               "body_quat": d.body_quat_w[:, ids], "body_lin_vel": d.body_lin_vel_w[:, ids], "body_ang_vel": d.body_ang_vel_w[:, ids],
               "joint_pos": d.joint_pos, "joint_limits": d.soft_joint_pos_limits, "joint_acc": d.joint_acc, "torque": d.applied_torque, "action": self.actions,
               "last_action": self.last_actions, "undesired_contacts": other.sum(-1), "f_l": self.press[:, 0], "f_r": self.press[:, 1],
               "box_pos": b.root_pos_w, "box_quat": b.root_quat_w, "nonhand_hit": sm["nonhand_hit"], "tilt": sm["tilt"], "box_ang_vel": sm["box_ang_vel"]}
        lifting = self.motion_time >= L.REF["low_t"]
        self.judge.add(torch.ones_like(lifting), self.reset_terminated, sm)
        if lifting.any():  # 들기 구간 로봇만 평균하고, 없으면 직전 값을 유지한다
            for k, v in (("press_n", self.press.amin(-1)), ("rise_m", sm["box_rise"]), ("tilt_deg", torch.rad2deg(sm["tilt"]))):
                self.log_vals[k] = torch.nan_to_num(v[lifting]).mean()
        self.extras["log"] = {**self.log_vals, "hold_pct": self.last_hold.mean() * 100.0, "ankle_viol": self.sub_viol.sum().float()}
        return torch.nan_to_num(compute_lift_rewards(self.ref, cur, lifting, self.step_dt))

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        DirectRLEnv._reset_idx(self, env_ids)  # 스쿼트 환경의 무작위 시각 초기화는 쓰지 않고 항상 0초 기립 자세에서 시작한다
        n, dev, d, origins = len(env_ids), self.device, self.robot.data, self.scene.env_origins[env_ids]
        self.last_hold[env_ids] = (self.judge.stage3_passed & ~self.judge.fell)[env_ids].float()  # 방금 끝난 에피소드의 유지 성공 여부
        self.judge.reset(env_ids)
        for buf in (self.motion_time, self.drop_cnt, self.actions, self.last_actions, self.press, self.f_hands):
            buf[env_ids] = 0
        noise, jpos = torch.zeros(n, len(S.POSE_AXES), device=dev), self.stand_pos.repeat(n, 1)
        if not self.cfg.eval_mode:  # 공식 리셋 자세·관절각 노이즈 (Phase 1-C는 정지 상태로 끝나므로 속도 노이즈는 넣지 않는다)
            low, high = torch.tensor([S.RESET_POSE_NOISE[k] for k in S.POSE_AXES], device=dev).unbind(-1)
            noise, jpos = sample_uniform(low, high, noise.shape, dev), jpos + sample_uniform(*S.RESET_JOINT_POS_NOISE, jpos.shape, dev)
        root = torch.cat([origins + noise[:, :3], quat_from_euler_xyz(*noise[:, 3:].unbind(-1)), torch.zeros(n, W.ROOT_VEL_DIM, device=dev)], -1)
        root[:, S.Z_AXIS] += W.WALK_INIT_ROOT_Z
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(jpos.clamp(*d.soft_joint_pos_limits[env_ids].unbind(-1)), torch.zeros_like(jpos), None, env_ids)
        # 방금 쓴 자세의 발·손 위치를 읽어 참조 궤적의 출발점과 상자의 최소 거리로 쓴다
        body, quat, yaw, zero = d.body_pos_w[env_ids][:, self.body_ids], d.body_quat_w[env_ids][:, self.body_ids], noise[:, -1], torch.zeros(n, device=dev)
        feet = torch.cat([body[:, L.FOOT_IDS].mean(1)[:, :2], origins[:, 2:]], -1)
        for key, val in (("yaw", yaw), ("feet", feet), ("hand_pos", body[:, L.HAND_IDS]), ("hand_quat", quat[:, L.HAND_IDS])):
            self.start[key][env_ids] = val
        soles = body[:, L.FOOT_IDS, None] + quat_apply(quat[:, L.FOOT_IDS, None].expand(-1, -1, len(L.FOOT_CORNERS), -1), L.FOOT_CORNERS.to(dev).expand(n, 2, -1, -1))
        pos, rel_yaw = sample_box_start(self.box_size[env_ids], root[:, :3], yaw, soles.flatten(1, 2), origins[:, S.Z_AXIS])
        err = 0.0 if self.cfg.eval_mode else sample_uniform(-L.OBS_BOX_POS_NOISE_M, L.OBS_BOX_POS_NOISE_M, pos.shape, dev)
        self.box_pos0[env_ids], self.est_box_pos0[env_ids], self.box_yaw0[env_ids] = pos, pos + err, yaw + rel_yaw
        self.box.write_root_state_to_sim(torch.cat([pos, quat_from_euler_xyz(zero, zero, yaw + rel_yaw), torch.zeros(n, W.ROOT_VEL_DIM, device=dev)], -1), env_ids)
        self._update_reference()

    def _get_observations(self) -> dict[str, torch.Tensor]:
        d, b, n, r, nb = self.robot.data, self.box.data, self.num_envs, self.ref, len(self.body_ids)
        t_pos, t_quat = d.body_pos_w[:, self.robot_anchor_id], d.body_quat_w[:, self.robot_anchor_id]
        rot6 = lambda q: matrix_from_quat(q)[..., :S.ROT6D_COLS].reshape(n, -1)
        heading = 2.0 * torch.atan2(*yaw_quat(t_quat)[:, [3, 0]].unbind(-1))
        progress = (self.motion_time / self.motion.duration).clamp(0.0, 1.0)[:, None]  # 1이면 유지 구간
        ref_cmd = torch.cat([r["joint_pos"][:, self.lower_ids], r["joint_vel"][:, self.lower_ids], progress, (progress >= 1.0).float()], -1)
        ori, ang, grav = rot6(subtract_frame_transforms(t_pos, t_quat, r["anchor_pos"], r["anchor_quat"])[1]), d.root_ang_vel_b, d.projected_gravity_b
        q_rel, dq, rel_yaw = d.joint_pos - self.default_pos, d.joint_vel, self.box_yaw0 - heading
        tail = torch.cat([self.actions, quat_apply_inverse(t_quat, self.est_box_pos0 - t_pos), rel_yaw.sin()[:, None], rel_yaw.cos()[:, None], self.box_size[:, None]], -1)
        b_pos, b_quat = subtract_frame_transforms(t_pos[:, None].expand(-1, nb, -1), t_quat[:, None].expand(-1, nb, -1), d.body_pos_w[:, self.body_ids], d.body_quat_w[:, self.body_ids])
        x_pos, x_quat = subtract_frame_transforms(t_pos, t_quat, b.root_pos_w, b.root_quat_w)
        policy = torch.cat([ref_cmd, ori, ang, grav, q_rel, dq, tail], -1)
        critic = torch.cat([policy, b_pos.reshape(n, -1), rot6(b_quat), x_pos, rot6(x_quat), quat_apply_inverse(t_quat, b.root_lin_vel_w),
                            quat_apply_inverse(t_quat, b.root_ang_vel_w), self.box_props, torch.cat([self.press, quat_apply_inverse(t_quat[:, None].expand(-1, 2, -1), self.f_hands).flatten(1)], -1) / L.PRESS_FORCE_REF_N], -1)
        policy = policy + self.obs_noise * sample_uniform(-1.0, 1.0, policy.shape, self.device)
        return {"policy": torch.nan_to_num(policy), "critic": torch.nan_to_num(critic)}
