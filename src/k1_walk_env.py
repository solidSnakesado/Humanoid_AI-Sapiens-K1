"""AI Sapiens K1 Rev.3 공식 cyclo_lab 23 DOF 평지 보행 DirectRLEnv (5스텝 히스토리·heading_command·DR)."""

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul, sample_uniform, wrap_to_pi, yaw_quat
import k1_squat_cfg as S
import k1_walk_cfg as W
import k1_walk_rewards as R
from k1_walk_scene import K1WalkEnvCfg
from k1_walk_selfcontact import SelfContactStats

CMD_KEYS = ("lin_vel_x", "lin_vel_y", "ang_vel_z")  # 속도 명령 벡터 축 순서
POLICY_TERM_SPECS = (
    ("base_ang_vel", S.VEC3_DIM), ("projected_gravity", S.VEC3_DIM), ("velocity_commands", S.VEC3_DIM),
    ("joint_pos_rel", W.NUM_JOINTS), ("joint_vel_rel", W.NUM_JOINTS), ("actions", W.NUM_JOINTS),
)  # 공식 K1Rev1ObservationsCfg.PolicyCfg 항 순서 및 차원


def _push_hist(buf: torch.Tensor, val: torch.Tensor, rst: torch.Tensor) -> None:
    """관측 히스토리 버퍼를 1스텝 시프트하거나 리셋 환경에 현재 값으로 초기화한다."""
    keep = ~rst
    if keep.any():
        buf[keep, :-1], buf[keep, -1] = buf[keep, 1:].clone(), val[keep]
    if rst.any():
        buf[rst] = val[rst].unsqueeze(1).expand(-1, buf.shape[1], -1)


class K1WalkEnv(DirectRLEnv):
    """공식 cyclo_lab K1Rev3FlatEnvCfg 기준 23 DOF 평지 보행 학습·평가 환경."""
    cfg: K1WalkEnvCfg

    def __init__(self, cfg: K1WalkEnvCfg):
        super().__init__(cfg)
        self.robot, self.contact = self.scene["robot"], self.scene["contact_forces"]
        dev, n = self.device, self.num_envs
        self.base_contact_ids = torch.tensor(self.contact.find_bodies(list(W.BASE_CONTACT_BODIES))[0], device=dev)
        self.default_pos_sim = self.robot.data.default_joint_pos[0].clone()
        self.cmd = torch.zeros(n, S.VEC3_DIM, device=dev)
        self.pending_cmd = torch.zeros(n, S.VEC3_DIM, device=dev)
        self.heading_target = torch.zeros(n, device=dev)
        self.is_standing_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cmd_time_left = torch.full((n,), W.CMD_RESAMPLE_TIME_S, device=dev)
        self.actions = torch.zeros(n, W.NUM_JOINTS, device=dev)
        self.last_actions = torch.zeros(n, W.NUM_JOINTS, device=dev)
        self.target_sim = self.default_pos_sim.unsqueeze(0).repeat(n, 1)

        self.obs_hist = {name: torch.zeros(n, W.OBS_HIST_LEN, dim, device=dev) for name, dim in POLICY_TERM_SPECS}
        self.critic_hist = {name: torch.zeros(n, W.OBS_HIST_LEN, dim, device=dev) for name, dim in POLICY_TERM_SPECS}
        self.lin_vel_hist = torch.zeros(n, W.OBS_HIST_LEN, S.VEC3_DIM, device=dev)
        self.rew_idx = R.init_reward_indices(self)
        self.need_hist_reset = torch.ones(n, dtype=torch.bool, device=dev)
        self._obs_dirty, self._last_obs = True, None
        self.self_contact = SelfContactStats(self.scene, dev) if cfg.eval_mode else None
        self.step_metrics = {}

    def set_velocity_command(self, vx: float, vy: float, wz: float) -> None:
        """평가 시 공식 명령 범위 안으로 클램핑해 다음 스텝 대기 명령을 갱신한다."""
        for i, (k, v) in enumerate(zip(CMD_KEYS, (vx, vy, wz))):
            lo, hi = W.WALK_CMD_RANGES[k]
            self.pending_cmd[:, i] = max(lo, min(hi, float(v)))

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        """공식 K1Rev1CommandsCfg대로 선속도·목표 방향·정지 비율(20%)을 추출한다."""
        n, dev = len(env_ids), self.device
        for i, k in enumerate(CMD_KEYS):
            self.pending_cmd[env_ids, i] = sample_uniform(*W.WALK_CMD_RANGES[k], (n,), dev)
        self.heading_target[env_ids] = sample_uniform(*W.WALK_CMD_RANGES["heading"], (n,), dev)
        stand = sample_uniform(0.0, 1.0, (n,), dev) < W.REL_STANDING_ENVS
        self.is_standing_env[env_ids] = stand
        self.pending_cmd[env_ids[stand]] = 0.0
        self.cmd_time_left[env_ids] = W.CMD_RESAMPLE_TIME_S

    def _update_heading_command(self) -> None:
        """공식 heading_command=True: 목표 방향 오차로 회전 명령 wz를 매 스텝 갱신한다."""
        lo, hi = W.WALK_CMD_RANGES["ang_vel_z"]
        err = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
        wz = (W.HEADING_CONTROL_STIFFNESS * err).clamp(lo, hi)
        self.cmd[:, S.Z_AXIS] = torch.where(self.is_standing_env, 0.0, wz)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.last_actions.copy_(self.actions)
        self.actions = actions.clone()
        self.target_sim = self.actions * W.WALK_ACTION_SCALE + self.default_pos_sim
        self._obs_dirty = True

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self.target_sim)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        c_force = self.contact.data.net_forces_w_history[:, :, self.base_contact_ids].norm(dim=-1).max(dim=1).values
        base_contact = (c_force > S.UNDESIRED_CONTACT_THRESH).any(-1)  # 공식 base_contact(pelvis, torso_link) > 1.0 N
        return base_contact, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self) -> torch.Tensor:
        d, z = self.robot.data, S.Z_AXIS
        vel_yaw = quat_apply_inverse(yaw_quat(d.root_quat_w), d.root_lin_vel_w)
        ang_z = d.root_ang_vel_w[:, z].clone()
        self.step_metrics = {
            "vel_xy": vel_yaw[:, :z], "ang_z": ang_z, "cmd": self.cmd.clone(),
            "root_xy": d.root_pos_w[:, :z].clone(),
        }
        if self.self_contact is not None:
            self.step_metrics["self_contact"] = self.self_contact.pair_forces()
        self.extras["log"] = {
            "lin_vel_err_mps": (self.cmd[:, :z] - vel_yaw[:, :z]).norm(dim=-1).mean(),
            "ang_vel_err_rps": (self.cmd[:, z] - ang_z).abs().mean(),
        }
        return R.compute_walk_rewards(self, vel_yaw)

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        super()._reset_idx(env_ids)
        n, dev, data = len(env_ids), self.device, self.robot.data
        root = data.default_root_state[env_ids].clone()
        root[:, :S.VEC3_DIM] += self.scene.env_origins[env_ids]
        root[:, :S.Z_AXIS] += sample_uniform(*W.WALK_RESET_POSE_XY, (n, S.Z_AXIS), dev)
        zero, yaw = torch.zeros(n, device=dev), sample_uniform(*W.WALK_RESET_POSE_YAW, (n,), dev)
        root[:, W.ROOT_QUAT_SLICE] = quat_mul(quat_from_euler_xyz(zero, zero, yaw), root[:, W.ROOT_QUAT_SLICE])
        root[:, W.ROOT_VEL_SLICE] += sample_uniform(*W.WALK_RESET_VEL_RANGE, (n, W.ROOT_VEL_DIM), dev)
        self.robot.write_root_state_to_sim(root, env_ids)

        # 공식 reset_joints_by_scale (0.5, 1.5) (velocity_env_cfg.py)
        scale = sample_uniform(*W.WALK_RESET_JOINT_SCALE, (n, W.NUM_JOINTS), dev)
        low, high = data.soft_joint_pos_limits[env_ids].unbind(dim=-1)
        q_init = (data.default_joint_pos[env_ids] * scale).clamp(low, high)
        self.robot.write_joint_state_to_sim(q_init, data.default_joint_vel[env_ids], None, env_ids)
        if not self.cfg.eval_mode:
            self._sample_commands(env_ids)
        self.actions[env_ids], self.last_actions[env_ids] = 0.0, 0.0
        self.need_hist_reset[env_ids], self._obs_dirty = True, True

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if not self._obs_dirty and self._last_obs is not None:
            return self._last_obs
        if not self.cfg.eval_mode:
            self.cmd_time_left -= self.step_dt
            expired = (self.cmd_time_left <= 0.0).nonzero(as_tuple=False).squeeze(-1)
            if len(expired) > 0:
                self._sample_commands(expired)
        self.cmd.copy_(self.pending_cmd)
        if not self.cfg.eval_mode:
            self._update_heading_command()

        d, rst = self.robot.data, self.need_hist_reset
        raw = {
            "base_ang_vel": d.root_ang_vel_b, "projected_gravity": d.projected_gravity_b,
            "velocity_commands": self.cmd, "joint_pos_rel": d.joint_pos - self.default_pos_sim,
            "joint_vel_rel": d.joint_vel, "actions": self.actions,
        }
        for name, _ in POLICY_TERM_SPECS:
            clean, amp = raw[name], W.WALK_OBS_NOISE.get(name)
            noisy = clean + sample_uniform(-amp, amp, clean.shape, self.device) if (amp is not None and not self.cfg.eval_mode) else clean
            _push_hist(self.obs_hist[name], noisy, rst)
            _push_hist(self.critic_hist[name], clean, rst)
        _push_hist(self.lin_vel_hist, d.root_lin_vel_b, rst)
        self.need_hist_reset.zero_()
        self._obs_dirty = False
        policy_obs = torch.cat([self.obs_hist[name].flatten(1) for name, _ in POLICY_TERM_SPECS], dim=-1)
        critic_obs = torch.cat([self.lin_vel_hist.flatten(1)] + [self.critic_hist[name].flatten(1) for name, _ in POLICY_TERM_SPECS], dim=-1)
        self._last_obs = {"policy": policy_obs, "critic": critic_obs}
        return self._last_obs
