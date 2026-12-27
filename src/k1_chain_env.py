"""K1 연속 환경: 탐색·접근·숙여 재확인·정렬(구간 1) → 물리 리셋 없는 즉시 전환 → 앉아 양손으로 들기·기립(구간 2) (물리 200Hz, 제어 50Hz, 탐색 명령 5Hz)."""
import math
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_mul, sample_uniform, yaw_quat
import k1_cam_cfg as K
import k1_lift_cfg as L
import k1_nav_cfg as N
import k1_squat_cfg as S
import k1_walk_cfg as W
from k1_bow_cfg import BowMotionLibrary
from k1_lift_env import K1LiftEnv, K1LiftEnvCfg, make_lift_env_cfg
from k1_nav_env import CAM_SETTLE_SUBSTEPS, EVENT_FLAGS, STATE_FLAGS, STATE_VALUES, K1NavEnv
from k1_policy_bridge import PHASE_EXIT, PHASE_WALK, SQUAT_CYCLE, PolicyBridge, load_rsl_policy
from k1_walk_env import POLICY_TERM_SPECS
from k1_walk_scene import _official_actuators

NAV, LIFT, PHASE_LIFT = 0, 1, PHASE_EXIT + 1  # 구간 번호(탐색·접근, 앉아 들기) 및 정책 연결기 비간섭 들기 구간 표시
NAV_STEPS = round(N.NAV_EPISODE_LENGTH_S / W.WALK_STEP_DT)  # 구간 1 제한 시간의 50Hz 스텝 수
CHAIN_LENGTH_S = N.NAV_EPISODE_LENGTH_S + L.LIFT_EPISODE_LENGTH_S  # 구간 1 60.00 s + 구간 2 7.96 s
QUARTER_TURN = 0.5 * math.pi  # 정육면체 옆면 사이 각도 [rad]
NAV_VALUES = (*(k for k in STATE_VALUES if k != "box_size"), "act_rate", "escape_prev", "escape_gain")  # 실수 상태. 상자 크기는 리셋해도 바뀌지 않는 환경별 실제 크기를 쓴다


def make_chain_env_cfg(num_envs: int = L.LIFT_NUM_ENVS, eval_mode: bool = False, use_camera: bool = False, cam_width: int = K.DEFAULT_CAM_WIDTH, cam_height: int = K.DEFAULT_CAM_HEIGHT) -> K1LiftEnvCfg:
    """들기 환경 설정에 탐색 거리만큼 넓힌 환경 간격, 두 구간을 더한 제한 시간, 필요할 때만 바이저 카메라를 더한다."""
    cfg = make_lift_env_cfg(num_envs, eval_mode)
    cfg.scene.env_spacing, cfg.episode_length_s = S.ENV_SPACING + 2 * K.D435I_DEPTH_RANGE_M[1], CHAIN_LENGTH_S  # 이웃 로봇·상자가 깊이 범위 밖에 있게 한다
    if use_camera:
        cfg.scene.visor_camera = K.make_visor_camera_cfg(cam_width, cam_height)
    return cfg


class FoldedBox:
    """상자 상태의 읽기 전용 보기. 정육면체 4면 대칭으로 로봇이 마주 본 면이 정면이 되게 자세만 90도 단위로 돌려 읽는다 (물리 상태는 그대로)."""
    def __init__(self, asset, num_envs: int, device: torch.device | str):
        self.asset, self.data, self.turn = asset, self, torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(num_envs, 1)

    def __getattr__(self, name: str) -> torch.Tensor:
        return getattr(self.asset.data, name)

    root_quat_w = property(lambda self: quat_mul(self.asset.data.root_quat_w, self.turn))
    root_state_w = property(lambda self: torch.cat([self.root_pos_w, self.root_quat_w, self.root_lin_vel_w, self.root_ang_vel_w], -1))


class K1ChainEnv(K1LiftEnv):
    """환경마다 구간 1과 구간 2를 따로 진행하는 연속 환경. 탐색 계산은 K1NavEnv, 들기 계산은 K1LiftEnv의 함수를 그대로 쓴다."""
    _relative, true_errors, is_ready, _accumulate_contacts = K1NavEnv._relative, K1NavEnv.true_errors, K1NavEnv.is_ready, K1NavEnv._accumulate_contacts
    box_pos_w = property(lambda self: self.box.data.root_pos_w)  # 탐색 계산이 보는 상자는 실제 동적 상자이다
    lifting = property(lambda self: self.stage == LIFT)  # 구간 2 환경 [N]
    nav_tick = property(lambda self: (self.stage == NAV) & (self.episode_length_buf % N.NAV_LOW_DECIMATION == 0))  # 새 탐색 행동을 받을 환경 [N]
    escape_prog = property(lambda self: ((self.robot.data.root_pos_w[:, :2] - self.escape_origin) * self.escape_dir).sum(-1).clamp(0.0, N.BLIND_ESCAPE_DIST_M))  # 탈출 방향으로 나아간 거리 [m]

    def __init__(self, cfg: K1LiftEnvCfg, walk_ckpt: str, squat_ckpt: str, use_camera: bool = False):
        super().__init__(cfg)
        n, dev, names, aabbs = self.num_envs, self.device, self.robot.body_names, K.load_robot_collision_aabbs()
        self.box, self.use_camera, self.default_pos_sim = FoldedBox(self.box, n, dev), use_camera, self.stand_pos
        self.standoff_m, self.with_obstacle, self.obstacle_pos_w = None, False, None  # K1NavEnv 함수가 읽는 선택 기능은 끈다
        self.base_contact_ids, self.head_id = self.contact.find_bodies(list(W.BASE_CONTACT_BODIES))[0], names.index(K.VISOR_PARENT_BODY)
        self.size_table, self.solid_ids = torch.tensor(K.DEFAULT_BOX_SIZES_M, device=dev), [i for i, b in enumerate(names) if b in aabbs]
        self.lo_hi = lo, hi = tuple(torch.tensor([aabbs[names[i]][j] for i in self.solid_ids], device=dev) for j in range(2))
        self.corners = (lo + hi)[:, None] / 2 + N.UNIT_CUBE.to(dev) * (hi - lo)[:, None]  # 링크 충돌상자 꼭짓점 (링크 좌표)
        for name in (*EVENT_FLAGS, *STATE_FLAGS, "walk_step", "handover", "escape_active", *NAV_VALUES):
            setattr(self, name, torch.zeros(n, dtype=torch.float32 if name in NAV_VALUES else torch.bool, device=dev))
        self.stage, self.mode_req, self.best_pts, self.ankle_viol_cnt, self.empty_squat_cnt = torch.zeros(5, n, dtype=torch.long, device=dev)
        self.mem_box_w, self.vel_cmd, self.prev_root_xy, self.escape_origin, self.escape_dir, self.ll_actions, self.prev_act = (
            torch.zeros(n, dim, device=dev) for dim in (S.VEC3_DIM, S.VEC3_DIM, 2, 2, 2, W.NUM_JOINTS, N.NAV_ACTION_DIM))
        self.target_sim, self._substep_idx = self.default_pos_sim.repeat(n, 1), 0
        self.obs_hist = {name: torch.zeros(n, W.OBS_HIST_LEN, dim, device=dev) for name, dim in POLICY_TERM_SPECS}
        walk, squat = (load_rsl_policy(path, m.POLICY_OBS_DIM, m.CRITIC_OBS_DIM, ppo, dev) for path, m, ppo in ((walk_ckpt, W, W.build_walk_ppo_runner_dict()), (squat_ckpt, S, S.build_ppo_runner_dict())))
        self.bridge = PolicyBridge(self.robot, self.default_pos_sim, W.WALK_STEP_DT, N.GAIT_CYCLE_S, walk, squat, dev, BowMotionLibrary(self.robot.joint_names, S.SIM2REAL["step_dt"], dev))  # 숙여 보기는 상체만 숙인다 (들기 참조 self.motion은 공식 스쿼트)
        for act in _official_actuators().values():  # 이 씬의 구동기는 스쿼트 게인이므로 공식 보행 강성·감쇠·관성을 넣는다. 토크 한계(2행)는 전 구간 72.6 / 30.0 N·m를 그대로 둔다
            for row, value in ((0, act.stiffness), (1, act.damping), (3, act.armature)):
                for expr, v in (value if isinstance(value, dict) else {tuple(act.joint_names_expr): value}).items():
                    self.bridge.walk_gains[row, self.robot.find_joints(expr)[0]] = v
        self.bridge.reset()

    def step_chain(self, nav_actions: torch.Tensor, lift_actions: torch.Tensor) -> tuple[dict, dict]:
        """탐색 행동 [N, 4]와 들기 행동 [N, 23]으로 50Hz 한 스텝을 진행하고 (탐색 전이, 들기 전이)를 반환한다. 다음 관측은 obs_buf에 있다."""
        self.step(torch.cat([nav_actions, lift_actions.clamp(-S.PPO_CLIP_ACTIONS, S.PPO_CLIP_ACTIONS)], -1))
        return self.nav_step, self.lift_step

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """들기 행동은 구간 2에만 넣고, 탐색 행동은 5Hz 시점이 된 환경에만 자동 제동·정지 인터록을 거쳐 넣는다 (K1NavEnv와 같은 규칙)."""
        nav_dim, tick, d, self._substep_idx = N.NAV_ACTION_DIM, self.nav_tick, self.robot.data, 0
        super()._pre_physics_step(actions[:, nav_dim:] * self.lifting[:, None])
        for name in (*EVENT_FLAGS, "escape_gain"):  # 사건 표시와 탈출 거리는 탐색 1스텝(0.2 s) 동안 누적한다
            getattr(self, name)[tick] = 0
        cmd, want = N.map_nav_actions(actions[:, :nav_dim])
        act = torch.cat([cmd / N.CMD_HI.to(self.device), want[:, None]], -1)  # 정규화한 정책 출력 (제동 적용 전)
        rate, walking, can = S.REW_ACTION_RATE * (act - self.prev_act).square().sum(-1), self.bridge.phase == PHASE_WALK, self.can_squat()
        want, cmd = (w := want | (~self.has_mem & can)), torch.where((w & can)[:, None], 0.0, cmd)  # 360도 미발견 시 1회 상체 숙임 자동 실행·자동 제동 (소유자 승인 e218)
        level = torch.maximum(N.motion_level(d.root_lin_vel_w, d.root_ang_vel_w), N.motion_level(cmd, cmd))
        valid = tick & can & want & (level <= W.STAND_THRESHOLD)  # 물리 정지 인터록: 실제 움직임과 명령이 모두 정지 임계 이하
        self.just_bad_squat |= tick & walking & want & ~can
        self.mode_req[valid], self.best_pts[valid], self.was_blind_at_squat_start[valid] = SQUAT_CYCLE, 0, True
        cmd[~walking | valid] = 0.0  # 상체 숙임 사이클 동안 정지
        for buf, new in ((self.act_rate, rate), (self.prev_act, act), (self.vel_cmd, cmd), (self.walk_step, walking & ~valid), (self.prev_scan, self.scan_yaw_acc.clamp(max=N.FULL_SCAN_RAD))):
            buf[tick] = new[tick]

    def _apply_action(self) -> None:
        """200Hz: 구간별 목표각을 고른 뒤 전 구간 같은 소프트 관절 한계·94구간 발목 항복 토크로 자른다 (위반은 K1LiftEnv._watch_ankle이 감시)."""
        K1NavEnv._apply_action(self)  # 접촉 누적과 50Hz 보행·숙임 정책 실행 (target_sim 갱신)
        self.robot.set_joint_position_target(self.bridge.clamp_substep_target(torch.where(self.lifting[:, None], self.raw_target, self.target_sim)))

    def can_squat(self) -> torch.Tensor:
        """K1NavEnv 조건에 더해, 상자를 못 찾은 채 상체를 숙이는 정면 확인은 에피소드당 한 번만 허용한다 (소유자 승인 e210)."""
        return K1NavEnv.can_squat(self) & (self.has_mem | (self.empty_squat_cnt == 0))

    def _low_level_step(self) -> None:
        """K1NavEnv의 50Hz 스텝 뒤 사각지대 탈출 상태를 갱신한다: 빈 상체 숙임 → 비어 있음을 본 정면으로 이동 → 서서 한 바퀴 → 못 찾으면 같은 방향으로 재이동 (소유자 승인 e210)."""
        K1NavEnv._low_level_step(self)
        lost, empty, yaw = ~self.has_mem, self.bridge.bend_done & ~self.has_mem, self.prev_yaw  # prev_yaw·prev_root_xy는 방금 갱신된 현재 값이다
        self.empty_squat_cnt += empty
        self.escape_dir[empty] = torch.stack([yaw.cos(), yaw.sin()], -1)[empty]
        start = empty | (lost & ~self.escape_active & (self.empty_squat_cnt > 0) & (self.scan_yaw_acc >= N.FULL_SCAN_RAD))
        self.escape_origin[start], self.escape_prev[start] = self.prev_root_xy[start], 0.0
        self.escape_active = (self.escape_active | start) & lost
        gain = (self.escape_prog - self.escape_prev).clamp(min=0.0) * self.escape_active  # 최대 진행 거리를 넘은 만큼만 세어 왕복 득점을 막는다
        self.escape_prev += gain
        self.escape_gain += gain
        reached = self.escape_active & (self.escape_prog >= N.BLIND_ESCAPE_DIST_M - N.PASS_POS_TOL_M)
        self.scan_yaw_acc[start | reached] = 0.0
        self.escape_active &= ~reached

    def _box_face(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """로봇 요, 로봇 정면에 가장 가까운 상자 옆면의 요, 그 면까지 상자 자세를 접은 회전 [N] [rad] (정육면체 4면 대칭)."""
        yaw, box_yaw = (2.0 * torch.atan2(*yaw_quat(q)[:, [3, 0]].unbind(-1)) for q in (self.robot.data.root_quat_w, self.box.asset.data.root_quat_w))
        fold = torch.round((yaw - box_yaw) / QUARTER_TURN) * QUARTER_TURN
        return yaw, box_yaw + fold, fold

    def _observe_box(self) -> dict[str, torch.Tensor]:
        """K1NavEnv와 같은 바이저 관측. 실제 카메라는 리셋 후 2회 렌더링 전 화면을 버린다."""
        return {**(est := K1NavEnv._observe_box(self)), "detected": est["detected"] & ((self.episode_length_buf * W.WALK_DECIMATION >= CAM_SETTLE_SUBSTEPS) | (not self.use_camera))}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        lift, lift_end = self.lifting, super()._get_dones()[0]  # 들기 시각을 올리고 낙하·과속·넘어짐을 판정한다
        self.motion_time *= lift
        self.hit_box |= (self.box_contact.data.force_matrix_w_history.norm(dim=-1) > S.UNDESIRED_CONTACT_THRESH).flatten(1).any(-1)
        nav_end = K1NavEnv._get_dones(self)[0] | ~torch.isfinite(self.box.data.root_state_w).all(-1)
        self.handover = ~lift & ~nav_end & self.rechecked & self.is_ready()
        end = torch.where(lift, lift_end, nav_end)
        return end, ~end & torch.where(lift, self.motion_time >= L.LIFT_EPISODE_LENGTH_S - 0.5 * self.step_dt, (self.episode_length_buf >= NAV_STEPS) & ~self.handover)  # 0.02초씩 더한 float32 오차에 반 스텝 여유

    def _get_rewards(self) -> torch.Tensor:
        lift, late, lift_rew, (pos_err, yaw_err) = self.lifting, self.reset_time_outs.clone(), super()._get_rewards(), self.true_errors()
        closed = ~lift & ((done := self.reset_terminated | late) | self.handover | (self.episode_length_buf % N.NAV_LOW_DECIMATION == 0))  # 탐색 1스텝이 끝난 환경
        d_pos = (self.prev_pos_err - pos_err) * (self.has_mem & ~self.just_found & self.walk_step)  # 발견 뒤 걸어서 줄인 목표 오차 [m]
        d_scan = (self.scan_yaw_acc.clamp(max=N.FULL_SCAN_RAD) - self.prev_scan).clamp(min=0.0) * self.walk_step  # 발견 전 탐색 회전 [rad]
        rate = N.nav_reward_rate(pos_err, yaw_err, self.has_mem, self.rechecked, self.handover, self.reset_terminated)
        nav_rew = torch.nan_to_num((rate + self.act_rate + N.REW_BAD_SQUAT * self.just_bad_squat) * N.NAV_STEP_DT + N.REW_FIRST_FIND * self.just_found
                                   + N.REW_BLIND_RECHECK * self.just_rechecked + N.REW_PROGRESS_W * (d_pos + self.escape_gain) + N.REW_SCAN_W * d_scan / N.FULL_SCAN_RAD
                                   + self.handover * N.REW_READY_RATE * (N.NAV_EPISODE_LENGTH_S - self.episode_length_buf * self.step_dt).clamp(min=0.0))  # 전환으로 아낀 탐색 시간만큼 보상
        self.prev_pos_err[closed], nxt = pos_err[closed], self._get_observations()  # 리셋·전환 전 상태의 관측 (시간 초과 부트스트랩용)
        self.nav_step, self.lift_step = (
            {"mask": mask, "reward": rew, "done": end, "timeout": late, "next_obs": nxt[key + "policy"], "next_critic": nxt[key + "critic"]}
            for mask, rew, end, key in ((closed, nav_rew, done | self.handover, "nav_"), (lift, lift_rew, done, "")))
        self.info = {"found": self.has_mem.clone(), "rechecked": self.ever_rechecked.clone(), "handover": self.handover, "nav_hit": ~lift & self.reset_terminated & self.hit_box,
                     "nav_fell": ~lift & self.reset_terminated & ~self.hit_box, "pos_err": pos_err, "empty_squat_cnt": self.empty_squat_cnt.clone(), "held": self.judge.stage3_passed & ~self.judge.fell}
        if self.handover.any():
            self._start_lift(self.handover.nonzero().flatten())
        return torch.where(lift, lift_rew, nav_rew * closed)

    def _start_lift(self, ids: torch.Tensor) -> None:
        """물리 상태는 한 값도 쓰지 않고, 지금 로봇·상자 상태를 들기 출발점으로 기록하고 게인만 공식 스쿼트 값으로 바꾼다."""
        d, box, z = self.robot.data, self.box.asset.data, S.Z_AXIS
        body, ground, (yaw, face, fold) = d.body_pos_w[ids][:, self.body_ids], self.scene.env_origins[ids, z:], (x[ids] for x in self._box_face())
        for key, val in (("yaw", yaw), ("feet", torch.cat([body[:, L.FOOT_IDS].mean(1)[:, :z], ground], -1)), ("hand_pos", body[:, L.HAND_IDS]), ("hand_quat", d.body_quat_w[ids][:, self.body_ids][:, L.HAND_IDS])):
            self.start[key][ids] = val
        self.box.turn[ids] = torch.stack([(fold / 2).cos(), 0 * fold, 0 * fold, (fold / 2).sin()], -1)
        self.box_yaw0[ids], self.box_pos0[ids], self.est_box_pos0[ids] = face, box.root_pos_w[ids], torch.cat([self.mem_box_w[ids, :z], ground + 0.5 * self.box_size[ids, None]], -1)  # 숙여 재확인한 기억 위치
        for buf in (self.motion_time, self.drop_cnt, self.actions, self.last_actions, self.press, self.f_hands):
            buf[ids] = 0
        self.judge.reset(ids)
        self.stage[ids], self.bridge.phase[ids], self.bridge.blend_cnt[ids] = LIFT, PHASE_LIFT, self.bridge.blend_steps
        self.bridge._apply_gains()
        self._update_reference()

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        """끝난 환경만 구간 1 처음으로 되돌린다: 로봇은 원점에서 무작위 방향, 상자는 0.75~3.00 m 앞 바닥."""
        DirectRLEnv._reset_idx(self, env_ids)
        n, dev, origins = len(env_ids), self.device, self.scene.env_origins[env_ids]
        yaw, dist, zero = sample_uniform(*N.SPAWN_YAW_RANGE_RAD, (n,), dev), sample_uniform(*N.SPAWN_DIST_RANGE_M, (n,), dev), torch.zeros(n, device=dev)
        pose = lambda x, z, turn: torch.cat([origins + torch.stack([x, zero, z], -1), torch.stack([(turn / 2).cos(), zero, zero, (turn / 2).sin()] + [zero] * W.ROOT_VEL_DIM, -1)], -1)
        self.robot.write_root_state_to_sim(pose(zero, zero + W.WALK_INIT_ROOT_Z, yaw), env_ids)
        self.robot.write_joint_state_to_sim(self.default_pos_sim.expand(n, -1), torch.zeros(n, W.NUM_JOINTS, device=dev), None, env_ids)
        self.box.asset.write_root_state_to_sim(box := pose(dist, 0.5 * self.box_size[env_ids], zero), env_ids)
        for name in (*STATE_FLAGS, *NAV_VALUES, "escape_active", "escape_origin", "escape_dir", "empty_squat_cnt", "mode_req", "best_pts", "mem_box_w", "vel_cmd", "ll_actions", "prev_act", "stage", "motion_time", "drop_cnt", "actions", "last_actions", "press", "f_hands"):
            getattr(self, name)[env_ids] = 0
        self.target_sim[env_ids], self.need_hist_reset[env_ids], self.prev_yaw[env_ids], self.prev_root_xy[env_ids] = self.default_pos_sim, True, yaw, origins[:, :2]
        self.box_pos0[env_ids], self.box.turn[env_ids] = box[:, :3], box.new_tensor([1.0, 0.0, 0.0, 0.0])
        self.judge.reset(env_ids)
        self.bridge.reset(env_ids)  # 보행 게인 복원

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """들기 관측(policy 115, critic 194)과 탐색 관측(nav_policy 21, nav_critic 27)을 함께 만든다. 21번째 값은 남은 탈출 거리 비율이다."""
        left = (1.0 - self.escape_prog / N.BLIND_ESCAPE_DIST_M) * (self.escape_active & ~self.has_mem)
        policy = torch.cat([K1NavEnv._get_observations(self)["policy"], torch.nan_to_num(left)[:, None]], -1)
        return {**super()._get_observations(), "nav_policy": policy, "nav_critic": torch.nan_to_num(torch.cat([policy, self._relative(self.box_pos_w), self.box_size[:, None]], -1))}
