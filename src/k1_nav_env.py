"""K1 Phase 1-C 상위 내비게이션 강화학습 환경: 탐색 → 접근 → 숙여 재확인 → 정렬 → 정지 (상위 5Hz, 하위 50Hz, 물리 200Hz)."""
import math
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import sample_uniform, wrap_to_pi
import k1_cam_cfg as K
import k1_nav_cfg as N
import k1_squat_cfg as S
import k1_vision_detect as V
import k1_walk_cfg as W
from k1_policy_bridge import PHASE_WALK, SQUAT_CYCLE, WALK, PolicyBridge, attach_200hz_safety, load_rsl_policy
from k1_walk_env import POLICY_TERM_SPECS, _push_hist
from k1_walk_scene import K1WalkEnvCfg, K1WalkEvalEventsCfg, make_walk_env_cfg

FAR = K.D435I_DEPTH_RANGE_M[1]  # D435i 최대 깊이 [m]: 이웃 간격과 대기 상자 깊이에 사용
CAM_SETTLE_SUBSTEPS = 2 * W.WALK_DECIMATION  # 리셋 후 깊이 버퍼 갱신에 필요한 2회 렌더링 (eval_vision_look.py와 동일)
EVENT_FLAGS = ("just_found", "just_rechecked", "just_bad_squat", "hit_box", "fell_substep")  # 상위 1스텝 동안의 사건
STATE_FLAGS = ("has_mem", "currently_visible", "rechecked", "ever_rechecked", "was_blind_at_squat_start", "need_hist_reset")
BOX_PRIMS = (*(f"box_{i}" for i in range(len(K.DEFAULT_BOX_SIZES_M))), "obstacle")  # 카메라·재생용 상자 프림 이름
STATE_VALUES = ("mem_staleness", "scan_yaw_acc", "prev_yaw", "box_size", "prev_pos_err", "prev_scan")


def make_nav_env_cfg(num_envs: int = N.NAV_NUM_ENVS, eval_mode: bool = False, use_camera: bool = False, cam_width: int = K.DEFAULT_CAM_WIDTH,
                     cam_height: int = K.DEFAULT_CAM_HEIGHT, spawn_boxes: bool = False) -> K1WalkEnvCfg:
    """공식 보행 씬에 상위 제어 주기를 적용하고 필요할 때만 카메라·상자를 더한다 (자기접촉 센서는 정식 평가 대수 이하의 평가에서만)."""
    cfg = make_walk_env_cfg(num_envs, N.NAV_EPISODE_LENGTH_S, eval_mode and num_envs <= N.EVAL_NUM_ENVS)
    cfg.eval_mode, cfg.events, cfg.decimation = eval_mode, K1WalkEvalEventsCfg(), N.NAV_DECIMATION
    cfg.action_space, cfg.observation_space, cfg.state_space = N.NAV_ACTION_DIM, N.NAV_OBS_DIM, N.NAV_CRITIC_DIM
    if use_camera:
        cfg.scene.visor_camera = K.make_visor_camera_cfg(cam_width, cam_height)
    if use_camera or spawn_boxes:
        cfg.scene.env_spacing = S.ENV_SPACING + 2 * FAR  # 이웃 로봇·상자가 깊이 범위 밖에 있게 한다
        for name, s in zip(BOX_PRIMS, (*K.DEFAULT_BOX_SIZES_M, K.DEFAULT_BOX_SIZES_M[0])):
            setattr(cfg.scene, name, RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}", init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -FAR)), spawn=sim_utils.CuboidCfg(
                    size=(s, s, s), collision_props=sim_utils.CollisionPropertiesCfg(), rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True))))
    return cfg


class K1NavEnv(DirectRLEnv):
    """얼린 보행·스쿼트 정책 위에서 속도 명령과 숙임 시점을 학습하는 상위 환경."""

    def __init__(self, cfg: K1WalkEnvCfg, walk_ckpt: str, squat_ckpt: str, use_camera: bool = False,
                 transition_s: float = N.GAIT_CYCLE_S, standoff_m: float | None = None, with_obstacle: bool = False):
        super().__init__(cfg)
        self.robot, self.contact, self.use_camera, self.with_obstacle = self.scene["robot"], self.scene["contact_forces"], use_camera, with_obstacle
        n, dev, names, aabbs = self.num_envs, self.device, self.robot.body_names, K.load_robot_collision_aabbs()
        self.default_pos_sim, self.standoff_m = self.robot.data.default_joint_pos[0].clone(), standoff_m
        self.base_contact_ids, self.head_id = self.contact.find_bodies(list(W.BASE_CONTACT_BODIES))[0], names.index(K.VISOR_PARENT_BODY)
        self.solid_ids = [i for i, b in enumerate(names) if b in aabbs]
        self.lo_hi = lo, hi = tuple(torch.tensor([aabbs[names[i]][j] for i in self.solid_ids], device=dev) for j in range(2))
        self.corners = (lo + hi)[:, None] / 2 + N.UNIT_CUBE.to(dev) * (hi - lo)[:, None]  # 링크 충돌상자 꼭짓점 (링크 좌표)
        self.size_table, self.boxes = torch.tensor(K.DEFAULT_BOX_SIZES_M, device=dev), [self.scene[name] for name in BOX_PRIMS if hasattr(cfg.scene, name)]
        for name in EVENT_FLAGS + STATE_FLAGS + STATE_VALUES:
            setattr(self, name, torch.zeros(n, dtype=torch.float32 if name in STATE_VALUES else torch.bool, device=dev))
        self.mode_req, self.best_pts, self.ankle_viol_cnt = torch.zeros(3, n, dtype=torch.long, device=dev)
        self.box_pos_w, self.obstacle_pos_w, self.mem_box_w, self.vel_cmd = torch.zeros(4, n, S.VEC3_DIM, device=dev)
        self.prev_root_xy, self.ll_actions, self.prev_act = (torch.zeros(n, dim, device=dev) for dim in (2, W.NUM_JOINTS, N.NAV_ACTION_DIM))
        self.target_sim, self._substep_idx = self.default_pos_sim.repeat(n, 1), 0
        self.obs_hist = {name: torch.zeros(n, W.OBS_HIST_LEN, dim, device=dev) for name, dim in POLICY_TERM_SPECS}
        walk = load_rsl_policy(walk_ckpt, W.POLICY_OBS_DIM, W.CRITIC_OBS_DIM, W.build_walk_ppo_runner_dict(), dev)
        squat = load_rsl_policy(squat_ckpt, S.POLICY_OBS_DIM, S.CRITIC_OBS_DIM, S.build_ppo_runner_dict(), dev)
        self.bridge = PolicyBridge(self.robot, self.default_pos_sim, W.WALK_STEP_DT, transition_s, walk, squat, dev)
        attach_200hz_safety(self, self.bridge)  # 매 서브스텝 목표각을 소프트 한계·발목 항복 토크로 자른다

    def _relative(self, pos_w: torch.Tensor) -> torch.Tensor:
        """월드 상자 중심의 로봇 기준 (목표점 오차 x·y, 방위 sin·cos, 거리) [N, 5]."""
        goal_dist, d = N.target_pelvis_dist_for_size(self.box_size, self.standoff_m), self.robot.data
        return N.target_features(pos_w, goal_dist, d.root_pos_w, d.root_quat_w, self.scene.env_origins)

    def true_errors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """실제 상자 기준 (목표 위치 오차 [m], 정면 방위 오차 [rad]). 비정상 상태는 최대 오차로 본다."""
        rel = self._relative(self.box_pos_w)
        return torch.nan_to_num(rel[:, :2].norm(dim=-1), nan=FAR), torch.nan_to_num(torch.atan2(rel[:, 2], rel[:, 3]).abs(), nan=math.pi)

    def is_ready(self) -> torch.Tensor:
        """상자를 찾아 허용 오차 안에서 보행 정책으로 정지해 앉을 준비가 된 환경 [N]."""
        (pos_err, yaw_err), d = self.true_errors(), self.robot.data
        still = N.motion_level(d.root_lin_vel_w, d.root_ang_vel_w) <= W.STAND_THRESHOLD
        return self.has_mem & (pos_err <= N.PASS_POS_TOL_M) & (yaw_err <= N.PASS_YAW_TOL_RAD) & still & (self.bridge.phase == PHASE_WALK)

    def can_squat(self) -> torch.Tensor:
        """지금 숙여도 되는 환경 [N]: 기억 상자 정면 1.0 m 이내 사각지대 재확인, 또는 한 바퀴를 돌고도 못 찾은 정면 확인 (소유자 승인 e210)."""
        rel = self._relative(self.mem_box_w)
        safe = (rel[:, -1] >= N.SQUAT_LOW_FRONT_X_M + 0.5 * self.box_size + N.PASS_POS_TOL_M) & (rel[:, -1] <= K.DEFAULT_BOX_DISTS_M[3])  # 무릎 안전 거리 ~ Phase 1-B 검증 상한 1.0 m
        recheck = self.has_mem & ~self.currently_visible & ~self.rechecked & safe & (torch.atan2(rel[:, 2], rel[:, 3]).abs() <= N.PASS_YAW_TOL_RAD)
        return (self.bridge.phase == PHASE_WALK) & (recheck | (~self.has_mem & (self.scan_yaw_acc >= N.FULL_SCAN_RAD)))

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        for name in EVENT_FLAGS:
            getattr(self, name).zero_()
        self.vel_cmd, want = N.map_nav_actions(actions)
        act = torch.cat([self.vel_cmd / N.CMD_HI.to(self.device), want[:, None]], -1)  # 정규화한 정책 출력 (제동 적용 전)
        self.act_rate, self.prev_act[:] = S.REW_ACTION_RATE * (act - self.prev_act).square().sum(-1), act
        d, walking, can = self.robot.data, self.bridge.phase == PHASE_WALK, self.can_squat()
        self.vel_cmd[want & can] = 0.0  # 숙일 수 있을 때만 자동 제동 (무효 요청은 브레이크가 되지 않는다)
        level = torch.maximum(N.motion_level(d.root_lin_vel_w, d.root_ang_vel_w), N.motion_level(self.vel_cmd, self.vel_cmd))
        valid = can & want & (level <= W.STAND_THRESHOLD)  # 물리 정지 인터록: 실제 움직임과 명령이 모두 정지 임계 이하
        self.just_bad_squat |= walking & want & ~can  # 무효 숙임은 실행하지 않고 켜 둔 스텝마다 벌점
        self.mode_req[valid], self.best_pts[valid], self.was_blind_at_squat_start[valid] = SQUAT_CYCLE, 0, True
        self.vel_cmd[~walking | valid] = 0.0  # 스쿼트 사이클 동안 정지
        self.walk_step, self.prev_scan[:], self._substep_idx = walking & ~valid, self.scan_yaw_acc.clamp(max=N.FULL_SCAN_RAD), 0

    def _apply_action(self) -> None:
        if self._substep_idx > 0:  # 0번째는 직전 상위 스텝의 _get_dones에서 이미 검사했다
            self._accumulate_contacts()
        if self._substep_idx % W.WALK_DECIMATION == 0:
            self._low_level_step()
        self._substep_idx += 1

    def _accumulate_contacts(self) -> None:
        """직전 물리 서브스텝의 넘어짐(골반·몸통 접촉)·상자 충돌과 50Hz 구간별 발목 위반을 누적한다."""
        if self._substep_idx % W.WALK_DECIMATION == 0:
            self.ankle_viol_cnt += self.bridge.ankle_viol_mask()
        d, ids = self.robot.data, self.solid_ids
        self.fell_substep |= (self.contact.data.net_forces_w_history[:, :, self.base_contact_ids].norm(dim=-1) > S.UNDESIRED_CONTACT_THRESH).any(-1).any(-1)
        for pos, size in [(self.box_pos_w, self.box_size)] + [(self.obstacle_pos_w, self.size_table[:1].expand(self.num_envs))] * self.with_obstacle:
            self.hit_box |= N.boxes_touching_obb(d.body_pos_w[:, ids], d.body_quat_w[:, ids], self.corners, self.lo_hi, pos, size)

    def _observe_box(self) -> dict[str, torch.Tensor]:
        """수식 카메라 또는 실제 깊이 카메라로 상자를 추정한다."""
        d = self.robot.data
        head, root = (d.body_pos_w[:, self.head_id], d.body_quat_w[:, self.head_id]), (d.root_pos_w, d.root_quat_w, self.scene.env_origins)
        if not self.use_camera:
            return N.simulate_visor_box_obs(self.box_pos_w, self.box_size, *head, *root)
        fresh = (self.episode_length_buf > 0) | (self._substep_idx >= CAM_SETTLE_SUBSTEPS)  # 리셋 전 화면은 버린다
        return N.camera_box_obs(self.scene["visor_camera"].data, head, root, (d.body_pos_w[:, self.solid_ids], d.body_quat_w[:, self.solid_ids], self.lo_hi), fresh)

    def _low_level_step(self) -> None:
        """50Hz: 이동·회전 누적 → 상자 기억 갱신 → 얼린 하위 정책 실행."""
        d, br = self.robot.data, self.bridge
        heading = V.yaw_quat(d.root_quat_w)
        yaw, xy = 2.0 * torch.atan2(heading[:, 3], heading[:, 0]), d.root_pos_w[:, :2]
        self.scan_yaw_acc += torch.where(self.has_mem, 0.0, torch.nan_to_num(wrap_to_pi(yaw - self.prev_yaw).abs()))
        self.mem_staleness += (xy - self.prev_root_xy).norm(dim=-1)
        self.prev_yaw[:], self.prev_root_xy[:] = yaw, xy
        seen, count, squatting = (est := self._observe_box())["detected"], est["point_count"], self.mode_req == SQUAT_CYCLE
        # 숙임 중에는 더 선명한 프레임만, 보행 중에는 점이 줄지 않은 프레임만 쓴다 (시야 하단에서 잘린 상자의 중심 밀림 방지)
        update = seen & (~self.has_mem | torch.where(squatting, count > self.best_pts, count >= self.best_pts))
        center_w = torch.cat([xy, self.scene.env_origins[:, 2:3]], -1) + (V.quat_to_mat(heading) @ est["center"][..., None])[..., 0]
        self.mem_box_w[update], self.best_pts[update] = center_w[update], count[update]
        front = torch.atan2(est["center"][:, 1], est["center"][:, 0]).abs() <= N.PASS_YAW_TOL_RAD  # 화면 끝에 걸린 조각은 재확인으로 치지 않는다
        recheck = seen & squatting & front & self.was_blind_at_squat_start & ~self.rechecked
        for name, event in (("just_found", seen & ~self.has_mem), ("has_mem", seen), *((k, recheck) for k in ("just_rechecked", "rechecked", "ever_rechecked"))):
            getattr(self, name).logical_or_(event)
        self.currently_visible[:], self.mem_staleness[seen] = seen, 0.0
        raw = {"base_ang_vel": d.root_ang_vel_b, "projected_gravity": d.projected_gravity_b, "velocity_commands": self.vel_cmd,
               "joint_pos_rel": d.joint_pos - self.default_pos_sim, "joint_vel_rel": d.joint_vel, "actions": self.ll_actions}
        for name, _ in POLICY_TERM_SPECS:
            _push_hist(self.obs_hist[name], raw[name], self.need_hist_reset)
        self.ll_actions = br.step(self.mode_req, torch.cat([self.obs_hist[name].flatten(1) for name, _ in POLICY_TERM_SPECS], -1))
        self.target_sim, self.need_hist_reset[:] = self.ll_actions * W.WALK_ACTION_SCALE + self.default_pos_sim, br.walk_hist_reset
        self.mode_req[br.bend_done], self.was_blind_at_squat_start[br.bend_done] = WALK, False
        self.scan_yaw_acc[br.bend_done & ~self.has_mem] = N.FULL_SCAN_RAD - N.CAM_HFOV_RAD  # 화각만큼 더 돌아야 다음 구역 숙임이 열린다

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._accumulate_contacts()
        d = self.robot.data  # 관절 과속과 NaN·Inf 상태도 넘어짐·충돌처럼 종료한다
        bad = (d.joint_vel.abs() > S.TERM_JOINT_VEL).any(-1) | ~torch.isfinite(torch.cat([d.joint_pos, d.joint_vel, d.root_state_w], -1)).all(-1)
        return self.fell_substep | self.hit_box | bad, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self) -> torch.Tensor:
        pos_err, yaw_err = self.true_errors()
        d_pos = (self.prev_pos_err - pos_err) * (self.has_mem & ~self.just_found & self.walk_step)  # 발견 뒤 걸어서 줄인 목표 오차 [m]
        d_scan = (self.scan_yaw_acc.clamp(max=N.FULL_SCAN_RAD) - self.prev_scan).clamp(min=0.0) * self.walk_step  # 발견 전 탐색 회전 [rad]
        self.prev_pos_err[:], ready = pos_err, self.rechecked & self.is_ready()
        rate = N.nav_reward_rate(pos_err, yaw_err, self.has_mem, self.rechecked, ready, self.reset_terminated)
        self.extras["log"] = {"pos_err_m": pos_err.mean(), "yaw_err_deg": torch.rad2deg(yaw_err).mean(), **{
            k: v.float().mean() * 100 for k, v in (("found_pct", self.has_mem), ("recheck_pct", self.ever_rechecked), ("ready_pct", ready))}}
        return ((rate + self.act_rate + N.REW_BAD_SQUAT * self.just_bad_squat) * self.step_dt + N.REW_FIRST_FIND * self.just_found + N.REW_BLIND_RECHECK * self.just_rechecked
                + N.REW_PROGRESS_W * d_pos + N.REW_SCAN_W * d_scan / N.FULL_SCAN_RAD)

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        super()._reset_idx(env_ids)
        n, dev, origins = len(env_ids), self.device, self.scene.env_origins[env_ids]
        yaw, dist = sample_uniform(*N.SPAWN_YAW_RANGE_RAD, (n,), dev), sample_uniform(*N.SPAWN_DIST_RANGE_M, (n,), dev)
        size, zero = self.size_table[idx := torch.randint(len(self.size_table), (n,), device=dev)], torch.zeros(n, device=dev)
        at = lambda x, z: origins + torch.stack([x, zero, z], -1)  # 환경 원점 기준 (x, 0, z): 상자는 +x에 두고 로봇 방향만 돌린다
        root = torch.cat([at(zero, zero + W.WALK_INIT_ROOT_Z), torch.stack([(yaw / 2).cos(), zero, zero, (yaw / 2).sin()] + [zero] * W.ROOT_VEL_DIM, -1)], -1)
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(self.default_pos_sim.expand(n, -1), torch.zeros(n, W.NUM_JOINTS, device=dev), None, env_ids)
        for name in (*STATE_FLAGS, *STATE_VALUES, "mode_req", "best_pts", "mem_box_w", "vel_cmd", "ll_actions", "prev_act"):
            getattr(self, name)[env_ids] = 0
        self.target_sim[env_ids], self.need_hist_reset[env_ids], self.prev_yaw[env_ids], self.prev_root_xy[env_ids] = self.default_pos_sim, True, yaw, origins[:, :2]
        self.bridge.reset(env_ids)
        self.box_size[env_ids], self.box_pos_w[env_ids], self.obstacle_pos_w[env_ids] = size, at(dist, size / 2), at(dist / 2, self.size_table[:1].expand(n) / 2)
        placed = [(idx == j, self.box_pos_w) for j in range(len(self.size_table))] + [((idx >= 0) & self.with_obstacle, self.obstacle_pos_w)]
        for prim, (used, pos_w) in zip(self.boxes, placed):  # 쓰지 않는 상자는 어느 방향에서도 안 보이게 바닥 아래에 둔다
            pos = torch.where(used[:, None], pos_w[env_ids], at(zero, zero - FAR))
            prim.write_root_pose_to_sim(torch.cat([pos, pos.new_tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, -1)], -1), env_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        d = self.robot.data
        status = (self.has_mem, self.currently_visible, self.rechecked, self.mem_staleness * self.has_mem, (self.scan_yaw_acc / N.FULL_SCAN_RAD).clamp(max=1.0),
                  self.can_squat())
        policy = torch.cat([d.root_lin_vel_b, d.root_ang_vel_b, d.projected_gravity_b, self._relative(self.mem_box_w) * self.has_mem[:, None],
                            torch.stack(status, -1)], -1)
        return {"policy": torch.nan_to_num(policy), "critic": torch.nan_to_num(torch.cat([policy, self._relative(self.box_pos_w), self.box_size[:, None]], -1))}
