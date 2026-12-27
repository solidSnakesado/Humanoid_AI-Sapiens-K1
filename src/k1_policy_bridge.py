"""보행 정책 ↔ 스쿼트 정책 폐루프 혼합 전환 및 발목 피치 94구간 항복 토크 200Hz 안전 가드.

K1WalkEnv 하나에서 두 정책의 실시간 목표각과 PD 게인·토크 한계·로터 관성을 선형 보간한다.
전환 구조와 보간 시간은 K1에서 미검증(실측 검증 대상)이다.
"""

from collections.abc import Callable
from pathlib import Path

import torch
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

import k1_squat_cfg as S
import k1_vision_detect as V
import k1_walk_cfg as W

WALK, SQUAT_CYCLE = 0, 1  # 모드 요청 번호: 보행, 숙임(스쿼트) 1사이클
PHASE_WALK, PHASE_ENTER, PHASE_SQUAT, PHASE_EXIT = range(4)  # 보행 → 진입 혼합 → 스쿼트 정책 → 복귀 혼합
YIELD_ROUND_TOL = 1e-5  # 항복 위반 판정의 float32 반올림 허용 비율 (소유자 작업 명세)


def load_rsl_policy(checkpoint_path: str | Path, obs_dim: int, critic_dim: int, runner_cfg: dict,
                    device: torch.device | str, num_actions: int = S.N_DOF) -> Callable[[torch.Tensor], torch.Tensor]:
    """환경 없이 rsl_rl 체크포인트를 불러와 추론 함수(관측 [N, obs_dim] → 액션 [N, num_actions])를 반환한다."""
    dummy = TensorDict({"policy": torch.zeros(1, obs_dim), "critic": torch.zeros(1, critic_dim)}, batch_size=[1])
    net_cfg = {k: v for k, v in runner_cfg["policy"].items() if k != "class_name"}
    net = ActorCritic(dummy, runner_cfg["obs_groups"], num_actions, **net_cfg)
    net.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False)["model_state_dict"])
    net.to(device).eval().requires_grad_(False)
    return lambda obs: net.act_inference({"policy": obs})


class PolicyBridge:
    """환경별로 보행·스쿼트 정책을 전환하고 매 스텝 K1WalkEnv용 액션을 만든다."""

    def __init__(self, robot, walk_default_pos: torch.Tensor, step_dt: float, transition_s: float,
                 walk_policy: Callable, squat_policy: Callable, device: torch.device | str, motion=None):
        """motion: 숙임 정책이 따라갈 참조 궤적 (미지정 시 공식 squat.csv, 상체만 숙여 보기는 BowMotionLibrary)."""
        if transition_s <= 0 or step_dt <= 0:
            raise ValueError("전환 시간과 제어 주기는 양수여야 합니다.")
        # isaaclab(pxr)이 필요한 모듈이므로 체크포인트 로더만 쓸 때는 불러오지 않도록 지연 로드한다
        from k1_squat_env import _build_policy_obs_scale
        from k1_squat_motion import SquatMotionLibrary

        names, s2r, n = list(robot.joint_names), S.SIM2REAL, robot.data.joint_pos.shape[0]
        vec = lambda table: torch.tensor([table[j] for j in names], dtype=torch.float32, device=device)
        self.robot, self.walk_policy, self.squat_policy, self.step_dt = robot, walk_policy, squat_policy, step_dt
        self.walk_default = walk_default_pos.to(device)
        self.squat_default, self.offset, self.scale = (vec(s2r[k]) for k in ("default_pos", "action_offset", "action_scale"))
        # 행 순서: 강성, 감쇠, 토크 한계, 로터 관성. 보행 값은 환경에 적용된 공식 구동기(_official_actuators)에서 읽는다
        self.walk_gains = torch.zeros(4, len(names), device=device)
        for act in robot.actuators.values():
            for row, value in zip(self.walk_gains, (act.stiffness, act.damping, act.effort_limit, act.armature)):
                row[act.joint_indices] = value[0]
        self.squat_gains = torch.stack([vec(t) for t in (
            s2r["stiffness"], s2r["damping"], S.JOINT_EFFORT_LIMIT_SIM, S.JOINT_ARMATURE_SIM)])
        self.ap_ids = torch.tensor([names.index(j) for j in S.ANKLE_PITCH_JOINTS], device=device)
        self.yield_lut = torch.tensor(S.ANKLE_YIELD_LIMITS_NM, device=device)
        self.motion = SquatMotionLibrary(names, s2r["step_dt"], device) if motion is None else motion
        self.obs_scale = _build_policy_obs_scale(names, device)
        self.ref_anchor, self.anchor_id = S.TRACKED_BODY_NAMES.index(S.ANCHOR_BODY), robot.body_names.index(S.ANCHOR_BODY)
        self.blend_steps = max(1, round(transition_s / step_dt))  # 정수 계수로 alpha가 정확히 0과 1에 닿게 한다
        self.cycle_steps = round(self.motion.duration / step_dt)  # 참조 궤적 1사이클 = 프레임 수 - 1

        self.phase, self.blend_cnt, self.cycle_cnt = torch.zeros(3, n, dtype=torch.long, device=device)
        self.squat_actions = torch.zeros(n, len(names), device=device)
        # substep_viol: 이번 제어 스텝의 서브스텝 위반 누적
        self.substep_viol, self.bend_done, self.walk_hist_reset = torch.zeros(3, n, dtype=torch.bool, device=device)
        self.yaw_align = torch.eye(S.VEC3_DIM, device=device).repeat(n, 1, 1)  # squat.csv 요 → 로봇 요 정렬 회전
        self.reset()

    @property
    def alpha(self) -> torch.Tensor:
        """보간 비율 [N] (0: 보행, 1: 스쿼트)."""
        return self.blend_cnt / self.blend_steps

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """지정 환경(기본 전체)만 보행 모드·보행 게인으로 되돌린다. 다른 환경의 진행 중인 스쿼트는 유지된다."""
        ids = slice(None) if env_ids is None else env_ids
        need_sync = env_ids is None or bool(self.blend_cnt[ids].any())  # 이미 보행 게인인 환경만 리셋하면 느린 PhysX 기록을 생략한다
        for buf in (self.phase, self.blend_cnt, self.cycle_cnt, self.squat_actions, self.substep_viol, self.bend_done, self.walk_hist_reset):
            buf[ids] = 0
        if need_sync:
            self._apply_gains()

    def _apply_gains(self) -> None:
        """보간된 게인·한계·관성을 PhysX와 구동기 캐시(applied_torque 계산용)에 함께 기록한다."""
        a = self.alpha[:, None]
        self.kp, self.kd, self.eff, self.arm = (
            torch.lerp(w.expand(len(a), -1), s.expand(len(a), -1), a) for w, s in zip(self.walk_gains, self.squat_gains))
        self.robot.write_joint_stiffness_to_sim(self.kp)
        self.robot.write_joint_damping_to_sim(self.kd)
        self.robot.write_joint_effort_limit_to_sim(self.eff)
        self.robot.write_joint_armature_to_sim(self.arm)
        for act in self.robot.actuators.values():
            act.stiffness[:] = self.kp[:, act.joint_indices]
            act.damping[:] = self.kd[:, act.joint_indices]
            act.effort_limit[:] = self.eff[:, act.joint_indices]

    def _ankle_yield_limit(self, pitch_rad: torch.Tensor) -> torch.Tensor:
        """발목 피치 각도별 공식 항복 토크 한계 [N·m] (k1_rev3.yaml 94구간, k1_squat_env.py와 동일 수식)."""
        idx = torch.floor((torch.rad2deg(pitch_rad) - S.ANKLE_YIELD_FIRST_DEG) / S.ANKLE_YIELD_BIN_DEG).long()
        return self.yield_lut[idx.clamp(0, len(self.yield_lut) - 1)].clamp(max=S.TORQUE_LIMIT_QC080)

    def clamp_substep_target(self, target_sim: torch.Tensor) -> torch.Tensor:
        """목표각을 소프트 관절 한계와 현재 순간의 발목 항복 토크 이내로 자른다."""
        data, ap = self.robot.data, self.ap_ids
        target = target_sim.clamp(*data.soft_joint_pos_limits.unbind(-1))
        q, damp, kp = data.joint_pos[:, ap], self.kd[:, ap] * data.joint_vel[:, ap], self.kp[:, ap]
        tau = self._ankle_yield_limit(q)
        target[:, ap] = target[:, ap].clamp(q + (-tau + damp) / kp, q + (tau + damp) / kp)
        return target

    def record_substep_viol(self) -> None:
        """방금 계산된 발목 피치 토크가 같은 순간 각도의 항복 한계를 넘었는지 누적한다."""
        data, ap = self.robot.data, self.ap_ids
        limit = self._ankle_yield_limit(data.joint_pos[:, ap]) * (1.0 + YIELD_ROUND_TOL)
        self.substep_viol |= (data.applied_torque[:, ap].abs() > limit).any(-1)

    def ankle_viol_mask(self) -> torch.Tensor:
        """이번 제어 스텝의 서브스텝 중 한 번이라도 발목 항복 한계를 넘은 환경 [N]."""
        return self.substep_viol

    def _squat_target(self, active: torch.Tensor) -> torch.Tensor:
        """스쿼트 정책 124차원 관측을 만들어 목표 관절각 [N, 23]을 구한다 (k1_squat_env.py와 동일 관측)."""
        # sample()은 duration에서 0프레임으로 되감기므로, 복귀 혼합 중 마지막 프레임을 유지하도록 직전 시각에서 멈춘다
        time_s = (self.cycle_cnt * self.step_dt).clamp(max=self.motion.duration - S.NORM_EPS)
        data, ref = self.robot.data, self.motion.sample(time_s)
        robot_rot = V.quat_to_mat(data.body_quat_w[:, self.anchor_id])
        ref_rot = self.yaw_align @ V.quat_to_mat(ref["body_quat_w"][:, self.ref_anchor])
        anchor_ori = (robot_rot.mT @ ref_rot)[..., :S.ROT6D_COLS].reshape(-1, S.ROT6D_DIM)
        obs = torch.cat([ref["joint_pos"], ref["joint_vel"], anchor_ori, data.root_ang_vel_b,
                         data.joint_pos - self.squat_default, data.joint_vel, self.squat_actions], -1) * self.obs_scale
        raw = torch.nan_to_num(self.squat_policy(obs)).clamp(-S.PPO_CLIP_ACTIONS, S.PPO_CLIP_ACTIONS)
        self.squat_actions = torch.where(active[:, None], raw, self.squat_actions)
        return self.offset + self.scale * raw

    def step(self, mode_req: torch.Tensor, walk_obs: torch.Tensor) -> torch.Tensor:
        """모드 요청 [N]과 보행 관측 [N, 390]으로 K1WalkEnv 액션 [N, 23]을 만들고 완료 신호를 갱신한다."""
        self.substep_viol.zero_()
        ph = self.phase

        # 1) 구간 전환: 시작한 스쿼트 사이클은 요청이 바뀌어도 끝까지 마친 뒤 보행으로 복귀한다
        enter = (ph == PHASE_WALK) & (mode_req != WALK)
        begin = (ph == PHASE_ENTER) & (self.blend_cnt == self.blend_steps)
        leave = (ph == PHASE_SQUAT) & (self.cycle_cnt >= self.cycle_steps)
        ph[enter], ph[begin], ph[leave] = PHASE_ENTER, PHASE_SQUAT, PHASE_EXIT
        self.cycle_cnt[enter], self.squat_actions[enter] = 0, 0.0
        # 스쿼트 정책은 월드 요 0 기준으로 학습됐으므로 진입 순간의 로봇 요에 참조 자세를 맞춘다
        yaw_rot = lambda quat: V.quat_to_mat(V.yaw_quat(quat))
        align = yaw_rot(self.robot.data.body_quat_w[:, self.anchor_id]) @ yaw_rot(self.motion.body_quat_w[:1, self.ref_anchor]).mT
        self.yaw_align = torch.where(enter[:, None, None], align, self.yaw_align)

        # 2) 보간 비율 갱신 (바뀐 환경이 있을 때만 게인 기록)
        delta = (ph == PHASE_ENTER).long() - (ph == PHASE_EXIT).long()
        self.blend_cnt += delta
        if delta.any():
            self._apply_gains()

        # 3) 두 정책의 실시간 목표각 혼합 → 안전 클램핑 → 보행 환경 액션 단위로 역변환
        action, active = self.walk_policy(walk_obs), ph != PHASE_WALK
        if active.any():
            walk_target = action * W.WALK_ACTION_SCALE + self.walk_default
            target = torch.lerp(walk_target, self._squat_target(active), self.alpha[:, None])
            bridged = (self.clamp_substep_target(target) - self.walk_default) / W.WALK_ACTION_SCALE
            action = torch.where(active[:, None], bridged, action)
            self.cycle_cnt += ph == PHASE_SQUAT

        # 4) 복귀 혼합이 끝난 환경은 완료·보행 관측 이력 초기화 신호를 1스텝 낸다
        self.bend_done = self.walk_hist_reset = (ph == PHASE_EXIT) & (self.blend_cnt == 0)
        ph[self.bend_done] = PHASE_WALK
        return torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)  # NaN 차단: 비정상 액션은 기본 기립 자세로 대체


def attach_200hz_safety(env, bridge: PolicyBridge) -> None:
    """환경의 물리 서브스텝(200Hz)마다 발목 항복 클램핑과 위반 감시를 건다 (환경 파일 수정 없음)."""
    write, apply = env.scene.write_data_to_sim, env._apply_action

    def guarded_apply() -> None:
        apply()  # 환경 고유 처리(상위 환경은 여기서 target_sim 갱신)를 마친 뒤 안전 목표각으로 덮어쓴다
        env.robot.set_joint_position_target(bridge.clamp_substep_target(env.target_sim))

    def guarded_write() -> None:
        write()  # 이 안에서 applied_torque가 현재 관절각으로 계산되므로 물리 진행 전에 바로 비교한다
        bridge.record_substep_viol()

    env._apply_action, env.scene.write_data_to_sim = guarded_apply, guarded_write
