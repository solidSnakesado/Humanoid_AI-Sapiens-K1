"""K1 Phase 2 상자 들기의 초기 상자 배치 표본, 보상 계산과 로봇별 직렬 4단계 판정기 (순수 PyTorch, CPU/GPU 공용)."""

import math

import torch
import k1_cam_cfg as K
import k1_lift_cfg as L
import k1_nav_cfg as N
import k1_squat_cfg as S

UNIT_PCT_OR_CM = 100.0  # 표준 단위 환산 (비율 -> %, m -> cm)
STAGE_NAMES = ("하강·양손 파지", f"상자 들어올리기({L.PASS_LIFT_M * UNIT_PCT_OR_CM:.0f} cm 이상)", f"완전 기립 {L.HOLD_TIME_S:.1f}초 유지", "비전도·발목 안전 완주")


def sample_box_start(size: torch.Tensor, root_pos: torch.Tensor, yaw: torch.Tensor, soles: torch.Tensor, ground_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """로봇 정면 목표 거리 둘레의 원판(반경 0.10 m)과 요 오차(±15도)에서 균등하게 상자 중심 [N, 3]과 상대 요 [N]를 뽑는다.

    Phase 1-C는 로봇이 상자와 겹치면 종료하므로, 발 충돌상자 꼭짓점 soles [N, P, 3]보다 앞에만 둔다.
    """
    uniform = lambda limit: (2.0 * torch.rand_like(size) - 1.0) * limit
    ang, rad, rel_yaw = uniform(math.pi), N.PASS_POS_TOL_M * torch.rand_like(size).sqrt(), uniform(N.PASS_YAW_TOL_RAD)
    c, s, zero = yaw.cos(), yaw.sin(), torch.zeros_like(yaw)
    head, side = torch.stack([c, s, zero], -1), torch.stack([-s, c, zero], -1)
    toe = ((soles - root_pos[:, None]) * head[:, None]).sum(-1).amax(1)
    reach = 0.5 * size * (rel_yaw.cos().abs() + rel_yaw.sin().abs())  # 돌아간 상자가 로봇 쪽으로 나온 길이
    ahead = torch.maximum(N.target_pelvis_dist_for_size(size) + rad * ang.cos(), toe + reach)
    pos = root_pos + ahead[:, None] * head + (rad * ang.sin())[:, None] * side
    pos[:, S.Z_AXIS] = ground_z + 0.5 * size
    return pos, rel_yaw


def quat_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """두 단위 쿼터니언(wxyz) 사이의 회전각 [rad]."""
    return 2.0 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0))


def tracking_reward(ref: dict[str, torch.Tensor], cur: dict[str, torch.Tensor]) -> torch.Tensor:
    """K1 공식 BeyondMimic 추적 보상 6항 [N]. 손 목표는 호출 전에 상자 측면 손바닥 참조로 바뀌어 있어야 한다."""
    sq = lambda k: ((ref[k] - cur[k]) ** 2).sum(-1)
    kernel = lambda err_sq, w_std: w_std[0] * torch.exp(-err_sq / w_std[1] ** 2)
    return (kernel(sq("anchor_pos"), S.REW_ANCHOR_POS)
            + kernel(quat_angle(ref["anchor_quat"], cur["anchor_quat"]) ** 2, S.REW_ANCHOR_ORI)
            + kernel(sq("body_pos").mean(-1), S.REW_BODY_POS)
            + kernel((quat_angle(ref["body_quat"], cur["body_quat"]) ** 2).mean(-1), S.REW_BODY_ORI)
            + kernel(sq("body_lin_vel").mean(-1), S.REW_BODY_LIN_VEL)
            + kernel(sq("body_ang_vel").mean(-1), S.REW_BODY_ANG_VEL))


def penalty_reward(cur: dict[str, torch.Tensor]) -> torch.Tensor:
    """K1 공식 규제 4항과 비허용 접촉 벌점 [N]. undesired_contacts는 바닥 등 비허용 접촉 부위 수, nonhand_hit은 하체의 상자 접촉 여부이다."""
    low, high = cur["joint_limits"].unbind(-1)
    over = (low - cur["joint_pos"]).clamp(min=0.0) + (cur["joint_pos"] - high).clamp(min=0.0)
    return (S.REW_JOINT_ACC * (cur["joint_acc"] ** 2).sum(-1) + S.REW_JOINT_TORQUE * (cur["torque"] ** 2).sum(-1)
            + S.REW_ACTION_RATE * ((cur["action"] - cur["last_action"]) ** 2).sum(-1)
            + S.REW_JOINT_LIMIT * over.sum(-1) + S.REW_UNDESIRED_CONTACT * cur["undesired_contacts"]
            + L.REW_BOX_HIT_PEN * cur["nonhand_hit"])


def press_reward(f_l: torch.Tensor, f_r: torch.Tensor, tilt: torch.Tensor, lifting: torch.Tensor) -> torch.Tensor:
    """HOI2ROI 양손 대칭 압착 보상 [N]에 15도 수평 게이트를 곱한다 (스쿼트 최저점 이후 약한 쪽 손만 인정, 기울면 소멸)."""
    ratio = lambda f: (f / L.PRESS_FORCE_REF_N).clamp(0.0, 1.0)
    return lifting * L.REW_PRESS_W * torch.minimum(ratio(f_l), ratio(f_r)) * torch.exp(-(tilt / L.PASS_TILT_RAD) ** 2)


def overpress_penalty(f_l: torch.Tensor, f_r: torch.Tensor, lifting: torch.Tensor) -> torch.Tensor:
    """들기·유지 구간에서 더 센 쪽 손의 30 N 초과분에 주는 제곱 벌점 [N]."""
    over = (torch.maximum(f_l, f_r) - L.OVERPRESS_REF_N).clamp(min=0.0) / L.OVERPRESS_REF_N
    return lifting * L.REW_OVERPRESS_W * over ** 2


def level_reward(cur: dict[str, torch.Tensor], lifting: torch.Tensor) -> torch.Tensor:
    """들기·유지 구간에서 양손이 모두 상자에 닿아 있을 때만 주는 수평·무진동 보상 [N] (바닥에 둔 상자로는 득점이 없다)."""
    both_touch = torch.minimum(cur["f_l"], cur["f_r"]) > S.UNDESIRED_CONTACT_THRESH
    return lifting * both_touch * L.REW_LEVEL_W * torch.exp(-(cur["tilt"] / L.PASS_TILT_RAD) ** 2 - (cur["box_ang_vel"] / L.PASS_BOX_ANG_VEL) ** 2)


def box_reward(pos: torch.Tensor, ref_pos: torch.Tensor, ori_err: torch.Tensor) -> torch.Tensor:
    """상자 위치(0.15 m 정규화)·수평 자세(15도 정규화) 추적 보상 [N] (과상승·기울기 동시 억제)."""
    return L.REW_BOX_W * torch.exp(-((pos - ref_pos) ** 2).sum(-1) / L.PASS_LIFT_M ** 2 - (ori_err / L.PASS_TILT_RAD) ** 2)


def compute_lift_rewards(ref: dict[str, torch.Tensor], cur: dict[str, torch.Tensor], lifting: torch.Tensor, step_dt: float) -> torch.Tensor:
    """추적·규제·압착·과압착·수평·상자 보상을 모두 더해 제어 주기를 곱한 스텝 보상 [N]을 구한다."""
    box = box_reward(cur["box_pos"], ref["box_pos"], quat_angle(cur["box_quat"], ref["box_quat"]))
    grip = press_reward(cur["f_l"], cur["f_r"], cur["tilt"], lifting) + overpress_penalty(cur["f_l"], cur["f_r"], lifting)
    return (tracking_reward(ref, cur) + penalty_reward(cur) + grip + level_reward(cur, lifting) + box) * step_dt


def lift_metrics(press: torch.Tensor, nonhand: torch.Tensor, box_state: torch.Tensor, box_pos0: torch.Tensor, pelvis_pos: torch.Tensor,
                 ankle_viol: torch.Tensor, ankle_ratio: torch.Tensor) -> dict[str, torch.Tensor]:
    """판정기와 학습 로그가 쓰는 한 제어 스텝의 로봇별 측정값을 만든다 (box_state는 위치 3·쿼터니언 4·선속도 3·각속도 3).

    nonhand [N, 손 외 링크] 중 하체(발·정강이·무릎·허벅지·골반) 접촉만 충돌로 세고 팔·몸통 받침은 허용한다 (소유자 확정 2026-12-27).
    """
    pos, quat, lin, ang = box_state.split((S.VEC3_DIM, 4, S.VEC3_DIM, S.VEC3_DIM), -1)
    return {"f_l": press[:, 0], "f_r": press[:, 1], "nonhand_hit": nonhand[:, L.LOWER_HIT_IDS].any(-1), "box_rise": (pos - box_pos0)[:, S.Z_AXIS], "tilt": L.box_tilt_rad(quat),
            "pelvis_z": pelvis_pos[:, S.Z_AXIS], "box_lin_vel": lin.norm(dim=-1), "box_ang_vel": ang.norm(dim=-1),
            "ankle_viol": ankle_viol.clone(), "ankle_ratio": ankle_ratio.clone()}


class LiftStageJudge:
    """로봇별 한 에피소드의 직렬 4단계 달성 여부를 집계하고 한글 보고 문장을 만든다. 기울기는 합격 조건이 아닌 참고 기록이다 (소유자 확정 2026-12-27)."""

    def __init__(self, size_idx: torch.Tensor):
        n, dev = len(size_idx), size_idx.device
        self.size_idx = size_idx
        self.grasped, self.nonhand_hit, self.stage3_passed, self.fell = torch.zeros(4, n, dtype=torch.bool, device=dev)
        self.consec_hold_steps, self.ankle_viol = torch.zeros(2, n, dtype=torch.long, device=dev)
        self.max_rise, self.max_tilt, self.last_rise, self.ankle_ratio = torch.zeros(4, n, device=dev)

    def reset(self, env_ids: torch.Tensor) -> None:
        """새 에피소드를 시작한 로봇의 기록만 지운다."""
        for name, buf in vars(self).items():
            if name != "size_idx":
                buf[env_ids] = 0

    def add(self, active: torch.Tensor, terminated: torch.Tensor, sm: dict[str, torch.Tensor]) -> None:
        """한 제어 스텝의 측정값을 더한다. active가 거짓인 로봇(이미 끝난 로봇)은 무시한다."""
        press, rise, tilt = torch.minimum(sm["f_l"], sm["f_r"]), torch.nan_to_num(sm["box_rise"]), torch.nan_to_num(sm["tilt"], nan=math.pi)
        lifted = active & (rise >= L.DROP_HEIGHT_M)
        self.grasped |= active & (press >= L.PASS_CONTACT_N)
        self.nonhand_hit |= active & sm["nonhand_hit"]
        self.max_tilt = torch.where(lifted, torch.maximum(self.max_tilt, tilt), self.max_tilt)
        self.max_rise = torch.where(active, torch.maximum(self.max_rise, rise), self.max_rise)
        self.last_rise = torch.where(active, rise, self.last_rise)
        hold = active & ~terminated & (sm["pelvis_z"] > L.PASS_PELVIS_Z_M) & (press >= L.PASS_CONTACT_N) & (rise >= L.PASS_LIFT_M)
        self.consec_hold_steps = torch.where(hold, self.consec_hold_steps + 1, torch.where(active, 0, self.consec_hold_steps))
        self.stage3_passed |= self.consec_hold_steps >= L.HOLD_STEPS
        self.fell |= active & terminated
        self.ankle_viol += torch.where(active, sm["ankle_viol"], 0)
        self.ankle_ratio = torch.where(active, torch.maximum(self.ankle_ratio, sm["ankle_ratio"]), self.ankle_ratio)

    def stages(self) -> tuple[torch.Tensor, ...]:
        """단계별 단독 통과 여부 [N] 4개 (직렬 판정은 앞 단계와 논리곱; 하체 스침은 학습 감점·참고 기록으로 유지, 소유자 승인 e198)."""
        return (self.grasped, self.max_rise >= L.PASS_LIFT_M, self.stage3_passed, ~self.fell & (self.ankle_viol == 0))

    def passed(self) -> torch.Tensor:
        """네 단계를 모두 통과한 로봇 [N]."""
        return torch.stack(self.stages()).all(0)

    def _size_line(self, i: int, size: float) -> str:
        """상자 크기 하나의 통과율·평균 최대 기울기·평균 최종 들기 높이 한 줄을 만든다."""
        group = self.size_idx == i
        n, ok, held = int(group.sum()), int((group & self.passed()).sum()), group & (self.max_rise >= L.DROP_HEIGHT_M)
        tilt = f"{math.degrees(self.max_tilt[held].mean().item()):.1f} deg" if held.any() else "들린 로봇 없음"
        rise = f"{self.last_rise[group].mean().item() * UNIT_PCT_OR_CM:.1f} cm" if n else "표본 없음"
        return (f"  한 변 {size:.2f} m | {n:,}대 중 {ok:,}대 통과 ({ok / max(n, 1) * UNIT_PCT_OR_CM:.1f}%) | "
                f"평균 최대 기울기 {tilt} | 평균 최종 들기 높이 {rise}")

    def lines(self, full_course: bool) -> list[str]:
        """단계별 진입·탈락·통과, 상자 크기별 통계, 발목 안전, 최종 판정 문장을 만든다."""
        n, alive, out = len(self.size_idx), torch.ones_like(self.fell), []
        for i, (name, ok) in enumerate(zip(STAGE_NAMES, self.stages()), 1):
            entered, alive = int(alive.sum()), alive & ok
            left = int(alive.sum())
            out.append(f"[{i}단계] {name}: 진입 {entered:,}대 | 탈락 {entered - left:,}대 | 통과 {left:,}대")
        out.append(f"[탈락 원인] 양손 파지 실패 {int((~self.grasped).sum()):,}대 | 하체 상자 접촉 {int(self.nonhand_hit.sum()):,}대 | "
                   f"들기 높이 미달 {int((self.max_rise < L.PASS_LIFT_M).sum()):,}대 | 넘어짐·낙하 종료 {int(self.fell.sum()):,}대 (중복 포함)")
        out += ["[상자 크기별]", *(self._size_line(i, s) for i, s in enumerate(K.DEFAULT_BOX_SIZES_M))]
        out.append(f"[발목 안전] 200Hz 항복 토크 최대 사용률 {self.ankle_ratio.max().item() * UNIT_PCT_OR_CM:.1f}% | "
                   f"위반 {int(self.ankle_viol.sum()):,}건")
        count, need = int(self.passed().sum()), math.ceil(n * L.EVAL_PASS_ENVS / L.EVAL_NUM_ENVS)
        note = "" if n == L.EVAL_NUM_ENVS and full_course else f" ※ 참고용 (정식 판정은 {L.EVAL_NUM_ENVS:,}대, {L.LIFT_EPISODE_LENGTH_S:.2f}초)"
        out.append(f"[최종] {n:,}대 중 {count:,}대 통과 ({count / n * UNIT_PCT_OR_CM:.1f}%) → {'합격' if count >= need else '불합격'} "
                   f"(기준 {n:,}대 중 {need:,}대 이상){note}")
        return out
