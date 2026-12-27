"""K1 발목 피치 명시적 PD 구동기: 계산 토크를 공식 항복표로 자른 값을 그대로 PhysX에 적용하고 200Hz로 기록한다."""

import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
import k1_squat_cfg as S


class AnkleYieldPDActuator(IdealPDActuator):
    """명시적 PD 토크를 현재 발목 각도의 항복 한계(ai_sapiens k1_rev3.yaml / torque_guard.cpp)로 자르는 구동기.

    암시적 구동기는 PhysX가 스텝 끝 속도로 토크를 다시 계산해 기록값과 실제값이 달랐다.
    명시적 구동기는 여기서 자른 토크를 그대로 관절 힘으로 전달하므로 기록값이 곧 적용값이다.
    """

    def __init__(self, cfg: "AnkleYieldPDActuatorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._yield_lut = torch.tensor(S.ANKLE_YIELD_LIMITS_NM, dtype=torch.float32, device=self._device)
        self.yield_limit = self.effort_limit.clone()

    def yield_limit_at(self, pitch_rad: torch.Tensor) -> torch.Tensor:
        """각도별 항복 한계를 1도 칸으로 조회한다(보간 없음, 범위 밖은 끝 칸: torque_guard.cpp limit())."""
        idx = torch.floor((torch.rad2deg(pitch_rad) - S.ANKLE_YIELD_FIRST_DEG) / S.ANKLE_YIELD_BIN_DEG).long()
        # 모터 한계(QC080 72.6 N·m, 공식 하드웨어 문서)와 항복 한계 중 작은 값 사용
        return torch.minimum(self._yield_lut[idx.clamp(0, len(self._yield_lut) - 1)], self.effort_limit)

    def compute(self, control_action, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        self.yield_limit = self.yield_limit_at(joint_pos)  # 토크 계산과 같은 시점의 각도로 한계 결정
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        return torch.clamp(effort, min=-self.yield_limit, max=self.yield_limit)


@configclass
class AnkleYieldPDActuatorCfg(IdealPDActuatorCfg):
    """발목 피치 항복 토크 제한 구동기 설정."""
    class_type: type = AnkleYieldPDActuator


class AnkleSafetyMonitor:
    """물리 서브스텝(200Hz)마다 발목 피치 적용 토크와 항복 한계의 관계를 누적한다."""

    def __init__(self, robot, actuator: AnkleYieldPDActuator):
        self.robot, self.act, self.ids = robot, actuator, actuator.joint_indices
        shape, dev = actuator.applied_effort.shape, robot.device
        self.pos_max = torch.zeros(shape, device=dev)
        self.ratio_max = torch.zeros(shape, device=dev)
        self.demand_max = torch.zeros(shape, device=dev)
        self.clip_cnt = torch.zeros(shape, dtype=torch.int64, device=dev)
        self.motor_max = torch.zeros(robot.num_instances, robot.num_joints, device=dev)
        self.substeps = 0
        # 학습 로그 한 줄마다 읽고 비우는 누적값: [잘린 표본 수, 전체 표본 수, 적용 비율 최대]
        self._iter_clip = torch.zeros((), dtype=torch.int64, device=dev)
        self._iter_total, self._iter_ratio = 0, torch.zeros((), device=dev)

    def begin_step(self) -> None:
        """제어 스텝 시작 시 스텝 단위 누적값을 비운다."""
        for buf in (self.pos_max, self.ratio_max, self.demand_max, self.clip_cnt, self.motor_max):
            buf.zero_()
        self.substeps = 0

    def record(self) -> None:
        """방금 끝난 서브스텝의 토크를 기록한다.

        적용 비율의 분모는 스텝이 끝난 뒤 각도의 한계다. 자를 때 쓴 한계와 다른 각도라서
        5ms 동안 발목이 움직여 한계가 낮아지면 1을 넘을 수 있다(항상 1 이하로 고정되는 값이 아님).
        """
        d, act = self.robot.data, self.act
        pos = d.joint_pos[:, self.ids]
        demand, applied = act.computed_effort.abs(), act.applied_effort.abs()
        ratio = applied / act.yield_limit_at(pos)
        clipped = demand > act.yield_limit
        self.pos_max = torch.maximum(self.pos_max, pos.abs())
        self.ratio_max = torch.maximum(self.ratio_max, ratio)
        self.demand_max = torch.maximum(self.demand_max, demand / act.yield_limit)
        self.clip_cnt += clipped
        motor = d.applied_torque.abs() / d.joint_effort_limits.clamp_min(S.NORM_EPS)
        self.motor_max = torch.maximum(self.motor_max, motor)
        self.substeps += 1
        self._iter_clip += clipped.sum()
        self._iter_total += clipped.numel()
        self._iter_ratio = torch.maximum(self._iter_ratio, torch.nan_to_num(ratio).max())

    def pop_iteration(self) -> tuple[float, float]:
        """직전 호출 이후의 (항복 한계에 잘린 비율, 적용 토크/항복 한계 최대 비율)을 반환하고 비운다."""
        out = float(self._iter_clip) / max(self._iter_total, 1), float(self._iter_ratio)
        self._iter_clip, self._iter_ratio = torch.zeros_like(self._iter_clip), torch.zeros_like(self._iter_ratio)
        self._iter_total = 0
        return out
