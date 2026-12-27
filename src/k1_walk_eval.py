"""K1 공식 cyclo_lab 보행 평가 구간 일정, 구간별 속도 추종 집계, 로봇별 과정 통과·탈락 판정."""

import math
from typing import NamedTuple
import torch
import k1_squat_cfg as S
import k1_walk_cfg as W

AXES = (("lin_vel_x", 0, "전진"), ("lin_vel_y", 1, "옆걸음"), ("ang_vel_z", 2, "회전"))
MODE_AXIS = {"straight": 0, "strafe": 1, "spin": 2}  # 평가 모드별 명령 축
PASS_ROBOTS, PASS_TOTAL = 950, 1000  # 합격 기준: 1,000대 중 950대 이상이 모든 과정 통과 (소유자 지정, 2026-12-26)
UNIT_PCT = 100.0  # 비율 -> 백분율(%) 표준 환산 상수


class PhaseSpec(NamedTuple):
    """평가 구간 정의(한글명, 시작 스텝, 종료 스텝, 속도 명령)."""
    label: str
    start: int
    end: int
    cmd: tuple[float, float, float]


def _axis_commands(axis: int, override: float | None) -> list[tuple[str, tuple]]:
    """한 축의 앞 방향 최대·반대 방향 최대 명령을 공식 평가 범위 양 끝값으로, 지정 명령은 학습 범위 안으로 만든다."""
    key, _, name = AXES[axis]
    lo, hi = (W.WALK_EVAL_CMD_RANGES if override is None else W.WALK_CMD_RANGES)[key]
    speeds = [("지정", max(lo, min(hi, override)))] if override is not None else [("최대", hi), ("반대 방향 최대", lo)]
    out = []
    for level, v in speeds:
        cmd = [0.0, 0.0, 0.0]
        cmd[axis] = v
        out.append((f"{name} ({level})", tuple(cmd)))
    return out


def build_schedule(mode: str, overrides: tuple, segment_steps: int, cycles: int = 1) -> list[PhaseSpec]:
    """모드별 평가 구간 일정을 cycles회 이어 붙인다. sequence는 회차마다 회전·전후진·측면을 모두 돌고 정지로 끝난다."""
    if cycles <= 0:
        raise ValueError(f"cycles는 1 이상이어야 합니다: {cycles}")
    axes = (2, 0, 1) if mode == "sequence" else (MODE_AXIS[mode],)
    cmds = [c for a in axes for c in _axis_commands(a, overrides[a])]
    if mode == "sequence":
        cmds.append(("정지", (0.0, 0.0, 0.0)))
    if cycles > 1:
        cmds = [(f"{cyc}회차 {name}", cmd) for cyc in range(1, cycles + 1) for name, cmd in cmds]
    return [PhaseSpec(name, i * segment_steps, (i + 1) * segment_steps, cmd) for i, (name, cmd) in enumerate(cmds)]


class TrackingStats:
    """구간별 RMSE와 전체 이동량·회전량을 넘어지지 않은 환경만으로 집계한다."""

    def __init__(self, n_phase: int, n_env: int, dt: float, dev: torch.device):
        self.dt = dt
        self.sq = torch.zeros(n_phase, S.VEC3_DIM, dtype=torch.float64, device=dev)
        self.mean = torch.zeros_like(self.sq)
        self.cnt = torch.zeros(n_phase, dtype=torch.int64, device=dev)
        self.path, self.yaw = (torch.zeros(n_env, dtype=torch.float64, device=dev) for _ in range(2))

    def add(self, phase: int, sm: dict, active: torch.Tensor) -> None:
        """한 제어 스텝의 측정값을 더한다."""
        m = active.unsqueeze(-1)
        vel = torch.cat([sm["vel_xy"], sm["ang_z"].unsqueeze(-1)], dim=-1).double()
        self.sq[phase] += torch.where(m, (vel - sm["cmd"]) ** 2, 0.0).sum(0)
        self.mean[phase] += torch.where(m, vel, 0.0).sum(0)
        self.cnt[phase] += active.sum()
        self.path += torch.where(active, sm["vel_xy"].norm(dim=-1).double() * self.dt, 0.0)
        self.yaw += torch.where(active, vel[:, S.Z_AXIS] * self.dt, 0.0)

    def phase_line(self, phase: int, spec: PhaseSpec) -> str:
        """구간의 속도 오차(RMSE)와 평균 실측 속도를 적는다."""
        n = int(self.cnt[phase])
        head = f"{spec.label} 명령({spec.cmd[0]:+.2f}, {spec.cmd[1]:+.2f}, {spec.cmd[2]:+.2f})"
        if n == 0:
            return f"{head} | 표본 없음(모든 환경이 이전 구간에서 넘어짐)"
        rmse, mean = (self.sq[phase] / n).sqrt().tolist(), (self.mean[phase] / n).tolist()
        fmt = lambda v: "/".join(f"{x:.3f}" for x in v)
        return f"{head} | RMSE {fmt(rmse)} | 평균 실측 {fmt(mean)} | 표본 {n}"

    def summary_lines(self, schedule: list[PhaseSpec], cycles: int = 1) -> list[str]:
        """같은 동작의 구간을 모든 회차에 걸쳐 합쳐 동작마다 한 줄로 적는다."""
        n_base = len(schedule) // cycles
        total = TrackingStats(n_base, 0, self.dt, self.cnt.device)
        total.sq, total.mean, total.cnt = (x.unflatten(0, (cycles, n_base)).sum(0) for x in (self.sq, self.mean, self.cnt))
        return [total.phase_line(i, p._replace(label=p.label.removeprefix("1회차 "))) for i, p in enumerate(schedule[:n_base])]


class StageJudge:
    """로봇마다 과정별 통과·탈락을 판정한다. 넘어지거나 이동·회전 구간에서 공식 정지 기준(0.1) 이하로 서 있으면 탈락한다."""

    def __init__(self, schedule: list[PhaseSpec], n_env: int, dev: torch.device, stand_thresh: float = W.STAND_THRESHOLD):
        self.schedule, self.stand_thresh, self.rows = schedule, stand_thresh, []
        self.passing = torch.ones(n_env, dtype=torch.bool, device=dev)
        self.fell = torch.zeros_like(self.passing)
        self.vel_sum = torch.zeros(n_env, S.VEC3_DIM, dtype=torch.float64, device=dev)
        self.step_cnt = torch.zeros(n_env, dtype=torch.int64, device=dev)

    def add(self, active: torch.Tensor, terminated: torch.Tensor, sm: dict) -> None:
        """한 제어 스텝의 넘어짐과 실측 속도를 로봇별로 누적한다."""
        self.fell |= terminated & active
        vel = torch.cat([sm["vel_xy"], sm["ang_z"].unsqueeze(-1)], dim=-1).double()
        self.vel_sum += torch.where(active.unsqueeze(-1), vel, 0.0)
        self.step_cnt += active.long()

    def close(self, spec: PhaseSpec) -> None:
        """과정이 끝날 때 진입한 로봇을 넘어짐·정지 탈락과 통과로 나눈다."""
        fell = self.passing & self.fell
        cmd_lvl = math.hypot(spec.cmd[0], spec.cmd[1]) + abs(spec.cmd[2])
        if cmd_lvl > self.stand_thresh:
            mean_v = self.vel_sum / self.step_cnt.clamp_min(1).unsqueeze(-1)
            move_lvl = torch.hypot(mean_v[:, 0], mean_v[:, 1]) + mean_v[:, S.Z_AXIS].abs()
            stood = self.passing & ~fell & ((self.step_cnt == 0) | (move_lvl <= self.stand_thresh))
        else:
            stood = torch.zeros_like(self.passing)
        self.rows.append((int(self.passing.sum()), int(fell.sum()), int(stood.sum())))
        self.passing = self.passing & ~fell & ~stood
        self.vel_sum.zero_()
        self.step_cnt.zero_()

    @staticmethod
    def _row(head: str, ent: int, fell: int, stood: int) -> str:
        """진입·탈락(넘어짐/정지)·통과 대수 한 줄을 만든다."""
        fail = fell + stood
        return (f"  {head} | 진입 {ent:,}대 | 탈락 {fail:,}대 "
                f"(넘어짐 {fell:,}·정지 {stood:,}, {fail / max(ent, 1) * UNIT_PCT:.1f}%) | 통과 {ent - fail:,}대")

    def lines(self, full_course: bool, cycles: int = 1) -> list[str]:
        """과정별(연속 회차면 회차별과 탈락 구간만) 진입·탈락·통과 수, 최종 합격 여부를 한글로 만든다."""
        n, passed = len(self.passing), int(self.passing.sum())
        rows = self.rows + [(0, 0, 0)] * (len(self.schedule) - len(self.rows))
        out = [f"[{'회차별' if cycles > 1 else '과정별'} 결과] 시작 {n:,}대 (탈락 = 넘어짐 또는 이동 구간 정지 ≤ {self.stand_thresh:g}, 탈락률은 진입 로봇 기준)"]
        if cycles > 1:
            n_base = len(rows) // cycles
            for c in range(cycles):
                ents, fells, stoods = zip(*rows[c * n_base:(c + 1) * n_base])
                out.append(self._row(f"{c + 1:2d}회차", ents[0], sum(fells), sum(stoods)))
            failed = [self._row(p.label, *row) for p, row in zip(self.schedule, rows) if row[1] + row[2] > 0]
            out += ["[탈락 구간]", *failed] if failed else []
        else:
            out += [self._row(f"{i:2d}. {p.label}", *row) for i, (p, row) in enumerate(zip(self.schedule, rows), start=1)]
        out.append(
            f"[주의] 이동·회전 구간에서 평균 움직임(수평속도+|회전|)이 공식 정지 기준({self.stand_thresh:g}) 이하이면 탈락한다. "
            "목표 속도 추종 정밀도는 위의 속도 오차와 평균 실측 속도로 따로 확인한다."
        )
        ok = passed * PASS_TOTAL >= n * PASS_ROBOTS
        verdict = ("합격" if ok else "불합격") + f" (기준 {PASS_TOTAL:,}대 중 {PASS_ROBOTS}대 이상)"
        if n != PASS_TOTAL or not full_course:
            verdict = f"참고용 결과: 정식 판정은 {PASS_TOTAL:,}대로 전체 과정을 평가해야 함"
        out.append(f"[최종] {n:,}대 중 {passed:,}대 통과 ({passed / n * UNIT_PCT:.1f}%) → {verdict}")
        return out
