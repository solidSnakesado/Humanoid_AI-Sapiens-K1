"""공식 배포 K1 보행 정책(ONNX)을 eval_walk.py와 같은 일정·지표·합격 기준으로 평가하고 재생하는 비교용 스크립트."""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_squat_cfg as S
import k1_walk_cfg as W

parser = argparse.ArgumentParser(description="K1 23 DOF 공식 배포 ONNX 보행 정책 비교 평가 및 GUI 재생")
parser.add_argument("--policy", type=str, default="walk_natural", choices=("walk_default", "walk_natural"), help="평가할 공식 배포 정책")
parser.add_argument("--mode", type=str, default="sequence", choices=("spin", "straight", "strafe", "sequence"), help="평가 주행 모드")
parser.add_argument("--vx", type=float, default=None, help="전후진 속도 [m/s] (미지정 시 공식 최대·반대 방향 최대를 차례로 평가)")
parser.add_argument("--vy", type=float, default=None, help="측면 속도 [m/s] (미지정 시 공식 최대·반대 방향 최대를 차례로 평가)")
parser.add_argument("--wz", type=float, default=None, help="제자리 회전 각속도 [rad/s] (미지정 시 공식 최대·반대 방향 최대를 차례로 평가)")
parser.add_argument("--segment_s", type=float, default=W.CMD_RESAMPLE_TIME_S, help="구간당 평가 시간 [s] (기본: 공식 명령 유지 시간 10초)")
parser.add_argument("--num_envs", type=int, default=S.PLAY_NUM_ENVS, help="평가 병렬 환경 수")
parser.add_argument("--play", action="store_true", help="평가 완료 후 GUI 창을 닫을 때까지 반복 재생")
parser.add_argument("--show_colliders", action="store_true", help="외형을 숨기고 충돌 형상만 화면에 표시(--play와 함께 사용)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.segment_s <= 0.0:
    parser.error("--num_envs와 --segment_s는 양수여야 합니다.")
if args.show_colliders and (not args.play or args.headless):
    parser.error("--show_colliders는 --headless 없이 --play와 함께 써야 합니다.")
if args.show_colliders:
    args.kit_args += " --/app/settings/persistent=false --/persistent/app/hydra/displayPurpose/guide=true"
simulation_app = AppLauncher(args).app

import isaaclab.sim as sim_utils
import omni.kit.app
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from k1_walk_eval import StageJudge, TrackingStats, build_schedule
from k1_walk_official_onnx import OnnxMlpPolicy, build_official_onnx_env, load_official_sim2real
from k1_walk_selfcontact import SelfContactNotice

UNIT_PCT = 100.0  # 비율 -> 백분율(%) 표준 환산 상수
SEC_PER_MIN = 60.0  # 초 -> 분 표준 환산 상수


def _print_progress(label: str, done: int, total: int, dt: float, alive: int, n: int, t_start: float) -> None:
    """구간이 끝날 때마다 진행률과 예상 종료 시각을 출력한다."""
    elapsed = time.perf_counter() - t_start
    rem = elapsed * (total - done) / done
    eta = (datetime.now() + timedelta(seconds=rem)).strftime("%H:%M:%S")
    print(f"[진행] {label} {done * dt:.1f}/{total * dt:.1f}초 ({done / total * UNIT_PCT:.1f}%) | 생존 {alive}/{n}대 | "
          f"경과 {elapsed:.1f}초 | 남은 시간 {rem:.1f}초 | 예상 종료 {eta}", flush=True)


def _print_report(stats: TrackingStats, judge: StageJudge, contact, schedule: list, survived: torch.Tensor, net: float, elapsed: float) -> None:
    """측정값과 과정별 탈락 수, 최종 합격 여부를 출력한다."""
    n, alive = len(survived), int(survived.sum())
    print("=== K1 23 DOF 공식 배포 ONNX 평지 보행 평가 결과 ===", flush=True)
    print(f"공식 정책: {args.policy} | 모드: {args.mode} | 환경 수: {n} | "
          f"평가 시간: {schedule[-1].end * stats.dt:.1f}초 | 총 소요: {elapsed:.2f}초 ({elapsed / SEC_PER_MIN:.2f}분)")
    print(f"생존율(넘어지지 않은 비율): {alive / n * UNIT_PCT:.2f}% ({alive}/{n})")
    print("구간별 추종 (vx m/s / vy m/s / wz rad/s, 명령 전환 구간 포함, 넘어진 뒤는 제외)")
    for i, spec in enumerate(schedule):
        print("  " + stats.phase_line(i, spec))
    print(f"평균 이동 경로/순변위: {stats.path.mean().item():.3f} m / {net:.3f} m | 누적 회전각: {math.degrees(stats.yaw.mean().item()):.2f} deg")
    print("\n".join(contact.lines()))
    full_course = args.mode == "sequence" and args.segment_s == W.CMD_RESAMPLE_TIME_S and (args.vx, args.vy, args.wz) == (None, None, None)
    print("\n".join(judge.lines(full_course)), flush=True)


def _phase_index(schedule: list, step: int) -> int:
    """스텝이 속한 구간 번호를 반환한다(끝을 넘으면 마지막 구간)."""
    return next((i for i, p in enumerate(schedule) if step < p.end), len(schedule) - 1)


def _play(base, env: RslRlVecEnvWrapper, policy, notice: SelfContactNotice, schedule: list, max_steps: int) -> None:
    """GUI 창을 닫을 때까지 같은 일정을 반복 재생한다."""
    obs, step = None, 0
    while simulation_app.is_running():
        if obs is None:
            base.set_velocity_command(*schedule[0].cmd)
            (obs, _), step = env.reset(), 0
            notice.reset()
            print("[재생] 로봇을 리셋하고 첫 구간부터 시작합니다.", flush=True)
        spec = schedule[_phase_index(schedule, step)]
        action = policy(obs["policy"])
        base.set_velocity_command(*schedule[_phase_index(schedule, (step + 1) % max_steps)].cmd)
        obs, _, dones, _ = env.step(action)
        step += 1
        notice.step(spec, step, base.step_metrics["self_contact"], torch.ones_like(base.reset_terminated), base.reset_terminated)
        if step == spec.end or dones.any():
            notice.end_segment(spec, step)
        if dones.any():
            obs = None


def main() -> None:
    segment_steps = max(round(args.segment_s / W.WALK_STEP_DT), 1)
    schedule = build_schedule(args.mode, (args.vx, args.vy, args.wz), segment_steps)
    max_steps = schedule[-1].end
    base = build_official_onnx_env(args.policy, args.num_envs, (max_steps - 0.5) * W.WALK_STEP_DT)
    env = RslRlVecEnvWrapper(base, clip_actions=W.WALK_PPO_CLIP_ACTIONS)
    policy = OnnxMlpPolicy.from_onnx(load_official_sim2real(args.policy)["onnx_path"], base.device)

    n, dev = base.num_envs, base.device
    stats = TrackingStats(len(schedule), n, base.step_dt, dev)
    judge = StageJudge(schedule, n, dev, W.STAND_THRESHOLD)
    notice = SelfContactNotice(base.scene, n, base.step_dt, dev) if args.play else None
    if args.play:
        quit_sub = omni.kit.app.get_app().get_shutdown_event_stream().create_subscription_to_pop_by_type(
            omni.kit.app.POST_QUIT_EVENT_TYPE, lambda _: os._exit(0), order=-1)
    if args.show_colliders:
        for prim in sim_utils.find_matching_prims("/World/envs/env_.*/Robot/.*/visuals"):
            sim_utils.set_prim_visibility(prim, False)
    with torch.inference_mode():
        base.set_velocity_command(*schedule[0].cmd)
        obs, _ = env.reset()
        init_xy = base.robot.data.root_pos_w[:, :S.Z_AXIS].clone()
        last_xy, active = init_xy.clone(), torch.ones(n, dtype=torch.bool, device=dev)
        survived, t_start = active.clone(), time.perf_counter()
        for step in range(max_steps):
            i = _phase_index(schedule, step)
            action = policy(obs["policy"])
            base.set_velocity_command(*schedule[_phase_index(schedule, step + 1)].cmd)
            obs, _, dones, _ = env.step(action)
            stats.add(i, base.step_metrics, active)
            judge.add(active, base.reset_terminated, base.step_metrics)
            base.self_contact.add(base.step_metrics["self_contact"], active)
            if notice:
                notice.step(schedule[i], step + 1, base.step_metrics["self_contact"], active, base.reset_terminated)
            last_xy = torch.where(active.unsqueeze(-1), base.step_metrics["root_xy"], last_xy)
            survived &= ~(base.reset_terminated & active)
            active &= dones == 0
            all_dead = not active.any()
            if step + 1 == schedule[i].end or all_dead:
                judge.close(schedule[i])
                _print_progress(schedule[i].label, step + 1, max_steps, base.step_dt, int(survived.sum()), n, t_start)
                if notice:
                    notice.end_segment(schedule[i], step + 1)
            if all_dead:
                break
        net = (last_xy - init_xy).norm(dim=-1).mean().item()
        _print_report(stats, judge, base.self_contact, schedule, survived, net, time.perf_counter() - t_start)
        if args.play and not getattr(args, "headless", False):
            _play(base, env, policy, notice, schedule, max_steps)

    sys.stdout.flush()
    sys.stderr.flush()
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
