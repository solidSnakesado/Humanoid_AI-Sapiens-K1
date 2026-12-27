"""K1 Phase 1-C 상자 탐색·접근 상위 정책 정식 평가(1,000대) 및 실시간 재생 스크립트."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_nav_cfg as N
import k1_walk_cfg as W

CAMERA_NUM_ENVS, PLAY_NUM_ENVS = 8, 1  # 실제 카메라 대조·재생 기본 대수 (소유자 확정, 2026-12-26)
PROGRESS_PRINTS = 10  # 에피소드당 진행 출력 횟수 (화면 표시 전용)
PCT_OR_CM = 100.0  # 표준 단위 환산 (비율->%, m->cm)

parser = argparse.ArgumentParser(description="K1 상자 탐색·접근 상위 정책 평가 및 재생")
parser.add_argument("--nav_checkpoint", type=str, required=True, help="상위 내비게이션 정책 체크포인트(.pt) 경로")
parser.add_argument("--num_envs", type=int, default=None, help="병렬 환경 수 (미지정: 정식 평가 1000, --use_camera 8, --play 1)")
parser.add_argument("--use_camera", action="store_true", help="수식 카메라 대신 실제 깊이 카메라(64x36)를 사용")
parser.add_argument("--with_obstacle", action="store_true", help="초기 거리의 절반 위치에 장애물 상자를 둔다")
parser.add_argument("--play", action="store_true", help="상자를 화면에 띄우고 창을 닫을 때까지 실시간 재생")
parser.add_argument("--eval_s", type=float, default=N.NAV_EPISODE_LENGTH_S, help="로봇당 평가 시간 [s]")
parser.add_argument("--walk_checkpoint", type=str, default=str(ROOT / "logs/k1_walk/2026-12-26_18-21-26/model_7497.pt"), help="보행 정책 체크포인트")
parser.add_argument("--squat_checkpoint", type=str, default=str(ROOT / "logs/k1_squat/2026-12-26_07-25-47/model_1499.pt"), help="스쿼트 정책 체크포인트")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs is None:
    args.num_envs = PLAY_NUM_ENVS if args.play else CAMERA_NUM_ENVS if args.use_camera else N.EVAL_NUM_ENVS
if args.num_envs <= 0 or not args.eval_s >= N.NAV_STEP_DT:
    parser.error(f"--num_envs는 양의 정수, --eval_s는 상위 제어 주기 {N.NAV_STEP_DT:.2f}초 이상이어야 합니다.")
for path in (args.nav_checkpoint, args.walk_checkpoint, args.squat_checkpoint):
    if not Path(path).is_file():
        parser.error(f"체크포인트 파일이 없습니다: {path}")
if args.use_camera:
    args.enable_cameras = True  # 깊이 카메라 렌더링 필수 설정
simulation_app = AppLauncher(args).app

import torch
from k1_nav_env import K1NavEnv, make_nav_env_cfg
from k1_policy_bridge import load_rsl_policy


def build_env() -> K1NavEnv:
    """평가용 상위 환경을 만든다. 시간 초과 리셋이 마지막 결과를 지우지 않도록 한 스텝 길게 잡는다."""
    cfg = make_nav_env_cfg(args.num_envs, eval_mode=True, use_camera=args.use_camera, spawn_boxes=args.play)
    cfg.seed, cfg.sim.device = N.build_nav_ppo_runner_dict()["seed"], args.device
    cfg.episode_length_s = args.eval_s + N.NAV_STEP_DT
    return K1NavEnv(cfg, args.walk_checkpoint, args.squat_checkpoint, use_camera=args.use_camera, with_obstacle=args.with_obstacle)


def pace_realtime(env: K1NavEnv) -> None:
    """재생이 끊겨 보이지 않도록 하위 제어 주기(50Hz)마다 실제 시간에 맞춰 기다린다."""
    low_level, clock = env._low_level_step, [time.perf_counter()]

    def paced() -> None:
        time.sleep(max(0.0, clock[0] + W.WALK_STEP_DT - time.perf_counter()))
        clock[0] = time.perf_counter()
        low_level()

    env._low_level_step = paced


@torch.inference_mode()
def run_episode(env: K1NavEnv, policy) -> bool:
    """전 로봇을 무작위 배치로 1회 실행하고 단계별 통과 대수를 출력한다. 창이 닫혀 중단되면 거짓을 반환한다."""
    n, steps, t0 = env.num_envs, round(args.eval_s / N.NAV_STEP_DT), time.time()
    active = torch.ones(n, dtype=torch.bool, device=env.device)
    found, rechecked, ready, hit = torch.zeros(4, n, dtype=torch.bool, device=env.device)
    viol, viol_prev = torch.zeros_like(env.ankle_viol_cnt), env.ankle_viol_cnt.clone()
    obs = env.reset()[0]
    for k in range(1, steps + 1):
        if not simulation_app.is_running():
            return False
        obs = env.step(policy(obs["policy"]))[0]
        # 종료된 로봇은 step 안에서 이미 리셋됐으므로, 사건 표시(다음 스텝 전까지 유지)로 종료 순간을 함께 센다
        viol += (env.ankle_viol_cnt - viol_prev) * active
        viol_prev = env.ankle_viol_cnt.clone()
        hit |= env.hit_box & active
        found |= env.just_found & active
        rechecked |= env.just_rechecked & active
        active &= ~env.reset_terminated
        ready |= env.is_ready() & active
        if k % max(1, steps // PROGRESS_PRINTS) == 0 or k == steps:
            end = time.strftime("%H:%M:%S", time.localtime(time.time() + (time.time() - t0) * (steps - k) / k))
            print(f"[진행] {k}/{steps} 스텝 ({k / steps * PCT_OR_CM:.0f}%) | 생존 {int(active.sum())}/{n}대 | "
                  f"발견 {int(found.sum())}대 | 앉기 준비 {int((ready & active).sum())}대 | 예상 종료 {end}", flush=True)
    report(env, active, hit, viol, (("탐색 발견", found), ("숙여 재확인", rechecked), ("비충돌·생존", active), ("앉기 준비 정렬·정지", ready)))
    return True


def report(env: K1NavEnv, active: torch.Tensor, hit: torch.Tensor, viol: torch.Tensor, stages: tuple) -> None:
    """앞 단계를 통과한 로봇만 다음 단계로 넘기며 진입·탈락·통과 대수와 최종 판정을 출력한다."""
    n, passed = env.num_envs, torch.ones_like(active)
    print(f"\n=== K1 상자 탐색·접근 평가 결과 ({n:,}대, {args.eval_s:.0f}초, "
          f"{'실제 깊이 카메라' if args.use_camera else '수식 카메라'}, 장애물 {'있음' if args.with_obstacle else '없음'}) ===")
    for i, (name, ok) in enumerate(stages, 1):
        entered, passed = int(passed.sum()), passed & ok
        print(f"[{i}단계] {name}: 진입 {entered:,}대 | 탈락 {entered - int(passed.sum()):,}대 | 통과 {int(passed.sum()):,}대")
    pos_err, yaw_err = env.true_errors()
    err = (f"{pos_err[active].mean().item() * PCT_OR_CM:.1f} cm | 평균 각도 오차 {math.degrees(yaw_err[active].mean().item()):.1f} deg"
           if active.any() else "생존 로봇 없음")
    print(f"[안전] 발목 항복 한계 위반 총 {int(viol.sum()):,}건 | 상자·장애물 충돌 {int(hit.sum()):,}대 | 넘어짐·비정상 종료 {int((~active & ~hit).sum()):,}대")
    print(f"[정확도] 생존 로봇의 최종 평균 위치 오차 {err}")
    count, need = int(passed.sum()), math.ceil(n * N.EVAL_PASS_ENVS / N.EVAL_NUM_ENVS)
    note = " ※ 참고용 (정식 판정은 수식 카메라 1,000대)" if n != N.EVAL_NUM_ENVS or args.use_camera else ""
    print(f"[최종] {n:,}대 중 {count:,}대 통과 ({count / n * PCT_OR_CM:.1f}%) → {'합격' if count >= need else '불합격'} "
          f"(기준 {n:,}대 중 {need:,}대 이상){note}", flush=True)


def main() -> None:
    env = build_env()
    policy = load_rsl_policy(args.nav_checkpoint, N.NAV_OBS_DIM, N.NAV_CRITIC_DIM, N.build_nav_ppo_runner_dict(), env.device, N.NAV_ACTION_DIM)
    if args.play:
        pace_realtime(env)
    while run_episode(env, policy) and args.play:
        pass  # 재생은 창을 닫을 때까지 새 무작위 배치로 반복한다
    sys.stdout.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
