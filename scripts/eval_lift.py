"""K1 Phase 2 상자 파지·수평 들기·기립 정책 정식 평가(1,000대) 및 실시간 재생 스크립트."""

import argparse
import contextlib
import io
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_lift_cfg as L
import k1_squat_cfg as S

PROGRESS_PRINTS = 10  # 에피소드당 진행 출력 횟수 (화면 표시 전용)

parser = argparse.ArgumentParser(description="K1 상자 파지·수평 들기 정책 평가 및 재생")
parser.add_argument("--checkpoint", type=str, required=True, help="평가할 들기 정책 체크포인트(.pt) 경로")
parser.add_argument("--num_envs", type=int, default=L.EVAL_NUM_ENVS, help="평가 병렬 환경 수 (정식 평가 1000)")
parser.add_argument("--eval_s", type=float, default=L.LIFT_EPISODE_LENGTH_S, help="로봇당 평가 시간 [s]")
parser.add_argument("--play", action="store_true", help="창을 닫을 때까지 50Hz 실시간으로 반복 재생")
parser.add_argument("--show_colliders", action="store_true", help="로봇 외형을 숨기고 충돌 형상만 표시 (--play와 함께 사용)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or not args.eval_s >= S.SIM2REAL["step_dt"]:
    parser.error(f"--num_envs는 양의 정수, --eval_s는 제어 주기 {S.SIM2REAL['step_dt']:.2f}초 이상이어야 합니다.")
if not Path(args.checkpoint).is_file():
    parser.error(f"체크포인트 파일이 없습니다: {args.checkpoint}")
if args.show_colliders and (not args.play or args.headless):
    parser.error("--show_colliders는 --headless 없이 --play와 함께 써야 합니다.")
if args.show_colliders:
    args.kit_args += " --/app/settings/persistent=false --/persistent/app/hydra/displayPurpose/guide=true"
simulation_app = AppLauncher(args).app

import isaaclab.sim as sim_utils
import torch
from k1_lift_env import K1LiftEnv, make_lift_env_cfg
from k1_lift_rewards import UNIT_PCT_OR_CM, LiftStageJudge
from k1_policy_bridge import load_rsl_policy
from k1_walk_selfcontact import SelfContactStats


def build_env() -> K1LiftEnv:
    """평가 환경을 만든다. 시간 초과 리셋이 마지막 스텝 결과를 지우지 않도록 한 스텝 길게 잡는다."""
    cfg = make_lift_env_cfg(args.num_envs, eval_mode=True)
    cfg.seed, cfg.sim.device = S.PPO_SEED, args.device
    cfg.episode_length_s = args.eval_s + S.SIM2REAL["step_dt"]
    return K1LiftEnv(cfg)


@torch.inference_mode()
def run_episode(env: K1LiftEnv, policy) -> bool:
    """전 로봇을 무작위 상자 배치로 1회 실행하고 결과를 출력한다. 창이 닫혀 중단되면 거짓을 반환한다."""
    n, steps, t0 = env.num_envs, round(args.eval_s / env.step_dt), time.time()
    active, judge = torch.ones(n, dtype=torch.bool, device=env.device), LiftStageJudge(env.size_idx)
    contact = SelfContactStats(env.scene, env.device) if env.has_self_contact else None
    obs, clock = env.reset()[0], time.perf_counter()
    for k in range(1, steps + 1):
        if not simulation_app.is_running():
            return False
        obs = env.step(policy(obs["policy"]).clamp(-S.PPO_CLIP_ACTIONS, S.PPO_CLIP_ACTIONS))[0]
        judge.add(active, env.reset_terminated, env.step_metrics)  # 측정값은 자동 리셋 직전에 저장된 값이다
        active &= ~env.reset_terminated
        if contact:
            contact.add(contact.pair_forces(), active)
        if args.play:  # 제어 주기(50Hz)마다 실제 시간에 맞춰 기다린다
            time.sleep(max(0.0, clock + env.step_dt - time.perf_counter()))
            clock = time.perf_counter()
        if k % max(1, steps // PROGRESS_PRINTS) == 0 or k == steps:
            remain = (time.time() - t0) * (steps - k) / k
            end = time.strftime("%H:%M:%S", time.localtime(time.time() + remain))
            print(f"[진행] {k}/{steps} 스텝 ({k / steps * UNIT_PCT_OR_CM:.0f}%) | 생존 {int(active.sum()):,}/{n:,}대 | "
                  f"유지 성공 {int((judge.stage3_passed & active).sum()):,}대 | 남은 시간 {remain:.1f}초 | 예상 종료 {end}", flush=True)
    print(f"\n=== K1 상자 파지·수평 들기 평가 결과 ({n:,}대, {args.eval_s:.2f}초, 상자 {L.EVAL_MASS_KG:.1f} kg, 마찰 {L.EVAL_BOX_FRICTION:.1f}) ===")
    print("\n".join(contact.lines() if contact else [f"자기접촉: {L.EVAL_NUM_ENVS:,}대 이하 평가에서만 측정"]))
    print("\n".join(judge.lines(full_course=args.eval_s == L.LIFT_EPISODE_LENGTH_S)), flush=True)
    return True


def main() -> None:
    env = build_env()
    with contextlib.redirect_stdout(io.StringIO()):  # rsl_rl의 영어 신경망 구조 출력을 숨긴다
        policy = load_rsl_policy(args.checkpoint, L.POLICY_OBS_DIM, L.CRITIC_OBS_DIM, L.build_lift_ppo_runner_dict(), env.device)
    if args.show_colliders:
        for prim in sim_utils.find_matching_prims("/World/envs/env_.*/Robot/.*/visuals"):
            sim_utils.set_prim_visibility(prim, False)
    while run_episode(env, policy) and args.play:
        pass  # 재생은 창을 닫을 때까지 새 무작위 배치로 반복한다
    sys.stdout.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
