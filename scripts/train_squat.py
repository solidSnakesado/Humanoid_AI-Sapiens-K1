"""AI Sapiens K1 Rev.3 23 DOF BeyondMimic 스쿼트 PPO 학습 스크립트."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
from k1_squat_cfg import DEFAULT_NUM_ENVS, PPO_CLIP_ACTIONS, PPO_MAX_ITERATIONS, build_ppo_runner_dict

parser = argparse.ArgumentParser(description="K1 23 DOF BeyondMimic 스쿼트 학습")
parser.add_argument("--num_envs", type=int, default=DEFAULT_NUM_ENVS, help="병렬 시뮬레이션 환경 수")
parser.add_argument("--max_iterations", type=int, default=PPO_MAX_ITERATIONS, help="PPO 최대 반복 횟수")
parser.add_argument("--checkpoint", type=str, default=None, help="이어서 학습할 체크포인트 경로")
parser.add_argument("--log_root", type=Path, default=ROOT / "logs/k1_squat", help="학습 로그 저장 루트 경로")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from k1_squat_env import K1SquatEnv, K1SquatEnvCfg


def main() -> None:
    ppo_dict = build_ppo_runner_dict(args.max_iterations)
    env_cfg = K1SquatEnvCfg()
    env_cfg.seed = ppo_dict["seed"]  # PPO 러너 시드와 환경 시드 동기화
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.eval_mode = False
    env = RslRlVecEnvWrapper(K1SquatEnv(env_cfg), clip_actions=PPO_CLIP_ACTIONS)

    log_dir = args.log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, ppo_dict, log_dir=str(log_dir), device=env.device)

    if args.checkpoint:
        runner.load(args.checkpoint)
        # 필수 버그 방지: 체크포인트 로드 후 옵티마이저 학습률과 PPO 내부 학습률 동기화
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    final_ckpt = log_dir / f"model_{runner.current_learning_iteration}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))  # 짧은 스모크 테스트에서도 최종 체크포인트 저장 보장
    if runner.writer is not None:
        runner.writer.close()
    print(f"[학습 완료] 로그 경로: {log_dir} | 체크포인트: {final_ckpt}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
