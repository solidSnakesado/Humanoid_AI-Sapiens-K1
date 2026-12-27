"""AI Sapiens K1 Rev.3 공식 cyclo_lab 23 DOF 평지 보행 PPO 직접 강화학습 스크립트."""

import argparse
import contextlib
import io
import os
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_walk_cfg as W

parser = argparse.ArgumentParser(description="K1 23 DOF 공식 cyclo_lab 평지 보행 직접 PPO 학습")
parser.add_argument("--num_envs", type=int, default=W.WALK_NUM_ENVS, help="병렬 시뮬레이션 환경 수 (공식 기본: 4096)")
parser.add_argument("--max_iterations", type=int, default=W.WALK_PPO_MAX_ITERATIONS, help="PPO 최대 반복 횟수 (공식 기본: 10000)")
parser.add_argument("--checkpoint", type=str, default=None, help="이어서 학습할 체크포인트(.pt) 경로")
parser.add_argument("--log_root", type=Path, default=ROOT / "logs/k1_walk", help="학습 로그 저장 루트 경로")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.max_iterations <= 0:
    parser.error("--num_envs와 --max_iterations는 양의 정수여야 합니다.")
simulation_app = AppLauncher(args).app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from k1_walk_env import K1WalkEnv
from k1_walk_scene import make_walk_env_cfg

# rsl_rl 기본 진행 UI의 영어 항목명 -> 한글 치환표 (원래 표기 형식·정렬은 유지)
RSL_RL_KO_LABELS = (
    ("Learning iteration", "학습 반복"),
    ("Computation:", "연산 속도:"),
    ("steps/s", "스텝/초"),
    ("(collection:", "(수집:"),
    (", learning ", ", 학습 "),
    ("Mean action noise std:", "평균 행동 노이즈 표준편차:"),
    ("Mean value_function loss:", "평균 가치함수 손실:"),
    ("Mean surrogate loss:", "평균 정책 손실:"),
    ("Mean entropy loss:", "평균 엔트로피 손실:"),
    ("value_function:", "가치함수 손실:"),
    ("surrogate:", "정책 손실:"),
    ("entropy:", "엔트로피 손실:"),
    ("Mean extrinsic reward:", "평균 외적 보상:"),
    ("Mean intrinsic reward:", "평균 내적 보상:"),
    ("Mean reward:", "평균 보상:"),
    ("Mean episode length:", "평균 에피소드 길이:"),
    ("Mean episode lin_vel_err_mps:", "평균 이동 속도 오차(m/s):"),
    ("Mean episode ang_vel_err_rps:", "평균 회전 속도 오차(rad/s):"),
    ("Total timesteps:", "누적 스텝:"),
    ("Iteration time:", "반복 소요 시간:"),
    ("Time elapsed:", "경과 시간:"),
    ("ETA:", "예상 남은 시간:"),
)


def _disp_width(text: str) -> int:
    """터미널 표시 너비(한글 2칸, 영문·숫자 1칸)를 계산한다."""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in text)


def _align_ko_log(text: str, pad: int) -> str:
    """rsl_rl 로그의 영어 항목명을 한글로 바꾸고 콜론(:) 위치를 세로로 맞춘다."""
    for eng, kor in RSL_RL_KO_LABELS:
        text = text.replace(eng, kor)
    lines = []
    for line in text.splitlines():
        if ":" in line and not line.startswith(("#", "-")):
            left, right = line.split(":", 1)
            label = left.strip()
            lines.append(f"{' ' * max(pad - _disp_width(label) - 1, 0)}{label}:{right}")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


class KoreanWalkRunner(OnPolicyRunner):
    """공식 rsl_rl 진행 UI 형식은 그대로 유지하고 영어 문자만 한글로 바꿔 줄을 맞춰 출력한다."""

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().log(locs, width=width, pad=pad)
        print(_align_ko_log(buf.getvalue(), pad), end="", flush=True)


def main() -> None:
    ppo_dict = W.build_walk_ppo_runner_dict(args.max_iterations)
    env_cfg = make_walk_env_cfg(num_envs=args.num_envs, eval_mode=False)
    env_cfg.seed = ppo_dict["seed"]
    base_env = K1WalkEnv(env_cfg)
    env = RslRlVecEnvWrapper(base_env, clip_actions=W.WALK_PPO_CLIP_ACTIONS)

    log_dir = args.log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[학습 시작] 공식 cyclo_lab K1 Rev.3 | 환경 수: {args.num_envs} | 목표 반복: {args.max_iterations} | 로그: {log_dir}", flush=True)
    runner = KoreanWalkRunner(env, ppo_dict, log_dir=str(log_dir), device=env.device)

    if args.checkpoint:
        runner.load(args.checkpoint)
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    final_ckpt = log_dir / f"model_{runner.current_learning_iteration}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))
    if runner.writer is not None:
        runner.writer.close()
    print(f"[학습 완료] 로그 경로: {log_dir} | 체크포인트: {final_ckpt}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
