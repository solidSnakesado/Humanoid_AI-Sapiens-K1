"""AI Sapiens K1 Rev.3 Phase 1-C 상자 탐색·접근 상위 정책 PPO 학습 스크립트 (하위 보행·스쿼트 정책은 얼려서 사용)."""

import argparse
import contextlib
import io
import math
import os
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_nav_cfg as N

parser = argparse.ArgumentParser(description="K1 상자 탐색·접근 상위 내비게이션 PPO 학습")
parser.add_argument("--num_envs", type=int, default=N.NAV_NUM_ENVS, help="병렬 시뮬레이션 환경 수")
parser.add_argument("--max_iterations", type=int, default=N.NAV_MAX_ITERATIONS, help="PPO 최대 반복 횟수")
parser.add_argument("--checkpoint", type=str, default=None, help="이어서 학습할 상위 정책 체크포인트(.pt) 경로")
parser.add_argument("--with_obstacle", action="store_true", help="초기 거리의 절반 위치에 장애물 상자를 둔다 (충돌 시 종료)")
parser.add_argument("--walk_checkpoint", type=str, default=str(ROOT / "logs/k1_walk/2026-12-26_18-21-26/model_7497.pt"), help="보행 정책 체크포인트")
parser.add_argument("--squat_checkpoint", type=str, default=str(ROOT / "logs/k1_squat/2026-12-26_07-25-47/model_1499.pt"), help="스쿼트 정책 체크포인트")
parser.add_argument("--log_root", type=Path, default=ROOT / "logs/k1_nav", help="학습 로그 저장 루트 경로")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.max_iterations <= 0:
    parser.error("--num_envs와 --max_iterations는 양의 정수여야 합니다.")
for path in filter(None, (args.walk_checkpoint, args.squat_checkpoint, args.checkpoint)):
    if not Path(path).is_file():
        parser.error(f"체크포인트 파일이 없습니다: {path}")
simulation_app = AppLauncher(args).app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from k1_nav_env import K1NavEnv, make_nav_env_cfg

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
    ("Mean reward:", "평균 보상:"),
    ("Mean episode length:", "평균 에피소드 길이:"),
    ("Mean episode pos_err_m:", "평균 목표 위치 오차(m):"),
    ("Mean episode yaw_err_deg:", "평균 목표 각도 오차(deg):"),
    ("Mean episode found_pct:", "평균 상자 탐색률(%):"),
    ("Mean episode recheck_pct:", "평균 숙여 재확인율(%):"),
    ("Mean episode ready_pct:", "평균 앉기 준비 도달률(%):"),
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


class KoreanNavRunner(OnPolicyRunner):
    """공식 rsl_rl 진행 UI 형식은 그대로 유지하고 영어 문자만 한글로 바꿔 줄을 맞춰 출력한다."""

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().log(locs, width=width, pad=pad)
        print(_align_ko_log(buf.getvalue(), pad), end="", flush=True)


def cap_noise_std(alg) -> None:
    """매 PPO 업데이트 직후 행동 노이즈 표준편차를 초기값 이하로 자른다 (엔트로피 보상으로 인한 폭주 방지)."""
    update = alg.update

    def capped_update() -> dict:
        losses = update()
        alg.policy.log_std.data.clamp_(max=math.log(N.NAV_INIT_NOISE_STD))
        return losses

    alg.update = capped_update


def main() -> None:
    ppo_dict = N.build_nav_ppo_runner_dict(args.max_iterations)
    env_cfg = make_nav_env_cfg(num_envs=args.num_envs)
    env_cfg.seed, env_cfg.sim.device = ppo_dict["seed"], args.device
    env = RslRlVecEnvWrapper(K1NavEnv(env_cfg, args.walk_checkpoint, args.squat_checkpoint, with_obstacle=args.with_obstacle))

    log_dir = args.log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[학습 시작] K1 상자 탐색·접근 | 환경 수: {args.num_envs} | 목표 반복: {args.max_iterations} | 로그: {log_dir}", flush=True)
    runner = KoreanNavRunner(env, ppo_dict, log_dir=str(log_dir), device=env.device)
    runner.git_status_repos = []  # rsl_rl의 Git 상태 조회와 영어 안내 문구를 막는다
    cap_noise_std(runner.alg)

    if args.checkpoint:
        runner.load(args.checkpoint)
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)  # 항상 0초부터 전 순서를 학습한다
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
