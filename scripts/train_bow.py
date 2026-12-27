"""AI Sapiens K1 Rev.3 상체만 숙여 보기(k1_bow) PPO 학습 스크립트 (무릎은 기립 각도 고정, 상체 40도, 1사이클 2초)."""

import argparse
import contextlib
import io
import os
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_bow_cfg as B
import k1_nav_cfg as N
import k1_squat_cfg as S

parser = argparse.ArgumentParser(description="K1 상체만 숙여 보기 PPO 학습")
parser.add_argument("--num_envs", type=int, default=N.NAV_NUM_ENVS, help="병렬 시뮬레이션 환경 수")
parser.add_argument("--max_iterations", type=int, default=B.BOW_MAX_ITERATIONS, help="PPO 최대 반복 횟수")
parser.add_argument("--checkpoint", type=str, default=None, help="이어서 학습할 숙임 정책 체크포인트(.pt) 경로")
parser.add_argument("--log_root", type=Path, default=ROOT / "logs/k1_bow", help="학습 로그 저장 루트 경로")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.max_iterations <= 0:
    parser.error("--num_envs와 --max_iterations는 양의 정수여야 합니다.")
if args.checkpoint and not Path(args.checkpoint).is_file():
    parser.error(f"체크포인트 파일이 없습니다: {args.checkpoint}")
simulation_app = AppLauncher(args).app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from k1_squat_env import K1SquatEnv, K1SquatEnvCfg

# rsl_rl 기본 진행 UI의 영어 항목명 -> 한글 치환표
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
    ("Mean episode pelvis_height_err_m:", "평균 골반 높이 오차(m):"),
    ("Mean episode anchor_ori_err_rad:", "평균 앵커 자세 오차(rad):"),
    ("Mean episode ankle_yield_ratio:", "발목 항복 토크 최대 사용률:"),
    ("Mean episode ankle_yield_viol_count:", "발목 위반 수:"),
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


class K1BowEnv(K1SquatEnv):
    """참조 궤적만 상체 숙임으로 바꾼 스쿼트 환경. 관측·행동·200Hz 발목 항복 클램핑·소프트 관절 한계·DR은 그대로 상속한다."""

    def __init__(self, cfg: K1SquatEnvCfg):
        super().__init__(cfg)
        self.motion = B.BowMotionLibrary(self.robot.joint_names, S.SIM2REAL["step_dt"], self.device)
        self._update_reference()


class KoreanBowRunner(OnPolicyRunner):
    """공식 rsl_rl 진행 UI 형식을 유지하고 한글 항목명·진행률·예상 종료 시각을 줄 맞춰 출력한다."""

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().log(locs, width=width, pad=pad)
        done, total = locs["it"] - locs["start_iter"] + 1, locs["num_learning_iterations"]
        end = time.strftime("%m-%d %H:%M:%S", time.localtime(time.time() + self.tot_time / done * (total - done)))
        text = buf.getvalue().rstrip("\n") + f"\n진행률: {done / total:.1%} ({done}/{total}회)\n예상 종료 시각: {end}\n"
        print(_align_ko_log(text, pad), flush=True)


def main() -> None:
    ppo_dict = B.build_bow_ppo_runner_dict(args.max_iterations)
    env_cfg = K1SquatEnvCfg()
    env_cfg.scene.num_envs, env_cfg.eval_mode, env_cfg.episode_length_s = args.num_envs, False, B.BOW_EPISODE_LENGTH_S
    env_cfg.seed, env_cfg.sim.device = ppo_dict["seed"], args.device  # PPO 러너 시드와 환경 시드 동기화
    env = RslRlVecEnvWrapper(K1BowEnv(env_cfg), clip_actions=S.PPO_CLIP_ACTIONS)

    log_dir = args.log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[학습 시작] K1 상체만 숙여 보기 | 환경 수: {args.num_envs} | 목표 반복: {args.max_iterations} | 로그: {log_dir}", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):  # rsl_rl의 영어 신경망 구조 출력을 숨긴다
        runner = KoreanBowRunner(env, ppo_dict, log_dir=str(log_dir), device=env.device)
    runner.git_status_repos = []  # rsl_rl의 Git 상태 조회와 영어 안내 문구를 막는다

    if args.checkpoint:
        runner.load(args.checkpoint)
        # 필수 버그 방지: 체크포인트 로드 후 옵티마이저 학습률과 PPO 내부 학습률 동기화
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    final_ckpt = log_dir / f"model_{runner.current_learning_iteration}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))  # 짧은 확인 학습에서도 최종 체크포인트 저장 보장
    if runner.writer is not None:
        runner.writer.close()
    print(f"[학습 완료] 로그 경로: {log_dir} | 체크포인트: {final_ckpt}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
