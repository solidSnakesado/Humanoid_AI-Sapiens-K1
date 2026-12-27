"""AI Sapiens K1 Rev.3 탐색·접근 → 리셋 없는 전환 → 앉아 들기·기립 연속 학습 스크립트 (탐색 PPO와 들기 PPO 동시 학습)."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_lift_cfg as L
import k1_squat_cfg as S
from k1_bow_cfg import find_bow_checkpoint

parser = argparse.ArgumentParser(description="K1 탐색·접근·들기 연속 PPO 학습")
parser.add_argument("--num_envs", type=int, default=L.LIFT_NUM_ENVS, help="병렬 시뮬레이션 환경 수")
parser.add_argument("--lift_updates", type=int, default=L.LIFT_MAX_ITERATIONS, help="이번 실행에서 진행할 들기 정책 업데이트 횟수")
parser.add_argument("--checkpoint", type=str, default=None, help="이어서 학습할 통합 체크포인트(.pt) 경로")
parser.add_argument("--nav_checkpoint", type=str, default=None, help="탐색 정책만 따로 불러올 단독 체크포인트(.pt) 경로")
parser.add_argument("--lift_checkpoint", type=str, default=None, help="들기 정책만 따로 불러올 단독 체크포인트(.pt) 경로")
parser.add_argument("--walk_checkpoint", type=str, default=str(ROOT / "logs/k1_walk/2026-12-26_18-21-26/model_7497.pt"), help="보행 정책 체크포인트")
parser.add_argument("--bow_checkpoint", type=str, default=None, help="상체만 숙여 보기 정책 체크포인트 (미지정 시 logs/k1_bow의 최신 파일)")
parser.add_argument("--squat_checkpoint", type=str, default=None, help="하위 호환용: 숙임 정책 대신 쓸 스쿼트 정책 체크포인트 (--bow_checkpoint가 우선)")
parser.add_argument("--log_root", type=Path, default=ROOT / "logs/k1_chain", help="학습 로그 저장 루트 경로")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.lift_updates <= 0:
    parser.error("--num_envs와 --lift_updates는 양의 정수여야 합니다.")
args.squat_checkpoint = find_bow_checkpoint(args.bow_checkpoint, args.squat_checkpoint, ROOT / "logs/k1_bow")
if args.squat_checkpoint is None:
    parser.error("숙임 정책이 없습니다. scripts/train_bow.py로 먼저 학습하거나 --bow_checkpoint로 파일을 지정하세요.")
for path in filter(None, (args.walk_checkpoint, args.squat_checkpoint, args.checkpoint, args.nav_checkpoint, args.lift_checkpoint)):
    if not Path(path).is_file():
        parser.error(f"체크포인트 파일이 없습니다: {path}")
simulation_app = AppLauncher(args).app

import contextlib
import io
from k1_chain_env import K1ChainEnv, make_chain_env_cfg
from k1_chain_trainer import ChainTrainer


def main() -> None:
    cfg = make_chain_env_cfg(args.num_envs)
    cfg.seed, cfg.sim.device = S.PPO_SEED, args.device
    print(f"[준비] 환경 {args.num_envs:,}대를 만드는 중입니다.", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):  # 하위 정책을 불러올 때 나오는 영어 신경망 구조 출력을 숨긴다
        env = K1ChainEnv(cfg, args.walk_checkpoint, args.squat_checkpoint)

    log_dir = args.log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[학습 시작] K1 탐색·접근·들기 연속 학습 | 환경 수: {args.num_envs} | 목표 들기 업데이트: {args.lift_updates} | 로그: {log_dir}", flush=True)
    trainer = ChainTrainer(env, log_dir, args.lift_updates, chain=args.checkpoint, nav=args.nav_checkpoint, lift=args.lift_checkpoint)
    final_ckpt = trainer.run()
    trainer.writer.close()
    print(f"[학습 완료] 로그 경로: {log_dir} | 체크포인트: {final_ckpt}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
