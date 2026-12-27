"""K1 탐색·접근 → 리셋 없는 전환 → 앉아 들기·기립 연속 정책의 직렬 6단계 정식 평가(1,000대 × 67.96초) 및 실시간 재생 스크립트."""

import argparse
import contextlib
import io
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_cam_cfg as K
import k1_lift_cfg as L
import k1_squat_cfg as S
from k1_bow_cfg import find_bow_checkpoint

CAMERA_NUM_ENVS, PLAY_NUM_ENVS = 8, 1  # 실제 카메라 대조·재생 기본 대수 (소유자 확정, 2026-12-26, eval_search_approach.py와 동일)
PROGRESS_PRINTS = 10  # 에피소드당 진행 출력 횟수 (화면 표시 전용)

parser = argparse.ArgumentParser(description="K1 탐색·접근·들기 연속 정책 평가 및 재생")
parser.add_argument("--checkpoint", type=str, default=None, help="평가할 통합 체크포인트(.pt) 경로")
parser.add_argument("--nav_checkpoint", type=str, default=None, help="탐색 정책만 따로 불러올 단독 체크포인트(.pt) 경로")
parser.add_argument("--lift_checkpoint", type=str, default=None, help="들기 정책만 따로 불러올 단독 체크포인트(.pt) 경로")
parser.add_argument("--num_envs", type=int, default=None, help="병렬 환경 수 (미지정: 정식 평가 1000, --use_camera 8, --play 1)")
parser.add_argument("--use_camera", action="store_true", help="수식 카메라 대신 실제 깊이 카메라(64x36)를 사용")
parser.add_argument("--play", action="store_true", help="창을 닫을 때까지 50Hz 실시간으로 반복 재생")
parser.add_argument("--show_colliders", action="store_true", help="로봇 외형을 숨기고 충돌 형상만 표시 (--play와 함께 사용)")
parser.add_argument("--walk_checkpoint", type=str, default=str(ROOT / "logs/k1_walk/2026-12-26_18-21-26/model_7497.pt"), help="보행 정책 체크포인트")
parser.add_argument("--bow_checkpoint", type=str, default=None, help="상체만 숙여 보기 정책 체크포인트 (미지정 시 logs/k1_bow의 최신 파일)")
parser.add_argument("--squat_checkpoint", type=str, default=None, help="하위 호환용: 숙임 정책 대신 쓸 스쿼트 정책 체크포인트 (--bow_checkpoint가 우선)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs is None:
    args.num_envs = PLAY_NUM_ENVS if args.play else CAMERA_NUM_ENVS if args.use_camera else L.EVAL_NUM_ENVS
if args.num_envs <= 0:
    parser.error("--num_envs는 양의 정수여야 합니다.")
if not args.checkpoint and not (args.nav_checkpoint and args.lift_checkpoint):
    parser.error("--checkpoint 하나 또는 --nav_checkpoint와 --lift_checkpoint 둘 다 지정해야 합니다.")
args.squat_checkpoint = find_bow_checkpoint(args.bow_checkpoint, args.squat_checkpoint, ROOT / "logs/k1_bow")
if args.squat_checkpoint is None:
    parser.error("숙임 정책이 없습니다. scripts/train_bow.py로 먼저 학습하거나 --bow_checkpoint로 파일을 지정하세요.")
for path in filter(None, (args.checkpoint, args.nav_checkpoint, args.lift_checkpoint, args.walk_checkpoint, args.squat_checkpoint)):
    if not Path(path).is_file():
        parser.error(f"체크포인트 파일이 없습니다: {path}")
if args.show_colliders and (not args.play or args.headless):
    parser.error("--show_colliders는 --headless 없이 --play와 함께 써야 합니다.")
if args.show_colliders:
    args.kit_args += " --/app/settings/persistent=false --/persistent/app/hydra/displayPurpose/guide=true"
if args.use_camera:
    args.enable_cameras = True  # 깊이 카메라 렌더링 필수 설정
simulation_app = AppLauncher(args).app

import isaaclab.sim as sim_utils
import torch
from k1_chain_env import CHAIN_LENGTH_S, K1ChainEnv, make_chain_env_cfg
from k1_chain_trainer import build_algs, load_weights
from k1_lift_rewards import STAGE_NAMES as LIFT_STAGE_NAMES, UNIT_PCT_OR_CM, LiftStageJudge
from k1_walk_selfcontact import SelfContactStats

STAGE_NAMES = ("탐색 발견", "사각지대 숙여 재확인", "비충돌 접근·정렬·들기 전환", *LIFT_STAGE_NAMES[:2],
               f"완전 기립 {L.HOLD_TIME_S:.1f}초 유지·발목 안전 완주")


@torch.inference_mode()
def run_episode(env: K1ChainEnv, nav_policy, lift_policy) -> bool:
    """전 로봇을 무작위 배치로 1회씩 실행하고 결과를 출력한다. 창이 닫혀 중단되면 거짓을 반환한다."""
    n, steps, t0 = env.num_envs, round(CHAIN_LENGTH_S / env.step_dt), time.time()
    active, judge = torch.ones(n, dtype=torch.bool, device=env.device), LiftStageJudge(env.size_idx)
    seen = {k: torch.zeros_like(active) for k in ("found", "rechecked", "handover", "nav_fell", "nav_hit")}
    empty_squats = torch.zeros(n, dtype=torch.long, device=env.device)
    contact = SelfContactStats(env.scene, env.device) if env.has_self_contact else None
    obs, clock = env.reset()[0], time.perf_counter()
    for k in range(1, steps + 1):
        if not simulation_app.is_running():
            return False
        lifting = active & env.lifting
        env.step_chain(nav_policy({"policy": obs["nav_policy"]}), lift_policy({"policy": obs["policy"]}))
        obs, sm = env.obs_buf, env.step_metrics  # 측정값은 자동 리셋 직전에 저장된 값이다
        judge.add(lifting, env.reset_terminated, sm)
        searching = active & ~lifting  # 구간 1의 발목 사용률·위반도 같은 기록에 더해 전 구간을 판정한다
        judge.ankle_viol += searching * sm["ankle_viol"]
        judge.ankle_ratio = torch.maximum(judge.ankle_ratio, searching * sm["ankle_ratio"])
        for key, flag in seen.items():
            flag |= active & env.info[key]
        empty_squats = torch.maximum(empty_squats, active * env.info["empty_squat_cnt"])
        active &= ~env.reset_buf
        if contact:
            contact.add(contact.pair_forces(), active)
        if args.play:  # 제어 주기(50Hz)마다 실제 시간에 맞춰 기다린다
            time.sleep(max(0.0, clock + env.step_dt - time.perf_counter()))
            clock = time.perf_counter()
        finished = not active.any()
        if k % max(1, steps // PROGRESS_PRINTS) == 0 or k == steps or finished:
            remain = 0.0 if finished else (time.time() - t0) * (steps - k) / k
            end = time.strftime("%H:%M:%S", time.localtime(time.time() + remain))
            print(f"[진행] {k}/{steps} 스텝 ({k / steps * UNIT_PCT_OR_CM:.0f}%) | 진행 중 {int(active.sum()):,}/{n:,}대 | 발견 {int(seen['found'].sum()):,}대 | "
                  f"전환 {int(seen['handover'].sum()):,}대 | 유지 성공 {int(judge.stage3_passed.sum()):,}대 | 최대 남은 시간 {remain:.1f}초 | 늦어도 {end} 종료", flush=True)
        if finished:
            break
    report(judge, seen, empty_squats, contact)
    return True


def report(judge: LiftStageJudge, seen: dict[str, torch.Tensor], empty_squats: torch.Tensor, contact: SelfContactStats | None) -> None:
    """앞 단계를 통과한 로봇만 다음 단계로 넘기며 6단계 진입·탈락·통과, 상자 크기별 통계, 안전 기록과 최종 판정을 출력한다."""
    n, alive, (grasp, rise, hold, safe) = len(judge.fell), torch.ones_like(judge.fell), judge.stages()
    print(f"\n=== K1 탐색·접근·들기 연속 평가 결과 ({n:,}대, 로봇당 최대 {CHAIN_LENGTH_S:.2f}초, 물리 리셋 없음, "
          f"{'실제 깊이 카메라' if args.use_camera else '수식 카메라'}, 상자 {L.EVAL_MASS_KG:.1f} kg, 마찰 {L.EVAL_BOX_FRICTION:.1f}) ===")
    print("\n".join(contact.lines() if contact else [f"자기접촉: {L.EVAL_NUM_ENVS:,}대 이하 평가에서만 측정"]))
    stages = (seen["found"], seen["rechecked"], seen["handover"] & ~seen["nav_fell"] & ~seen["nav_hit"], grasp, rise, hold & safe)
    for i, (name, ok) in enumerate(zip(STAGE_NAMES, stages), 1):
        entered, alive = int(alive.sum()), alive & ok
        print(f"[{i}단계] {name}: 진입 {entered:,}대 | 탈락 {entered - int(alive.sum()):,}대 | 통과 {int(alive.sum()):,}대")
    moved, count = seen["handover"], lambda flag: f"{int(flag.sum()):,}대"
    print(f"[구간 1 탈락 원인] 상자 충돌 {count(seen['nav_hit'])} | 넘어짐·비정상 종료 {count(seen['nav_fell'])} | "
          f"시간 초과 {count(~moved & ~seen['nav_hit'] & ~seen['nav_fell'])}")
    print(f"[구간 1 빈 상체 숙임(스쿼트 0회)] 로봇당 최대 {int(empty_squats.max())}회 | 2회 이상 {count(empty_squats >= 2)}")
    print(f"[구간 2 탈락 원인] 양손 파지 실패 {count(moved & ~judge.grasped)} | 하체 상자 접촉 {count(judge.nonhand_hit)} | "
          f"들기 높이 미달 {count(moved & (judge.max_rise < L.PASS_LIFT_M))} | 넘어짐·낙하 종료 {count(judge.fell)} (중복 포함)")
    print("\n".join(["[상자 크기별]", *(judge._size_line(i, s) for i, s in enumerate(K.DEFAULT_BOX_SIZES_M))]))
    print(f"[발목 안전] 전 구간 200Hz 항복 토크 최대 사용률 {judge.ankle_ratio.max().item() * UNIT_PCT_OR_CM:.1f}% | 위반 {int(judge.ankle_viol.sum()):,}건")
    passed, need = int(alive.sum()), math.ceil(n * L.EVAL_PASS_ENVS / L.EVAL_NUM_ENVS)
    note = f" ※ 참고용 (정식 판정은 수식 카메라 {L.EVAL_NUM_ENVS:,}대)" if n != L.EVAL_NUM_ENVS or args.use_camera else ""
    print(f"[최종] {n:,}대 중 {passed:,}대 통과 ({passed / n * UNIT_PCT_OR_CM:.1f}%) → {'합격' if passed >= need else '불합격'} "
          f"(기준 {n:,}대 중 {need:,}대 이상){note}", flush=True)


def main() -> None:
    cfg = make_chain_env_cfg(args.num_envs, eval_mode=True, use_camera=args.use_camera)
    cfg.seed, cfg.sim.device = S.PPO_SEED, args.device
    print(f"[준비] 환경 {args.num_envs:,}대를 만드는 중입니다.", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):  # 하위 정책을 불러올 때 나오는 영어 신경망 구조 출력을 숨긴다
        env = K1ChainEnv(cfg, args.walk_checkpoint, args.squat_checkpoint, args.use_camera)
    algs = build_algs(env.device)
    load_weights(algs, args.checkpoint, args.nav_checkpoint, args.lift_checkpoint)
    if args.show_colliders:
        for prim in sim_utils.find_matching_prims("/World/envs/env_.*/Robot/.*/visuals"):
            sim_utils.set_prim_visibility(prim, False)
    while run_episode(env, *(alg.policy.act_inference for alg in algs)) and args.play:
        pass  # 재생은 창을 닫을 때까지 새 무작위 배치로 반복한다
    sys.stdout.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
