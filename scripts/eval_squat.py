"""AI Sapiens K1 Rev.3 23 DOF BeyondMimic 스쿼트 평가·내구 검증 및 GUI 재생 스크립트."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
from k1_squat_cfg import (
    EPISODE_LENGTH_S, PLAY_NUM_ENVS, PPO_CLIP_ACTIONS, SIM2REAL, SQUAT_CSV, build_ppo_runner_dict,
)

parser = argparse.ArgumentParser(description="K1 23 DOF BeyondMimic 스쿼트 평가 및 연속 내구 검증")
parser.add_argument("--num_envs", type=int, default=None, help="평가 병렬 환경 수 (미지정 시 공식 PLAY_NUM_ENVS=1)")
parser.add_argument("--checkpoint", type=str, required=True, help="평가할 체크포인트(.pt) 경로")
parser.add_argument("--cycles", type=int, default=None, help="연속 실행할 스쿼트 사이클 수 (미지정 시 공식 30.0초)")
parser.add_argument("--play", action="store_true", help="평가 완료 후 GUI 창을 닫을 때까지 연속 재생")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.cycles is not None and args.cycles <= 0:
    parser.error("--cycles는 양의 정수여야 합니다.")
simulation_app = AppLauncher(args).app

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from k1_squat_env import K1SquatEnv, K1SquatEnvCfg

UNIT_PERCENT_OR_CM = 100.0  # 표준 단위 환산 상수 (비율->%, m->cm)
SEC_PER_MIN = 60.0  # 표준 시간 단위 환산 상수 (1분 = 60초)


def main() -> None:
    num_csv_frames = sum(1 for ln in SQUAT_CSV.open(encoding="utf-8") if ln.strip())
    steps_per_cycle = num_csv_frames - 1  # squat.csv 1사이클 정책 스텝 수 (motion_reference.cpp num_frames - 1)
    cycle_duration_s = steps_per_cycle * SIM2REAL["step_dt"]  # squat.csv 공식 1사이클 주기 [s]

    ppo_dict = build_ppo_runner_dict()
    env_cfg = K1SquatEnvCfg()
    env_cfg.seed = ppo_dict["seed"]  # 공식 시드 동기화
    env_cfg.scene.num_envs = PLAY_NUM_ENVS if args.num_envs is None else args.num_envs
    env_cfg.eval_mode = True
    if args.cycles is not None:
        env_cfg.episode_length_s = cycle_duration_s * args.cycles  # squat.csv 주기 × N 연속 1에피소드 설정

    env = RslRlVecEnvWrapper(K1SquatEnv(env_cfg), clip_actions=PPO_CLIP_ACTIONS)
    base: K1SquatEnv = env.unwrapped
    runner = OnPolicyRunner(env, ppo_dict, log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)

    obs = env.get_observations()
    n, dev = base.num_envs, base.device
    max_steps = steps_per_cycle * args.cycles if args.cycles is not None else base.max_episode_length
    total_cycles = args.cycles if args.cycles is not None else max_steps / steps_per_cycle
    log_every_cycles = max(1, round(EPISODE_LENGTH_S / cycle_duration_s))  # 공식 1에피소드(30초≈5사이클) 단위 진행 로그 주기
    log_every_steps = steps_per_cycle * log_every_cycles

    active = torch.ones(n, dtype=torch.bool, device=dev)
    survived = torch.ones(n, dtype=torch.bool, device=dev)
    pelvis_err_sum = torch.zeros((), dtype=torch.float64, device=dev)
    ori_err_sum = torch.zeros((), dtype=torch.float64, device=dev)
    valid_samples = torch.zeros((), dtype=torch.int64, device=dev)
    knee_max_rad = torch.zeros(n, dtype=torch.float32, device=dev)
    bottom_knee_sum = torch.zeros((), dtype=torch.float64, device=dev)
    bottom_knee_cnt = torch.zeros((), dtype=torch.int64, device=dev)
    ap_ratio_sum = torch.zeros((), dtype=torch.float64, device=dev)
    ap_samples = torch.zeros((), dtype=torch.int64, device=dev)
    ap_viol_count = torch.zeros((), dtype=torch.int64, device=dev)
    ap_ratio_max = torch.zeros((), dtype=torch.float32, device=dev)
    ap_peak_rad = torch.zeros((), dtype=torch.float32, device=dev)
    all_tau_ratio_max = torch.zeros((), dtype=torch.float32, device=dev)

    bottom_t = base.motion.lowest_frame * base.motion.dt  # squat.csv 최저점 시각 [s]
    half_dt = 0.5 * base.step_dt  # 단일 최저점 프레임 매칭 허용 반폭 [s]
    t_start = time.perf_counter()

    with torch.inference_mode():
        for step in range(1, max_steps + 1):
            obs, _, dones, _ = env.step(policy(obs))
            sm, m = base.step_metrics, active  # 리셋 직전 스텝 스냅샷에서 첫 에피소드 활성 로봇만 GPU 누적
            m2 = m.unsqueeze(-1)
            pelvis_err_sum += torch.where(m, sm["pelvis_err"], 0.0).sum(dtype=torch.float64)
            ori_err_sum += torch.where(m, sm["ori_err"], 0.0).sum(dtype=torch.float64)
            valid_samples += m.sum(dtype=torch.int64)
            knee_max_rad = torch.where(m, torch.maximum(knee_max_rad, sm["knees"]), knee_max_rad)

            near_bottom = m & ((sm["phase"] - bottom_t).abs() < half_dt)
            bottom_knee_sum += torch.where(near_bottom, sm["knees"], 0.0).sum(dtype=torch.float64)
            bottom_knee_cnt += near_bottom.sum(dtype=torch.int64)

            ap_ratio_m = torch.where(m2, sm["ap_ratio"], 0.0)
            ap_ratio_sum += ap_ratio_m.sum(dtype=torch.float64)
            ap_samples += m.sum(dtype=torch.int64) * sm["ap_ratio"].shape[-1]
            ap_ratio_max = torch.maximum(ap_ratio_max, ap_ratio_m.max())
            ap_viol_count += (sm["ap_viol"] & m2).sum(dtype=torch.int64)
            ap_peak_rad = torch.maximum(ap_peak_rad, torch.where(m2, sm["ap_pos_abs"], 0.0).max())
            all_tau_ratio_max = torch.maximum(all_tau_ratio_max, torch.where(m2, sm["all_tau_ratio"], 0.0).max())

            survived &= ~(base.reset_terminated & active)
            active &= (dones == 0)

            if step % log_every_steps == 0 or step == max_steps:
                elapsed = time.perf_counter() - t_start
                rem = elapsed * (max_steps - step) / step
                cur_cyc = step / steps_per_cycle
                pct = step / max_steps * UNIT_PERCENT_OR_CM
                alive = int(survived.sum().item())
                print(
                    f"[진행] 사이클 {cur_cyc:.1f}/{total_cycles:.1f} ({pct:.1f}%) | 생존 {alive}/{n}대 | "
                    f"경과 {elapsed:.1f}초 ({elapsed / SEC_PER_MIN:.2f}분) | "
                    f"예상 남은 시간 {rem:.1f}초 ({rem / SEC_PER_MIN:.2f}분) | "
                    f"전체 예상 {(elapsed + rem) / SEC_PER_MIN:.2f}분",
                    flush=True,
                )
                if not active.any():
                    break

        total_elapsed = time.perf_counter() - t_start
        denom = max(int(valid_samples.item()), 1)
        ap_denom = max(int(ap_samples.item()), 1)
        b_cnt = int(bottom_knee_cnt.item())
        bottom_knee_rad = (bottom_knee_sum.item() / b_cnt) if b_cnt > 0 else knee_max_rad.mean().item()
        p_err = pelvis_err_sum.item() / denom
        o_err = ori_err_sum.item() / denom
        surv_cnt = int(survived.sum().item())

        print("=== K1 23 DOF 스쿼트 평가 결과 ===", flush=True)
        print(f"체크포인트: {args.checkpoint}", flush=True)
        print(f"환경 수: {n} | 목표 사이클: {total_cycles:.2f}회 ({max_steps * base.step_dt:.2f}초) | 총 소요 시간: {total_elapsed:.2f}초 ({total_elapsed / SEC_PER_MIN:.2f}분)", flush=True)
        print(f"무이탈 완료율: {survived.float().mean().item() * UNIT_PERCENT_OR_CM:.2f}% ({surv_cnt}/{n})", flush=True)
        print(f"평균 골반 높이 오차: {p_err * UNIT_PERCENT_OR_CM:.2f} cm ({p_err:.4f} m)", flush=True)
        print(f"평균 자세 오차(앵커): {math.degrees(o_err):.2f} deg ({o_err:.4f} rad)", flush=True)
        print(f"최저점 무릎 굽힘 각도: {math.degrees(bottom_knee_rad):.2f} deg ({bottom_knee_rad:.4f} rad) | 최대: {math.degrees(knee_max_rad.mean().item()):.2f} deg", flush=True)
        print(f"발목 피치 최대 각도: {math.degrees(ap_peak_rad.item()):.2f} deg | 항복 토크 대비 사용률 평균/최대: {ap_ratio_sum.item() / ap_denom * UNIT_PERCENT_OR_CM:.2f}% / {ap_ratio_max.item() * UNIT_PERCENT_OR_CM:.2f}%", flush=True)
        print(f"전체 모터 토크 한계 대비 최대 사용률: {all_tau_ratio_max.item() * UNIT_PERCENT_OR_CM:.2f}% | 발목 항복 토크 위반 횟수: {int(ap_viol_count.item())}회", flush=True)

        if args.play and not getattr(args, "headless", False):
            while simulation_app.is_running():
                obs, _, _, _ = env.step(policy(obs))

    sys.stdout.flush()
    sys.stderr.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
