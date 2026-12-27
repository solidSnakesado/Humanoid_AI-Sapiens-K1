"""AI Sapiens K1 Rev.3 상체만 숙여 보기(k1_bow) 정책의 정식 평가(1,000대 × 연속 5사이클 10초) 및 실시간 재생 스크립트."""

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
import k1_bow_cfg as B
import k1_nav_cfg as N
import k1_squat_cfg as S
import k1_walk_cfg as W

BOW_CYCLES = round(B.BOW_EPISODE_LENGTH_S / B.BOW_DURATION_S)  # 기본 연속 숙임 횟수 5회 = 학습 에피소드 10초 (소유자 승인 e210)
PROGRESS_PRINTS = 10  # 에피소드당 진행 출력 횟수, 10% 단위 (화면 표시 전용)
UNIT_PCT_OR_CM = 100.0  # 표준 단위 환산 (비율 -> %, m -> cm)

parser = argparse.ArgumentParser(description="K1 상체만 숙여 보기 정책 평가 및 재생")
parser.add_argument("--checkpoint", type=str, default=None, help="평가할 숙임 정책 체크포인트(.pt) 경로 (미지정 시 logs/k1_bow의 최신 파일)")
parser.add_argument("--num_envs", type=int, default=None, help=f"병렬 환경 수 (미지정: 정식 평가 {N.EVAL_NUM_ENVS}, --play {S.PLAY_NUM_ENVS})")
parser.add_argument("--cycles", type=int, default=BOW_CYCLES, help=f"연속 상체 숙임 횟수 (1사이클 {B.BOW_DURATION_S:.1f}초)")
parser.add_argument("--play", action="store_true", help="창을 닫을 때까지 50Hz 실시간으로 반복 재생")
parser.add_argument("--show_colliders", action="store_true", help="로봇 외형을 숨기고 충돌 형상만 표시 (--play와 함께 사용)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs is None:
    args.num_envs = S.PLAY_NUM_ENVS if args.play else N.EVAL_NUM_ENVS
if args.num_envs <= 0 or args.cycles <= 0:
    parser.error("--num_envs와 --cycles는 양의 정수여야 합니다.")
args.checkpoint = B.find_bow_checkpoint(args.checkpoint, None, ROOT / "logs/k1_bow")
if args.checkpoint is None:
    parser.error("숙임 정책이 없습니다. scripts/train_bow.py로 먼저 학습하거나 --checkpoint로 파일을 지정하세요.")
if not Path(args.checkpoint).is_file():
    parser.error(f"체크포인트 파일이 없습니다: {args.checkpoint}")
if args.show_colliders and (not args.play or args.headless):
    parser.error("--show_colliders는 --headless 없이 --play와 함께 써야 합니다.")
if args.show_colliders:
    args.kit_args += " --/app/settings/persistent=false --/persistent/app/hydra/displayPurpose/guide=true"
simulation_app = AppLauncher(args).app

import isaaclab.sim as sim_utils
import torch
from k1_policy_bridge import YIELD_ROUND_TOL, load_rsl_policy
from k1_squat_env import K1SquatEnv, K1SquatEnvCfg
from k1_vision_detect import quat_to_mat

PITCH_BODIES = {"머리": "head_link", "몸통": S.ANCHOR_BODY}  # 숙임각을 재는 링크 (K1 공식 URDF)


class K1BowEvalEnv(K1SquatEnv):
    """상체 숙임 참조를 쓰는 스쿼트 환경(train_bow.py의 K1BowEnv와 동일)에 200Hz 토크 감시와 무릎·숙임각 측정만 더한다."""

    def __init__(self, cfg: K1SquatEnvCfg):
        super().__init__(cfg)
        self.motion = B.BowMotionLibrary(self.robot.joint_names, S.SIM2REAL["step_dt"], self.device)
        self._update_reference()
        self.pitch_ids = [self.robot.body_names.index(name) for name in PITCH_BODIES.values()]
        self.start_watch()
        write = self.scene.write_data_to_sim
        self.scene.write_data_to_sim = lambda: (write(), self._watch_torque())  # 200Hz 전 서브스텝 토크 감시

    def start_watch(self) -> None:
        """토크 기록을 비우고 모든 로봇을 감시 대상으로 되돌린다."""
        self.active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)  # 아직 이탈하지 않은 로봇
        self.ankle_viol = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ankle_ratio, self.motor_ratio = torch.zeros(2, self.num_envs, device=self.device)

    def _watch_torque(self) -> None:
        """방금 현재 관절각으로 계산된 토크를 물리 진행 전에 발목 항복 한계·모터 한계와 비교해 누적한다."""
        d, ap = self.robot.data, self.ankle_pitch_ids
        ankle = d.applied_torque[:, ap].abs() / self._ankle_yield_limit(d.joint_pos[:, ap])
        motor = d.applied_torque.abs() / d.joint_effort_limits.clamp_min(S.NORM_EPS)
        self.ankle_viol += self.active * (ankle > 1.0 + YIELD_ROUND_TOL).sum(-1)
        self.ankle_ratio = torch.maximum(self.ankle_ratio, self.active * ankle.amax(-1))
        self.motor_ratio = torch.maximum(self.motor_ratio, self.active * motor.amax(-1))

    def _get_rewards(self) -> torch.Tensor:
        """자동 리셋이 상태를 지우기 전에 무릎 편차와 링크 숙임각을 기록한다."""
        reward, d = super()._get_rewards(), self.robot.data
        down = -quat_to_mat(d.body_quat_w[:, self.pitch_ids])[..., S.Z_AXIS, 0]  # 링크 정면(+X)이 아래로 향한 정도
        self.step_metrics["pitch"] = torch.asin(down.clamp(-1.0, 1.0))
        self.step_metrics["knee_dev"] = (d.joint_pos[:, self.knee_ids] - W.WALK_DEFAULT_JOINT_POS["left_knee_joint"]).abs()
        return reward


def build_env() -> K1BowEvalEnv:
    """외란·DR·노이즈 없이 기립 자세(0초)에서 시작하는 평가 환경을 만든다."""
    cfg = K1SquatEnvCfg()
    cfg.scene.num_envs, cfg.eval_mode, cfg.episode_length_s = args.num_envs, True, args.cycles * B.BOW_DURATION_S
    cfg.seed, cfg.sim.device = S.PPO_SEED, args.device
    return K1BowEvalEnv(cfg)


@torch.inference_mode()
def run_episode(env: K1BowEvalEnv, policy) -> bool:
    """전 로봇이 연속으로 숙였다 일어나는 1회 평가를 실행하고 결과를 출력한다. 창이 닫혀 중단되면 거짓을 반환한다."""
    n, dev, steps, t0 = env.num_envs, env.device, round(args.cycles * B.BOW_DURATION_S / env.step_dt), time.time()
    sums, samples = dict.fromkeys(("pelvis_err", "ori_err", "knee_dev"), 0.0), 0
    knee_max, pitch_max = torch.zeros(n, device=dev), torch.full((n, len(PITCH_BODIES)), -math.inf, device=dev)
    obs, clock = env.reset()[0], time.perf_counter()
    env.start_watch()
    for k in range(1, steps + 1):
        if not simulation_app.is_running():
            return False
        obs, active = env.step(policy(obs["policy"]).clamp(-S.PPO_CLIP_ACTIONS, S.PPO_CLIP_ACTIONS))[0], env.active
        sm = env.step_metrics  # 측정값은 자동 리셋 직전에 저장된 값이다
        samples += active.sum()
        for key in sums:
            sums[key] += torch.where(active, sm[key].reshape(n, -1).mean(-1), 0.0).sum(dtype=torch.float64)
        knee_max = torch.where(active, torch.maximum(knee_max, sm["knee_dev"].amax(-1)), knee_max)
        pitch_max = torch.where(active[:, None], torch.maximum(pitch_max, sm["pitch"]), pitch_max)
        env.active = active & ~env.reset_terminated
        if args.play:  # 제어 주기(50Hz)마다 실제 시간에 맞춰 기다린다
            time.sleep(max(0.0, clock + env.step_dt - time.perf_counter()))
            clock = time.perf_counter()
        finished = not env.active.any()  # 모두 이탈하면 남은 시간을 돌리지 않는다
        if k % max(1, steps // PROGRESS_PRINTS) == 0 or k == steps or finished:
            remain = 0.0 if finished else (time.time() - t0) * (steps - k) / k
            end = time.strftime("%H:%M:%S", time.localtime(time.time() + remain))
            print(f"[진행] {k}/{steps} 스텝 ({k / steps * UNIT_PCT_OR_CM:.0f}%) | 사이클 {k * env.step_dt / B.BOW_DURATION_S:.1f}/{args.cycles} | "
                  f"생존 {int(env.active.sum()):,}/{n:,}대 | 남은 시간 {remain:.1f}초 | 예상 종료 {end}", flush=True)
        if finished:
            break
    report(env, {key: float(val / samples) for key, val in sums.items()}, knee_max, pitch_max)
    return True


def report(env: K1BowEvalEnv, mean: dict[str, float], knee_max: torch.Tensor, pitch_max: torch.Tensor) -> None:
    """무릎 고정·숙임 도달·200Hz 안전 지표와 생존율 기준 최종 판정을 출력한다."""
    n, alive, viol, deg = env.num_envs, int(env.active.sum()), int(env.ankle_viol.sum()), torch.rad2deg(pitch_max)
    print(f"\n=== K1 상체만 숙여 보기 평가 결과 ({n:,}대, 연속 {args.cycles}사이클 {args.cycles * B.BOW_DURATION_S:.1f}초, 외란·노이즈 없음) ===")
    print(f"[체크포인트] {args.checkpoint}")
    print(f"[생존] {n:,}대 중 {alive:,}대가 넘어짐·이탈 없이 전 사이클 완료 ({alive / n * UNIT_PCT_OR_CM:.1f}%)")
    print(f"[무릎 고정] 기립 각도 {W.WALK_DEFAULT_JOINT_POS['left_knee_joint']:.2f} rad 대비 최대 편차 {math.degrees(knee_max.max()):.2f}도 | 평균 편차 {math.degrees(mean['knee_dev']):.2f}도")
    for i, name in enumerate(PITCH_BODIES):
        print(f"[상체 숙임] {name} 최대 전방 피치각: 로봇 평균 {deg[:, i].mean():.1f}도 | 최소 {deg[:, i].min():.1f}도 | 최대 {deg[:, i].max():.1f}도 (목표 {B.BOW_PITCH_DEG:.1f}도)")
    print(f"[자세 추적] 평균 골반 높이 오차 {mean['pelvis_err'] * UNIT_PCT_OR_CM:.2f} cm | 평균 앵커 자세 오차 {math.degrees(mean['ori_err']):.2f}도")
    print(f"[200Hz 안전] 발목 피치 항복 토크 최대 사용률 {env.ankle_ratio.max() * UNIT_PCT_OR_CM:.1f}% | 위반 {viol:,}건 | 전체 모터 토크 최대 사용률 {env.motor_ratio.max() * UNIT_PCT_OR_CM:.1f}%")
    need = math.ceil(n * N.EVAL_PASS_ENVS / N.EVAL_NUM_ENVS)
    note = "" if n == N.EVAL_NUM_ENVS and args.cycles == BOW_CYCLES else f" ※ 참고용 (정식 판정은 {N.EVAL_NUM_ENVS:,}대, {BOW_CYCLES}사이클)"
    print(f"[최종] {'합격' if alive >= need and viol == 0 else '불합격'} (기준: {n:,}대 중 {need:,}대 이상 생존, 발목 위반 0건){note}", flush=True)


def main() -> None:
    print(f"[준비] 환경 {args.num_envs:,}대를 만드는 중입니다. 체크포인트: {args.checkpoint}", flush=True)
    env = build_env()
    with contextlib.redirect_stdout(io.StringIO()):  # rsl_rl의 영어 신경망 구조 출력을 숨긴다
        policy = load_rsl_policy(args.checkpoint, S.POLICY_OBS_DIM, S.CRITIC_OBS_DIM, B.build_bow_ppo_runner_dict(), env.device)
    if args.show_colliders:
        for prim in sim_utils.find_matching_prims("/World/envs/env_.*/Robot/.*/visuals"):
            sim_utils.set_prim_visibility(prim, False)
    while run_episode(env, policy) and args.play:
        pass  # 재생은 창을 닫을 때까지 처음부터 반복한다
    sys.stdout.flush()
    env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료


if __name__ == "__main__":
    main()
