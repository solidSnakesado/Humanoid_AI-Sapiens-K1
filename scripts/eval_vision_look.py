"""K1 바이저 D435i 깊이 카메라 상자·장애물 인식 및 공식 스쿼트 숙여 재확인 평가 스크립트."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # 저장소 루트
sys.path.insert(0, str(ROOT / "src"))

from isaaclab.app import AppLauncher
import k1_cam_cfg as K
import k1_squat_cfg as S

parser = argparse.ArgumentParser(description="K1 바이저 카메라 상자·장애물 인식 및 숙여 재확인 평가")
parser.add_argument("--cam_width", type=int, default=K.DEFAULT_CAM_WIDTH, help="깊이 이미지 가로 [px]")
parser.add_argument("--cam_height", type=int, default=K.DEFAULT_CAM_HEIGHT, help="깊이 이미지 세로 [px]")
parser.add_argument("--box_sizes", nargs="+", type=float, default=list(K.DEFAULT_BOX_SIZES_M), help="상자 한 변 [m]")
parser.add_argument("--box_dists", nargs="+", type=float, default=list(K.DEFAULT_BOX_DISTS_M), help="골반-상자 중심 거리 [m]")
parser.add_argument("--squat_checkpoint", type=str, default=str(ROOT / "logs/k1_squat/2026-12-26_07-25-47/model_1499.pt"), help="스쿼트 정책 경로")
parser.add_argument("--num_envs", type=int, default=S.PLAY_NUM_ENVS, help="병렬 환경 수")
parser.add_argument("--floor_z_m", type=float, default=None, help="바닥 제거 높이 [m] (미지정 시 광학 반픽셀 자동 계산)")
parser.add_argument("--play", action="store_true", help="평가 후 창을 닫을 때까지 숙임 재관측 재생")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True  # 깊이 카메라 렌더링 필수 설정
if min(args.cam_width, args.cam_height, args.num_envs, *args.box_sizes, *args.box_dists) <= 0:
    parser.error("해상도·환경 수·상자 크기·거리는 모두 양수여야 합니다.")
if not Path(args.squat_checkpoint).is_file():
    parser.error(f"스쿼트 체크포인트가 없습니다: {args.squat_checkpoint}")
simulation_app = AppLauncher(args).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import k1_vision_detect as V
from k1_squat_env import K1SquatEnv, K1SquatEnvCfg

PCT_OR_CM = 100.0  # 표준 단위 환산 (비율->%, m->cm)
SETTLE_STEPS = 2  # 상자 이동 후 깊이 버퍼 갱신에 필요한 최소 렌더링 스텝 (소유자 작업 명세)
FAR = K.D435I_DEPTH_RANGE_M[1]  # D435i 최대 깊이 [m]


def build_env_and_policy():
    """공식 스쿼트 씬에 바이저 카메라와 크기별 키네마틱 상자를 더해 환경을 한 번만 만들고 정책을 불러온다."""
    ppo = S.build_ppo_runner_dict()
    cfg = K1SquatEnvCfg(eval_mode=True)
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = ppo["seed"], args.device, args.num_envs
    cfg.scene.env_spacing = S.ENV_SPACING + 2 * FAR  # 이웃이 화각 밖에 있도록 공식 간격 + 전방 관측 + 후방 대기 거리
    cfg.scene.visor_camera = K.make_visor_camera_cfg(args.cam_width, args.cam_height)
    for i, s in enumerate(args.box_sizes):
        setattr(cfg.scene, f"box_{i}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Box_{i}",
            spawn=sim_utils.CuboidCfg(
                size=(s, s, s), collision_props=sim_utils.CollisionPropertiesCfg(),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-FAR, 0.0, s / 2))))
    env = RslRlVecEnvWrapper(K1SquatEnv(cfg), clip_actions=S.PPO_CLIP_ACTIONS)
    runner = OnPolicyRunner(env, ppo, log_dir=None, device=env.device)
    runner.load(args.squat_checkpoint, load_optimizer=False)
    return env, runner.get_inference_policy(device=env.device)


def fmt(x: torch.Tensor) -> str:
    """미인식(NaN·inf)을 제외한 환경 평균 [m]을 cm 문자열로 바꾼다."""
    ok = x[torch.isfinite(x)]
    return f"{ok.mean().item() * PCT_OR_CM:.2f}" if ok.numel() else "미인식"


def table(title: str, header: str, rows: list[str]) -> None:
    print(f"\n=== {title} ===\n{header}\n" + "\n".join(rows), flush=True)


def progress(tag: str, k: int, total: int, t0: float) -> None:
    rem = (time.time() - t0) * (total - k) / k
    print(f"[진행] {tag} {k}/{total} ({k / total * PCT_OR_CM:.1f}%) | 예상 남은 시간 {rem:.0f}초 | "
          f"예상 종료 {time.strftime('%H:%M:%S', time.localtime(time.time() + rem))}", flush=True)


@torch.inference_mode()
def evaluate(env: RslRlVecEnvWrapper, policy) -> None:
    base: K1SquatEnv = env.unwrapped
    n, dev, robot, data, origins = base.num_envs, base.device, base.robot, base.robot.data, base.scene.env_origins
    cam, boxes = base.scene["visor_camera"], [base.scene[f"box_{i}"] for i in range(len(args.box_sizes))]
    head = robot.body_names.index(K.VISOR_PARENT_BODY)
    aabbs = K.load_robot_collision_aabbs()
    body_ids = [k for k, b in enumerate(robot.body_names) if b in aabbs]
    lo_hi = tuple(torch.tensor([aabbs[robot.body_names[k]][j] for k in body_ids], device=dev) for j in range(2))
    # (fx, fy, cx, cy): 렌더러가 실제로 쓰는 정사각 픽셀 초점거리 (설정값의 fx, fy 평균)
    intr = tuple(cam.data.intrinsic_matrices[0][r, c].item() for r, c in ((0, 0), (1, 1), (0, 2), (1, 2)))

    def start(i: int, dist: float, y: float = 0.0):
        """기립 자세로 리셋하고 i번 상자만 전방에 놓는다 (나머지는 뒤쪽 시야 밖 대기)."""
        obs, _ = env.reset()
        yaw = V.yaw_quat(data.root_quat_w)
        ground = torch.cat([data.root_pos_w[:, :2], origins[:, 2:3]], -1)
        for j, (s, box) in enumerate(zip(args.box_sizes, boxes)):
            local = torch.tensor([dist, y, s / 2] if j == i else [-FAR, 0.0, s / 2], device=dev)
            box.write_root_pose_to_sim(torch.cat([ground + V.quat_to_mat(yaw) @ local, yaw], -1))
        return obs

    def observe(i: int):
        """현재 깊이로 상자·장애물을 추정하고 상자 중심 정답(지면 정렬 좌표)을 함께 반환한다."""
        depth, root = cam.data.output["distance_to_image_plane"], (data.root_pos_w, data.root_quat_w, origins)
        pts_g, pts_w, valid = V.depth_to_yaw_ground_points(depth, data.body_pos_w[:, head], data.body_quat_w[:, head], *root, intr)
        fg = V.filter_self_and_ground(pts_g, pts_w, valid, intr, depth.reshape(n, -1), data.body_pos_w[:, body_ids],
                                      data.body_quat_w[:, body_ids], lo_hi, args.floor_z_m)
        truth = V.world_to_yaw_ground(boxes[i].data.root_pos_w[:, None], *root)[:, 0]
        return V.estimate_box_3d(pts_g, fg), V.detect_front_obstacle(pts_g, fg, fx=intr[0]), truth

    def stand(i: int, dist: float, y: float = 0.0):
        """리셋 직후 기립 자세에서 깊이 버퍼를 갱신한 뒤 관측한다."""
        obs = start(i, dist, y)
        for _ in range(SETTLE_STEPS):
            obs = env.step(policy(obs))[0]
        return observe(i)

    def squat_cycle(i: int, dist: float, realtime: bool = False):
        """공식 스쿼트 1사이클 동안 (인식 여부, 최다 관측 프레임 오차, 최대 숙임각, 생존, 발목 위반 수)를 잰다."""
        obs, active = start(i, dist), torch.ones(n, dtype=torch.bool, device=dev)
        best, viol = torch.zeros(n, dtype=torch.long, device=dev), torch.zeros((), dtype=torch.long, device=dev)
        err, pitch = torch.full((n,), torch.nan, device=dev), torch.full((n,), -torch.inf, device=dev)
        for k in range(1, base.motion.num_frames):  # squat.csv 1사이클 = 프레임 수 - 1 스텝
            t = time.perf_counter()
            obs, _, dones, _ = env.step(policy(obs))
            viol += (base.step_metrics["ap_viol"] & active[:, None]).sum()  # 리셋 직전 값이므로 갱신 전 활성 환경 기준
            active &= dones == 0
            fwd = V.quat_to_mat(data.body_quat_w[:, head])[..., 0]  # 머리 정면(+X) 방향의 월드 벡터
            pitch = torch.where(active, torch.maximum(pitch, torch.atan2(-fwd[:, 2], fwd[:, :2].norm(dim=-1))), pitch)
            if k >= SETTLE_STEPS:
                est, _, truth = observe(i)
                better = active & (est["point_count"] > best)
                err = torch.where(better, (est["center"] - truth).norm(dim=-1), err)
                best = torch.where(better, est["point_count"], best)
            if realtime:
                time.sleep(max(0.0, base.step_dt - (time.perf_counter() - t)))
                if not simulation_app.is_running():
                    break
        return best > 0, err, math.degrees(pitch.max().item()), active, int(viol.item())

    print("[안내] D435i 장착 및 논문 참조 인식 구조는 K1에서 미검증(실측 검증 대상)입니다. 합격선 없이 실측값만 출력합니다.")
    print(f"[안내] 환경 {n}개 | 해상도 {args.cam_width}x{args.cam_height} | 실제 렌더 초점거리 {intr[0]:.2f} px | 자기 신체 제거 링크 {len(body_ids)}개", flush=True)
    combos = [(i, s, d) for i, s in enumerate(args.box_sizes) for d in args.box_dists]
    stand(*combos[0][::2])  # 첫 렌더 프레임이 비어 있을 수 있어 1회 예열 후 결과 폐기

    rows, stand_rate, t0 = [], {}, time.time()
    for k, (i, s, d) in enumerate(combos, 1):
        est, _, truth = stand(i, d)
        e, rate = (est["center"] - truth).abs(), est["detected"].float().mean().item()
        stand_rate[i, d] = rate
        rows.append(f"{s:.2f} | {d:.2f} | {rate * PCT_OR_CM:.1f} | {fmt(e[:, 0])} | {fmt(e[:, 1])} | {fmt(e[:, 2])} | "
                    f"{fmt(e.norm(dim=-1))} | {fmt((est['size'] - s).abs().mean(-1))}")
        progress("검증 1 기립 인식", k, len(combos), t0)
    table("검증 1: 기립 상태 거리·크기별 인식", "상자[m] | 거리[m] | 인식률[%] | x오차[cm] | y오차[cm] | z오차[cm] | 3D오차[cm] | 크기오차(3축 평균)[cm]", rows)

    # 수평 카메라의 화각 하단 광선이 바닥과 만나는 거리 = 바닥 사각지대 경계 [m]
    cam_x_z = V.world_to_yaw_ground(V.camera_pos_w(data.body_pos_w[:, head], data.body_quat_w[:, head])[:, None], data.root_pos_w, data.root_quat_w, origins)[:, 0].mean(0)
    blind = (cam_x_z[0] + cam_x_z[2] * intr[1] / intr[3]).item()
    near = [(i, s, d) for i, s, d in combos if stand_rate[i, d] < 1.0 or d < blind]
    rows, look_rate, t0 = [], {}, time.time()
    for k, (i, s, d) in enumerate(near, 1):
        seen, err, pitch_deg, alive, viol = squat_cycle(i, d)
        look_rate[i, d] = seen.float().mean().item()
        rows.append(f"{s:.2f} | {d:.2f} | {stand_rate[i, d] * PCT_OR_CM:.1f} | {look_rate[i, d] * PCT_OR_CM:.1f} | {fmt(err)} | "
                    f"{pitch_deg:.2f} | {alive.float().mean().item() * PCT_OR_CM:.1f} | {viol}")
        progress("검증 2 숙여 재확인", k, len(near), t0)
    table(f"검증 2: 바닥 사각지대({blind:.2f} m 미만) 공식 스쿼트 숙여 재확인", "상자[m] | 거리[m] | 기립 인식률[%] | 재인식률[%] | 3D오차[cm] | 최대 숙임[deg] | 생존율[%] | 발목 위반[회]", rows)
    rows = []
    for i, s in enumerate(args.box_sizes):  # 숙임 포함 값은 재확인 결과를 우선한다
        lows = [min((d for (j, d), r in rates.items() if j == i and r > 0), default=None) for rates in (stand_rate, {**stand_rate, **look_rate})]
        rows.append(f"{s:.2f} | " + " | ".join("없음" if v is None else f"{v:.2f}" for v in lows))
    table("최소 가시 거리 (스윕 거리 중 1개 환경 이상 인식)", "상자[m] | 기립[m] | 숙임 포함[m]", rows)

    rows, d = [], min((d for d in args.box_dists if d >= blind), default=max(args.box_dists))  # 바닥까지 보이는 최단 스윕 거리
    for i, s in enumerate(args.box_sizes):
        for label, code, y in (("좌", 1, s), ("중", 0, 0.0), ("우", -1, -s)):
            _, obst, truth = stand(i, d, y)
            hit = obst["detected"] & (obst["dir_code"] == code)
            rows.append(f"{s:.2f} | {label} | {obst['detected'].float().mean().item() * PCT_OR_CM:.1f} | "
                        f"{fmt((obst['min_dist_m'] - (truth[:, 0] - s / 2)).abs())} | {hit.float().mean().item() * PCT_OR_CM:.1f}")
    table(f"검증 3: 전방 장애물 좌/중/우 감지 (거리 {d:.2f} m)", "상자[m] | 위치 | 감지율[%] | 최소 거리 오차[cm] | 방향 일치율[%]", rows)

    while args.play and not getattr(args, "headless", False) and simulation_app.is_running():
        for i, s, d in near or combos:
            if simulation_app.is_running():
                seen, err, pitch_deg, _, _ = squat_cycle(i, d, realtime=True)
                print(f"[재생] 상자 {s:.2f} m, 거리 {d:.2f} m | 인식률 {seen.float().mean().item() * PCT_OR_CM:.1f}% | 3D오차 {fmt(err)} cm | 최대 숙임 {pitch_deg:.2f} deg", flush=True)


if __name__ == "__main__":
    vec_env, squat_policy = build_env_and_policy()
    evaluate(vec_env, squat_policy)
    sys.stdout.flush()
    sys.stderr.flush()
    vec_env.close()
    os._exit(0)  # Omniverse app.close() 무한 대기 방지 안전 종료
