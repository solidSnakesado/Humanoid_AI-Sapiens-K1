"""K1 블록 터치(touch)·녹색 구역 밀기(push) 시연 자동 생성 → LeRobotDataset (30 fps).

  게이트: .venv/bin/python src/gen_demos.py [--task push] --gate
  생성  : .venv/bin/python src/gen_demos.py --episodes 100 --out data/k1_touch_blocks
          .venv/bin/python src/gen_demos.py --task push --episodes 200 --out data/k1_push_blocks
  --depth를 붙이면 깊이 영상(observation.images.depth)도 함께 저장한다.
"""

import argparse
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(WS / ".cache/hf"))  # 캐시도 작업 폴더 안에만
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # Hub 접속·업로드 없음
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")  # 영어 진행 로그 끄기
os.environ.setdefault("SVT_LOG", "1")  # 영상 인코더는 오류만 출력
warnings.filterwarnings("ignore", message="Cannot enable progress bars")  # 위 설정에 따른 영어 안내

import numpy as np
from PIL import Image

from k1_vla_env import (BLOCK, CAM_H, CAM_W, COLORS, FPS, GOAL_SIZE, GOAL_X, GOAL_Y, SHOULDER_RANGE, STATE_NAMES,
                        TABLE_FRONT, TABLE_Z, K1VLAEnv, task_text)

BOW_S = 2.0  # 숙임 시간 [s] (k1_bow_cfg.py BOW_DURATION_S)
MOVE_S = BOW_S / 2  # 팔 구간 1개 시간 [s]. 접촉 대기 상한도 동일
HOLD_FRAMES = 10  # 접촉 후 유지 (작업 지시 2단계)
MAX_FAIL_RATE = 0.05  # 작업 지시 2단계


def smooth(a, b, seconds):
    """시작·끝 속도 0인 코사인 보간 (k1_bow_cfg.py 방식)."""
    n = round(seconds * FPS)
    for k in range(1, n + 1):
        yield a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * k / n))


def push_path(env, side, bow, lift, block, z_table):
    """손을 블록 바깥 옆면 바깥에 내린 뒤 녹색 구역 쪽으로 수평으로 민다 (손은 수평·손끝 전방).

    손 충돌 메시 실측(손바닥 기준점 대비): x -2.5~+13.3, 안쪽 y 4.3, 아래 z 4.4 cm.
    """
    s = 1 if side == "left" else -1
    back = BLOCK  # 손 x 중심(+5.4 cm)이 블록에 오도록 기준점을 뒤로
    start = np.array([block[0] - back, block[1] + s * 2 * BLOCK,  # 블록 반변 3 + 손 안쪽 4.3 cm + 여유
                      z_table + 1.25 * BLOCK])  # 손 아래 4.4 cm → 탁자 위 약 3 cm (54지점 격자로 선택)
    end = np.array([GOAL_X - back / 2, s * BLOCK / 2, start[2]])  # 구역 중심 쪽으로 BLOCK/2 더 밀어 경계 여유 확보 (54/54 검증)
    points = [np.array([TABLE_FRONT, start[1], z_table + 4 * BLOCK]), start + [0, 0, 2 * BLOCK], start, end]
    return env.arm_path(side, bow, lift, points, round(MOVE_S * FPS), hand_level=True)


def episode(env, rng, z_table, color, red_left, block_x=None, depth=False):
    """시연 1개 실행. (성공 여부, 실패 이유, 프레임 목록, 정보)를 돌려준다."""
    env.reset(z_table, red_left, rng)
    if block_x is not None:  # 게이트: 블록을 지정 x, |y| 중앙(0.13 m)에 배치
        for name in COLORS:
            adr = env.m.joint(f"{name}_free").qposadr[0]
            env.d.qpos[adr:adr + 2] = block_x, 0.13 * np.sign(env.d.qpos[adr + 1])
            env.block_start[name][:2] = env.d.qpos[adr:adr + 2]
    block = env.block_start[color]
    side = "left" if block[1] > 0 else "right"
    ready = env.ready[env.arm].copy()
    push = env.task_mode == "push"
    # push는 구역 중심 x를 조준: 가까운 블록에서 과하게 숙이면 팔이 탁자와 몸 사이에 끼인다 (블록·구역 가시성은 아래 검사)
    bow = env.bow_target(np.r_[GOAL_X, block[1:]] if push else block)
    info = dict(bow=np.degrees(bow), side=side, z=z_table, color=color)

    # ① 관절 보간: shoulder_pitch로 상체 숙임을 상쇄하고 roll을 작업 범위 상한까지 벌려 어깨 높이로 든다
    lift = ready.copy()
    offset = 0 if side == "left" else 5
    lift[offset] -= bow
    lift[offset + 1] = (1 if side == "left" else -1) * SHOULDER_RANGE["roll"][1]
    # ② 손끝 직선 경로: 탁자 앞끝 위 → 블록 앞·바깥·위 → 블록 윗면 앞바깥 모서리 (여유는 블록 한 변의 배수.
    #    앞끝을 넘는 높이 4개분=0.24 m: 손끝이 손바닥 중심 아래 최대 0.13 m(AABB 실측) + 팔 추종 지연 kd/kp=0.25 s)
    #    깊이 숙이면 머리가 블록 위까지 나오므로 블록 바깥쪽(몸 중심 반대편)에서 접근한다
    out = np.sign(block[1]) * BLOCK
    points = [np.array([TABLE_FRONT, block[1] + out, z_table + 4 * BLOCK]),
              block + [-BLOCK, out, BLOCK],
              block + [-BLOCK / 2, out / 2, BLOCK / 2]]
    moves = (push_path(env, side, bow, lift, block, z_table) if push
             else env.arm_path(side, bow, lift, points, round(MOVE_S * FPS)))
    # push는 높이와 무관한 공통 숙임(탁자 높이 중앙·구역 중심)으로 먼저 본 뒤, 팔을 들며 보이는 높이에 맞춘다
    first = env.bow_target(np.array([GOAL_X, GOAL_Y, np.mean(TABLE_Z) + BLOCK / 2])) if push else bow

    def plan():
        for b in smooth(0.0, first, BOW_S):
            yield "bow", np.r_[b, ready]
        # touch는 first == bow라 숙임각 고정. push는 팔과 숙임을 함께 움직여 상태 중복을 없앤다
        for b, a in zip(smooth(first, bow, MOVE_S), smooth(ready, lift, MOVE_S)):
            yield "move", np.r_[b, a]
        for a in moves:
            yield "move", np.r_[bow, a]
        for _ in range(round(MOVE_S * FPS)):
            yield "move", np.r_[bow, moves[-1]]

    frames, previous, hold, held_action = [], "bow", None, None
    for phase, action in plan():
        if hold is not None:
            action = held_action
        obs = {"observation.images.head": env.render().copy(), "observation.state": env.state(),
               "action": action.astype(np.float32), "task": task_text(env.task_mode, color)}
        if depth:
            obs["observation.images.depth"] = env.render_depth()
        if phase == "move" and previous == "bow":  # 숙임 완료 시점: 보임 여부와 좌우 반전 검증
            pixel = env.block_pixel(color)
            if pixel is None:
                return False, "블록이 화면에 없음", frames, info
            if push and env.block_pixel("green_zone") is None:
                return False, "녹색 구역이 화면에 없음", frames, info
            if (pixel[0] < CAM_W / 2) != (block[1] > 0):
                return False, "영상 좌우 반전", frames, info
            info.update(bow_frame=len(frames), bow_real=np.degrees(obs["observation.state"][0]), pixel=pixel)
        previous = phase
        frames.append(obs)
        touched = env.step(action)
        if env.reason:
            return False, env.reason, frames, info
        if env.robot_touched - {color}:
            return False, "다른 색 접촉", frames, info
        if env.stats["ankle_violation"]:
            return False, "발목 항복 토크 위반", frames, info
        if env.stats["limit_violation"]:
            return False, "토크·속도 한계 초과", frames, info
        if hold is None:  # 성공 사건: 실제 접촉 / push 시연은 구역 중앙 2/3 코어 진입 (평가 판정 in_goal은 그대로)
            bx, by = env.d.body(f"{color}_block").xpos[:2]
            core = max(abs(bx - GOAL_X), abs(by - GOAL_Y)) <= GOAL_SIZE / 3
            if core if push else color in touched:
                hold, held_action = 0, action
                info["touch_frame"] = len(frames)  # 다음 프레임이 접촉(push는 코어 진입) 직후 영상
        elif hold is not None:
            if push and not env.in_goal(color):
                return False, "목표 구역 이탈", frames, info
            hold += 1
            if hold == HOLD_FRAMES:
                info.update(env.stats, block_end=env.d.body(f"{color}_block").xpos[:2].copy())
                if push:  # 2단계 숙임 뒤의 최종 실측 숙임각
                    info["bow_real"] = np.degrees(env.state()[0])
                return True, None, frames, info
    info.update(env.stats)
    return False, "목표 구역 미도달" if push else "접촉 실패", frames, info


def describe(env, info):
    tau = info["max_tau"]
    pick = lambda key: max(tau[i] for i, n in enumerate(env.names) if key in n)
    return (f"z={info['z']:.3f} {info['color']:4s} {info['side']:5s} bow 명령={info['bow']:.1f}° "
            f"실측={info['bow_real']:.1f}° CoM편차={info['max_com_dev'] * 100:.1f}cm "
            f"발목항복 사용률={info['ankle_use'] * 100:.0f}% 최대토크[N·m] 발목={pick('ankle_pitch'):.1f} "
            f"고관절={pick('hip_pitch'):.1f} 무릎={pick('knee'):.1f} 어깨={pick('shoulder'):.1f}"
            + (" 블록 종료=({:.3f}, {:+.3f}) m".format(*info["block_end"])
               if env.task_mode == "push" and "block_end" in info else ""))


def gate(env):
    """자립 동역학 게이트: 탁자 양 극단 × 좌/우 팔, 블록 x=0.44 m (작업 지시)."""
    rng, passed = np.random.default_rng(0), True
    for z in TABLE_Z:
        for red_left in (True, False):
            ok, reason, frames, info = episode(env, rng, z, "red", red_left, block_x=0.44)
            passed &= ok
            print(f"[게이트] {'통과' if ok else '실패: ' + reason} ({len(frames)}프레임)")
            if "max_tau" in info and "bow_real" in info:
                print("        ", describe(env, info))
    print("게이트 전체:", "통과" if passed else "실패")
    return passed


def schedule(count, rng):
    """색 50:50, 좌우 50:50, 탁자 높이 층화 샘플링."""
    order = rng.permutation(count)
    heights = TABLE_Z[0] + (TABLE_Z[1] - TABLE_Z[0]) * (rng.permutation(count) + rng.random(count)) / count
    return [(float(heights[i]), COLORS[k % 2], (k // 2) % 2 == 0) for i, k in enumerate(order)]


def save_previews(samples, task_mode="touch"):
    """samples: (z, 시작, 숙임, 접촉(push는 구역 진입) 영상[, 숙임 깊이]) 목록."""
    data = WS / "data"
    data.mkdir(exist_ok=True)
    samples = sorted(samples, key=lambda s: s[0])
    prefix, last = ("preview_push_", "goal") if task_mode == "push" else ("preview_", "touch")
    for name, image in zip(("start", "bow", last), samples[0][1:]):
        Image.fromarray(image).save(data / f"{prefix}{name}.png")
    if len(samples[0]) > 4:
        Image.fromarray(samples[0][4]).save(data / f"{prefix}depth.png")
    grid = Image.new("RGB", (CAM_W * 2, CAM_H * 2))
    for i, k in enumerate(np.linspace(0, len(samples) - 1, 4).round().astype(int)):
        grid.paste(Image.fromarray(samples[k][2]), (i % 2 * CAM_W, i // 2 * CAM_H))
    grid.save(data / f"{prefix}dr_grid.png")


def generate(env, count, out, seed, depth=False):
    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    av.logging.set_libav_level(av.logging.ERROR)

    if out.exists():
        sys.exit(f"출력 폴더가 이미 있습니다. 직접 지우거나 다른 --out을 쓰세요: {out}")
    vector = {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES}
    features = {"observation.images.head": {"dtype": "video", "shape": (CAM_H, CAM_W, 3),
                                            "names": ["height", "width", "channels"]},
                "observation.state": vector, "action": vector}
    if depth:
        features["observation.images.depth"] = dict(features["observation.images.head"])
    repo = f"local/{out.name}"
    dataset = LeRobotDataset.create(repo, fps=FPS, features=features, root=out, robot_type="k1_rev3")
    rng = np.random.default_rng(seed)
    failures, samples, infos, lengths, started = Counter(), [], [], [], time.time()
    tasks = []
    for index, (z, color, red_left) in enumerate(schedule(count, rng)):
        for attempt in range(5):  # 같은 조건 재시도 상한. 넘으면 원인 확인이 필요
            ok, reason, frames, info = episode(env, rng, z, color, red_left, depth=depth)
            if ok:
                break
            failures[reason] += 1
            print(f"  [실패] 에피소드 {index} 시도 {attempt + 1}: {reason} (z={z:.3f} {color} {info['side']})")
        else:
            dataset.finalize()
            sys.exit(f"에피소드 {index}가 5회 연속 실패했습니다: {dict(failures)}")
        for frame in frames:
            dataset.add_frame(frame)
        dataset.save_episode()
        infos.append(info)
        lengths.append(len(frames))
        tasks.append(task_text(env.task_mode, color))
        pick = lambda i: frames[i]["observation.images.head"]
        extra = (frames[info["bow_frame"]]["observation.images.depth"],) if depth else ()
        samples.append((z, pick(0), pick(info["bow_frame"]), pick(info["touch_frame"]), *extra))
        eta = (time.time() - started) / (index + 1) * (count - index - 1)
        print(f"[{index + 1}/{count} {100 * (index + 1) / count:.0f}%] {len(frames)}프레임 "
              f"남은 시간 약 {eta / 60:.1f}분 | {describe(env, info)}", flush=True)
    dataset.finalize()
    save_previews(samples, env.task_mode)
    verify(repo, out, count, lengths, tasks, depth)

    failed = sum(failures.values())
    rate = failed / (count + failed)
    print("\n=== 생성 통계 ===")
    print(f"총 프레임 {sum(lengths)}, 평균 길이 {np.mean(lengths):.1f}프레임 ({np.mean(lengths) / FPS:.2f}초)")
    for lo, hi in ((0.65, 0.70), (0.70, 0.75), (0.75, 0.80)):
        group = [i for i in infos if lo <= i["z"] <= hi]
        if group:
            print(f"높이 {lo:.2f}~{hi:.2f} m: {len(group)}개, 평균 bow 명령 {np.mean([i['bow'] for i in group]):.1f}° "
                  f"/ 실측 {np.mean([i['bow_real'] for i in group]):.1f}°")
    print(f"발목 항복 토크 최대 사용률 {max(i['ankle_use'] for i in infos) * 100:.0f}%, "
          f"CoM_x 최대 편차 {max(i['max_com_dev'] for i in infos) * 100:.1f} cm")
    print(f"성공 {count}, 실패(재시도) {failed}, 실패율 {rate * 100:.1f}% {dict(failures)}")
    if rate > MAX_FAIL_RATE:
        print("경고: 실패율이 5%를 넘었습니다. 원인을 확인하세요.")


def verify(repo, out, count, lengths, tasks, depth=False):
    """저장본을 다시 읽어 에피소드 수·shape·dtype·값 범위·언어 명령을 확인한다."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(repo, root=out)
    assert data.num_episodes == count, data.num_episodes
    assert len(data) == sum(lengths), (len(data), sum(lengths))
    for i in (0, len(data) - 1):
        item = data[i]
        image, state, action = item["observation.images.head"], item["observation.state"], item["action"]
        assert tuple(image.shape) == (3, CAM_H, CAM_W) and 0 <= float(image.min()) <= float(image.max()) <= 1
        assert float(image.max()) > 0
        if depth:
            d = item["observation.images.depth"]
            assert tuple(d.shape) == (3, CAM_H, CAM_W) and 0 <= float(d.min()) <= float(d.max()) <= 1
            # 직립 첫 프레임은 모두 DEPTH_MAX_M 밖이라 검정이 정상. 숙인 마지막 프레임에서 확인한다
            assert i == 0 or float(d.max()) > 0, "깊이 영상에 유효 화소가 없습니다"
            print(f"[검증] 샘플 {i}: depth {tuple(d.shape)} [{d.min():.2f}, {d.max():.2f}], "
                  f"유효 화소 {float((d[0] > 0).float().mean()) * 100:.1f}%")
        for vector in (state, action):
            assert tuple(vector.shape) == (len(STATE_NAMES),) and str(vector.dtype) == "torch.float32"
            assert bool(vector.isfinite().all()) and float(vector.abs().max()) <= np.pi
        print(f"[검증] 샘플 {i}: image {tuple(image.shape)} {image.dtype} [{image.min():.2f}, {image.max():.2f}], "
              f"state [{state.min():.2f}, {state.max():.2f}], action [{action.min():.2f}, {action.max():.2f}], "
              f"task='{item['task']}'")
    restored = [data[start]["task"] for start in np.cumsum([0, *lengths[:-1]]).tolist()]
    assert restored == tasks, (restored, tasks)
    print(f"[검증] 에피소드별 언어 명령 복원 일치: {sorted(set(restored))}")
    print(f"[검증] 재로딩 통과: {data.num_episodes}에피소드, {len(data)}프레임 → {out}")


def main():
    parser = argparse.ArgumentParser(description="K1 블록 터치·밀기 시연 생성")
    parser.add_argument("--task", choices=("touch", "push"), default="touch")
    parser.add_argument("--gate", action="store_true", help="자립 동역학 게이트만 실행")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=Path, help="기본: data/k1_<task>_blocks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depth", action="store_true", help="깊이 영상(observation.images.depth)도 저장")
    args = parser.parse_args()
    env = K1VLAEnv(args.task)
    if args.gate:
        sys.exit(0 if gate(env) else 1)
    generate(env, args.episodes, (args.out or WS / f"data/k1_{args.task}_blocks").resolve(), args.seed, args.depth)


if __name__ == "__main__":
    main()
