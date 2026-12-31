"""Isaac Sim 5.1 Sim-to-Sim 평가 (env_isaaclab). 추론은 eval_mujoco.py --serve 서버가 맡는다.

  게이트(서버 불필요): ~/isaac/env_isaaclab/bin/python src/eval_isaac.py --gate
  평가             : ~/isaac/env_isaaclab/bin/python src/eval_isaac.py --server http://127.0.0.1:8765
  화면 표시는 --play를 붙인다 (기본은 headless). 녹색 구역 밀기는 --task push.
깊이 입력 체크포인트는 서버 /health로 자동 인식한다. --gate --depth는 깊이 미리보기도 저장한다.
"""

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from k1_isaac_env import K1IsaacEnv  # mujoco·mink 대체 모듈을 먼저 등록하므로 아래 import보다 앞에 둔다
from eval_mujoco import eval_args, evaluate, out_dir, violation
from gen_demos import BOW_S, MOVE_S, smooth
from k1_vla_env import FPS, TABLE_Z

GATE_BOW = np.radians(50.0)  # 게이트 숙임각 상한 (작업 지시 4단계)
TIMEOUT_S = 120.0  # 첫 추론의 모델 준비 시간을 포함한 요청 대기 상한 [s]


class RemotePolicy:
    """추론 서버 클라이언트. eval_mujoco.LeRobotPolicy와 같은 reset/act."""

    def __init__(self, url):
        self.url, self.use_depth = url.rstrip("/"), False
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 로컬 요청은 프록시 미사용

    def call(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=TIMEOUT_S) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"서버 오류 {error.code} {path}: {error.read().decode(errors='replace')}") from error

    def health(self):
        info = self.call("/health")
        self.use_depth = bool(info.get("use_depth", False))
        return info

    def reset(self):
        self.call("/reset", {})

    def act(self, image, state, task, depth=None):
        encode = lambda a: base64.b64encode(np.ascontiguousarray(a, np.uint8).tobytes()).decode()
        payload = {"image_b64": encode(image), "shape": list(image.shape),
                   "state": np.asarray(state, float).tolist(), "task": task}
        if depth is not None:
            payload["depth_b64"] = encode(depth)
        reply = self.call("/act", payload)
        return np.asarray(reply["action"], float)


class TargetHUD:
    """--play 전용 목표 색 창. 앱 UI라서 USD 장면과 head_cam 영상(정책 입력)에는 찍히지 않는다."""

    COLORS = {"red": 0xFF0000FF, "blue": 0xFFFF0000}  # omni.ui 색은 0xAABBGGRR (omni/ui/color_utils.py)

    def __init__(self, task_mode="touch"):
        import omni.ui as ui  # AppLauncher 뒤에만 import할 수 있다

        self.task_mode = task_mode

        self.window = ui.Window("K1 VLA Target", width=360, height=220)
        with self.window.frame:
            with ui.VStack(spacing=6):  # 기본 글꼴의 한글 깨짐을 피해 영문으로 표시
                self.title = ui.Label("EP -/- | TARGET: -", height=0, style={"font_size": 28})
                self.box = ui.Rectangle(height=100, style={"background_color": 0xFF000000})
                self.height = ui.Label("z=-", height=0, style={"font_size": 20})
                self.last = ui.Label("LAST: -", height=0, style={"font_size": 20})

    def update(self, index, episodes, color, z, result):
        """eval_mujoco.evaluate의 on_episode: result가 None이면 시작, 아니면 종료."""
        if result is None:
            self.title.text = f"EP {index + 1}/{episodes} | {self.task_mode.upper()} {color.upper()}"
            self.box.style = {"background_color": self.COLORS[color]}
            self.height.text = f"z={z:.3f} m"
        else:
            self.last.text = f"LAST: {'PASS' if result['ok'] else 'FAIL'} (EP {index + 1})"


def gate(env, out):
    """탁자 0.65/0.80 m에서 팔을 내린 채 bow 0→50° 숙여 유지: 자립 안정과 head_cam 미리보기 확인."""
    out.mkdir(parents=True, exist_ok=True)
    passed, ready = True, env.kin.ready[env.kin.arm]
    for z in TABLE_Z:
        env.reset(z, True, np.random.default_rng(0))
        Image.fromarray(env.render()).save(out / f"gate_z{z:.2f}_bow00.png")
        reason = None
        targets = [*smooth(0.0, GATE_BOW, BOW_S), *[GATE_BOW] * round(MOVE_S * FPS)]  # 숙임 뒤 MOVE_S 유지
        for frame, bow in enumerate(targets):
            env.step(np.r_[bow, ready])
            reason = violation(env, None)  # 게이트에서는 어떤 블록도 건드리면 안 된다
            if reason:
                reason = f"{reason} ({frame}번째 프레임)"
                break
        Image.fromarray(env.render()).save(out / f"gate_z{z:.2f}_bow50.png")
        if env.use_depth:
            depth = env.render_depth()
            Image.fromarray(depth).save(out / f"gate_z{z:.2f}_bow50_depth.png")
            valid = depth[..., 0] > 0
            print(f"[게이트] z={z:.2f} m 깊이 유효 화소 {valid.mean() * 100:.1f}%, 최대 밝기 {depth.max()}", flush=True)
            if not valid.any():
                reason = reason or "깊이 유효 화소 없음"
        passed &= reason is None
        print(f"[게이트] z={z:.2f} m {'통과' if reason is None else '실패: ' + reason} | 실측 bow="
              f"{np.degrees(env.state()[0]):.1f}° CoM_x 최대 편차={env.stats['max_com_dev'] * 100:.1f}cm "
              f"발목 항복 사용률={env.stats['ankle_use'] * 100:.0f}% "
              f"한계 초과 횟수={env.stats['limit_violation']}", flush=True)
    print(f"게이트 전체: {'통과' if passed else '실패'} | 미리보기: {out}", flush=True)
    return passed


def main():
    from isaaclab.app import AppLauncher  # 이 import만으로는 Isaac이 기동되지 않는다

    parser = argparse.ArgumentParser(description="K1 SmolVLA Isaac Sim 5.1 Sim-to-Sim 평가")
    parser.add_argument("--gate", action="store_true", help="서버 없이 자립 게이트와 카메라 미리보기만")
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--play", action="store_true", help="GUI 뷰포트 표시")
    parser.add_argument("--depth", action="store_true", help="깊이 카메라 켜기 (--gate 미리보기용)")
    eval_args(parser, "eval_isaac")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1:
        parser.error("--episodes와 --max-steps는 1 이상이어야 합니다")
    policy = None
    if not args.gate:  # Isaac 기동 전에 서버부터 확인
        policy = RemotePolicy(args.server)
        try:
            print(f"추론 서버 확인: {policy.health()['checkpoint']}", flush=True)
        except OSError as error:
            sys.exit(f"추론 서버에 연결할 수 없습니다 ({args.server}): {error}")
    args.headless, args.enable_cameras = not args.play, True
    app = AppLauncher(args).app
    passed = True
    try:
        use_depth = args.depth or bool(policy and policy.use_depth)
        env = K1IsaacEnv(args.device, task_mode=args.task, use_depth=use_depth, low_level=args.low_level)
        if args.gate:
            passed = gate(env, out_dir(args))
        else:
            hud = TargetHUD(args.task) if args.play else None
            evaluate(env, policy, args.episodes, args.seed, args.max_steps, out_dir(args),
                     f"Isaac Sim 5.1 {args.task}", on_episode=hud and hud.update, task_mode=args.task)
    except Exception:
        import traceback

        traceback.print_exc()  # app.close()가 프로세스를 끝내기 전에 원인을 남긴다
        passed = False
        raise
    finally:
        sys.stdout.flush()
        if not passed:
            print("Isaac 실행이 실패로 끝났습니다. 위 출력의 원인을 확인하세요.", flush=True)
        app.close()
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
