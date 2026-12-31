"""SmolVLA 체크포인트의 MuJoCo 폐루프 평가 / 로컬 추론 서버 (.venv).

  평가: .venv/bin/python src/eval_mujoco.py --checkpoint <.../pretrained_model>
  서버: .venv/bin/python src/eval_mujoco.py --checkpoint <.../pretrained_model> --serve
  녹색 구역 밀기 체크포인트 평가는 --task push를 붙인다.
"""

import argparse
import base64
import contextlib
import json
import os
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from gen_demos import HOLD_FRAMES, WS, schedule  # import 시 HF 캐시(작업 폴더)·오프라인 환경변수 설정
from k1_vla_env import CAM_H, CAM_W, COLORS, FPS, STATE_NAMES, K1VLAEnv, task_text

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # 영어 안내 끄기
IMAGE_KEY = "observation.images.head"  # 수집 데이터의 카메라 키 (gen_demos.py)
DEPTH_KEY = "observation.images.depth"  # gen_demos.py --depth
CHECKPOINT_FILES = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
MAX_BODY = 4 * CAM_H * CAM_W * 3  # 요청 크기 상한 [byte]: base64 영상 2장(RGB+깊이, 원본의 4/3)과 JSON 여유
HEIGHT_BANDS = ((0.65, 0.70), (0.70, 0.75), (0.75, 0.80))  # [m] (작업 지시 4단계)


class LeRobotPolicy:
    """lerobot 0.4.4 체크포인트(pretrained_model) 로드. act(영상 HWC uint8, 상태 11, 문장[, 깊이]) → 행동 11."""

    def __init__(self, checkpoint, device="cuda", action_steps=None):
        path = Path(checkpoint).resolve()
        missing = [f for f in CHECKPOINT_FILES if not (path / f).is_file()]
        if missing:
            sys.exit(f"체크포인트 파일이 없습니다: {path} {missing} (…/checkpoints/<step>/pretrained_model 경로를 주세요)")
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.utils import prepare_observation_for_inference
        from lerobot.processor import RenameObservationsProcessorStep

        if device.startswith("cuda") and not torch.cuda.is_available():
            sys.exit("CUDA를 쓸 수 없습니다. --device cpu를 쓰거나 GPU 상태를 확인하세요.")
        config = PreTrainedConfig.from_pretrained(path)
        config.device = device
        if action_steps is not None:
            if not 1 <= action_steps <= config.chunk_size:
                sys.exit(f"--action-steps는 1~{config.chunk_size} 범위여야 합니다")
            config.n_action_steps = action_steps  # 행동 대기열 길이는 생성 시점에 정해진다
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):  # lerobot의 영어 로딩 안내 끄기
            self.policy = SmolVLAPolicy.from_pretrained(path, config=config)
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": device}})
        # 학습의 --rename_map은 저장된 전처리기에 들어 있다. 카메라 키가 모델 입력으로 바뀌는지 확인한다
        rename = next(s.rename_map for s in self.pre.steps if isinstance(s, RenameObservationsProcessorStep))
        if rename.get(IMAGE_KEY, IMAGE_KEY) not in config.image_features:
            sys.exit(f"전처리기 rename_map {rename}이 {IMAGE_KEY}를 모델 영상 키 {list(config.image_features)}로 바꾸지 않습니다")
        self.use_depth = rename.get(DEPTH_KEY, DEPTH_KEY) in config.image_features  # 깊이로 학습한 체크포인트만
        if config.output_features["action"].shape[0] != len(STATE_NAMES):
            sys.exit(f"행동 차원이 {len(STATE_NAMES)}이 아닙니다: {config.output_features['action'].shape}")
        self.torch, self.device, self.prepare = torch, torch.device(device), prepare_observation_for_inference
        self.path, self.action_steps = path, config.n_action_steps

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def act(self, image, state, task, depth=None):
        # lerobot control_utils.predict_action과 같은 순서
        obs = {IMAGE_KEY: np.array(image), "observation.state": np.array(state, np.float32)}
        if self.use_depth:
            if depth is None:
                raise ValueError("이 체크포인트는 깊이 영상이 필요합니다")
            obs[DEPTH_KEY] = np.array(depth)
        obs = self.prepare(obs, self.device, task)
        with self.torch.inference_mode():
            action = self.post(self.policy.select_action(self.pre(obs)))
        return action[0].cpu().numpy()


def parse_act(data):
    """/act 요청 JSON 검증 → (영상, 상태, 문장, 깊이 또는 None). shape는 두 영상에 공통이다."""
    if data["shape"] != [CAM_H, CAM_W, 3]:
        raise ValueError(f"shape는 [{CAM_H}, {CAM_W}, 3]이어야 합니다")

    def image(key):
        raw = base64.b64decode(data[key], validate=True)
        if len(raw) != CAM_H * CAM_W * 3:
            raise ValueError(f"{key} 바이트 수가 shape와 다릅니다")
        return np.frombuffer(raw, np.uint8).reshape(CAM_H, CAM_W, 3)

    rgb = image("image_b64")
    state = np.asarray(data["state"], np.float32)
    if state.shape != (len(STATE_NAMES),) or not np.isfinite(state).all():
        raise ValueError(f"state는 유한한 수 {len(STATE_NAMES)}개여야 합니다")
    if not isinstance(data["task"], str) or not data["task"]:
        raise ValueError("task 문장이 필요합니다")
    return rgb, state, data["task"], image("depth_b64") if "depth_b64" in data else None


def make_server(policy, checkpoint, host="127.0.0.1", port=8765):
    """policy(reset, act)를 감싼 HTTP 서버. 시험에서는 모의 정책을 넣는다."""
    lock = threading.Lock()  # 정책의 행동 대기열은 공유 상태다

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            payload = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"ok": False, "error": "없는 경로"})
            self.reply(200, {"ok": True, "checkpoint": str(checkpoint),
                             "use_depth": bool(getattr(policy, "use_depth", False))})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= MAX_BODY:
                    return self.reply(413, {"ok": False, "error": "요청이 너무 큽니다"})
                body = self.rfile.read(length)
                if self.path == "/reset":
                    with lock:
                        policy.reset()
                    print("[서버] 정책 리셋", flush=True)
                    return self.reply(200, {"ok": True})
                if self.path != "/act":
                    return self.reply(404, {"ok": False, "error": "없는 경로"})
                request = parse_act(json.loads(body))
                use_depth = getattr(policy, "use_depth", False)
                if use_depth and request[3] is None:
                    raise ValueError("depth_b64가 필요합니다 (깊이 입력 체크포인트)")
                with lock:  # RGB 전용 정책에는 깊이를 넘기지 않는다
                    action = np.asarray(policy.act(*request[:4 if use_depth else 3]), float)
                self.reply(200, {"action": action.tolist()})
            except (ValueError, KeyError, TypeError) as error:
                print(f"[서버] 잘못된 요청: {error}", flush=True)
                self.reply(400, {"ok": False, "error": str(error)})
            except Exception as error:  # 추론 오류는 클라이언트에 알리고 서버는 유지
                print(f"[서버] 추론 오류: {error!r}", flush=True)
                self.reply(500, {"ok": False, "error": repr(error)})

        def log_message(self, *args):  # 30 Hz 요청의 영어 접속 로그 끄기
            pass

    return ThreadingHTTPServer((host, port), Handler)


def violation(env, color):
    """gen_demos.episode와 같은 실패 판정. 정상이면 None."""
    if env.reason:
        return env.reason
    if env.robot_touched - {color}:
        return "다른 색 접촉"
    if env.stats["ankle_violation"]:
        return "발목 항복 토크 위반"
    if env.stats["limit_violation"]:
        return "토크·속도 한계 초과"
    return None


def run_episode(env, policy, color, max_steps, task_mode="touch"):
    """리셋된 env에서 폐루프 1회 (정책은 계속 구동). 성공 = 위반 없이
    touch: 목표 블록 실제 접촉 뒤 HOLD_FRAMES 경과 / push: 목표 블록이 녹색 구역에 HOLD_FRAMES 연속 유지.
    """
    policy.reset()
    frames, hold, max_bow, reason = [], None, 0.0, None
    use_depth = getattr(policy, "use_depth", False)
    for _ in range(max_steps):
        image, state = env.render().copy(), env.state()
        frames.append(image)
        max_bow = max(max_bow, float(state[0]))
        depth = (env.render_depth(),) if use_depth else ()
        action = np.asarray(policy.act(image, state, task_text(task_mode, color), *depth), float)
        if action.shape != (len(STATE_NAMES),) or not np.isfinite(action).all():
            reason = "비정상 행동(NaN/Inf)"
            break
        touched = env.step(action)
        reason = violation(env, color)
        if reason:
            break
        inside = env.in_goal(color) if task_mode == "push" else color in touched
        if task_mode == "push" and not inside:
            hold = None  # 구역을 벗어나면 처음부터 다시 센다
        elif hold is not None:
            hold += 1
            if hold == HOLD_FRAMES:
                break
        elif inside:
            hold = 0
    ok = reason is None and hold == HOLD_FRAMES
    if not ok and reason is None:
        reason = ("목표 구역 미도달(시간 초과)" if task_mode == "push"
                  else "접촉 실패(시간 초과)" if hold is None else "접촉 후 유지 시간 부족")
    frames.append(env.render().copy())
    stats = {k: v for k, v in env.stats.items() if np.isscalar(v)}  # MuJoCo의 관절별 max_tau 배열은 제외
    if table_hit := getattr(env, "table_hit", None):  # K1IsaacEnv에는 없다
        stats["table_hit"] = table_hit
    return dict(ok=ok, reason=reason, max_bow=float(np.degrees(max_bow)), **stats), frames


def write_video(path, frames):
    """MP4 저장: .venv는 av, env_isaaclab은 imageio."""
    try:
        import av
    except ImportError:
        import imageio.v2 as imageio

        imageio.mimsave(path, frames, fps=FPS, macro_block_size=8)  # 640x360 유지 (기본 16은 368로 늘림)
        return
    av.logging.set_libav_level(av.logging.ERROR)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("h264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = CAM_W, CAM_H, "yuv420p"
        for image in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())


def report(results, title):
    """한글 결과 표 문자열."""
    def row(name, group):
        if not group:
            return f"{name:<18} {'-':>9}"
        passed = sum(r["ok"] for r in group)
        return (f"{name:<18} {passed:>4}/{len(group):<4} {100 * passed / len(group):6.1f}% "
                f"{np.mean([r['max_bow'] for r in group]):9.1f}°")

    lines = [f"=== {title} 평가 결과 ===", "구분                성공/전체  성공률  평균 최대 bow", row("전체", results)]
    lines += [row(f"색 {c}", [r for r in results if r["color"] == c]) for c in COLORS]
    lines += [row(f"팔 {s}", [r for r in results if r["side"] == s]) for s in ("left", "right")]
    for i, (lo, hi) in enumerate(HEIGHT_BANDS):  # 마지막 구간만 위 끝 포함
        group = [r for r in results if lo <= r["z"] and (r["z"] < hi or i == len(HEIGHT_BANDS) - 1)]
        lines.append(row(f"높이 {lo:.2f}~{hi:.2f} m", group))
    lines.append(f"실패 사유: {dict(Counter(r['reason'] for r in results if not r['ok'])) or '없음'}")
    if hits := [r["table_hit"] for r in results if r.get("table_hit")]:
        hand = sum(h["is_hand"] for h in hits)
        lines.append(f"탁자 충돌 상세: 고무 손 {hand}건 / 비손 {len(hits) - hand}건, "
                     f"부위={dict(Counter(h['body'] for h in hits))}")
    lines.append(f"발목 항복 토크 최대 사용률 {max(r['ankle_use'] for r in results) * 100:.0f}%, "
                 f"CoM_x 최대 편차 {max(r['max_com_dev'] for r in results) * 100:.1f} cm")
    return "\n".join(lines)


def evaluate(env, policy, episodes, seed, max_steps, out, title, on_episode=None, task_mode="touch"):
    """MuJoCo·Isaac 공용 평가 루프. 결과 표·JSON·대표 영상을 out에 저장한다."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    results, first, early = [], {}, []
    for index, (z, color, red_left) in enumerate(schedule(episodes, rng)):
        on_episode and on_episode(index, episodes, color, z, None)  # 시작 알림 (화면 표시용)
        env.reset(z, red_left, rng)
        result, frames = run_episode(env, policy, color, max_steps, task_mode)
        on_episode and on_episode(index, episodes, color, z, result)  # 종료 알림 (ok, reason 포함)
        side = "left" if (color == "red") == red_left else "right"
        results.append(dict(result, z=z, color=color, side=side))
        label = "success" if result["ok"] else "failure"
        first.setdefault(label, (f"{label}_ep{index:02d}.mp4", frames))
        if index < 2:
            early.append((f"{label}_ep{index:02d}.mp4", frames))
        hit = result.get("table_hit")
        tail = (f" | 충돌={hit['body']}({'손' if hit['is_hand'] else '비손'}) F={hit['force_n']:.1f}N "
                f"dx={hit['dx_front'] * 100:+.1f}cm dz={hit['dz_top'] * 100:+.1f}cm f={hit['frame']}") if hit else ""
        print(f"[{index + 1}/{episodes}] {'성공' if result['ok'] else '실패: ' + result['reason']} | "
              f"z={z:.3f} {color} {side} 최대 bow={result['max_bow']:.1f}°{tail}", flush=True)
    for name, frames in (first.values() if len(first) == 2 else early):  # 첫 성공·첫 실패, 한쪽뿐이면 처음 2개
        write_video(out / name, frames)
    text = report(results, title)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{text}\n저장 폴더: {out}")
    return results


def eval_args(parser, out):
    """평가 공통 인자. 기본값(20회, 시드 1000, 300프레임)은 작업 지시 4단계."""
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000, help="학습 데이터 시드(0)와 분리")
    parser.add_argument("--max-steps", type=int, default=300, help="30 fps에서 10초")
    parser.add_argument("--task", choices=("touch", "push"), default="touch")
    parser.add_argument("--out", type=Path, help=f"기본: outputs/{out} (push는 뒤에 _push)")
    parser.add_argument("--low-level", type=Path, default=None, help="저수준 자립 숙임 RL 가중치(.npz) 경로 (지정 시 BALANCE_GAIN 제거)")
    parser.set_defaults(out_name=out)


def out_dir(args):
    """결과 폴더. push 결과가 touch 결과를 덮어쓰지 않게 기본 이름을 나눈다."""
    suffix = "_push" if args.task == "push" else ""
    return (args.out or WS / "outputs" / (args.out_name + suffix)).resolve()


def main():
    parser = argparse.ArgumentParser(description="K1 SmolVLA MuJoCo 폐루프 평가 / 추론 서버")
    parser.add_argument("--checkpoint", type=Path, required=True, help="pretrained_model 폴더")
    parser.add_argument("--action-steps", type=int, help="기본: 체크포인트의 n_action_steps")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--serve", action="store_true", help="추론 서버로 실행 (Isaac 평가용)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    eval_args(parser, "eval_mujoco")
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1:
        parser.error("--episodes와 --max-steps는 1 이상이어야 합니다")
    policy = LeRobotPolicy(args.checkpoint, args.device, args.action_steps)
    print(f"체크포인트 로드 완료: {policy.path} (n_action_steps={policy.action_steps}, {args.device})", flush=True)
    if args.serve:
        with make_server(policy, policy.path, args.host, args.port) as server:
            print(f"추론 서버 시작: http://{args.host}:{args.port} (종료: Ctrl+C)", flush=True)
            with contextlib.suppress(KeyboardInterrupt):
                server.serve_forever()
        return
    evaluate(K1VLAEnv(args.task, low_level=args.low_level), policy, args.episodes, args.seed, args.max_steps, out_dir(args),
             f"MuJoCo {args.task}" + (" (RL 저수준)" if args.low_level else ""), task_mode=args.task)


if __name__ == "__main__":
    main()
