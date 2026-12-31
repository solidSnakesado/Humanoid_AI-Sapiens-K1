#!/usr/bin/python3
"""실물 K1 읽기 전용 VLA 드라이런 (Stage 1A, python3.12 + ROS 2 Jazzy). 모터 명령 발행 경로 없음.
점검: source /opt/ros/jazzy/setup.bash && /usr/bin/python3 src/real_k1_dryrun.py --observe-only"""

import argparse, base64, http.client, io, json, os, sys, threading, time, urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CompressedImage, Imu, JointState
except ImportError as error:
    sys.exit(f"ROS 2 를 불러올 수 없습니다. 'source /opt/ros/jazzy/setup.bash' 후 /usr/bin/python3 로 실행하세요: {error}")

WS = Path(__file__).resolve().parents[1]
ROBOT_IP, ZENOH_PORT = "192.168.10.80", 7447  # 출처: k1_intel_realsense_d436.md 1장 로봇 IP, 4장 라우터 포트
SERVER = "http://127.0.0.1:8765"  # 출처: eval_mujoco.py --serve 의 기본 host·port
CAM_W, CAM_H = 640, 360  # 출처: k1_vla_env.py (D436 1280x720의 1/2)
PUSH_TEXT = {"red": "빨간 블록을 초록 구역으로 밀어", "blue": "파란 블록을 초록 구역으로 밀어"}  # 출처: k1_vla_env.py
STALE_S = 0.5  # [s] 출처: k1_real_vla_bridge_design.md 1장 (0.5 s HOLD_LATCH·패킷 폐기)
HTTP_TIMEOUT_S = 120.0  # [s] 출처: eval_isaac.py TIMEOUT_S (첫 추론 준비 시간 포함)
QOS_DEPTH = 5  # 출처: 작업 지시·ros_state_tap.py (BEST_EFFORT KEEP_LAST 5)
IMAGE_TOPIC = "/camera/camera/color/image_raw/compressed"  # 출처: k1_intel_realsense_d436.md 3장
JOINT_TOPIC = "/joint_states"  # 출처: k1_real_vla_bridge_design.md 1장
IMU_TOPIC = "/imu_sensor_broadcaster/imu"  # 출처: 작업 지시 (선택 토픽, 실물 미확인)
JOINT_YAML = WS.parent / "k1_real_ws/src/k1_teleop_real/config/upper_body_joints.yaml"  # 출처: upper_body_joints.yaml
URDF_REL = "ai_sapiens_description/urdf/k1_rev3/k1.urdf"  # 출처: k1_vla_env.py URDF (k1.urdf rev3)
HTTP_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError)  # 서버 통신·응답 형식 오류

class ReadOnlyNode(Node):
    """발행자 생성을 원천 차단한 노드. rclpy 가 항상 만드는 /parameter_events 만 허용한다."""

    def __init__(self, name="k1_vla_dryrun"):
        super().__init__(name, enable_rosout=False, start_parameter_services=False)

    def create_publisher(self, msg_type, topic, *args, **kwargs):
        if topic != "/parameter_events":
            raise RuntimeError(f"읽기 전용 드라이런: 발행자 생성 금지 ({topic})")
        return super().create_publisher(msg_type, topic, *args, **kwargs)

class Tap:
    """구독 전용. 콜백은 최신 메시지와 도착 시각만 보관한다 (디코딩은 주 스레드)."""

    def __init__(self, node):
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=QOS_DEPTH)
        self.latest, self.times = {}, {IMAGE_TOPIC: [], JOINT_TOPIC: [], IMU_TOPIC: []}  # 도착 시각(monotonic)
        self.new_frame = threading.Event()
        for msg_type, topic in ((CompressedImage, IMAGE_TOPIC), (JointState, JOINT_TOPIC), (Imu, IMU_TOPIC)):
            node.create_subscription(msg_type, topic, lambda msg, topic=topic: self.on_message(topic, msg), qos)

    def on_message(self, topic, msg):
        self.times[topic].append(time.monotonic())
        self.latest[topic] = (self.times[topic][-1], msg)
        if topic == IMAGE_TOPIC:
            self.new_frame.set()

    def fresh(self, topic, now):
        stamp, msg = self.latest.get(topic, (None, None))
        return msg if msg is not None and now - stamp <= STALE_S else None

    def hz(self, topic):
        t = self.times[topic]
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

def decode_image(data):
    """JPEG → (360, 640, 3) RGB uint8. 16:9 가 아니면 화면이 찌그러지므로 거부."""
    with Image.open(io.BytesIO(data)) as image:
        if image.width * CAM_H != image.height * CAM_W:
            raise ValueError(f"16:9 영상이 아닙니다: {image.width}x{image.height}")
        return np.asarray(image.convert("RGB").resize((CAM_W, CAM_H), Image.BOX), np.uint8)

def joint_order(path=JOINT_YAML):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return config["left"] + config["right"]

def map_joints(names, positions, order):
    """관절 이름으로만 추출 (인덱스 슬라이스 금지). 누락·NaN/Inf 는 ValueError."""
    by_name = dict(zip(names, positions))
    bad = [n for n in order if n not in by_name or not np.isfinite(by_name[n])]
    if bad:
        raise ValueError(f"관절 누락 또는 비유한 값: {bad}")
    return np.array([by_name[n] for n in order], float)

def bow_from_quat(x, y, z, w):
    """골반 IMU 쿼터니언 → 전방 기울기[rad]. k1_vla_env.py state()의 arctan2(R[0,2], R[2,2])와 같은 식."""
    norm = np.linalg.norm([x, y, z, w])
    if not (np.isfinite(norm) and norm > 0):
        return None
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return float(np.arctan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y)))

def load_limits(order):
    env = os.environ.get("K1_AI_SAPIENS_ROOT")  # 공식 k1.urdf 에서 상체 10관절 (lower, upper) 를 읽는다
    roots = [Path(env)] if env else [WS / "assets/ai_sapiens", WS.parent / "k1_teleop_ws/ai_sapiens"]
    urdf = next((r / URDF_REL for r in roots if (r / URDF_REL).is_file()), None)
    if urdf is None:
        sys.exit(f"k1.urdf 를 찾을 수 없습니다 (K1_AI_SAPIENS_ROOT 로 지정): {[str(r) for r in roots]}")
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    return tuple(np.array([float(limits[n].get(k)) for n in order]) for k in ("lower", "upper"))

def call(url, path, payload=None):
    """eval_mujoco.py --serve 의 HTTP 계약 (/health, /reset, /act). 로컬 요청은 프록시 미사용."""
    request = urllib.request.Request(url.rstrip("/") + path, None if payload is None else json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=HTTP_TIMEOUT_S) as response:
        return json.load(response)

def run(args, tap, order, limits, out):
    """새 영상마다 1스텝. 로그·스냅샷을 저장하고 한글 요약을 출력한다. 유효 스텝이 있으면 True."""
    count, latency, deltas, last = Counter(), [], [], None
    task = args.instruction or (PUSH_TEXT[args.color] if args.task == "push" else f"Touch the {args.color} block")
    out.mkdir(parents=True, exist_ok=True)
    log_path, first_png, last_png = out / "dryrun_log.jsonl", out / "d436_snapshot_first.png", out / "d436_snapshot_last.png"

    def warn(key, text):
        count[key] += 1
        if count[key] % 100 == 1:  # 출처: 로그 억제용 자체 설정 (같은 경고는 100회에 한 번 출력)
            print(f"[경고 {count[key]}회] {text}", flush=True)

    end = time.monotonic() + args.duration
    with open(log_path, "w", encoding="utf-8", buffering=1) as log:  # 줄 단위 저장 (중단돼도 기록 보존)
        try:
            while (now := time.monotonic()) < end:
                if not tap.new_frame.wait(min(0.1, end - now)):  # 출처: 자체 설정, 종료 시각 확인 주기 0.1 s
                    continue
                tap.new_frame.clear()
                start = time.monotonic()
                try:
                    image = decode_image(bytes(tap.latest[IMAGE_TOPIC][1].data))
                except (OSError, ValueError) as error:
                    warn("decode", f"영상 디코딩 실패: {error}")
                    continue
                if last is None:
                    Image.fromarray(image).save(first_png)
                last = image
                joints = tap.fresh(JOINT_TOPIC, start)  # 미수신·끊김이면 전 관절 누락으로 거부
                try:
                    meas = map_joints(*((joints.name, joints.position) if joints else ((), ())), order)
                except ValueError as error:
                    warn("joint", f"{error}: 추론 건너뜀")
                    continue
                imu, bow = tap.fresh(IMU_TOPIC, start), None
                if imu and imu.orientation_covariance[0] != -1:  # -1 = 자세 정보 없음 (sensor_msgs/Imu 규약)
                    bow = bow_from_quat(*(getattr(imu.orientation, axis) for axis in "xyzw"))
                record = {"t": time.time(), "bow_rad": bow or 0.0, "bow_src": "zero" if bow is None else "imu",
                          "meas": meas.tolist(), "decode_ms": (time.monotonic() - start) * 1e3}
                if not args.observe_only:
                    sent = time.monotonic()
                    try:
                        reply = call(args.server, "/act", {
                            "image_b64": base64.b64encode(image.tobytes()).decode(), "shape": list(image.shape),
                            "state": [record["bow_rad"], *record["meas"]], "task": task})
                        action = np.asarray(reply["action"], float)
                        if action.shape != (len(order) + 1,):  # bow + 10관절 (k1_vla_env.py STATE_NAMES)
                            raise ValueError(f"행동 차원이 {len(order) + 1}이 아닙니다: {action.shape}")
                    except HTTP_ERRORS as error:
                        warn("server", f"추론 요청 실패: {error}")
                        continue
                    latency.append((time.monotonic() - sent) * 1e3)
                    finite = bool(np.isfinite(action).all())
                    outside = [n for n, a, lo, hi in zip(order, action[1:], *limits) if not lo <= a <= hi]
                    delta = float(np.abs(action[1:] - meas).max()) if finite else None
                    deltas += [delta] if finite else []
                    if not finite:
                        warn("nonfinite", "예측 행동에 NaN/Inf")
                    elif outside:
                        warn("outside", f"URDF 범위 초과: {outside}")
                    record.update(action=[float(a) if np.isfinite(a) else None for a in action], task=task,
                                  latency_ms=latency[-1], max_delta_rad=delta, finite=finite, outside=outside)
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                count["step"] += 1
                count[record["bow_src"]] += 1
        except KeyboardInterrupt:
            print("\nCtrl+C: 종료합니다.", flush=True)

    print("\n=== K1 읽기 전용 드라이런 요약 ===")
    print(f"수신 프레임: {len(tap.times[IMAGE_TOPIC])} (카메라 {tap.hz(IMAGE_TOPIC):.1f} Hz, 관절 {tap.hz(JOINT_TOPIC):.1f} Hz)")
    print(f"처리 스텝: {count['step']} (bow: IMU {count['imu']}, zero {count['zero']})")
    print(f"건너뜀: 디코딩 실패 {count['decode']}, 관절 {count['joint']}, 서버 오류 {count['server']}")
    if args.observe_only:
        print("관측 전용(--observe-only): 추론·행동 검사 없음")
    else:
        stat = f"{np.median(latency):.1f} / {np.percentile(latency, 95):.1f}" if latency else "- / -"
        print(f"추론 지연 중앙값/p95: {stat} ms")
        print(f"최대 |pred-meas|: {f'{max(deltas):.4f}' if deltas else '-'} rad")
        print(f"URDF 범위 초과 {count['outside']}건, 비유한 {count['nonfinite']}건")
    if last is None:
        print("영상 수신 없음: 스냅샷 미저장 (폴더의 PNG 가 있다면 이전 실행 결과입니다)")
    else:
        Image.fromarray(last).save(last_png)
    print("저장: " + ", ".join(map(str, [log_path] if last is None else [log_path, first_png, last_png])))
    return count["step"] > 0

def main(argv=None):
    parser = argparse.ArgumentParser(description="실물 K1 읽기 전용 VLA 드라이런 (모터 명령 발행 없음)", add_help=False)
    add = parser.add_argument
    add("-h", "--help", action="help", help="도움말을 보여주고 종료")
    add("--robot-ip", default=ROBOT_IP, help="K1 Zenoh 라우터 IP (기본: %(default)s)")
    add("--zenoh-port", type=int, default=ZENOH_PORT, help="Zenoh 포트 (기본: %(default)s)")
    add("--server", default=SERVER, help="eval_mujoco.py --serve 주소 (기본: %(default)s)")
    add("--observe-only", action="store_true", help="추론 서버 없이 영상·관절 수신만 점검")
    add("--instruction", help="정책에 줄 문장 (지정하면 --task·--color 무시)")
    add("--task", choices=("touch", "push"), default="push", help="과제 (기본: %(default)s)")
    add("--color", choices=("red", "blue"), default="red", help="블록 색 (기본: %(default)s)")
    add("--duration", type=float, default=20.0, help="실행 시간 초 (기본: %(default)s)")  # [s] 출처: 작업 지시
    add("--out", type=Path, default=WS / "outputs/real_dryrun", help="저장 폴더 (다시 실행하면 덮어씀)")
    args = parser.parse_args(argv)
    if not args.duration > 0:
        parser.error("--duration 은 0보다 커야 합니다")

    order = joint_order()
    limits = load_limits(order)
    if not args.observe_only:
        try:
            print(f"추론 서버 확인: {call(args.server, '/health')['checkpoint']}", flush=True)
            call(args.server, "/reset", {})
        except HTTP_ERRORS as error:
            sys.exit(f"추론 서버에 연결할 수 없습니다 ({args.server}): {error}")

    os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"  # 출처: k1_intel_realsense_d436.md 4장
    os.environ["ZENOH_CONFIG_OVERRIDE"] = f'mode="client";connect/endpoints=["tcp/{args.robot_ip}:{args.zenoh_port}"]'
    print(f"K1 연결 중 (구독 전용): tcp/{args.robot_ip}:{args.zenoh_port}", flush=True)
    try:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C 는 KeyboardInterrupt 로 받아 요약 저장
    except Exception as error:
        sys.exit(f"ROS 2 초기화 실패 (로봇 전원·IP·포트 확인): {error}")
    node = ReadOnlyNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    tap = Tap(node)
    thread.start()
    try:
        return 0 if run(args, tap, order, limits, args.out.resolve()) else 1
    finally:
        executor.shutdown()
        thread.join(timeout=3.0)  # [s] 출처: ros_state_tap.py safe_ros_shutdown
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    sys.exit(main())
