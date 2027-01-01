"""K1 실물 상체 단독 자립 숙임 안전 실행기: 0° → 목표각 → 유지 → 0° 균형 유지. Jetson ai_sapiens 컨테이너 /tmp/k1_bow_exec에서 이 파일만으로 돈다.
  번들    : python3 src/real_k1_bow.py --pack /tmp/k1_bow_exec.tar.gz   |  CPU 점검: python3 src/real_k1_bow.py --self-check
  드라이런: python3 real_k1_bow.py   (기본값, 명령 발행 0)
  실기    : python3 real_k1_bow.py --arm-interlock && K1_BOW_REAL_ARM=I_CONFIRM_SLING_AND_ESTOP_READY python3 real_k1_bow.py --mode real --confirm-sling-estop
  자율    : 위 명령에 --auto-desk 를 더하면 D436 깊이로 테이블을 찾아 숙인 채 유지하고(desk_gaze.py), --push red|blue 면 큐브를 초록 구역으로 민다(desk_push.py)
감독    : k1_bow_supervisor.py가 조종기 트리거로 sim2real을 멈추고 이 run()을 이어받는다  |  음성: 제어 PC의 k1_voice_cmd.py가 보낸 /k1_bow/voice_cmd 를 HOLD_STAND·HOLD_DESK에서 터미널 입력과 똑같이 처리한다
시작·종료 때는 슬링/손으로 지지한다. 정지 ReadyPose(발목 kp 40 N·m/rad × 2)만으로는 자립하지 못한다 (MuJoCo 0.9 s 낙상).
"""
import argparse, json, math, os, secrets, select, signal, subprocess, sys, tarfile, tempfile, threading, time
import numpy as np, yaml, xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as NS
import desk_gaze as D
import desk_push as P
HERE = Path(__file__).resolve().parent
WS, INTERLOCK = HERE.parent, HERE / ".real_bow_interlock"  # WS는 개발 PC의 k1_vla_ws (Jetson에서는 쓰지 않는다)
CMD_TOPIC = "/joint_group_impedance_controller/commands"  # real_interlock.py COMMAND_TOPIC
JS_TOPIC, IMU_TOPIC, RC_TOPIC = "/joint_states", "/imu_sensor_broadcaster/imu", "/ai_sapiens_rc/status"  # 공식 sim2real launch 기본값, ros_state_tap.py
FILES = {"urdf": ("ai_sapiens_description", "urdf/k1_rev3/k1.urdf"), "k1_config": ("ai_sapiens_sim2real", "config/k1_config.yaml"), "safety_config": ("ai_sapiens_safety_controller", "config/k1_rev3.yaml")}
STEP_DT, HISTORY_LEN, LOWER_LEN, JOINTS = 0.02, 5, 13, 23  # [s] 50 Hz, 관측 프레임, 다리 12+허리, 전체 관절. 정책 규약은 bow_rl.py와 같은 값 (--self-check 2번이 일치 검증)
ACTION_SCALE, RAW_CLIP, ANG_VEL_SCALE, JOINT_VEL_SCALE = 0.25, 5.0, 0.2, 0.05  # 공식 sim2real.yaml
SIZES = (HISTORY_LEN * 77, 256, 128, 128, LOWER_LEN)  # bow_rl.py OBS_DIM, HIDDEN
G, FEET = 9.81, ("left_ankle_roll_link", "right_ankle_roll_link")  # [m/s^2] k1_isaac_env.py
SHOULDER_RANGE, ELBOW_MAX = {"pitch": (-3.0, 0.6), "roll": (0.0, 1.5), "yaw": (-1.8, 0.35)}, 1.45  # [rad] k1_vla_env.py
DT, SOFT_LIMIT, ANKLE_SAFE_RATIO = 0.01, 0.9, 0.8  # safety_levels.yaml control_rate_hz 100·soft_limit_factor, k1_values.yaml 모터 안전율 80%
DAMPING_KD, DAMP_COUNT, FLUSH_S, REPUBLISH_S = 3.0, 10, 0.2, 0.1  # k1_config.yaml damping, ros_command_publisher.py, bridge_app.py EXIT_FLUSH_S
RC_DAMP_S, RC_LINK_S, SENSOR_DAMP_S, OVERRUN_S = 0.3, 0.5, 0.2, 3 * DT  # safety_levels.yaml rc.damp_s, rc_link_debounce_s, tracking_hold_s, loop_overrun_factor
CH7_DAMPING, CH7_READY, CH7_TOL = 1000, 1500, 50  # [us] radiomaster_pocket.yaml SC 스위치, safety_levels.yaml tolerance
CH7_WORK = 2000  # [us] radiomaster_pocket.yaml CH7=2000 Velocity/Mimic 영역
START_Q_VEL = 0.55  # [rad] walk_natural/params/sim2real.yaml 무릎 기본 0.63 vs ready 0.36 차 0.27 rad + 균형 여유, MuJoCo 0~150 ms 인계 실측 |q-ready|max=0.39 rad
FAST_WATCH_S, FAST_PUB_WAIT_S = 0.01, 0.5  # [s] Velocity 인계 시 명령 발행자 0 확인 10 ms×3회=30 ms, 최대 대기 0.5 s (자립 낙상 한계 200 ms는 발행자가 이미 0일 때의 30 ms로 지킨다)
WATCH_S, PRECHECK_N, FRESH_S, WAIT_S = 0.5, 3, 0.1, 15.0  # real_interlock.py 발행자 감시·표본 수, 작업 지시 Stage 3-A 신선도, bridge_app.py 첫 수신 대기
TILT_MAX, TILT_MARGIN, TILT_MIN, SIDE_MAX = (math.radians(d) for d in (72, 20, 25, 18))  # 작업 지시 Stage 3-A 동적 기울기 가드
START_BOW, START_SIDE, START_Q = math.radians(15), 0.20, 0.35  # 작업 지시 Stage 3-A 직립 시작 자세 [rad, 중력 y성분, rad]
TTL_S, ARM_ENV, ARM_VALUE = 600.0, "K1_BOW_REAL_ARM", "I_CONFIRM_SLING_AND_ESTOP_READY"  # real_interlock.py 10분 유효
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGTSTP)  # bridge_app.py: Damping 없이 죽거나 멈추지 않게
BLEND_S = 0.2  # [s] 측정각 → RL 목표 무충격 인계 (코디네이터 확정 2026-12-31: 2.0 s 정적 보간은 MuJoCo 낙상)
STAGE_S = {"HANDOVER": 2.0, "BOW_UP": 1.0}  # [s] 숙이기 전 RL 직립 안정화 (04_bow_look.py HOLD), 복귀 후 안정화 (gen_demos.py MOVE_S)
NEXT = {"HANDOVER": "BOW_DOWN", "BOW_DOWN": "HOLD_BOW", "HOLD_BOW": "BOW_UP", "BOW_UP": "HOLD_STAND", "HOLD_STAND": "HOLD_STAND"}
LIMITS = {"bow_deg": (0.0, D.BOW_MAX_DEG), "max_bow_deg": (0.0, D.BOW_MAX_DEG), "down_rate": (0.0, 0.9), "up_rate": (0.0, 0.5), "hold_s": (0.0, 15.0)}  # bow_rl.py PLAY_BOWS 58°, 04_bow_look.py DOWN·UP, 작업 지시
LOG_MAX_BYTES = 200 * 2**20  # 08_k1_jetson_bridge.py --max-log-mb
S6_HINT = "docker exec ai_sapiens /command/s6-svc -d /run/service/ai_sapiens_sim2real"
VOICE_TOPIC = "/k1_bow/voice_cmd"  # 작업 지시 Stage 3-D, k1_voice_cmd.py 발행 토픽과 같은 값
VOICE_FRESH_S = 1.5  # [s] 작업 지시 Stage 3-D: 수신 후 이보다 늦게 처리되는 음성 명령은 폐기
VOICE_CMDS = frozenset(("scan", "push red", "push blue", "red", "blue", "0", "stand", "auto"))  # 작업 지시 Stage 3-D: 터미널 입력 중 음성 허용 목록 (숙임각 숫자는 0만)
def find_official(key, override=None):
    pkg, rel = FILES[key]; paths = [Path(p) / "share" / pkg / rel for p in (f"/root/ros2_ws/install/{pkg}", *os.environ.get("AMENT_PREFIX_PATH", "").split(":")) if p]
    paths += [root / sub / pkg / rel for root in (Path.home() / "k1_teleop_ws/ai_sapiens", WS / "assets/ai_sapiens") for sub in ("", "ai_sapiens_controllers")]
    found = next((p for p in ([Path(override)] if override else paths) if os.path.isfile(p)), None)  # /root 권한 없음도 "없음"으로 처리
    if found is None: raise SystemExit(f"[거부] 공식 설정 파일 없음: {override or f'{pkg}/{rel}'} (--{key.replace('_', '-')} 로 지정하세요)")
    return found
def check_names(a, label_a, b, label_b):
    if len(a) != JOINTS or len(set(a)) != JOINTS or set(a) != set(b): raise SystemExit(f"[거부] 관절 이름 불일치: {label_a}({len(a)}) != {label_b}({len(b)}): {sorted(set(a) ^ set(b))}")
def remap(values, src, dst):  # src 이름 순서의 값을 dst 이름 순서로 바꾼다 (인덱스 슬라이스를 쓰지 않는다).
    table = dict(zip(src, values)); return np.array([table[n] for n in dst], float)
def rot(axis, angle):
    x, y, z = axis; k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
class Kin:  # k1_isaac_env.K1Kinematics에서 실기에 필요한 부분 (공식 URDF·yaml만 사용, 식 동일).
    def __init__(self, urdf, k1_config, safety_config):
        cfg, root, vec = yaml.safe_load(Path(k1_config).read_text()), ET.parse(urdf).getroot(), lambda text: np.array(text.split(), float); self.names, ready = cfg["robot_joint_order"], cfg["state_behaviors"]["ready_pose"]
        self.ready, self.kp, self.kd = (np.array([v for row in ready[k]["values"] for v in row], float) for k in ("target_position", "stiffness", "damping"))
        inertials = {link.get("name"): link.find("inertial") for link in root.findall("link")}
        self.body = {n: (0.0, np.zeros(3)) if i is None else (float(i.find("mass").get("value")), vec(i.find("origin").get("xyz"))) for n, i in inertials.items()}
        self.joints, limits, pending = [], {}, root.findall("joint"); (self.root,) = set(self.body) - {j.find("child").get("link") for j in pending}; placed = {self.root}
        while pending:  # 부모가 먼저 오도록 정렬
            for j in [j for j in pending if j.find("parent").get("link") in placed]:
                name, parent, child, moving = j.get("name"), j.find("parent").get("link"), j.find("child").get("link"), j.get("type") != "fixed"; r = vec(j.find("origin").get("rpy", "0 0 0"))
                self.joints.append((name, parent, child, vec(j.find("origin").get("xyz")), rot((0, 0, 1), r[2]) @ rot((0, 1, 0), r[1]) @ rot((1, 0, 0), r[0]),
                                    vec(j.find("axis").get("xyz")) if moving else None))
                limits.update({name: j.find("limit")} if moving else {}); placed.add(child), pending.remove(j)
        check_names(self.names, "k1_config robot_joint_order", limits, "k1.urdf 가동 관절"); self.vmax, self.lo, self.hi = (np.array([float(limits[n].get(k)) for n in self.names]) for k in ("velocity", "lower", "upper"))
        self.soft_lo, self.soft_hi, at = SOFT_LIMIT * self.lo, SOFT_LIMIT * self.hi, {n: i for i, n in enumerate(self.names)}
        self.arm = np.array([i for n, i in at.items() if any(k in n for k in ("shoulder", "elbow", "wrist"))]); self.ankle, self.hip = ([at[f"{s}_{j}_pitch_joint"] for s in ("left", "right")] for j in ("ankle", "hip"))
        if list(self.arm) != list(range(LOWER_LEN, JOINTS)) or (self.lo > 0).any() or (self.hi < 0).any() or (self.ready < self.soft_lo).any() or (self.ready > self.soft_hi).any():
            raise SystemExit("[거부] 관절 순서(다리 12·허리·팔 10), URDF 가동범위 또는 ready_pose가 학습 때와 다릅니다")
        for side, sign in (("left", 1), ("right", -1)):  # 팔 명령 범위 (k1_vla_env.py)
            for part, (a, b) in SHOULDER_RANGE.items():
                i = at[f"{side}_shoulder_{part}_joint"]; self.lo[i], self.hi[i] = sorted((a, b) if part == "pitch" else (sign * a, sign * b))
            self.hi[at[f"{side}_elbow_joint"]] = ELBOW_MAX
        s = yaml.safe_load(Path(safety_config).read_text())["/**"]["safety_controller"]["ros__parameters"]; self.yield_nm = np.minimum(np.array(s["yield_limits_nm"]) * s["safety_factor"], s["max_torque_nm"])
        self.first_bin, self.bin_width, self.mass = s["first_bin_deg"], s["bin_width_deg"], sum(m for m, _ in self.body.values())
    def fk(self, q, base):  # 순기구학과 링크별 (아래쪽 질량, 질량×CoM).
        angle, frames, axes = dict(zip(self.names, q)), {self.root: (base, np.zeros(3))}, {}
        for name, parent, child, xyz, rpy, axis in self.joints:
            r, p = frames[parent]; p, r = p + r @ xyz, r @ rpy
            if axis is not None: axes[name] = (child, p, r @ axis); r = r @ rot(axis, angle[name])
            frames[child] = (r, p)
        sub = {n: (self.body[n][0], self.body[n][0] * (p + r @ self.body[n][1])) for n, (r, p) in frames.items()}
        for _, parent, child, *_ in reversed(self.joints): sub[parent] = (sub[parent][0] + sub[child][0], sub[parent][1] + sub[child][1])
        return frames, axes, sub
    def gravity_moment(self, name, axes, sub):  # 관절 아래쪽 전체 질량의 중력 모멘트, 관절 기준점, 축.
        child, anchor, axis = axes[name]; return np.cross(sub[child][1] / sub[child][0] - anchor, [0, 0, -sub[child][0] * G]), anchor, axis
    def command_v1(self, bow_cmd, bow_meas, arms):  # v1: ready에서 hip_pitch -= bow_cmd, 팔은 측정 bow의 중력 토크 / kp 보상 (bow_rl.py _command_v1).
        (cmd := self.ready.copy())[self.arm] = arms; _, axes, sub = self.fk(cmd, rot((0, 1, 0), bow_meas)); cmd[self.hip] -= bow_cmd
        for i in self.arm: moment, _, axis = self.gravity_moment(self.names[i], axes, sub); cmd[i] -= moment @ axis / self.kp[i]
        return cmd
    def pose(self, bow, arms, ank):
        (q := self.ready.copy())[self.arm] = arms; q[self.ankle] += ank; q[self.hip] -= bow + ank; frames, axes, sub = self.fk(q, rot((0, 1, 0), bow))
        return sub[self.root][1][0] / sub[self.root][0] - np.mean([frames[f][1][0] for f in FEET]), q, frames, axes, sub
    def command_v2(self, bow, arms):  # v2: 힙 힌지 균형 자세(할선법) + 정적 중력 보상 (K1Kinematics.target_pose·command).
        a0, a1, f0, result = 0.0, 0.05, self.pose(bow, arms, 0.0)[0], self.pose(bow, arms, 0.05)
        for _ in range(20):
            if abs(f1 := result[0]) < 1e-6 or f1 == f0: break
            a0, a1, f0 = a1, a1 - f1 * (a1 - a0) / (f1 - f0), f1; result = self.pose(bow, arms, a1)
        _, q, frames, axes, sub = result; com, (yl, yr), tau = sub[self.root][1] / sub[self.root][0], (frames[f][1][1] for f in FEET), np.zeros(JOINTS); left = (com[1] - yr) / (yl - yr)  # 좌우 정역학 하중 분배
        for i, name in enumerate(self.names):
            moment, anchor, axis = self.gravity_moment(name, axes, sub)
            if i < LOWER_LEN - 1:  # 다리: CoM 아래 지면반력 모멘트
                foot, share = (FEET[0], left) if name.startswith("left") else (FEET[1], 1 - left); moment += np.cross(np.array([com[0], frames[foot][1][1], frames[foot][1][2]]) - anchor, [0, 0, self.mass * G * share])
            tau[i] = -moment @ axis
        return q + tau / self.kp
class Controller:  # bow_rl.BowRLController의 단독 사본: 50 Hz 추론, 사이에는 목표 유지. sim2real_bow.yaml로 v1/v2를 판별한다.
    def __init__(self, npz_path, kin):
        self.kin, self.layers = kin, []
        with np.load(npz_path) as data:
            for i, n_in, n_out in zip((0, 2, 4, 6), SIZES, SIZES[1:]):
                w, b = data[f"w{i}"], data[f"b{i}"]
                if w.shape != (n_out, n_in) or b.shape != (n_out,) or not (np.isfinite(w).all() and np.isfinite(b).all()): raise ValueError(f"가중치 형식 오류: {npz_path} 층 {i}")
                self.layers.append((w, b))
        info = yaml.safe_load(Path(npz_path).with_name("sim2real_bow.yaml").read_text(encoding="utf-8")); base = str(info["action_base"])
        if "K1Kinematics" not in base and "hip_pitch -= bow_cmd" not in base: raise ValueError(f"알 수 없는 action_base: {base!r}")  # yaml이 없어도 거부: v1을 v2로 돌리면 오류 없이 넘어진다
        if info["joint_names"] != kin.names or not np.allclose([info["default_position"], info["stiffness"], info["damping"]], [kin.ready, kin.kp, kin.kd]):
            raise ValueError("학습 때와 k1_config.yaml의 관절 순서·ready_pose·게인이 다릅니다")
        self.use_hinge = "K1Kinematics" in base; self.reset()
    def reset(self): self.history, self.target, self.since, self.last_action = None, None, STEP_DT, np.zeros(LOWER_LEN)
    def step_substep(self, dt, gyro, grav, bow_cmd, arm_cmd, q, qd):
        if self.since >= STEP_DT - 1e-9: self.since -= STEP_DT; self._infer(gyro, grav, bow_cmd, arm_cmd, q, qd)
        self.since += dt; return self.target.copy()
    def _infer(self, gyro, grav, bow_cmd, arm_cmd, q, qd):
        kin, bow = self.kin, bow_of(grav); x = np.concatenate([gyro * ANG_VEL_SCALE, grav, [bow_cmd, bow - bow_cmd], arm_cmd - kin.ready[kin.arm], q - kin.ready, qd * JOINT_VEL_SCALE, self.last_action])
        self.history = np.tile(x, (HISTORY_LEN, 1)) if self.history is None else np.vstack([self.history[1:], x]); x = self.history.reshape(-1)
        for i, (w, b) in enumerate(self.layers): x = x @ w.T + b; x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1) if i < 3 else x  # ELU
        self.last_action, arms = np.clip(x, -RAW_CLIP, RAW_CLIP), np.clip(arm_cmd, kin.lo[kin.arm], kin.hi[kin.arm]); self.target = kin.command_v2(bow_cmd, arms) if self.use_hinge else kin.command_v1(bow_cmd, bow, arms)
        self.target[:LOWER_LEN] = np.clip(self.target[:LOWER_LEN] + ACTION_SCALE * self.last_action, kin.lo[:LOWER_LEN], kin.hi[:LOWER_LEN])
bow_of = lambda grav: float(np.arctan2(grav[0], -grav[2]))  # 골반 좌표계 중력 → 전방 숙임각 [rad]
say = D.say
tilt_of = lambda grav: math.acos(min(1.0, max(-1.0, -grav[2])))
def gravity_of(w, x, y, z):  # orientation.conjugate() * [0, 0, -1] (imu_sensor_handle.cpp, shared_control_data.hpp). 월드 yaw와 무관하다.
    w, x, y, z = np.array([w, x, y, z], float) / math.hypot(w, x, y, z); return np.array([2.0 * (w * y - x * z), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y))], float)
ch7_damping = lambda rc: rc.ch7 is not None and abs(rc.ch7 - CH7_DAMPING) <= CH7_TOL
def rc_emergency(rc):
    bad = ((not rc.valid, "RC 상태 무효"), (rc.estop, "E-Stop 활성"), (not rc.released, "E-Stop 미해제"), (ch7_damping(rc), "CH7 Damping")); return ", ".join(why for on, why in bad if on) or None
class Sensors:  # 최신값과 도착 시각 보관. 무효 메시지는 버려서 수신 두절로 처리하고, RC 비상은 뒤이은 정상 메시지가 덮지 못하게 붙잡는다.
    def __init__(self, order, clock): self.order, self.clock, self.js, self.imu, self.rc, self.sticky, self.link_bad, self.cam, self.voice = order, clock, None, None, None, None, None, None, None  # cam: D436 프로세스 연결(D.DeskLink), voice: 아직 처리 안 한 음성 (시각, 명령)
    def on_js(self, m):
        if len(m.name) == len(m.position) == len(m.velocity) and set(self.order) <= set(m.name):
            q, qd = remap(m.position, m.name, self.order), remap(m.velocity, m.name, self.order)
            if np.isfinite(q).all() and np.isfinite(qd).all(): self.js = (self.clock(), q, qd)
    def on_imu(self, m):
        quat, gyro = (m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z), (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)
        valid = m.orientation_covariance[0] != -1.0 and m.angular_velocity_covariance[0] != -1.0  # -1 = 데이터 없음 (sensor_msgs/Imu)
        if valid and all(map(math.isfinite, quat + gyro)) and math.hypot(*quat) > 1e-6: self.imu = (self.clock(), np.array(gyro, float), gravity_of(*quat))
    def on_voice(self, m):
        if (text := m.data.strip()) in VOICE_CMDS: self.voice = (self.clock(), text)
    def on_rc(self, m):
        ch = {int(c.rc_channel): int(c.rc_us) for c in m.channels if c.valid}; ch7 = ch.get(7)
        rc = NS(ch=ch, valid=m.status_data_valid, estop=m.estop_active, released=m.estop_released, link=m.rc_link_ok and m.is_control_input_safe and ch7 is not None, ch7=ch7)
        self.rc = (self.clock(), rc); self.sticky, self.link_bad = self.sticky or rc_emergency(rc), None if rc.link else self.link_bad or self.rc[0]
def arm_interlock():
    INTERLOCK.unlink(missing_ok=True)
    with os.fdopen(os.open(INTERLOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f: json.dump({"created": time.time(), "uid": os.getuid(), "nonce": secrets.token_hex(8)}, f)
def static_fails(args):  # 인터락 1: ROS 접속 전 검사. 무장 파일은 결과와 관계없이 즉시 소모한다 (재시도 = 재무장).
    fails = [] if args.confirm_sling_estop else ["[1] --confirm-sling-estop 플래그 없음 (슬링 체결·E-Stop 대기 확인)"]
    if os.environ.get(ARM_ENV) != ARM_VALUE: fails.append(f"[1] 환경변수 {ARM_ENV}={ARM_VALUE} 없음")
    try:
        st = os.lstat(INTERLOCK); body = json.loads(INTERLOCK.read_text()) if st.st_mode == 0o100600 and st.st_uid == os.getuid() else {}  # 일반 파일 + 0600
        if body.get("uid") != os.getuid() or not -5.0 <= time.time() - float(body["created"]) <= TTL_S:  # 5 s: real_interlock.py 시계 여유
            fails.append("[1] 무장 파일 만료(10분) 또는 소유자·권한·시각 이상")
    except (OSError, ValueError, KeyError, TypeError, AttributeError): fails.append("[1] 무장 파일 없음 또는 손상: --arm-interlock 을 먼저 실행하세요")
    INTERLOCK.unlink(missing_ok=True); return fails
def runtime_fails(io, kin, auto_desk=False, from_velocity=False):  # 인터락 3~6: 구독 연결 뒤, 발행자 생성 전 검사 (2번 범위 검사는 parse_args).
    if from_velocity:  # 로봇이 혼자 서 있으므로 0이 연속 PRECHECK_N회면 바로 통과한다
        counts, end = [], io.now() + FAST_PUB_WAIT_S
        while (len(counts) < PRECHECK_N or any(counts[-PRECHECK_N:])) and io.now() < end: io.sleep(FAST_WATCH_S); counts.append(io.pubs())
        counts = counts[-PRECHECK_N:]
    else: counts = [(io.sleep(WATCH_S if i else 0.0), io.pubs())[1] for i in range(PRECHECK_N)]
    fails = [f"[3] 명령 발행자 수 {counts} (모두 0이어야 함) → {S6_HINT}"] if any(counts) else []; s, now = io.sensors, io.now()
    if io.joint_source != "param": fails.append("[4] 컨트롤러 joints 파라미터 조회 실패 (실기는 설정 파일로 대체할 수 없음)")
    if auto_desk and (s.cam is None or s.cam.stamp is None or now - s.cam.stamp > D.FRESH_DEPTH_S): fails.append(f"[7] D436 깊이 수신 없음 (최근 {D.FRESH_DEPTH_S} s): {D.DEPTH_TOPIC}")
    if old := [topic for topic, x in ((JS_TOPIC, s.js), (IMU_TOPIC, s.imu), (RC_TOPIC, s.rc)) if x is None or now - x[0] > FRESH_S]: return fails + [f"[4] 최근 {FRESH_S} s 수신 없음 또는 형식·관절 이름 이상: {old}"]
    rc, off, grav = s.rc[1], np.abs(s.js[1] - kin.ready), s.imu[2]
    if s.sticky or not rc.link: fails.append(f"[5] RC 비정상: {s.sticky or '링크 불량 또는 입력 불안전'}")
    if rc.ch7 is None or all(abs(rc.ch7 - us) > CH7_TOL for us in ((CH7_READY, CH7_WORK) if from_velocity else (CH7_READY,))): fails.append(f"[5] CH7(SC)={rc.ch7}: ReadyPose({CH7_READY}±{CH7_TOL}){f'·Velocity({CH7_WORK})' if from_velocity else ''} 위치가 아님")
    if abs(bow_of(grav)) > START_BOW or abs(grav[1]) > START_SIDE or off.max() > (START_Q_VEL if from_velocity else START_Q):
        fails.append(f"[6] 직립 ReadyPose 아님: bow {math.degrees(bow_of(grav)):.1f}°, 측면 {grav[1]:.2f}, 관절 최대차 {off.max():.2f} rad ({kin.names[off.argmax()]})")
    return fails
def refuse(fails):
    if fails: raise SystemExit("[실기 인터락 거부] 명령 발행자를 만들지 않고 종료합니다:\n  - " + "\n  - ".join(fails))
def guard(kin, target, prev, q, qd):  # 소프트 한계 → 속도 제한 → 발목 pitch 예상 PD 토크를 항복의 80% 이내로 (토크 보호가 최우선).
    pos = prev + np.clip(np.clip(target, kin.soft_lo, kin.soft_hi) - prev, -kin.vmax * DT, kin.vmax * DT)
    for i in kin.ankle:
        limit = ANKLE_SAFE_RATIO * kin.yield_nm[int(np.clip((np.degrees(q[i]) - kin.first_bin) / kin.bin_width, 0, len(kin.yield_nm) - 1))]
        pos[i] = np.clip(pos[i], q[i] + (kin.kd[i] * qd[i] - limit) / kin.kp[i], q[i] + (kin.kd[i] * qd[i] + limit) / kin.kp[i])
    return pos
def verify_command(kin, joints, pos, ff, kp, kd):  # 발행 직전 최종 배열(컨트롤러 순서) 검증.
    if any(len(a) != JOINTS or not all(map(math.isfinite, a)) for a in (pos, ff, kp, kd)): raise ValueError("명령 배열 길이 또는 유한값 위반")
    if any(ff) or list(kp) != remap(kin.kp, kin.names, joints).tolist() or list(kd) != remap(kin.kd, kin.names, joints).tolist(): raise ValueError("명령 ff·kp·kd 불변 위반")
class BowMachine:  # HANDOVER → BOW_DOWN → HOLD_BOW → BOW_UP → HOLD_STAND, --auto-desk는 HANDOVER → DESK_SEARCH → HOLD_DESK. 모든 단계에서 RL이 균형을 잡는다. 팔 명령(arm)은 밀기 중(desk_push.py)에만 ready를 벗어난다.
    def __init__(self, kin, ctrl, args, q0):
        self.kin, self.ctrl, self.args, self.goal, self.stage_s = kin, ctrl, args, math.radians(args.bow_deg), {**STAGE_S, "HOLD_BOW": args.hold_s}
        self.phase, self.t, self.bow_cmd, self.q0, self.prev = "HANDOVER", 0.0, 0.0, q0.copy(), q0.copy(); self.desk = D.DeskTracker(math.radians(args.max_bow_deg)) if args.auto_desk else None; self.arm = kin.ready[kin.arm]
    def step(self, q, qd, gyro, grav):
        target = self.ctrl.step_substep(DT, gyro, grav, self.bow_cmd, self.arm, q, qd)
        if self.phase == "HANDOVER" and self.t < BLEND_S: target = target + (self.q0 - target) * (0.5 + 0.5 * math.cos(math.pi * self.t / BLEND_S))  # t=0에서 목표 == 측정각
        self.prev, self.t = guard(self.kin, target, self.prev, q, qd), self.t + DT
        if self.phase in ("BOW_DOWN", "DESK_SEARCH", "HOLD_DESK"):  # 양방향 속도 제한 (낮은 각도로 바꿔도 명령이 뛰지 않게)
            self.bow_cmd += min(max(self.goal - self.bow_cmd, -self.args.up_rate * DT), self.args.down_rate * DT); done = self.phase == "BOW_DOWN" and abs(self.goal - self.bow_cmd) <= 1e-9
        elif self.phase == "BOW_UP" and self.bow_cmd > 0: self.bow_cmd, self.t, done = max(0.0, self.bow_cmd - self.args.up_rate * DT), 0.0, False
        else: done = self.t >= self.stage_s.get(self.phase, math.inf) - 1e-9
        if done: self.phase, self.t = "DESK_SEARCH" if self.desk and self.phase == "HANDOVER" else NEXT[self.phase], 0.0
        return self.prev
def hazard(s, now, gap, bow_cmd):  # 즉시 Damping 사유 (없으면 None).
    grav, limit = s.imu[2], min(TILT_MAX, max(bow_cmd + TILT_MARGIN, TILT_MIN)); checks = ((s.sticky, f"RC 비상: {s.sticky}"), (now - s.rc[0] > RC_DAMP_S, "RC 수신 두절"),
              (s.link_bad is not None and now - s.link_bad > RC_LINK_S, "RC 링크 불량 지속 (Damping 스위치를 쓸 수 없음)"),
              (now - s.js[0] > SENSOR_DAMP_S, "joint_states 두절"), (now - s.imu[0] > SENSOR_DAMP_S, "IMU 두절"), (gap > SENSOR_DAMP_S, f"루프 정지 {gap * 1000:.0f} ms"),
              (tilt_of(grav) > limit, f"전체 기울기 {math.degrees(tilt_of(grav)):.0f}° > {math.degrees(limit):.0f}°"), (abs(grav[1]) > math.sin(SIDE_MAX), f"측면 기울기 {grav[1]:+.2f}"))
    return next((why for bad, why in checks if bad), None)
def poll_bow_input(machine, hold_s, session):  # HOLD_STAND·HOLD_DESK 중 비차단 표준입력: 숙임각(0~58°), 0·stand 직립 복귀, auto 재탐색, scan·push 색.
    try:
        if not (sys.stdin and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.0)[0]): return
        apply_input(sys.stdin.readline().strip(), machine, hold_s, session)
    except (OSError, ValueError): say("[거부] 터미널 입력을 읽지 못했습니다")
def apply_input(line, machine, hold_s, session):  # 터미널과 음성 입력이 같이 쓰는 명령 실행 경로
    try:
        if not line or session and session.command(line, machine): return
        if line == "auto" and machine.desk:
            machine.desk.reset(); machine.phase, machine.t = "DESK_SEARCH", 0.0
            if session and session.auto is None: session.auto = "all"  # 재고정 뒤에도 자동 1회 3D 스캔
            return say("[자율] 테이블 재탐색 시작")
        deg = 0.0 if line == "stand" else float(line); lo, hi = LIMITS["bow_deg"]
        if not (math.isfinite(deg) and lo <= deg <= hi): return say(f"[거부] {lo}~{hi} 사이 각도(도)만 입력하세요: {line!r}")
        machine.goal, machine.phase, machine.t = math.radians(deg), "BOW_DOWN" if deg else "BOW_UP", 0.0; say(f"[실기] 새 목표 {deg:.1f}° 숙임 → {hold_s:.1f}s 유지 → 0° 복귀 시작 (RL 자립 유지)" if deg else "[실기] 0° 직립 복귀 시작 (RL 자립 유지)")
    except (OSError, ValueError): say("[거부] 숫자 각도(예: 35 또는 50.8), stand, auto·scan·push red|blue(--auto-desk)를 입력하세요")
def damp(io, publish, count=DAMP_COUNT):  # pos=측정각, kp=0, kd=3, ff=0. 한 번이 실패해도 나머지를 계속 보낸다.
    pos, zeros = remap(io.sensors.js[1], io.sensors.order, io.joints).tolist(), [0.0] * JOINTS
    for _ in range(count):
        try: publish(pos, zeros, zeros, [DAMPING_KD] * JOINTS)
        except Exception as ex: say(f"[경고] Damping 발행 실패: {ex!r}")
        io.sleep(DT)
def run(args, kin, ctrl, make_io, on_tick=None, keep_io=False):  # keep_io: 감독 모듈이 io를 계속 쓴다 (발행자만 해제)
    real, stop, old, publish, handed, why, log = args.mode == "real", [], {}, None, False, None, None
    if real: refuse(static_fails(args))
    io, tag = make_io(), "[실기]" if real else "[드라이런]"
    try:
        check_names(io.joints, "컨트롤러 joints", kin.names, "robot_joint_order"); Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        log = open(Path(args.log_dir) / f"bow_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}.jsonl", "w", encoding="utf-8")
        for sig in STOP_SIGNALS: old[sig] = signal.signal(sig, lambda signum, _: stop.append(signum))  # 플래그만 세워 finally의 Damping을 보장한다
        s, zeros, kp, kd = io.sensors, [0.0] * JOINTS, remap(kin.kp, kin.names, io.joints).tolist(), remap(kin.kd, kin.names, io.joints).tolist()
        if real:
            say("[실기] 사전 점검 중. HANDOVER가 끝날 때까지 슬링/손으로 지지하세요"); refuse(runtime_fails(io, kin, args.auto_desk, args.from_velocity) + (["종료 신호 수신"] if stop else [])); publish = io.make_publisher()
        ctrl.step_substep(DT, s.imu[1], s.imu[2], 0.0, kin.ready[kin.arm], s.js[1], s.js[2]); ctrl.reset()  # 루프 시작 전 NumPy 캐시 예열
        machine, start, ticks, worst_gap, worst_err, worst_j, seen = BowMachine(kin, ctrl, args, s.js[1]), io.now(), 0, 0.0, 0.0, "-", set(); prev = watch = report = next_t = start
        session = P.PushSession(kin, say, (args.push or "all") if real else None) if machine.desk else None
        while not stop and (real or (io.now() - start < args.duration and (args.auto_desk or machine.phase != "HOLD_STAND"))):
            now = io.now(); gap, prev = now - prev, now; why = hazard(s, now, gap, machine.bow_cmd)
            if gap > OVERRUN_S and "overrun" not in seen: seen.add("overrun"); say(f"{tag} [경고] 단일 틱 루프 지연 {gap * 1000:.1f}ms (> {OVERRUN_S * 1000:.0f}ms, {SENSOR_DAMP_S * 1000:.0f}ms 초과 시 Damping)")
            if real and not why and now - watch >= WATCH_S - 1e-9:
                watch, n = now, io.pubs()
                if n > 1 and machine.phase == "HOLD_STAND":
                    handed = True; say("[인계] 다른 발행자(sim2real) 감지 → 발행 중지, 정상 종료. sim2real은 Damping에서 시작하고 ReadyPose는 정지 자세라 자립하지 못합니다. "
                          "슬링으로 계속 지지하거나 조종기로 Velocity 모드로 전환하세요")
                    break
                why = f"이중 발행자 {n}" if n > 1 else None
            if why and real:
                damp(io, publish); say(f"[DAMP_LATCH] {why} → Damping {DAMP_COUNT}회 발행, 종료까지 10 Hz 재발행 (Ctrl+C로 종료)"); log.write(json.dumps({"t": now - start, "phase": machine.phase, "why": why}, ensure_ascii=False) + "\n")
                while not stop and io.pubs() <= 1 and not (keep_io and ch7_damping(s.rc[1]) and io.now() - s.rc[0] <= FRESH_S):  # 다른 발행자가 있으면 서로 덮어쓰지 않게 멈춘다. 감독 실행은 CH7=1000이면 복귀
                    damp(io, publish, 1); io.sleep(REPUBLISH_S - DT)
                break
            if why and why[:5] not in seen:
                seen.add(why[:5]); say(f"[드라이런] 실기였다면 DAMP_LATCH: {why}")
            (_, q, qd), (_, gyro, grav), phase, bow_cmd = s.js, s.imu, machine.phase, machine.bow_cmd
            if session: D.desk_tick(s.cam, machine, now, q, grav, session.push); session.tick(machine, s.cam, now, q, grav)
            pos = machine.step(q, qd, gyro, grav); verify_command(kin, io.joints, out := remap(pos, kin.names, io.joints).tolist(), zeros, kp, kd)
            if real: publish(out, zeros, kp, kd)
            diff = np.abs(pos - q); idx = int(diff.argmax()); err, jname, ticks, bow = float(diff[idx]), kin.names[idx], ticks + 1, bow_of(grav)
            worst_gap = max(worst_gap, gap); worst_err, worst_j = (err, jname) if err >= worst_err else (worst_err, worst_j)
            if ticks % 2 and log.tell() < LOG_MAX_BYTES:  # 50 Hz 기록
                log.write(json.dumps({"t": round(now - start, 4), "phase": phase, "bow_cmd": round(bow_cmd, 4), "bow": round(bow, 4), "side": round(float(grav[1]), 4), "gap_ms": round(gap * 1000, 2),
                                      "ch7": s.rc[1].ch7, "why": why, "q": q.round(4).tolist(), "target": pos.round(4).tolist(), **({"goal": round(machine.goal, 4)} if machine.desk else {}), **({"push": session.push.stage} if session and session.push else {})}, ensure_ascii=False) + "\n")
            if machine.desk: D.desk_report(s.cam, machine, args.log_dir, bow, machine.phase != phase or now - report >= 2.0)
            if machine.phase != phase:
                say(f"{tag} {phase} → {machine.phase}")
                if real and machine.phase == "HOLD_STAND": say(f"[완료] 직립 복귀, RL 균형 유지 중! 다음 숙임각(0~58 숫자+Enter, 예: 35 또는 50.8{', auto=테이블 재탐색, scan, push red|blue' if machine.desk else ''})을 입력하거나, 완전 종료 시 슬링 지지 후 SC(CH7)=1000 / Ctrl+C")
            if real and machine.phase in ("HOLD_STAND", "HOLD_DESK"): poll_bow_input(machine, args.hold_s, session)
            if s.voice:  # 한 번만 소비한다. 이동 중에 온 음성은 나중에 실행하지 않고 버린다
                (stamp, cmd), s.voice = s.voice, None
                if now - stamp <= VOICE_FRESH_S:
                    if not real: say(f"[드라이런][음성 수신] {cmd}")
                    elif machine.phase in ("HOLD_STAND", "HOLD_DESK"): say(f"[음성] 명령 수신: {cmd}"); apply_input(cmd, machine, args.hold_s, session)
                    else: say(f"[음성] 무시({machine.phase}): {cmd}")
            if on_tick: on_tick(s, machine, session, now)
            if now - report >= 2.0:  # 작업 지시 Stage 3-A 상태 줄 주기
                report = now; say(f"{tag} bow실측={math.degrees(bow):.1f}° 목표={math.degrees(bow_cmd):.1f}° |target-meas|최대={err:.3f}rad({jname}) CH7={s.rc[1].ch7} 루프최대={worst_gap * 1000:.1f}ms")
            next_t = max(next_t + DT, now); io.sleep(max(0.0, next_t - io.now()))
        say(f"{tag} 끝: {machine.phase}, {ticks}틱, |target-meas|최대={worst_err:.3f}rad({worst_j}), 루프최대={worst_gap * 1000:.1f}ms, 로그 {log.name}")
        if machine.desk and not real:
            D.desk_dryrun_summary(io, machine.desk, DT)
            if args.scan_desk or args.push: P.dryrun_scan(io, machine.desk, say)
        return NS(phase=machine.phase, why=why, handed=handed, seen=seen, log=log.name, stop=bool(stop))
    finally:
        try:
            if publish and not handed:
                damp(io, publish); io.sleep(FLUSH_S)  # 전송 큐가 비기 전에 ROS가 닫히지 않게
                say(f"[종료] Damping {DAMP_COUNT}회 발행 (kp=0 kd=3 ff=0)")
        finally:
            getattr(io, "drop_publisher", lambda: None)() if keep_io else io.close()
            if log: log.close()
            for sig, handler in old.items(): signal.signal(sig, handler)
class RosIO:  # 컨테이너 로컬 ROS 2 (환경의 RMW·공유메모리 설정 그대로). 명령 발행자는 실기 인터락 통과 뒤 make_publisher()만 만든다.
    now, link, _pub = staticmethod(time.monotonic), None, None
    def sleep(self, seconds): self.link.sleep(seconds) if self.link else time.sleep(seconds)  # 자는 동안 카메라 프로세스 파이프를 비운다
    def __init__(self, args, kin):
        import rclpy; from ai_sapiens_interfaces.msg import JointImpedanceCommand, RcStatus; from rcl_interfaces.srv import GetParameters
        from rclpy.executors import SingleThreadedExecutor; from rclpy.node import Node; from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions; from sensor_msgs.msg import Imu, JointState; from std_msgs.msg import String
        class GuardedNode(Node):
            unlocked = False
            def create_publisher(self, msg_type, topic, *a, **k):
                if topic != "/parameter_events" and not (self.unlocked and args.mode == "real" and topic == CMD_TOPIC): raise RuntimeError(f"발행자 생성 차단: {topic}")
                return super().create_publisher(msg_type, topic, *a, **k)
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C 때 Damping보다 ROS가 먼저 닫히지 않게
        self.rclpy, self.msg, self.sensors, self.thread = rclpy, JointImpedanceCommand, Sensors(kin.names, self.now), None
        self.node, self.executor = GuardedNode(f"k1_bow_{args.mode.replace('-', '_')}", enable_rosout=False, start_parameter_services=False), SingleThreadedExecutor()
        try:
            self.executor.add_node(self.node); best = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=5)  # ros_state_tap.py
            self.node.create_subscription(JointState, JS_TOPIC, self.sensors.on_js, best), self.node.create_subscription(Imu, IMU_TOPIC, self.sensors.on_imu, best)
            self.node.create_subscription(RcStatus, RC_TOPIC, self.sensors.on_rc, 200)  # RC_DEPTH: 순간 E-Stop도 놓치지 않게
            self.node.create_subscription(String, VOICE_TOPIC, self.sensors.on_voice, 10)  # 읽기 전용 구독 (작업 지시 Stage 3-D: depth 10)
            if args.auto_desk:  # 영상 역직렬화가 100 Hz 루프의 GIL을 잡지 않게 카메라는 별도 프로세스가 구독한다 (실기 드라이런 루프최대 167 ms)
                self.link = self.sensors.cam = D.DeskLink(self.now, D.worker_cmd("--ros-worker", [find_official(key, getattr(args, key)) for key in FILES], args.log_dir, args.max_bow_deg))
            self.thread = threading.Thread(target=self.executor.spin, daemon=True); self.thread.start(); client = self.node.create_client(GetParameters, "/joint_group_impedance_controller/get_parameters")
            future, end = client.call_async(GetParameters.Request(names=["joints"])) if client.wait_for_service(8.0) else None, self.now() + 8.0  # ros_state_tap.py timeout
            while future and not future.done() and self.now() < end: self.sleep(DT)
            values = future.result().values if future and future.done() else []
            self.joints, self.joint_source = (list(values[0].string_array_value), "param") if values and values[0].string_array_value else (list(kin.names), "k1_config")
            print(f"[ROS] 컨트롤러 joints {len(self.joints)}개, 출처 {self.joint_source}", flush=True); end, s = self.now() + WAIT_S, self.sensors; need_depth = args.auto_desk and args.mode == "real"
            while not (s.js and s.imu and s.rc and (not need_depth or s.cam.stamp)):
                if self.now() > end: raise SystemExit(f"[거부] {WAIT_S:.0f} s 안에 유효 수신 없음: {JS_TOPIC} {bool(s.js)}, {IMU_TOPIC} {bool(s.imu)}, {RC_TOPIC} {bool(s.rc)}" + (f", {D.DEPTH_TOPIC} {bool(s.cam.stamp)}" if need_depth else ""))
                self.sleep(DT)
            end = self.now() + (2.0 if args.auto_desk else 0.0)  # [s] 드라이런은 첫 깊이 프레임을 잠깐 더 기다린다 (작업 지시 Stage 3-B)
            while s.cam and not s.cam.stamp and self.now() < end: self.sleep(DT)
            if s.cam: print(f"[ROS] D436 깊이 {'수신' if s.cam.stamp else '없음'} (카메라 프로세스 {s.cam.proc.pid})", flush=True)
        except BaseException: self.close(); raise
    def pubs(self): return self.node.count_publishers(CMD_TOPIC)
    def make_publisher(self):
        self.node.unlocked = True; pub, self.node.unlocked = self.node.create_publisher(self.msg, CMD_TOPIC, 10), False  # RELIABLE/VOLATILE depth 10 (ros_command_publisher.py)
        def publish(pos, ff, kp, kd):
            msg = self.msg(positions=pos, feedforward=ff, kp=kp, kd=kd); msg.header.stamp = self.node.get_clock().now().to_msg(); pub.publish(msg)
        self._pub = pub
        return publish
    def drop_publisher(self):  # STANDBY 복귀 때 CMD_TOPIC 발행자를 0으로
        try: self._pub and self.node.destroy_publisher(self._pub)
        except Exception: pass
        self._pub = None
    def close(self):
        for fn in (self.rclpy.try_shutdown, lambda: self.thread and self.thread.join(3.0), self.executor.shutdown, self.node.destroy_node, lambda: self.link and self.link.close()):
            try: fn()
            except Exception: pass
def pack(out, weights, kin):
    ctrl = Controller(weights, kin)  # 형식·기준점·게인 검증을 통과한 정책만 묶는다
    with tarfile.open(out, "w:gz") as tar:
        for path in (Path(__file__).resolve(), Path(D.__file__).resolve(), Path(P.__file__).resolve(), Path(__file__).resolve().with_name("k1_bow_supervisor.py"), Path(weights).resolve(), Path(weights).resolve().with_name("sim2real_bow.yaml")): tar.add(path, f"k1_bow_exec/{path.name}")
    print(f"""[번들] {out} (정책 {Path(weights).resolve().parent.name}, 기준점 {'v2' if ctrl.use_hinge else 'v1'})
  1) PC    : scp {out} <jetson>:/tmp/k1_bow_exec.tar.gz   2) Jetson: docker cp /tmp/k1_bow_exec.tar.gz ai_sapiens:/tmp/ && docker exec ai_sapiens tar -xzf /tmp/k1_bow_exec.tar.gz -C /tmp
  3) 컨테이너 안(docker exec -it ai_sapiens bash, ROS 환경 source 뒤): cd /tmp/k1_bow_exec && python3 real_k1_bow.py   ← 드라이런부터
  4) 실기 전: 슬링 체결·E-Stop 대기, SC(CH7)=1500, 로봇을 받친 상태에서 {S6_HINT}""")
class FakeIO:  # 가상 시계로 run()을 그대로 돌리는 점검용 입출력. inject(io, 발행 시작 뒤 초)로 고장을 넣고, env(MuJoCo)가 있으면 발행된 명령으로 물리를 적분한다.
    def __init__(self, kin, inject=None, env=None, **state):
        self.kin, self.inject, self.env, self.t, self.n, self.others, self.sent, self.ch7, self.imu_on = kin, inject, env, 0.0, 0, 0, [], CH7_READY, True
        self.bow, self.roll, self.joint_source, self.joints, self.sensors = 0.0, 0.0, "param", sorted(kin.names), Sensors(kin.names, self.now)
        self.desk, self.frame_t, self.log_dir = None, -math.inf, "."; vars(self).update(state); self.feed()  # desk: None=깊이 없음, 아니면 바닥 좌표계 상자 목록
        self.sensors.cam = cam = D.DeskLink(self.now); cam.local = D.DeskEyes(kin, self.log_dir, math.radians(D.BOW_MAX_DEG), self.now, cam.feed)
    now, pubs, close = lambda self: self.t, lambda self: self.n + self.others, lambda self: None
    def make_publisher(self):
        self.n, self.t0 = 1, self.t; return lambda *arrays: self.sent.append((self.t, *map(np.array, arrays)))
    def feed(self):
        d, xyz = self.env and self.env.d, lambda v: NS(x=v[0], y=v[1], z=v[2])
        quat = d.xquat[self.env.pelvis] if d else [math.cos((self.bow + self.roll) / 2), math.sin(self.roll / 2), math.sin(self.bow / 2), 0.0]  # 정지 시험은 한 축만 기울인다
        q, qd, gyro = (d.qpos[self.env.qadr], d.qvel[self.env.vadr], d.qvel[3:6]) if d else (self.kin.ready, np.zeros(JOINTS), np.zeros(3)); names = self.kin.names[::-1]  # 컨트롤러·설정과 다른 순서
        self.sensors.on_js(NS(name=[*names, "extra"], position=[*q[::-1], 9.0], velocity=[*qd[::-1], 9.0]))
        self.sensors.on_imu(NS(orientation=NS(w=quat[0], **vars(xyz(quat[1:]))), angular_velocity=xyz(gyro), orientation_covariance=[0.0 if self.imu_on else -1.0], angular_velocity_covariance=[0.0]))
        self.sensors.on_rc(NS(channels=[NS(rc_channel=7, rc_us=self.ch7, valid=True)], status_data_valid=True, estop_active=False, estop_released=True, rc_link_ok=True, is_control_input_safe=True))
    def camera(self):  # MuJoCo 진실 자세(없으면 직립)에서 합성 D436 메시지를 30 Hz로 넣는다
        if self.desk is None or self.t - self.frame_t < 1 / 30 - 1e-9: return
        self.frame_t, p, r = self.t, np.array([0.045, 0.0, 1.277]), D.rot_y(self.bow)
        items = self.desk(self.env) if callable(self.desk) else [(box, D.SYNTH_RGB["desk"]) for box in self.desk]
        if self.env:
            d, offset, mat = self.env.d, np.array([self.env.ankle_x, 0.0, 0.0]), lambda body: body.xmat.reshape(3, 3).copy()
            r, p = mat(d.body("head_link")), d.body("head_link").xpos + mat(d.body("head_link")) @ D.CAM_POS - offset
            items += [((h.xpos + mat(h) @ [D.HAND_TIP_X, 0, 0] - offset, (0.07, 0.03, 0.03), mat(h)), D.SYNTH_RGB["dark"]) for h in (d.body(f"{side}_wrist_roll_rubber_hand") for side in ("left", "right"))]  # 자기 손
        D.feed_synth(self.sensors.cam.local, p, r, items)
    def sleep(self, seconds):
        for _ in range(round(seconds / DT)):
            self.t += DT
            if self.env and self.sent and self.sent[-1][3].any(): self.physics(remap(self.sent[-1][1], self.joints, self.env.names))  # 발행 전은 슬링 지지, Damping 뒤는 생략
            if self.n and self.inject: self.inject(self, self.t - self.t0)
            self.feed(); self.camera()
    def physics(self, ctrl):
        import mujoco; env, d = self.env, self.env.d; d.ctrl[:] = ctrl
        for _ in range(round(DT / env.m.opt.timestep)):
            for i in env.ankle:  # 각도별 항복 토크 (k1_vla_env.K1VLAEnv.step)
                limit = min(env.tmax[i], env.yield_nm[int(np.clip((np.degrees(d.qpos[env.qadr[i]]) - env.first_bin) / env.bin_width, 0, len(env.yield_nm) - 1))]); env.m.actuator_forcerange[i] = [-limit, limit]
            mujoco.mj_step(env.m, d); env.reason = env.reason or env.failure()
            env.robot_touched |= {env.block_geoms[b] for a, b in env._contacts() if env.robot_geom[a] and b in env.block_geoms}
def self_check(weights):  # CPU 오프라인 점검 9항목 (ROS·실물 접속 없음).
    global INTERLOCK; kin, rng = Kin(*(find_official(k) for k in FILES)), np.random.default_rng(0)
    for yaw, bow in np.radians([(yaw, bow) for yaw in (-180, -90, 0, 73, 180) for bow in (0, 25, 50.8)]):
        cy, sy, cb, sb = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(bow / 2), math.sin(bow / 2)
        assert np.allclose(gravity_of(cy * cb, -sy * sb, cy * sb, sy * cb), [math.sin(bow), 0, -math.cos(bow)], rtol=0, atol=1e-6)
    print("[점검 1] IMU 중력 투영: yaw 5 × 숙임 3 조합 모두 [sinθ, 0, -cosθ]와 1e-6 이내")
    with tempfile.TemporaryDirectory() as name:
        tmp, INTERLOCK, B = Path(name), Path(name) / ".interlock", None
        if (HERE / "bow_rl.py").exists(): import bow_rl as B
        (tmp / "v2").mkdir(); np.savez(tmp / "v2/policy_weights.npz", **{f"{k}{2 * i}": rng.normal(0, 0.05, (o, n) if k == "w" else o).astype(np.float32) for i, (n, o) in enumerate(zip(SIZES, SIZES[1:])) for k in "wb"})
        meta = yaml.safe_load(Path(weights).with_name("sim2real_bow.yaml").read_text(encoding="utf-8"))
        (tmp / "v2/sim2real_bow.yaml").write_text(yaml.safe_dump({**meta, "action_base": "K1Kinematics.command(bow_cmd, clip(arm_cmd))[:13]"}))
        for path in (weights, tmp / "v2/policy_weights.npz"):
            fine, coarse, ref = Controller(path, kin), Controller(path, kin), B and B.BowRLController(path)
            for i in range(10):
                x = (rng.normal(0, 0.2, 3), gravity_of(1, *rng.normal(0, 0.2, 3)), 0.09 * i, kin.ready[kin.arm] + rng.normal(0, 0.1, 10), kin.ready + rng.normal(0, 0.1, JOINTS), rng.normal(0, 0.5, JOINTS))
                a, b, c = fine.step_substep(DT, *x), fine.step_substep(DT, *x), coarse.step_substep(STEP_DT, *x); assert np.array_equal(a, b) and np.array_equal(a, c)
                assert ref is None or (np.abs(a - ref.step_substep(STEP_DT, *x)).max() <= 1e-12 and fine.use_hinge == ref.use_hinge)
            print(f"[점검 2] {'v2' if fine.use_hinge else 'v1'} 10스텝: 0.01 s×2 == 0.02 s×1, {'bow_rl.BowRLController와 1e-12 이내 일치' if B else 'bow_rl.py 없음(대조 생략)'}")
        joints, values = list(rng.permutation(kin.names)), rng.normal(size=JOINTS)
        assert joints != kin.names and np.array_equal(remap(remap(values, kin.names, joints), joints, kin.names), values) and remap(values, kin.names, joints)[0] == values[kin.names.index(joints[0])]
        for deg, sign in ((deg, sign) for deg in (-60, -47, 0, 20, 46, 60) for sign in (-1, 1)):  # 94구간과 양 끝 밖
            q, qd = kin.ready.copy(), rng.normal(0, 1, JOINTS); q[kin.ankle] = math.radians(deg); pos = guard(kin, q + sign * 3.0, q + sign * 3.0, q, qd)
            torque, limit = np.abs(kin.kp * (pos - q) - kin.kd * qd)[kin.ankle], 0.8 * kin.yield_nm[min(max(deg + 47, 0), 93)]; assert len(kin.yield_nm) == 94 and (torque <= limit + 1e-9).all(), (deg, torque, limit)
        print("[점검 3] 관절 이름 셔플 왕복 일치, 발목 pitch 예상 PD 토크 <= 0.8 × 항복 (94구간)")
        def attempt(argv=(), inject=None, armed=True, **state):
            os.environ[ARM_ENV], args = ARM_VALUE, parse_args(["--mode", "real", "--confirm-sling-estop", "--log-dir", name, *argv]); io = FakeIO(kin, inject, log_dir=args.log_dir, **state); arm_interlock() if armed else None
            try: return run(args, kin, Controller(weights, kin), lambda: io), io
            except SystemExit as ex: return str(ex), io
        for want, state in (("무장 파일", dict(armed=False)), ("발행자 수", dict(others=1)), ("CH7(SC)=1000", dict(ch7=1000)), ("CH7(SC)=2000", dict(ch7=2000)),
                            ("직립", dict(bow=math.radians(25))), ("파라미터", dict(joint_source="k1_config")), ("수신 없음", dict(imu_on=False))):
            text, io = attempt(**state); assert isinstance(text, str) and want in text and io.n == 0 and not io.sent and not INTERLOCK.exists(), (want, text)
        def fault(**change):  # 1.0 s에 고장, 1.25 s에 원상 복구 (비상은 복구돼도 래치), 2 s에 Ctrl+C
            def inject(io, t):
                vars(io).update({k: v if 1.0 - 1e-6 <= t < 1.25 else {"ch7": CH7_READY, "imu_on": True}.get(k, 0.0) for k, v in change.items()})
                io.t += 0.25 if not change and abs(t - 1.0) < DT / 2 else 0.0; signal.raise_signal(signal.SIGINT) if abs(t - 2.0) < DT / 2 else None
            return inject
        for want, delay, change in (("CH7", 0, dict(ch7=1000)), ("측면", 0, dict(roll=math.radians(20))), ("IMU 두절", SENSOR_DAMP_S, dict(imu_on=False)), ("이중", WATCH_S, dict(others=1)), ("루프 정지", 0.25, {})):
            result, io = attempt(inject=fault(**change)); first = next(i for i, x in enumerate(io.sent) if not x[3].any())
            assert want in result.why and io.sent[first][0] - io.t0 <= 1.0 + delay + 2 * DT + 1e-6, (want, result, io.sent[first][0] - io.t0)
            assert len(io.sent) - first >= 2 * DAMP_COUNT and all(not ff.any() and not kp.any() and (kd == DAMPING_KD).all() for _, _, ff, kp, kd in io.sent[first:])
        result, io = attempt(["--bow-deg", "0", "--hold-s", "0"], lambda io, t: setattr(io, "others", int(t > 4.0)))
        assert result.handed and result.phase == "HOLD_STAND" and all(x[3].any() for x in io.sent); text, io = attempt(["--auto-desk"])
        assert isinstance(text, str) and "[7] D436 깊이 수신 없음" in text and io.n == 0 and not io.sent, text
        print("[점검 4] 발행자 생성 전 거부 8종([7] --auto-desk 깊이 미수신 포함), 실행 중 DAMP_LATCH 5종(CH7·측면 20°·IMU 두절·이중 발행자·루프 지연), HOLD_STAND 인계 때 Damping 없음")
        if B and hasattr(B.V.mujoco, "MjModel"):
            B.V.mujoco.Renderer = lambda *a, **k: None  # EGL(GPU) 컨텍스트를 만들지 않는다
            for deg in (35.0, 50.8):
                (env := B.V.K1VLAEnv("push")).reset(B.V.TABLE_Z[0], True, np.random.default_rng(0)); q0, end = env.d.qpos[env.qadr].copy(), 2 + math.radians(deg) * (1 / 0.25 + 1 / 0.2) + 2 + 10  # 전 주기 + 균형 유지 10 s
                result, io = attempt(["--bow-deg", str(deg), "--hold-s", "1"], lambda io, t: signal.raise_signal(signal.SIGINT) if abs(t - end) < DT / 2 else None, env=env)
                assert not isinstance(result, str) and env.reason is None and result.why is None and result.phase == "HOLD_STAND", (result, env.reason)
                rows = [json.loads(line) for line in Path(result.log).read_text().splitlines()]
                error = {p: math.degrees(max(abs(r["bow"] - r["bow_cmd"]) for r in rows if r["phase"] == p)) for p in ("HOLD_BOW", "HOLD_STAND")}
                assert np.array_equal(remap(io.sent[0][1], io.joints, env.names), q0) and max(error.values()) < 2.5, error
                print(f"[점검 5] MuJoCo {deg}° 전 주기 + 균형 유지 10 s: 낙상 0, 첫 목표 == 측정각, 추종 오차 최대 유지 {error['HOLD_BOW']:.2f}° / 직립 {error['HOLD_STAND']:.2f}°")
            D.desk_check(attempt, B, tmp, DT)
            P.push_check(attempt, B, tmp)
        else: print("[점검 5·7·9] 생략: mujoco 또는 bow_rl.py 없음 (.venv에서 실행하세요)")
        pack(tmp / "b.tar.gz", weights, kin)
        code = "import sys; sys.modules.update(dict.fromkeys(('mujoco', 'PIL', 'cv2', 'torch', 'rclpy'))); import numpy as np, real_k1_bow as r, k1_bow_supervisor; D = r.D; k = r.Kin(*(r.find_official(x) for x in r.FILES)); " \
               "c = r.Controller('policy_weights.npz', k); g = np.array([0, 0, -1.0]); t = c.step_substep(0.01, np.zeros(3), g, 0.0, k.ready[k.arm], k.ready, np.zeros(23)); " \
               "p, rot, arms = D.cam_pose_ground(k, k.ready, g); mm = D.synth_depth(p, rot, [((0.66, 0, 0.835), (0.3, 0.45, 0.015), None)]); det = D.detect_desk(mm, D.intrinsics_of(848, 480), p, rot, arms); " \
               "D.write_depth_png('desk.png', mm, det['mask']); assert np.isfinite(t).all() and abs(det['z_m'] - 0.85) < 0.02 and 'bow_rl' not in sys.modules; " \
               "import desk_push as P; b = 0.7; g = np.array([np.sin(b), 0, -np.cos(b)]); q = D.balanced_q(k, b); p, rot, _ = D.cam_pose_ground(k, q, g); " \
               "items = [(box, D.SYNTH_RGB[c]) for box, c in D.MOCK_SCENE]; s = P.scan_scene(k, D.synth_rgb(p, rot, items), D.synth_depth(p, rot, [x for x, _ in items]), None, None, dict(q=q, grav=g, x_edge=0.36), 1.0, '.'); " \
               "assert s['green'] and s['red'] and s['blue'] and s['png'], s; " \
               "c = P.PushController(k, s['red'], s['green'], s['z_desk'], b); a = P.ik_step_5dof(k, q, g, c.side, [0.45, 0.1, 0.9], c.r_des, c.lift, c.lift, 0.862); assert np.isfinite(a).all()"
        for i, bundle in enumerate(p for p in (tmp / "b.tar.gz", WS / "outputs/real_k1_bow_exec.tar.gz") if p.exists()):
            (out := tmp / f"bundle{i}").mkdir()
            with tarfile.open(bundle) as tar: tar.extractall(out, filter="data")
            assert sorted(p.name for p in (out / "k1_bow_exec").iterdir()) == ["desk_gaze.py", "desk_push.py", "k1_bow_supervisor.py", "policy_weights.npz", "real_k1_bow.py", "sim2real_bow.yaml"], bundle
            subprocess.run([sys.executable, "-c", code], cwd=out / "k1_bow_exec", check=True)
    print("[점검 6·8] 번들 풀기(6파일) → mujoco·PIL·cv2·torch·rclpy 없이 import·추론·테이블·3D 물체 검출·IK 1스텝·PNG 저장 성공\n[점검] 모두 통과")
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--mode", choices=("dry-run", "real"), default="dry-run", help="기본 dry-run은 명령을 발행하지 않는다")
    for flag, text in (("--confirm-sling-estop", "실기: 슬링 체결·E-Stop 대기 확인"), ("--arm-interlock", "10분 일회용 무장 파일 생성"), ("--disarm-interlock", "무장 파일 삭제"), ("--self-check", "CPU 오프라인 점검"), ("--auto-desk", "D436 깊이로 테이블을 찾아 숙인 채 유지"), ("--scan-desk", "드라이런 3D 좌표 스캔 실행 (실기 --auto-desk는 고정 뒤 항상 1회 스캔)"), ("--from-velocity", "Velocity(CH7=2000) 직립 인계 모드: 30 ms 빠른 발행자 확인 + 0.55 rad 관절 허용")):
        ap.add_argument(flag, action="store_true", help=text)
    for flag, value, text in (("--bow-deg", 20.0, "[도]"), ("--down-rate", 0.25, "[rad/s]"), ("--up-rate", 0.20, "[rad/s]"), ("--hold-s", 3.0, "[s]"), ("--duration", 15.0, "드라이런 시간 [s] (실기는 무시)"), ("--max-bow-deg", D.BOW_MAX_DEG, "[도] 자율 탐색·추종 최대 숙임각")):
        ap.add_argument(flag, type=float, default=value, help=f"{text} (기본 {value})")
    ap.add_argument("--push", choices=("red", "blue"), help="--auto-desk 고정 후 해당 색 큐브를 중앙 초록 구역으로 밀기 (드라이런은 3D 좌표 스캔만 수행)")
    weights = next(p for p in (HERE / "policy_weights.npz", WS / "outputs/bow_rl/last/policy_weights.npz") if p.exists() or p.parent != HERE)
    for flag, value in (("--weights", weights), ("--pack", None), ("--log-dir", "/tmp/k1_bow_exec/logs"), ("--urdf", None), ("--k1-config", None), ("--safety-config", None)): ap.add_argument(flag, default=value, help=f"기본 {value}")
    args = ap.parse_args(argv)
    if (args.push or args.scan_desk) and not args.auto_desk: ap.error("--push·--scan-desk 는 --auto-desk 와 함께 써야 합니다")
    for key, (low, high) in LIMITS.items():  # 인터락 2 (NaN도 거부된다)
        if not low <= getattr(args, key) <= high or (key.endswith("rate") and getattr(args, key) == 0): ap.error(f"--{key.replace('_', '-')} 는 {low}~{high} 범위여야 합니다 (rate는 0 초과)")
    return args
def main():
    args = parse_args()
    if args.arm_interlock or args.disarm_interlock:
        arm_interlock() if args.arm_interlock else INTERLOCK.unlink(missing_ok=True); return print(f"[인터락] {'무장: 10분 안에 한 번만 유효' if args.arm_interlock else '해제'} ({INTERLOCK})")
    if args.self_check: return self_check(args.weights)
    kin = Kin(*(find_official(key, getattr(args, key)) for key in FILES))
    if args.pack: return pack(args.pack, args.weights, kin)
    run(args, kin, Controller(args.weights, kin), lambda: RosIO(args, kin))
if __name__ == "__main__": main()
