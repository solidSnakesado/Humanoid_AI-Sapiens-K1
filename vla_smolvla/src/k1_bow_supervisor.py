"""K1 조종기 트리거 온보드 감독 모듈: Velocity 직립에서 스위치 ON → sim2real 중지 → real_k1_bow --auto-desk 인계 → CH7=1000이면 sim2real 복구.
  드라이런: python3 k1_bow_supervisor.py            (기본값: s6-svc 호출 0, 명령 발행 0, 스위치·진입 조건만 확인)
  실기    : K1_BOW_REAL_ARM=I_CONFIRM_SLING_AND_ESTOP_READY python3 k1_bow_supervisor.py --mode real --confirm-sling-estop
  점검    : CUDA_VISIBLE_DEVICES="" python3 src/k1_bow_supervisor.py --self-check   (개발 PC .venv 전용)
스위치(기본 CH6=1500): OFF→ON 인계 시작 · ON→OFF 0° 직립 · 직립 뒤 다시 ON 테이블 재탐색 · SC(CH7)=1000 종료(Damping) 뒤 sim2real 자동 복구.
"""
import argparse, math, os, signal, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import desk_gaze as D
import desk_push as P
import real_k1_bow as R

MODE_TOPIC = "/ai_sapiens/mode_status"  # ai_sapiens_interfaces/msg/ModeStatus, ai_sapiens_sim2real/README.md
SIM2REAL_SVC = "/run/service/ai_sapiens_sim2real"  # s6-svc 서비스 경로 (docker/s6-services/ai_sapiens_sim2real)
DEFAULT_TRIGGER_CH, DEFAULT_TRIGGER_US, TRIGGER_TOL = 6, 1500, 50  # radiomaster_pocket.yaml CH6(SB)=1500 빈 중립 단, switch_match_tolerance: 50
STICK_CHS, STICK_CENTER, STICK_TOL = (1, 3, 4), 1500, 80  # radiomaster_pocket.yaml CH1=angular_z, CH3=linear_x, CH4=linear_y, 중립 [us]
DEBOUNCE_S, MODE_FRESH_S, MAX_START_QD = 0.2, 0.5, 1.5  # [s, s, rad/s] 작업 지시 Stage 3-E: 스위치 채터링 방지, 모드 신선도, 정지 직립 관절속도 상한
S6_STOP_CMD = ["/command/s6-svc", "-wD", "-T", "2000", "-d", SIM2REAL_SVC]  # s6-svc: 내려갈 때까지 최대 2000 ms 대기 (작업 지시 Stage 3-E)
S6_START_CMD = ["/command/s6-svc", "-u", SIM2REAL_SVC]  # 작업 지시 Stage 3-E
S6_TIMEOUT_S, S6_RETRY_S = 3.0, 2.0  # [s] S6_STOP_CMD의 -T 2000 ms + 여유, 복구 실패 시 재시도 간격 (루프가 s6-svc를 도배하지 않게)
HOW_UP = " ".join(S6_START_CMD)  # 사람이 직접 복구할 때의 명령


def s6(cmd):
    try: return subprocess.run(cmd, timeout=S6_TIMEOUT_S).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as ex: R.say(f"[감독][경고] s6-svc 실패: {ex!r}"); return False


def stop_sim2real(): return s6(S6_STOP_CMD)
def start_sim2real(): return s6(S6_START_CMD)


class Supervisor:  # STANDBY(발행자 0) ↔ real_k1_bow.run(). io·kin·ctrl·카메라 프로세스는 예열한 것을 계속 쓴다
    def __init__(self, args, bow_args, kin, ctrl, io, stop=stop_sim2real, start=start_sim2real):
        self.args, self.bow_args, self.kin, self.ctrl, self.io, self.stop_svc, self.start_svc = args, bow_args, kin, ctrl, io, stop, start
        self.mode, self.on, self.pending, self.want_stand, self.stopped, self.retry_at, self.quit = None, None, None, False, False, 0.0, []
        # 아래 둘은 sim2real을 끈 뒤에 실패하면 로봇이 제어 없이 남으므로 미리 확인한다
        R.check_names(io.joints, "컨트롤러 joints", kin.names, "robot_joint_order")
        Path(bow_args.log_dir).mkdir(parents=True, exist_ok=True); tempfile.TemporaryFile(dir=bow_args.log_dir).close()

    def on_mode(self, m): self.mode = (self.io.now(), m.active_mode)

    def edge(self, now):  # 디바운스된 트리거 변화: True=OFF→ON, False=ON→OFF, None=변화 없음. 처음 관측한 상태는 변화가 아니다
        s, a = self.io.sensors, self.args
        us = s.rc[1].ch.get(a.trigger_ch) if s.rc and now - s.rc[0] <= R.FRESH_S else None
        on = None if us is None else abs(us - a.trigger_us) <= a.trigger_tol
        if on is None or on == self.on: self.pending = None; return None
        if self.pending is None or self.pending[0] != on: self.pending = (on, now)
        if now - self.pending[1] < DEBOUNCE_S - 1e-9: return None
        first, self.on, self.pending = self.on is None, on, None
        if first and on: R.say("[감독] 트리거가 이미 ON입니다. OFF로 내린 뒤 다시 올리세요")
        return None if first else on

    def entry_fails(self):  # s6-svc -d 전에 모두 통과해야 한다 (real_k1_bow.runtime_fails보다 좁거나 같게)
        s, now, a, fails = self.io.sensors, self.io.now(), self.args, []
        modes = ("Velocity", "ReadyPose") if a.allow_ready else ("Velocity",)
        if self.mode is None or now - self.mode[0] > MODE_FRESH_S: fails.append(f"{MODE_TOPIC} 수신 없음 (최근 {MODE_FRESH_S} s)")
        elif self.mode[1] not in modes: fails.append(f"active_mode={self.mode[1]!r} (필요: {'·'.join(modes)})")
        if s.cam is None or s.cam.stamp is None or now - s.cam.stamp > D.FRESH_DEPTH_S: fails.append(f"D436 깊이 수신 없음 (최근 {D.FRESH_DEPTH_S} s)")
        if self.io.joint_source != "param": fails.append("컨트롤러 joints 파라미터 조회 실패")
        if self.io.pubs() > 1: fails.append(f"명령 발행자 {self.io.pubs()}개 (sim2real 말고 다른 발행자가 있음)")
        old = [name for name, x in (("joint_states", s.js), ("IMU", s.imu), ("RC", s.rc)) if x is None or now - x[0] > R.FRESH_S]
        if old: return fails + [f"최근 {R.FRESH_S} s 수신 없음: {', '.join(old)}"]
        rc, (_, q, qd), grav = s.rc[1], s.js, s.imu[2]
        if not (rc.valid and not rc.estop and rc.released and rc.link): fails.append("RC 비정상 (무효·E-Stop·링크 불량)")
        allowed = (R.CH7_WORK, R.CH7_READY) if a.allow_ready else (R.CH7_WORK,)
        if rc.ch7 is None or all(abs(rc.ch7 - us) > R.CH7_TOL for us in allowed): fails.append(f"CH7(SC)={rc.ch7} (필요: {'·'.join(map(str, allowed))}±{R.CH7_TOL})")
        bad = [f"CH{c}={rc.ch.get(c)}" for c in STICK_CHS if rc.ch.get(c) is None or abs(rc.ch[c] - STICK_CENTER) > STICK_TOL]
        if bad: fails.append(f"보행 스틱이 중립 아님: {', '.join(bad)}")
        off = np.abs(q - self.kin.ready)
        if abs(R.bow_of(grav)) > R.START_BOW or abs(grav[1]) > R.START_SIDE: fails.append(f"직립 아님: bow {math.degrees(R.bow_of(grav)):.1f}°, 측면 {grav[1]:.2f}")
        if np.abs(qd).max() > MAX_START_QD: fails.append(f"움직이는 중: 관절속도 최대 {np.abs(qd).max():.2f} rad/s")
        if off.max() > R.START_Q_VEL: fails.append(f"자세 차 {off.max():.2f} rad ({self.kin.names[off.argmax()]})")
        return fails

    def on_tick(self, s, machine, session, now):  # run() 안에서 매 틱: OFF → 직립, HOLD_STAND에서 다시 ON → 재탐색
        edge = self.edge(now)
        if R.ch7_damping(s.rc[1]): return
        if edge is False: self.want_stand = True
        elif edge:
            self.want_stand = False
            if machine.phase == "HOLD_STAND": R.say("[감독] 트리거 ON → 테이블 재탐색"); R.apply_input("auto", machine, self.bow_args.hold_s, session)
            else: R.say(f"[감독] {machine.phase} 중 트리거 ON은 무시합니다. HOLD_STAND에서 껐다 켜세요")
        if self.want_stand and not (machine.phase == "HANDOVER" and machine.t < R.BLEND_S):  # 무충격 블렌드는 끊지 않는다
            self.want_stand = False; R.say("[감독] 트리거 OFF → 0° 직립 복귀"); R.apply_input("stand", machine, self.bow_args.hold_s, session)

    def poll(self):  # STANDBY 1틱: sim2real 복구와 트리거 상승 에지
        s, now = self.io.sensors, self.io.now()
        if self.stopped and now >= self.retry_at and s.rc and now - s.rc[0] <= R.FRESH_S and R.ch7_damping(s.rc[1]):
            self.stopped, self.retry_at = not self.start_svc(), now + S6_RETRY_S
            R.say(f"[감독][경고] sim2real 복구 실패, 직접 실행: {HOW_UP}" if self.stopped else "[감독] CH7=1000 확인 → sim2real 재기동 (Damping에서 시작)")
        if self.edge(now): self.engage()

    def engage(self):
        fails = self.entry_fails()
        if fails: return R.say(f"[감독][거부] {' / '.join(fails)} → STANDBY (스위치를 껐다 다시 켜세요)")
        if self.args.mode != "real": return R.say("[드라이런][감독] 진입 조건 통과: 실기였다면 sim2real 중지 → real_k1_bow --auto-desk 인계")
        R.arm_interlock()
        s = self.io.sensors; s.sticky = s.link_bad = s.voice = None; s.cam.scan = s.cam.saved = None  # 이전 세션의 RC 래치·스캔 회신을 물려받지 않는다
        self.want_stand, t0 = False, self.io.now()
        ok, self.stopped = self.stop_svc(), True  # 실패해도 계속: 발행자가 남아 있으면 run()의 [3]이 거부한다
        R.say(f"[감독] sim2real 중지 {'완료' if ok else '실패/시간 초과'} ({(self.io.now() - t0) * 1000:.0f} ms) → 인계")
        try: self.quit += [1] if R.run(self.bow_args, self.kin, self.ctrl, lambda: self.io, on_tick=self.on_tick, keep_io=True).stop else []
        except SystemExit as ex: R.say(f"[감독][인계 실패] {ex}")
        except Exception as ex: R.say(f"[감독][오류] {ex!r}")
        finally:
            self.io.drop_publisher()
            self.on, self.pending = None, None  # 스위치가 켜진 채면 한 번 OFF를 봐야 다시 무장된다
        if self.stopped and not R.ch7_damping(s.rc[1]): R.say("[감독] STANDBY: sim2real 중지 상태. 슬링/손으로 지지한 뒤 SC(CH7)=1000으로 내리면 자동 복구합니다")

    def serve(self):
        old = {sig: signal.signal(sig, lambda signum, _: self.quit.append(signum)) for sig in R.STOP_SIGNALS}
        R.say(f"[감독] STANDBY (mode={self.args.mode}): 트리거 CH{self.args.trigger_ch}={self.args.trigger_us}±{self.args.trigger_tol} 대기, 종료는 Ctrl+C")
        try:
            while not self.quit: self.poll(); self.io.sleep(R.DT)
        finally:
            for sig, handler in old.items(): signal.signal(sig, handler)
            if self.stopped: R.say(f"[감독][주의] sim2real이 중지된 채 종료합니다. 복구: {HOW_UP}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    ap.add_argument("-h", "--help", action="help", help="도움말을 보여주고 종료")
    ap.add_argument("--mode", choices=("dry-run", "real"), default="dry-run", help="기본 dry-run은 s6-svc 호출과 명령 발행이 없다")
    for flag, text in (("--confirm-sling-estop", "실기: 슬링 체결·E-Stop 대기 확인"), ("--allow-ready", "ReadyPose(CH7=1500)에서도 인계 허용"), ("--self-check", "CPU 오프라인 점검")):
        ap.add_argument(flag, action="store_true", help=text)
    for flag, value, text in (("--trigger-ch", DEFAULT_TRIGGER_CH, "트리거 스위치 채널"), ("--trigger-us", DEFAULT_TRIGGER_US, "ON 위치 [us]"), ("--trigger-tol", TRIGGER_TOL, "허용 오차 [us]")):
        ap.add_argument(flag, type=int, default=value, help=f"{text} (기본 {value})")
    ap.add_argument("--max-bow-deg", type=float, default=D.BOW_MAX_DEG, help=f"[도] 자율 탐색·추종 최대 숙임각 (기본 {D.BOW_MAX_DEG})")
    for flag, value in (("--weights", None), ("--log-dir", "/tmp/k1_bow_exec/logs"), ("--urdf", None), ("--k1-config", None), ("--safety-config", None)):
        ap.add_argument(flag, default=value, help=f"기본 {value}")
    args = ap.parse_args(argv)
    if args.trigger_ch in (*STICK_CHS, 7): ap.error("--trigger-ch 는 보행 스틱(CH1·3·4)과 SC(CH7)가 아니어야 합니다")
    return args


def bow_args_of(args):  # real_k1_bow.run()에 넘길 인자: 범위 검사(parse_args)를 그대로 거친다
    argv = ["--mode", args.mode, "--auto-desk", "--from-velocity", "--max-bow-deg", str(args.max_bow_deg), "--log-dir", args.log_dir]
    argv += ["--confirm-sling-estop"] if args.confirm_sling_estop else []
    for key in ("weights", "urdf", "k1_config", "safety_config"):
        if getattr(args, key): argv += [f"--{key.replace('_', '-')}", str(getattr(args, key))]
    return R.parse_args(argv)


class SupIO(R.FakeIO):  # 점검용: 조종기 채널·ModeStatus·sim2real(발행자 1)·s6-svc를 흉내낸다
    def __init__(self, kin, **state):
        base = dict(ch={1: 1500, 3: 1500, 4: 1500, 6: 1000, 7: 2000, 8: 1000}, active="Velocity", qd=0.0, knee=0.0, others=1, desk=[])
        self.sup, self.script, self.stops, self.starts, self.hold, self.stuck, self.sent_at_stop = None, lambda io: None, [], [], None, False, 0
        super().__init__(kin, **{**base, **state})

    def feed(self):
        super().feed()
        if self.qd or self.knee:  # 왼 무릎(3번) 자세 차와 관절속도를 덮어쓴다
            q = self.sensors.js[1].copy(); q[3] += self.knee; self.sensors.js = (self.t, q, np.full(R.JOINTS, self.qd))
        channels = [NS(rc_channel=c, rc_us=u, valid=True) for c, u in self.ch.items()]
        self.sensors.on_rc(NS(channels=channels, status_data_valid=True, estop_active=False, estop_released=True, rc_link_ok=True, is_control_input_safe=True))

    def sleep(self, seconds):
        for _ in range(round(seconds / R.DT)):
            if self.hold is not None and len(self.sent) == self.sent_at_stop: self.physics(self.hold)  # 인계 공백: 마지막 sim2real 목표만 유지
            super().sleep(R.DT)
            if self.sup: self.sup.on_mode(NS(active_mode=self.active))
            self.script(self)

    def drop_publisher(self): self.n = 0

    def stop_svc(self):
        self.stops.append(self.t); self.sent_at_stop = len(self.sent); self.others = int(self.stuck); return True

    def start_svc(self): self.starts.append(self.t); self.others, self.hold = 1, None; return True


def self_check(args):  # CPU 오프라인 점검 4항목 (ROS·실물 접속 없음). 개발 PC 전용: bow_rl·mujoco를 여기서만 불러온다
    import bow_rl as B
    B.V.mujoco.Renderer = lambda *a, **k: None  # EGL(GPU) 컨텍스트를 만들지 않는다
    kin, lines, say = R.Kin(*(R.find_official(k) for k in R.FILES)), [], R.say
    R.say, os.environ[R.ARM_ENV] = lambda text: (lines.append(str(text)), say(text)), R.ARM_VALUE
    count = lambda text: sum(text in line for line in lines)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name); R.INTERLOCK = tmp / ".interlock"

        def build(argv=(), mode="real", tag="unit", **state):
            a = parse_args(["--mode", mode, "--confirm-sling-estop", "--log-dir", str(tmp / tag), *argv])
            bow, io = bow_args_of(a), SupIO(kin, log_dir=str(tmp / tag), **state)
            io.sup = Supervisor(a, bow, kin, R.Controller(bow.weights, kin), io, io.stop_svc, io.start_svc); lines.clear()
            return io

        def drive(io, steps, limit):  # steps = [(조건, 지연 s, 행동)]을 차례로 실행, 끝나거나 limit이면 종료 신호
            mark, todo = [None], list(steps)

            def script(io):
                if todo and mark[0] is None and todo[0][0](io): mark[0] = io.t
                if todo and mark[0] is not None and io.t - mark[0] >= todo[0][1] - 1e-9: mark[0] = None; todo.pop(0)[2](io)
                if not todo or io.t > limit: io.sup.quit.append(0); signal.raise_signal(signal.SIGINT) if io.n else None

            io.script = script; io.sup.serve()
            assert not todo, f"시간 초과: 남은 단계 {len(todo)}, t={io.t:.1f}\n" + "\n".join(lines[-15:])

        at = lambda t: lambda io: io.t >= t
        ch = lambda n, us: lambda io: io.ch.update({n: us})
        idle = lambda io: None

        # 점검 1: 거부 8종
        cases = (("이미 ON", "이미 ON", dict(ch={1: 1500, 3: 1500, 4: 1500, 6: 1500, 7: 2000}), {}),
                 ("ReadyPose", "active_mode='ReadyPose'", dict(active="ReadyPose"), {}), ("스틱", "CH3=1800", {}, {3: 1800}),
                 ("Damping", "CH7(SC)=1000", {}, {7: 1000}), ("기울기", "bow 20.0°", dict(bow=math.radians(20)), {}),
                 ("관절속도", "2.00 rad/s", dict(qd=2.0), {}), ("깊이", "D436", dict(desk=None), {}), ("디바운스", None, {}, {}))
        for label, want, state, fault in cases:
            io = build(**state)
            steps = [(at(0.5), 0, lambda io, fault=fault: io.ch.update({**fault, 6: 1500}))]
            steps += [(at(0.6), 0, ch(6, 1000))] if want is None else []
            drive(io, steps + [(at(1.5), 0, idle)], 3.0)
            assert not io.stops and not io.sent and io.n == 0 and (want is None and not count("[감독][거부]") or want and count(want)), (label, lines)
        assert not R.runtime_fails(SupIO(kin, others=0, desk=None), kin, from_velocity=True)
        for off, velocity, ok in ((0.38, True, True), (0.38, False, False), (0.60, True, False)):
            io = SupIO(kin, others=0, knee=off, ch={7: 2000 if velocity else 1500})
            assert (not R.runtime_fails(io, kin, from_velocity=velocity)) == ok, (off, velocity)
        print("[점검 1] 진입 거부 8종(상승 에지 없음·ReadyPose·스틱·Damping·기울기 20°·관절속도·깊이 두절·디바운스 0.1 s): s6 중지 0, 발행 0. 관절 허용 0.55 rad(인계)/0.35 rad(기존) 확인")

        # 점검 2: 드라이런, 그리고 중지해도 발행자가 남는 경우
        io = build(mode="dry-run"); drive(io, [(at(0.5), 0, ch(6, 1500)), (at(1.5), 0, idle)], 3.0)
        assert count("[드라이런][감독] 진입 조건 통과") == 1 and not io.stops and not io.sent and io.n == 0, lines
        io = build(stuck=True); drive(io, [(at(0.5), 0, ch(6, 1500)), (at(2.0), 0, ch(7, 1000)), (at(2.5), 0, idle)], 5.0)
        assert count("[3] 명령 발행자 수") and len(io.stops) == 1 and len(io.starts) == 1 and not io.sent and io.n == 0, lines
        print("[점검 2] 드라이런: s6 호출 0·발행 0. 발행자가 남으면 인계 거부 → CH7=1000에서 sim2real 복구")

        # 점검 3: MuJoCo + v1 RL + 모의 ModeStatus·RcStatus·s6-svc 전 주기
        sim = yaml_walk()
        (env := B.V.K1VLAEnv("push")).reset(0.71, False, np.random.default_rng(3))
        walk = np.array([sim[n]["default_position"] for n in kin.names]); place(B.V.mujoco, env, walk)
        io = build(tag="e2e", env=env, desk=P.env_scene, others=0)
        for _ in range(50): io.physics(walk)  # 0.5 s: sim2real이 잡고 있던 보행 자세로 가라앉힘 (개루프 유지는 1.4 s 뒤 넘어지므로 STANDBY에서는 멈춰 둔다)
        off0 = float(np.abs(env.d.qpos[env.qadr] - kin.ready).max()); io.others = 1; io.feed()
        stop_svc = io.stop_svc
        io.sup.stop_svc = lambda: (setattr(io, "hold", walk), stop_svc())[1]
        marks = {}

        def voice(io): io.sensors.on_voice(NS(data="push blue"))
        def blue(io): assert env.in_goal("blue") and env.reason is None and "red" not in env.robot_touched, (env.d.body("blue_block").xpos, env.reason)
        def upright(io):
            assert env.reason is None and abs(R.bow_of(io.sensors.imu[2])) < math.radians(5) and io.n == 1, env.reason
            marks["scans"] = count("[스캔] z_desk=")

        seen = lambda text, n=1: lambda io: count(text) >= n
        drive(io, [(at(1.0), 0, ch(6, 1500)),
                   (seen("→ HOLD_DESK"), 0, idle),
                   (seen("[스캔] z_desk="), 2.0, lambda io: (marks.update(auto=list((tmp / "e2e").glob("push_scan_*.png"))), voice(io))),
                   (seen("팔 ready 복귀 완료"), 2.0, lambda io: (blue(io), io.ch.update({6: 1000}))),
                   (seen("직립 복귀, RL 균형 유지"), 3.0, lambda io: (upright(io), io.ch.update({6: 1500}))),
                   (seen("→ HOLD_DESK", 2), 0, idle),
                   (lambda io: count("[스캔] z_desk=") > marks["scans"], 1.0, ch(7, 1000)),
                   (lambda io: io.starts, 0.5, idle)], 120.0)
        gap = io.sent[0][0] - io.stops[0]
        damps = [x for x in io.sent if not x[3].any()]
        assert 0.35 < off0 < 0.40 and len(io.stops) == 1 and gap < 0.060 and marks["auto"], (off0, gap, marks)
        assert env.reason is None and env.in_goal("blue") and "red" not in env.robot_touched and count("[DAMP_LATCH]") == 1 and count("CH7 Damping"), (env.reason, lines[-10:])
        assert len(damps) >= R.DAMP_COUNT and all((kd == R.DAMPING_KD).all() for *_, kd in damps) and io.n == 0 and len(io.starts) == 1 and not io.sup.stopped
        print(f"[점검 3] 보행 직립(|q-ready| {off0:.2f} rad) → 트리거 → {gap * 1000:.0f} ms 인계 → 자동 스캔 → push blue 안착 → OFF 직립 → 재ON 재숙임·재스캔 → CH7=1000 Damping·발행자 0·sim2real 복구, 낙상 0")

        # 점검 4: CH8=2000 대체 스위치 + 같은 io로 두 번째 인계
        io = build(["--trigger-ch", "8", "--trigger-us", "2000"])
        drive(io, [(at(0.5), 0, ch(6, 1500)), (at(1.5), 0, lambda io: (io.stops and sys.exit("CH6에 반응함"), io.ch.update({6: 1000, 8: 2000}))),
                   (lambda io: io.sent, 3.0, ch(7, 1000)), (lambda io: io.starts, 0.5, lambda io: io.ch.update({7: 2000, 8: 1000})),
                   (at(0), 0.5, lambda io: (setattr(io.sensors.cam, "scan", dict(id=1)), io.ch.update({8: 2000}))), (lambda io: len(io.stops) == 2, 4.0, idle),
                   (at(0), 0, lambda io: marks.update(second=count("[DAMP_LATCH]"), live=io.sent[-1][3].any())), (at(0), 0, ch(7, 1000)), (lambda io: len(io.starts) == 2, 0.2, idle)], 40.0)
        assert marks["second"] == 1 and marks["live"] and io.n == 0 and io.sensors.cam.scan is None, (marks, lines[-10:])
        print("[점검 4] --trigger-ch 8 --trigger-us 2000: CH6 무시, CH8 상승 에지로 인계 2회 (두 번째에 이전 RC 래치·스캔 회신 없음)")
    R.say = say
    print("[점검] 모두 통과")


def yaml_walk():  # 점검용: 공식 walk_natural 기본 자세 (R.find_official과 같은 설치 위치 기준)
    import yaml
    path = R.find_official("k1_config").parents[1] / "assets/k1/locomotion/velocity/walk_natural/params/sim2real.yaml"
    return yaml.safe_load(path.read_text())["joint_properties"]


def place(mujoco, env, q):  # 점검용: 관절각 q로 놓고 발바닥 높이를 유지한다
    d = env.d; feet = lambda: min(d.body(f"{s}_ankle_roll_link").xpos[2] for s in ("left", "right"))
    z0 = feet(); d.qpos[env.qadr] = q; mujoco.mj_forward(env.m, d); d.qpos[2] -= feet() - z0; mujoco.mj_forward(env.m, d)


def main():
    args = parse_args()
    if args.self_check: return self_check(args)
    if args.mode == "real" and (not args.confirm_sling_estop or os.environ.get(R.ARM_ENV) != R.ARM_VALUE):
        raise SystemExit(f"[거부] --mode real 은 --confirm-sling-estop 과 환경변수 {R.ARM_ENV}={R.ARM_VALUE} 가 필요합니다")
    bow = bow_args_of(args)
    kin = R.Kin(*(R.find_official(key, getattr(args, key)) for key in R.FILES)); ctrl = R.Controller(bow.weights, kin)
    io = R.RosIO(bow, kin)
    try:
        from ai_sapiens_interfaces.msg import ModeStatus
        supervisor = Supervisor(args, bow, kin, ctrl, io)
        io.node.create_subscription(ModeStatus, MODE_TOPIC, supervisor.on_mode, 10)  # sim2real 발행 QoS와 같은 depth 10
        supervisor.serve()
    finally: io.close()


if __name__ == "__main__": main()
