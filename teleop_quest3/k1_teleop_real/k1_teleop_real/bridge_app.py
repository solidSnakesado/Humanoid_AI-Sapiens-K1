"""안전 브리지 본체. 기본(--mode dry-run)은 명령 토픽 발행 경로가 존재하지 않는 드라이런.

입력: ROS 구독(/joint_states, RC, mode_status) 또는 --sim-plant(가상 로봇) + 프런트엔드 UDP.
출력: JSONL 로그, (선택) /k1_teleop/ 토픽, 프런트엔드로 되돌리는 UDP 상태.
3단계 --mode real: real_interlock 6중 인터락 통과 후에만 ros_command_publisher 를 (지연 import 로) 생성한다.
종료(Ctrl+C/Ctrl+Z/Ctrl+\\/SIGTERM/터미널 닫힘/예외) 시 실기 모드는 반드시 Damping 프레임 10회를 발행한 뒤 ROS 컨텍스트를 종료한다.
"""
import signal
import threading
import time
from dataclasses import replace

from . import ipc, paths, real_interlock
from .collision_guard import CollisionGuard
from .dryrun_sink import DryRunPublisher, JsonlLogger
from .joint_registry import (JointMismatch, JointRegistry, four_way_check, load_controller_joints_yaml,
                             load_mjcf_joint_names, load_robot_joint_order, load_upper_body)
from .limits import LimitTable, get_level, load_config, parse_mjcf_limits
from .lower_body import load_ready_tables
from .rc_status import RcSnapshot
from .safety_core import SafetyCore
from .sim_plant import SimPlant


def build_core(controller_joints, level_name, arm, lower_mode="hold", require_damping_mode=False):
    """이름 기반으로 코어 구성. 4자 일치 검증 중 joint_states 항목은 호출자가 별도로 수행."""
    cfg = load_config(paths.CONFIG_DIR / "safety_levels.yaml")
    upper = load_upper_body(paths.CONFIG_DIR / "upper_body_joints.yaml")
    reg = JointRegistry(controller_joints, upper)
    limits = LimitTable(parse_mjcf_limits(paths.MJCF_K1), cfg["common"])
    guard = CollisionGuard(paths.MJCF_K1, reg.controller_joints)
    kp, kd, ready = load_ready_tables(paths.K1_CONFIG)
    allowed = ("left", "right") if arm == "both" else (arm,)
    core = SafetyCore(reg, limits, get_level(cfg, level_name), cfg["common"], guard, (kp, kd, ready),
                      allowed_arms=allowed, lower_mode=lower_mode, ready_q=ready,
                      require_damping_mode=require_damping_mode)
    return core, reg, cfg


def healthy_rc():
    """--sim-plant 전용 가짜 RC 상태 (ROS 로 발행하지 않고 코어에 직접 주입)"""
    return RcSnapshot(estop_active=False, estop_released=True, rc_link_ok=True, is_control_input_safe=True,
                      status_data_valid=True, realtime_tick=0, crsf_failsafe=0, crsf_link_quality=100,
                      channels={7: 1500}, channel_valid={7: True})


EXIT_FLUSH_S = 0.2   # 종료 Damping 이 전송 큐를 빠져나가기 전에 ROS 세션이 닫히지 않도록 대기
# 터미널 닫힘(HUP)·Ctrl+\\(QUIT)·Ctrl+Z(TSTP)도 Damping 없이 죽거나 멈추면 컨트롤러가 마지막 강성 명령을 계속 적용한다
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGTSTP)

NOISY = {"workspace_block", "collision_block", "collision_slow", "freeze"}


class FrontendInbox:
    """UDP 수신 검증: 유효 메시지는 마지막 것만 유지, 무효는 개수만 센다."""

    def __init__(self, link, allowed):
        self.link, self.allowed, self.invalid, self.valid, self.last_seq = link, set(allowed), 0, 0, None

    def poll(self):
        last = None
        for t, raw in self.link.recv_all():
            try:
                msg = ipc.decode_target(raw, self.allowed)
            except ipc.IpcError:
                self.invalid += 1
                continue
            self.valid += 1
            last = (t, msg)
        return last


class _Stop:
    """STOP_SIGNALS 를 예외가 아닌 플래그로만 처리 → 루프가 정상 종료하고 finally 에서 Damping 후 ROS 를 종료한다.
    (rclpy 의 자체 SIGINT 핸들러는 init_ros_no_signal() 로 끈다. 종료 처리 중 반복 Ctrl+C 도 무해하다.)"""

    def __init__(self):
        self.flag, self.sig, self._old = False, None, {}

    def _handler(self, signum, _frame):
        self.flag, self.sig = True, signum

    def install(self):
        for s in STOP_SIGNALS:
            try:
                self._old[s] = signal.signal(s, self._handler)
            except ValueError:   # 메인 스레드가 아님
                pass

    def restore(self):
        for s, h in self._old.items():
            signal.signal(s, h)


def run_bridge(args, ros_factory=None):
    """args: mode, level, arm, duration, endpoint, sim_plant, dry_run_topic, log_dir, allow_yaml_joints, confirm_gantry.
    ros_factory: 시험용 주입(기본 _start_ros)."""
    mode = getattr(args, "mode", None)
    if mode not in ("dry-run", "real"):
        raise SystemExit(f"알 수 없는 --mode: {mode!r} (dry-run | real)")
    if mode == "real":
        real_interlock.require_static(args)   # 인터락 1~5: ROS 접속·발행자 생성 전에 거부
    stop = _Stop()
    try:
        ros = None if args.sim_plant else (ros_factory or _start_ros)(args)
        try:
            return _run_with_ros(args, mode == "real", ros, stop)
        finally:
            if ros:
                ros["shutdown"]()
    except KeyboardInterrupt:   # 신호 핸들러 설치 전(시작 단계) Ctrl+C: 이때는 발행자가 존재하지 않는다
        print("[bridge] 시작 중 중단(Ctrl+C): 명령은 발행되지 않았습니다", flush=True)
        return None
    finally:
        stop.restore()   # ROS 종료까지 끝난 뒤 복원: 종료 중 두 번째 Ctrl+C 가 전송을 끊지 않는다


def _real_preflight(ros, cfg, controller_joints):
    """인터락 6: 구독 연결 후, 발행자 생성 전 런타임 점검. 실패 시 한글 사유와 함께 거부."""
    ri, counts = real_interlock, []
    for i in range(ri.PRECHECK_SAMPLES):
        counts.append(ros["pubs"]())
        if i + 1 < ri.PRECHECK_SAMPLES:
            time.sleep(ri.PRECHECK_GAP_S)
    fails = ri.check_runtime(publisher_counts=counts, controller_joints=controller_joints, js_names=ros["js_names"],
                             k1_order=load_robot_joint_order(paths.K1_CONFIG),
                             mjcf_names=load_mjcf_joint_names(paths.MJCF_K1), rc=ros["rc"](),
                             damping_switch=cfg["common"]["damping_switch"])
    if fails:
        ri.refuse(fails)


def _halt_real(core, now, logger, why):
    core.force_damp(now, why)
    logger.event(now, "real_publish_halted", why)
    print(f"[경고] 실기 발행 중단·DAMP_LATCH: {why}", flush=True)


def _real_tick(pub, core, frame, now, ros, logger, st):
    """실기 발행 1틱: 이중 발행자 감시(0.5 s) → DAMP_LATCH 면 Damping 10프레임 후 중단 → 아니면 검증된 프레임 발행"""
    from .ros_command_publisher import WATCH_PERIOD_S, FrameRejected
    if pub.halted:
        return
    meas = core.js[0] if core.js else None
    if now - st["watch"] >= WATCH_PERIOD_S:
        st["watch"] = now
        why = pub.watch(ros["pubs"], meas)
        if why:
            return _halt_real(core, now, logger, why)
    if core.sm.damped:
        n = pub.publish_emergency_damping(meas)
        logger.event(now, "emergency_damping", f"{core.sm.reason} sent={n}")
        return print(f"[bridge] DAMP_LATCH({core.sm.reason}) → Damping {n}회 발행 후 발행 중단", flush=True)
    try:
        pub.publish(frame, meas)
    except FrameRejected as ex:
        _halt_real(core, now, logger, f"publish_rejected:{ex}")


def _run_with_ros(args, real, ros, stop):
    if ros:
        controller_joints, tap, node, publisher_count = ros["joints"], ros["tap"], ros["node"], ros["pubs"]
    else:
        controller_joints = load_controller_joints_yaml(paths.CONTROLLERS_YAML)
        tap, node, publisher_count = None, None, None
    core, reg, cfg = build_core(controller_joints, args.level, args.arm, require_damping_mode=False)
    if real:
        _real_preflight(ros, cfg, controller_joints)
    four_way_check(controller_joints, ros["js_names"] if ros else controller_joints,
                   load_robot_joint_order(paths.K1_CONFIG), load_mjcf_joint_names(paths.MJCF_K1))
    dt = 1.0 / cfg["common"]["control_rate_hz"]
    link = ipc.UdpLink(ipc.PORT_A_TO_B, ipc.PORT_B_TO_A)
    inbox = FrontendInbox(link, reg.upper_all)
    logger = JsonlLogger(args.log_dir or paths.LOG_DIR, "bridge")
    dr_pub = None
    if args.dry_run_topic and ros:
        from ai_sapiens_interfaces.msg import JointImpedanceCommand
        dr_pub = DryRunPublisher(node, JointImpedanceCommand, reg, args.dry_run_topic)
    plant = SimPlant(reg.controller_joints, core_ready(core)) if args.sim_plant else None
    pub, rst = None, {"watch": 0.0}
    stop.install()
    t_start = next_t = time.monotonic()
    n, last_pub_check, base_pubs, last_ev = 0, 0.0, None, {}
    try:
        if real:
            real_interlock.disarm()   # 인터락 파일은 일회용: 통과 직후 소모(재시작 = 재무장)
            pub = ros["make_publisher"](reg, core)   # 실기 발행자는 여기서만, 인터락 통과 후에만 생성된다
        print(f"[bridge] {'REAL 실기' if real else 'dry-run'} 시작 level={args.level} arm={args.arm} "
              f"sim_plant={bool(plant)} log={logger.path}", flush=True)
        while not stop.flag and (args.duration <= 0 or time.monotonic() - t_start < args.duration):
            now = time.monotonic()
            if plant:
                core.feed_joint_state(now, *plant.q_v_e())
                core.feed_rc(now, replace(healthy_rc(), realtime_tick=n % 32768))
            else:
                _feed_ros(core, tap, now)
            fe = inbox.poll()
            if fe:
                core.feed_frontend(fe[0], fe[1])
            frame = core.step(now)
            if plant:
                plant.step(frame, dt)
            if n % 2 == 0:
                link.send(core.status(now))
            logger.frame(now, frame, None)
            for ev in core.events:   # 반복 차단 이벤트는 종류별 1초에 1회만 기록/출력 (카운터는 전부 집계)
                if ev[1] in NOISY and now - last_ev.get(ev[1], -9.0) < 1.0:
                    continue
                last_ev[ev[1]] = now
                logger.event(*ev)
                print(f"[event] {ev[1]} {ev[2]}", flush=True)
            core.events.clear()
            if dr_pub:
                dr_pub.publish(frame)
            if pub:
                _real_tick(pub, core, frame, now, ros, logger, rst)
            elif publisher_count and now - last_pub_check > 1.0:
                last_pub_check = now
                cnt = publisher_count()
                base_pubs = cnt if base_pubs is None else base_pubs
                if cnt != base_pubs:
                    logger.event(now, "publisher_count_changed", f"{base_pubs}->{cnt}")
                    print(f"[경고] 명령 토픽 발행자 수 변화 {base_pubs}->{cnt}", flush=True)
            n += 1
            next_t += dt
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if pub is not None:   # 실기: 어떤 종료 경로든 ROS 종료 '전에' Damping 10회. print 보다 먼저(터미널이 죽었을 수 있다)
            try:
                sent = pub.publish_emergency_damping(core.js[0] if core.js else None)
                time.sleep(EXIT_FLUSH_S)
                logger.event(time.monotonic(), "exit_damping", f"sent={sent} errors={len(pub.errors)}")
                print(f"[bridge] 종료 Damping 프레임 {sent}회 발행(kp=0 kd=3 ff=0) 후 ROS 종료", flush=True)
            except BaseException as ex:   # 비상 경로: 어떤 예외도 이후 정리를 막지 않는다
                print(f"[경고] 종료 Damping 발행 실패: {ex!r}", flush=True)
        if stop.flag:
            print(f"[bridge] 종료 신호 수신(signal {stop.sig})", flush=True)
        logger.event(time.monotonic(), "shutdown", f"ticks={n} state={core.sm.state.value} cmd_topic_publishers={base_pubs}")
        logger.close()
        link.close()
        if real:
            real_interlock.disarm()
    print(f"[bridge] 종료 ticks={n} state={core.sm.state.value} 이벤트={core.counters}", flush=True)
    return core


def core_ready(core):
    return dict(core.ready_target)


def _feed_ros(core, tap, now):
    try:
        js = tap.poll_joint_state()
    except JointMismatch as ex:
        core.report_fault(f"joint_names:{ex}")
        js = None
    if js:
        core.feed_joint_state(js[0], js[1], js[2], js[3])
    rc = tap.poll_rc()
    if rc:
        core.feed_rc(rc[0], rc[1])
    mode = tap.poll_mode()
    if mode:
        core.feed_mode(mode[0], mode[1])


def _start_ros(args):
    """ROS 2 연결. 컨트롤러 joints 는 읽기 전용 파라미터 조회, 실패 시 --allow-yaml-joints 에서만 YAML 대체.
    구독 전용 — 실기 발행자는 make_publisher() 가 (인터락 통과 후) 따로 만든다."""
    from rclpy.executors import SingleThreadedExecutor
    from .ros_state_tap import configure_zenoh_client, init_ros_no_signal, make_node, safe_ros_shutdown
    real = getattr(args, "mode", "dry-run") == "real"
    configure_zenoh_client(args.endpoint)
    init_ros_no_signal()
    node = make_node("k1_safety_bridge_real" if real else "k1_safety_bridge_dryrun")
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    try:
        return _start_ros_body(args, real, node, ex)
    except BaseException:   # 시작 단계 실패/Ctrl+C: 컨텍스트 정리 (발행자는 아직 없다)
        safe_ros_shutdown(node, ex, None)
        raise


def make_real_publisher(node, reg, core):
    """실기 발행자 생성 (인터락 통과 후에만 호출됨). 노드의 명령 토픽 잠금을 생성 순간에만 연다."""
    from .ros_command_publisher import RealCommandPublisher   # 실기 모드에서만 import
    node.command_topic_unlocked = True
    try:
        return RealCommandPublisher(node, reg, core.kp_final, core.c["kd_min"], core.lv.delta_cmd, core.c["damping_kd"])
    finally:
        node.command_topic_unlocked = False


def _start_ros_body(args, real, node, ex):
    from .ros_state_tap import StateTap, publisher_info, read_controller_joints, safe_ros_shutdown

    def spin_until(fut, timeout):
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            ex.spin_once(timeout_sec=0.05)
        return fut.done()

    try:
        joints = read_controller_joints(node, spin_until)
        src = "param"
    except (TimeoutError, ValueError):
        if not args.allow_yaml_joints:
            raise SystemExit("컨트롤러 joints 파라미터 조회 실패 (--allow-yaml-joints 로만 YAML 대체 허용)")
        joints, src = load_controller_joints_yaml(paths.CONTROLLERS_YAML), "yaml-fallback"
    print(f"[bridge] controller joints source={src} n={len(joints)}", flush=True)
    tap = StateTap(node, joints)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    end = time.monotonic() + 15.0
    names = None
    while time.monotonic() < end and names is None:
        if tap._js is not None:
            names = list(tap._js.name)
        time.sleep(0.05)
    if names is None:
        raise SystemExit("/joint_states 수신 없음")
    if real:   # 사전 점검용 RC 상태 (없으면 인터락 6 이 거부)
        end = time.monotonic() + 5.0
        while time.monotonic() < end and tap.latest_rc() is None:
            time.sleep(0.05)

    def shutdown():
        safe_ros_shutdown(node, ex, th)   # 스핀 스레드 join 후 정리, 중복 rclpy.shutdown() 오류 방지

    return {"joints": joints, "tap": tap, "node": node, "js_names": names, "shutdown": shutdown,
            "pubs": lambda: len(publisher_info(node)), "rc": tap.latest_rc,
            "make_publisher": lambda reg, core: make_real_publisher(node, reg, core)}
