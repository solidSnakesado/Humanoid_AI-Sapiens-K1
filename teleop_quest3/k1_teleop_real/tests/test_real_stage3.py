"""3단계 실기 발행: 6중 인터락 / 최종 검증 발행자 / 이중 발행자 / SIGINT→Damping 시험.
모두 오프라인: ROS 그래프에 접속하지 않고(가짜 노드·가짜 탭), K1(192.168.10.80)과 통신하지 않는다."""
import math
import os
import signal
import sys
import time
import types
from dataclasses import replace

import pytest
from helpers import Loop, target_msg
from k1_teleop_real import bridge_app, paths, real_interlock as ri, ros_command_publisher as rcp
from k1_teleop_real.bridge_app import build_core, healthy_rc, run_bridge
from k1_teleop_real.joint_registry import (load_controller_joints_yaml, load_mjcf_joint_names,
                                           load_robot_joint_order)
from k1_teleop_real.limits import load_config
from k1_teleop_real.ros_command_publisher import FrameRejected, RealCommandPublisher
from k1_teleop_real.safety_core import CommandFrame

CJ = load_controller_joints_yaml(paths.CONTROLLERS_YAML)
KC, MJ = load_robot_joint_order(paths.K1_CONFIG), load_mjcf_joint_names(paths.MJCF_K1)
CFG = load_config(paths.CONFIG_DIR / "safety_levels.yaml")
SW = CFG["common"]["damping_switch"]
T0 = 1_000_000.0


# ----------------------------------------------------------------------------- 인터락 1~5 (정적)
def good_args(**kw):
    a = dict(mode="real", level="L1", arm="left", sim_plant=False, dry_run_topic=None, allow_yaml_joints=False,
             confirm_gantry=True)
    a.update(kw)
    return types.SimpleNamespace(**a)


GOOD_ENV = {ri.ARM_ENV: ri.ARM_VALUE}


@pytest.fixture
def armed(tmp_path):
    f = tmp_path / ".real_arm_interlock"
    ri.write_interlock(f, now=T0)
    return f


def static(armed, args=None, env=None, now=T0 + 1, **kw):
    return ri.check_static(args or good_args(), GOOD_ENV if env is None else env, now, interlock_path=armed, **kw)


def test_static_all_pass(armed):
    assert static(armed) == []


def test_approved_hash_matches_current_yaml():
    """승인 해시 파일은 현재 L1 승인 safety_levels.yaml 과 일치해야 한다 (한계값을 바꾸면 재승인 필요)."""
    assert ri.check_safety_hash() is None


@pytest.mark.parametrize("kw,tag", [
    ({"args": good_args(mode="dry-run")}, "[1]"), ({"args": good_args(mode=None)}, "[1]"),
    ({"args": good_args(level="L2")}, "[1]"), ({"args": good_args(arm="both")}, "[1]"),
    ({"args": good_args(sim_plant=True)}, "[1]"), ({"args": good_args(dry_run_topic="/k1_teleop/x")}, "[1]"),
    ({"args": good_args(allow_yaml_joints=True)}, "[1]"),
    ({"env": {}}, "[2]"), ({"env": {ri.ARM_ENV: "yes"}}, "[2]"), ({"env": {ri.ARM_ENV: ri.ARM_VALUE.lower()}}, "[2]"),
    ({"args": good_args(confirm_gantry=False)}, "[4]"), ({"args": types.SimpleNamespace(mode="real", level="L1", arm="left")}, "[4]"),
    ({"args": good_args(confirm_gantry=1)}, "[4]"),
])
def test_static_rejects(armed, kw, tag):
    fails = static(armed, **kw)
    assert fails and any(f.startswith(tag) for f in fails), fails


def test_static_missing_publisher_module(armed, tmp_path):
    assert any(f.startswith("[1]") for f in static(armed, module_path=tmp_path / "nope.py"))


def test_interlock_missing_expired_future(armed, tmp_path):
    assert any(f.startswith("[3]") and "없음" in f for f in ri.check_static(
        good_args(), GOOD_ENV, T0, interlock_path=tmp_path / "missing"))
    assert static(armed, now=T0 + 599) == []
    exp = static(armed, now=T0 + 601)
    assert any(f.startswith("[3]") and "만료" in f for f in exp), exp
    assert any(f.startswith("[3]") for f in static(armed, now=T0 - 60))   # 미래에 생성된 파일


def test_interlock_forged_forms(tmp_path):
    f = tmp_path / "il"
    for body in ("garbage", "{}", '{"created": 1, "expires": 2, "yaml_sha256": "x"}'):
        f.write_text(body)
        os.chmod(f, 0o600)
        assert ri.check_interlock_file(f, now=T0)
    ri.write_interlock(f, now=T0)
    import json
    d = json.loads(f.read_text())
    d["expires"] = T0 + 36000          # 유효기간 임의 연장 위조
    f.write_text(json.dumps(d))
    assert "10분 초과" in ri.check_interlock_file(f, now=T0 + 1)
    ri.write_interlock(f, now=T0)
    os.chmod(f, 0o666)
    assert "권한" in ri.check_interlock_file(f, now=T0 + 1)
    os.chmod(f, 0o600)
    link = tmp_path / "link"
    link.symlink_to(f)
    assert ri.check_interlock_file(link, now=T0 + 1)


def test_interlock_bound_to_yaml_version(armed, tmp_path):
    other = tmp_path / "safety_levels.yaml"
    other.write_text((paths.CONFIG_DIR / "safety_levels.yaml").read_text() + "\n# 변경\n")
    assert any(f.startswith("[3]") and "다른 버전" in f for f in static(armed, yaml_path=other))


def test_hash_mismatch_and_missing(armed, tmp_path):
    bad = tmp_path / "safety_levels.yaml"
    bad.write_text((paths.CONFIG_DIR / "safety_levels.yaml").read_text().replace("v_max: 0.3", "v_max: 3.0"))
    assert any(f.startswith("[5]") and "불일치" in f for f in static(armed, yaml_path=bad))
    assert any(f.startswith("[5]") for f in static(armed, hash_path=tmp_path / "none.sha256"))
    junk = tmp_path / "j.sha256"
    junk.write_text("zzz  safety_levels.yaml")
    assert any(f.startswith("[5]") for f in static(armed, hash_path=junk))
    with pytest.raises(SystemExit):   # 승인되지 않은 yaml 로는 무장 자체가 거부
        ri.write_interlock(tmp_path / "x", now=T0, yaml_path=bad)


def test_require_static_prints_korean_reason(armed):
    with pytest.raises(SystemExit) as ei:
        ri.require_static(good_args(confirm_gantry=False), env={}, interlock_path=armed, now=T0 + 1)
    msg = str(ei.value)
    assert "발행자를 만들지 않고" in msg and "[2]" in msg and "[4]" in msg


def test_arm_script_roundtrip(tmp_path):
    import subprocess
    env = dict(os.environ, HOME=str(tmp_path))
    r = subprocess.run(["bash", str(paths.PKG_ROOT / "scripts/arm_real_interlock.sh")], input="WRONG\n", text=True,
                       capture_output=True, env=env, timeout=30)
    assert r.returncode != 0 and not (tmp_path / "k1_real_ws/.real_arm_interlock").exists()
    env["K1_PY"] = sys.executable
    r = subprocess.run(["bash", str(paths.PKG_ROOT / "scripts/arm_real_interlock.sh")], input=ri.ARM_VALUE + "\n",
                       text=True, capture_output=True, env=env, timeout=30)
    f = tmp_path / "k1_real_ws/.real_arm_interlock"
    assert r.returncode == 0 and f.exists() and ri.check_interlock_file(f, now=time.time()) is None
    assert "export K1_REAL_ARM" in r.stdout                  # 환경변수는 사용자가 직접 설정하도록 안내만
    subprocess.run(["bash", str(paths.PKG_ROOT / "scripts/arm_real_interlock.sh"), "disarm"], env=env, timeout=30)
    assert not f.exists()
    r = subprocess.run(["bash", str(paths.PKG_ROOT / "scripts/run_real_bridge.sh"),
                        "--endpoint", "127.0.0.1:1"], capture_output=True, text=True,
                       env=dict(os.environ, HOME=str(tmp_path), K1_REAL_ARM=""), timeout=30)
    assert r.returncode != 0 and "arm_real_interlock.sh" in r.stderr   # 래퍼는 자동 무장하지 않는다


# ----------------------------------------------------------------------------- 인터락 6 (런타임)
def runtime(**kw):
    a = dict(publisher_counts=[0, 0, 0], controller_joints=CJ, js_names=list(reversed(CJ)), k1_order=KC, mjcf_names=MJ,
             rc=healthy_rc(), damping_switch=SW)
    a.update(kw)
    return ri.check_runtime(**a)


def test_runtime_pass():
    assert runtime() == []


@pytest.mark.parametrize("kw,needle", [
    ({"publisher_counts": [1, 1, 1]}, "발행자"), ({"publisher_counts": [0, 0, 1]}, "발행자"), ({"publisher_counts": []}, "발행자"),
    ({"js_names": CJ[:-1]}, "이름 불일치"), ({"js_names": CJ + ["x"]}, "이름 불일치"), ({"controller_joints": CJ[:-1]}, "관절"),
    ({"rc": None}, "수신 없음"), ({"rc": replace(healthy_rc(), estop_active=True)}, "E-Stop"),
    ({"rc": replace(healthy_rc(), estop_released=False)}, "E-Stop"), ({"rc": replace(healthy_rc(), rc_link_ok=False)}, "링크"),
    ({"rc": replace(healthy_rc(), is_control_input_safe=False)}, "불안전"),
    ({"rc": replace(healthy_rc(), status_data_valid=False)}, "무효"),
    ({"rc": replace(healthy_rc(), channels={})}, "CH7"), ({"rc": replace(healthy_rc(), channel_valid={7: False})}, "CH7"),
])
def test_runtime_rejects(kw, needle):
    fails = runtime(**kw)
    assert fails and all(f.startswith("[6]") for f in fails) and any(needle in f for f in fails), fails


@pytest.mark.parametrize("us,rejected", [(1000, True), (950, True), (1050, True), (1051, False), (1500, False), (949, False)])
def test_runtime_ch7_damping_band(us, rejected):
    fails = runtime(rc=replace(healthy_rc(), channels={7: us}))
    assert bool(fails) == rejected
    if rejected:
        assert "SC 스위치를 가운데(1500)로 옮겨 주세요" in fails[0] and "다시 1000으로 내리면 즉시 Damping" in fails[0]


# ----------------------------------------------------------------------------- 발행자 단위 (가짜 노드)
class FakeMsg:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None)
        self.positions = self.feedforward = self.kp = self.kd = None


class FakePub:
    def __init__(self, node):
        self.node = node

    def publish(self, msg):
        if self.node.dead:
            raise RuntimeError("context is not valid")
        self.node.log.append(("msg", list(msg.positions), list(msg.feedforward), list(msg.kp), list(msg.kd)))


class FakeNode:
    def __init__(self):
        self.log, self.dead, self.created = [], False, []

    def create_publisher(self, msg_type, topic, qos, **kw):
        self.created.append((msg_type, topic, qos))
        return FakePub(self)

    def msgs(self):
        return [e for e in self.log if e[0] == "msg"]


def make_pub(node=None, sleep=None, **kw):
    core, reg, cfg = build_core(CJ, "L1", "left")
    node = node or FakeNode()
    pub = RealCommandPublisher(node, reg, core.kp_final, core.c["kd_min"], core.lv.delta_cmd, core.c["damping_kd"],
                               msg_type=FakeMsg, sleep=sleep or (lambda s: None), **kw)
    return pub, node, core, reg


def good_frame(core, scale=0.5):
    q = dict(core.ready_target)
    return CommandFrame(dict(q), {n: core.kp_final[n] * scale for n in CJ}, {n: core.kd_final[n] for n in CJ},
                        {n: 0.0 for n in CJ}, "x"), q


def is_damping(m, meas=None, kd=3.0):
    _, pos, ff, kp, kd_ = m
    return len(pos) == 23 and all(x == 0.0 for x in ff) and all(x == 0.0 for x in kp) and all(x == kd for x in kd_) \
        and (meas is None or pos == [meas[n] for n in CJ])


def test_publisher_topic_qos_and_normal_publish():
    pub, node, core, reg = make_pub()
    (mt, topic, qos), = node.created
    assert topic == "/joint_group_impedance_controller/commands" and mt is FakeMsg
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy
    assert qos.reliability == ReliabilityPolicy.RELIABLE and qos.durability == DurabilityPolicy.VOLATILE
    assert qos.history == HistoryPolicy.KEEP_LAST and qos.depth == 10
    fr, q = good_frame(core)
    pub.publish(fr, q)
    (m,) = node.msgs()
    assert len(m[1]) == len(m[2]) == len(m[3]) == len(m[4]) == 23 and not pub.halted
    assert m[1] == [q[n] for n in CJ]     # 컨트롤러 순서 배열 (이름으로 구성)


def bad(core, how):
    fr, q = good_frame(core)
    n_up, n_lo = core.reg.upper["left"][0], core.reg.lower[0]
    if how == "ff":
        fr.ff[n_lo] = 0.1
    elif how == "nan_pos":
        fr.positions[n_lo] = float("nan")
    elif how == "inf_kp":
        fr.kp[n_lo] = float("inf")
    elif how == "kp_over":
        fr.kp[n_lo] = core.kp_final[n_lo] + 1.0
    elif how == "kp_neg":
        fr.kp[n_lo] = -0.1
    elif how == "kd_low":
        fr.kd[n_lo] = 0.5
    elif how == "kd_zero":
        fr.kd[n_lo] = 0.0
    elif how == "delta":
        fr.positions[n_up] = q[n_up] + core.lv.delta_cmd + 0.02
    elif how == "missing":
        del fr.positions[n_lo]
    elif how == "extra":
        fr.positions["head_joint"] = 0.0
    elif how == "meas_none":
        q = None
    return fr, q


@pytest.mark.parametrize("how", ["ff", "nan_pos", "inf_kp", "kp_over", "kp_neg", "kd_low", "kd_zero", "delta", "missing",
                                 "extra", "meas_none"])
def test_publish_rejects_unsafe_frame_and_sends_damping(how):
    pub, node, core, reg = make_pub()
    fr, q = bad(core, how)
    meas = core.ready_target
    with pytest.raises(FrameRejected):
        pub.publish(fr, q)
    ms = node.msgs()
    assert len(ms) == 10 and all(is_damping(m) for m in ms)          # 불안전 프레임은 한 번도 나가지 않고 Damping 10회
    assert pub.halted and pub.latch_reason.startswith("frame_rejected")
    good, _ = good_frame(core)
    with pytest.raises(FrameRejected):                                 # 래치 후에는 정상 프레임도 거부
        pub.publish(good, meas)
    assert len(node.msgs()) == 10


def test_publish_rejects_wrong_length(monkeypatch):
    pub, node, core, reg = make_pub()
    real = reg.build_arrays
    monkeypatch.setattr(reg, "build_arrays", lambda *a: tuple(x[:-1] for x in real(*a)))
    fr, q = good_frame(core)
    with pytest.raises(FrameRejected, match="22"):
        pub.publish(fr, q)
    assert len(node.msgs()) == 10 and all(is_damping(m) for m in node.msgs())


def test_lower_body_and_boundary_delta_ok():
    pub, node, core, reg = make_pub()
    fr, q = good_frame(core)
    fr.positions[reg.upper["left"][0]] = q[reg.upper["left"][0]] + core.lv.delta_cmd   # 정확히 경계
    fr.positions[reg.lower[0]] = q[reg.lower[0]] + 1.0    # 하체는 delta 검사 대상 아님
    pub.publish(fr, q)
    assert len(node.msgs()) == 1


def test_emergency_damping_params_and_values():
    sleeps = []
    pub, node, core, reg = make_pub(sleep=sleeps.append)
    meas = {n: 0.1 * i for i, n in enumerate(CJ)}
    assert pub.publish_emergency_damping(meas) == 10
    ms = node.msgs()
    assert len(ms) == 10 and all(is_damping(m, meas) for m in ms)
    assert sleeps == [0.01] * 9 and pub.halted
    node.log.clear()
    assert pub.publish_emergency_damping(meas, count=3, period_s=0.5) == 3 and len(node.msgs()) == 3


def test_emergency_damping_tolerates_missing_meas_and_dead_context():
    pub, node, core, reg = make_pub()
    node.dead = True                       # 컨텍스트 이미 종료: 예외 없이 시도만 기록
    assert pub.publish_emergency_damping({CJ[0]: float("nan")}) == 0 and len(pub.errors) == 10
    node.dead = False
    pub2, node2, *_ = make_pub()
    pub2.publish_emergency_damping(None)
    assert all(is_damping(m) and all(math.isfinite(x) for x in m[1]) for m in node2.msgs())


def test_watch_dual_publisher():
    pub, node, core, reg = make_pub()
    q = core.ready_target
    assert pub.watch(lambda: 1, q) is None and pub.watch(lambda: 0, q) is None and not node.log
    why = pub.watch(lambda: 2, q)
    assert why == "dual_publisher:2" and pub.halted and len(node.msgs()) == 10 and all(is_damping(m, q) for m in node.msgs())


# ----------------------------------------------------------------------------- run_bridge 통합 (가짜 ROS)
class FakeTap:
    def __init__(self, q0, hook=None, rc=None):
        self.q0, self.hook, self.n, self.rc = q0, hook, 0, rc or healthy_rc()

    def poll_joint_state(self):
        self.n += 1
        if self.hook:
            self.hook(self.n)
        z = {k: 0.0 for k in self.q0}
        return time.monotonic(), dict(self.q0), dict(z), dict(z)

    def poll_rc(self):
        return time.monotonic(), replace(self.rc, realtime_tick=self.n % 32768)

    def poll_mode(self):
        return None


class FakeRos:
    """run_bridge 에 주입되는 ROS 대역. 호출 순서를 log 에 남긴다."""

    def __init__(self, hook=None, rc=None, js_names=None, pubs=lambda calls: 0):
        self.node, self.calls, self.made, self.order = FakeNode(), 0, [], []
        q0 = build_core(CJ, "L1", "left")[0].ready_target
        self.tap, self.pubs_fn, self.rc, self.js_names, self.shutdown_snapshot = FakeTap(q0, hook, rc), pubs, rc, \
            js_names or list(CJ), None

    def __call__(self, args):
        node = self.node

        def pubs():
            self.calls += 1
            return self.pubs_fn(self.calls)

        def shutdown():
            self.order.append("ros_shutdown")
            self.shutdown_snapshot = list(node.msgs())

        def make_publisher(reg, core):
            self.order.append("make_publisher")
            p = RealCommandPublisher(node, reg, core.kp_final, core.c["kd_min"], core.lv.delta_cmd, core.c["damping_kd"],
                                     msg_type=FakeMsg)
            self.made.append(p)
            return p

        return {"joints": CJ, "tap": self.tap, "node": node, "js_names": self.js_names, "shutdown": shutdown, "pubs": pubs,
                "rc": lambda: self.tap.rc, "make_publisher": make_publisher}


@pytest.fixture
def real_env(tmp_path, monkeypatch):
    f = tmp_path / ".il"
    monkeypatch.setattr(ri, "INTERLOCK_FILE", f)
    monkeypatch.setattr(ri, "PRECHECK_GAP_S", 0.0)
    monkeypatch.setenv(ri.ARM_ENV, ri.ARM_VALUE)
    ri.write_interlock(f)
    return types.SimpleNamespace(file=f, args=lambda **kw: good_args(**{"duration": 1.0, "endpoint": "none",
                                                                       "log_dir": str(tmp_path), **kw}))


def refused(real_env, ros, needle):
    with pytest.raises(SystemExit) as ei:
        run_bridge(real_env.args(), ros)
    assert needle in str(ei.value)
    assert not ros.made and "make_publisher" not in ros.order     # 발행자는 만들어지지 않음
    assert not ros.node.created and real_env.file.exists()        # 인터락 파일도 소모되지 않음


def test_bridge_refuses_before_ros_when_static_fails(real_env, monkeypatch):
    ros = FakeRos()
    monkeypatch.delenv(ri.ARM_ENV)
    with pytest.raises(SystemExit) as ei:
        run_bridge(real_env.args(), ros)
    assert "[2]" in str(ei.value) and ros.calls == 0 and not ros.node.created


def test_bridge_refuses_expired_interlock_file(real_env):
    d = ri.json.loads(real_env.file.read_text())
    real_env.file.write_text(ri.json.dumps({**d, "created": d["created"] - 700, "expires": d["expires"] - 700}))
    with pytest.raises(SystemExit) as ei:
        run_bridge(real_env.args(), FakeRos())
    assert "만료" in str(ei.value)


def test_bridge_refuses_existing_publisher(real_env):
    refused(real_env, FakeRos(pubs=lambda c: 1), "발행자 수 [1, 1, 1]")


def test_bridge_refuses_late_publisher_sample(real_env):
    refused(real_env, FakeRos(pubs=lambda c: 1 if c == 3 else 0), "발행자")


def test_bridge_refuses_ch7_damping(real_env):
    refused(real_env, FakeRos(rc=replace(healthy_rc(), channels={7: 1000})), "가운데(1500)")


@pytest.mark.parametrize("kw", [{"estop_active": True}, {"estop_released": False}, {"rc_link_ok": False},
                                {"is_control_input_safe": False}])
def test_bridge_refuses_rc_faults(real_env, kw):
    refused(real_env, FakeRos(rc=replace(healthy_rc(), **kw)), "[6]")


def test_bridge_refuses_joint_name_mismatch(real_env):
    refused(real_env, FakeRos(js_names=CJ[:-1]), "이름 불일치")


def test_dry_run_never_builds_real_publisher(tmp_path):
    ros = FakeRos()
    args = types.SimpleNamespace(mode="dry-run", level="L1", arm="left", duration=0.3, endpoint="none", sim_plant=False,
                                 dry_run_topic=None, log_dir=str(tmp_path), allow_yaml_joints=False)
    run_bridge(args, ros)
    assert not ros.made and not ros.node.created and not ros.node.log and "make_publisher" not in ros.order
    assert ros.order == ["ros_shutdown"]


def test_dry_run_does_not_even_import_publisher_module():
    import subprocess
    code = ("import sys,types\nfrom k1_teleop_real.bridge_app import run_bridge\n"
            "a=types.SimpleNamespace(mode='dry-run',level='L1',arm='left',duration=0.3,endpoint='x',sim_plant=True,"
            "dry_run_topic=None,log_dir=sys.argv[1],allow_yaml_joints=False)\nrun_bridge(a)\n"
            "print('LOADED' if 'k1_teleop_real.ros_command_publisher' in sys.modules else 'NOT_LOADED')")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, "-B", "-c", code, d], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, PYTHONPATH=str(paths.PKG_ROOT)))
    assert r.returncode == 0 and "NOT_LOADED" in r.stdout, r.stdout + r.stderr


def test_real_happy_path_then_sigint_damps_before_context_shutdown(real_env):
    """Ctrl+C(SIGINT) → 루프 정상 종료 → Damping 10프레임 발행 → 그 '다음에' ROS 컨텍스트 종료."""
    def hook(n):
        if n == 60:
            os.kill(os.getpid(), signal.SIGINT)      # 실제 시그널 전달 (KeyboardInterrupt 가 아닌 플래그 핸들러)
    ros = FakeRos(hook)
    old = signal.getsignal(signal.SIGINT)
    core = run_bridge(real_env.args(duration=0.0), ros)        # 예외 없이 반환 = traceback 없음
    assert signal.getsignal(signal.SIGINT) is old                # 핸들러 복원
    snap = ros.shutdown_snapshot                                 # 컨텍스트 종료 시점까지 발행된 메시지
    assert ros.order == ["make_publisher", "ros_shutdown"] and len(snap) >= 60
    assert all(is_damping(m) for m in snap[-10:])
    assert len(ros.made) == 1 and ros.made[0].halted and not real_env.file.exists()   # 인터락 파일 소모
    assert core.sm.state.value != "DAMP_LATCH"                  # 정상 종료(래치 아님)


def test_real_normal_frames_before_exit_damping(real_env):
    """램프 구간(kp>0)의 정상 프레임이 나간 뒤 종료 시 마지막 10개만 Damping 임을 확인 (킬 시점을 램프 중으로)"""
    def hook(n):
        if n == 330:                                  # ≈3.3 s: CAPTURE(0.5)+HANDOVER(1.0) 이후 RAMP 중
            os.kill(os.getpid(), signal.SIGINT)
    ros = FakeRos(hook)
    run_bridge(real_env.args(duration=0.0), ros)
    snap = ros.shutdown_snapshot
    assert any(any(x > 0.0 for x in m[3]) for m in snap[:-10]), "램프 중 kp>0 프레임이 있어야 함"
    assert all(is_damping(m) for m in snap[-10:])
    assert all(m[2] == [0.0] * 23 for m in snap)    # 모든 프레임 ff == 0


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGTSTP])
def test_real_other_stop_signals_same_as_sigint(real_env, sig):
    ros = FakeRos(lambda n: os.kill(os.getpid(), sig) if n == 40 else None)
    run_bridge(real_env.args(duration=0.0), ros)
    assert all(is_damping(m) for m in ros.shutdown_snapshot[-10:]) and ros.order[-1] == "ros_shutdown"


def test_real_exception_in_loop_still_damps_before_shutdown(real_env):
    def hook(n):
        if n == 30:
            raise RuntimeError("boom")
    ros = FakeRos(hook)
    with pytest.raises(RuntimeError):
        run_bridge(real_env.args(duration=0.0), ros)
    assert all(is_damping(m) for m in ros.shutdown_snapshot[-10:]) and len(ros.shutdown_snapshot) >= 39
    assert ros.order == ["make_publisher", "ros_shutdown"]


def test_real_runtime_dual_publisher_latches_damp(real_env, monkeypatch):
    monkeypatch.setattr(rcp, "WATCH_PERIOD_S", 0.05)
    # 사전 점검 3회는 0, 이후 감시: 처음 몇 번은 1(자신), 그 뒤 2(다른 발행자 출현)
    ros = FakeRos(pubs=lambda c: 0 if c <= 3 else (1 if c <= 8 else 2))
    core = run_bridge(real_env.args(duration=1.5), ros)
    pub = ros.made[0]
    snap = ros.shutdown_snapshot
    assert core.sm.state.value == "DAMP_LATCH" and core.sm.reason == "dual_publisher:2"
    assert pub.halted and pub.latch_reason == "dual_publisher:2"
    # 150틱(1.5 s) 동안 계속 발행했다면 ≈150개. 감지(≈25틱) 후 발행 중단 → 감지 전 ≈25 + 감지 버스트 10 + 종료 버스트 10
    assert 30 <= len(snap) < 60 and all(is_damping(m) for m in snap[-20:])

def test_real_publish_rejection_latches_core(real_env, monkeypatch):
    from k1_teleop_real.safety_core import SafetyCore
    orig, cnt = SafetyCore.step, {"n": 0}

    def step(self, now):
        f = orig(self, now)
        cnt["n"] += 1
        if cnt["n"] == 30:
            f.ff[next(iter(f.ff))] = 5.0      # 코어 검증을 우회한 불량 프레임 가정 → 발행자가 막아야 함
        return f
    monkeypatch.setattr(SafetyCore, "step", step)
    ros = FakeRos()
    core = run_bridge(real_env.args(duration=0.8), ros)
    snap = ros.shutdown_snapshot
    assert core.sm.state.value == "DAMP_LATCH" and core.sm.reason.startswith("publish_rejected")
    assert all(m[2] == [0.0] * 23 for m in snap) and all(is_damping(m) for m in snap[-20:])
    assert 30 <= len(snap) < 60       # 29틱 정상 발행 + 거부 시 Damping 10 + 종료 Damping 10, 이후 발행 중단


def test_real_core_damp_latch_emits_damping_and_stops(real_env):
    from k1_teleop_real.joint_registry import JointMismatch

    def hook(n):
        if n == 40:
            raise JointMismatch("test")        # tap 이 이름 불일치를 던지면 core 가 즉시 DAMP_LATCH
    ros = FakeRos(hook)
    core = run_bridge(real_env.args(duration=1.0), ros)
    assert core.sm.state.value == "DAMP_LATCH" and ros.made[0].halted
    assert all(is_damping(m) for m in ros.shutdown_snapshot[-20:])


def test_real_damps_even_if_terminal_is_dead(real_env, monkeypatch):
    """터미널이 닫히거나 `| tee` 가 먼저 죽으면 print 가 OSError → 그래도 Damping 은 나가야 한다"""
    def boom(*a, **k):
        raise BrokenPipeError("tty gone")

    def hook(n):
        if n == 40:
            monkeypatch.setattr(bridge_app, "print", boom, raising=False)
            os.kill(os.getpid(), signal.SIGHUP)
    ros = FakeRos(hook)
    with pytest.raises(BrokenPipeError):
        run_bridge(real_env.args(duration=0.0), ros)
    assert all(is_damping(m) for m in ros.shutdown_snapshot[-10:]) and ros.order[-1] == "ros_shutdown"


def test_second_sigint_during_ros_shutdown_is_harmless(real_env):
    ros = FakeRos(lambda n: os.kill(os.getpid(), signal.SIGINT) if n == 40 else None)

    def factory(args):
        d = ros(args)
        inner = d["shutdown"]

        def shutdown():
            os.kill(os.getpid(), signal.SIGINT)     # 종료 중 연타
            inner()
        return dict(d, shutdown=shutdown)
    old = signal.getsignal(signal.SIGINT)
    assert run_bridge(real_env.args(duration=0.0), factory) is not None
    assert ros.order[-1] == "ros_shutdown" and signal.getsignal(signal.SIGINT) is old


def test_publisher_accepts_every_frame_while_arm_moves():
    """실기 시험 시나리오(Grip 후 왼팔 이동 + 중력 처짐)에서 정상 프레임이 최종 검증에 걸려 멈추지 않아야 한다"""
    loop = Loop("L1", "left")
    loop.arm_up()
    loop.plant.sag = 0.05     # 홀드 고정 후에 처짐 부여 (램프 중에는 목표=측정이라 가상 모델이 표류한다)
    pub = RealCommandPublisher(FakeNode(), loop.reg, loop.core.kp_final, loop.core.c["kd_min"], loop.core.lv.delta_cmd,
                               loop.core.c["damping_kd"], msg_type=FakeMsg)
    loop.fe_msg = target_msg(loop, "left", 0.0, grip=False)
    loop.tick(5)
    start = dict(loop.plant.q)
    loop.fe_msg = target_msg(loop, "left", 0.2, base=start)
    for _ in range(300):
        pub.publish(loop.tick(), loop.core.js[0])     # 거부되면 FrameRejected 로 실패
    assert loop.core.sm.state.value == "ACTIVE" and pub.sent == 300
    assert max(abs(loop.plant.q[n] - start[n]) for n in loop.reg.upper["left"]) > 0.02
