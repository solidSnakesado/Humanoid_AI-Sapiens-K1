import json
import math

import pytest
from k1_teleop_real import ipc
from k1_teleop_real.bridge_app import healthy_rc
from k1_teleop_real.limits import load_config
from k1_teleop_real.paths import CONFIG_DIR
from k1_teleop_real.rc_status import RcMonitor
from dataclasses import replace

C = load_config(CONFIG_DIR / "safety_levels.yaml")["common"]
NAMES = {"left_elbow_joint", "right_elbow_joint"}


def ok_msg(**kw):
    m = {"v": 1, "type": "target", "seq": 1, "joints": {"left_elbow_joint": 0.5}, "grip": {"left": True, "right": False}, "epoch": {"left": 1}}
    m.update(kw)
    return json.dumps(m).encode()


def test_ipc_valid():
    assert ipc.decode_target(ok_msg(), NAMES)["joints"]["left_elbow_joint"] == 0.5


@pytest.mark.parametrize("bad", [
    {"joints": {"left_elbow_joint": float("nan")}}, {"joints": {"left_elbow_joint": 99.0}},
    {"joints": {"head_joint": 0.0}}, {"joints": {}}, {"joints": {"left_elbow_joint": True}},
    {"grip": {"left": 1, "right": 0}}, {"grip": {"left": True}}, {"v": 2}, {"type": "x"}, {"seq": "a"}, {"epoch": {"left": "x"}}])
def test_ipc_rejects(bad):
    with pytest.raises(ipc.IpcError):
        raw = ok_msg(**bad)
        ipc.decode_target(raw, NAMES)


def test_ipc_garbage_and_size():
    for raw in (b"\xff\xfe", b"[1,2]", b"{", b"x" * 20000):
        with pytest.raises(ipc.IpcError):
            ipc.decode_target(raw, NAMES)


def test_rc_estop_default_is_stop():
    m = RcMonitor(C)
    assert m.evaluate(0.0, True)[0] == "wait"
    m.update(replace(healthy_rc()), 0.0)
    assert m.evaluate(0.0, True)[0] == "ok"
    m.update(replace(healthy_rc(), estop_active=True, estop_released=False), 0.1)
    assert m.evaluate(0.1, True)[0] == "damp" and m.evaluate(0.1, False)[0] == "wait"


def test_rc_damping_switch_and_stale():
    m = RcMonitor(C)
    m.update(replace(healthy_rc(), realtime_tick=1, channels={7: 1000}), 0.0)
    assert "rc_damping_switch" in m.evaluate(0.0, True)[1]
    m.update(replace(healthy_rc(), realtime_tick=2, channels={7: 1049}), 0.01)
    assert m.evaluate(0.01, True)[0] == "damp"          # 허용오차 50 이내
    m.update(replace(healthy_rc(), realtime_tick=3, channels={7: 1051}), 0.02)
    assert m.evaluate(0.02, True)[0] == "ok"
    assert m.evaluate(0.02 + 0.2, True)[0] == "freeze"   # 0.15 < age < 0.3
    assert m.evaluate(0.02 + 0.31, True)[0] == "damp"
    m.update(replace(healthy_rc(), realtime_tick=3), 0.5)  # 도착은 하지만 tick 이 안 변함
    assert m.evaluate(0.5 + 0.12, True)[0] in ("freeze", "damp")
