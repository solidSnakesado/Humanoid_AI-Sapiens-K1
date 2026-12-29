"""T5(장애 주입)·T7(초기 동기화)·동작 검증. 모든 장애는 프로세스 내부 어댑터로만 주입한다 (ROS 토픽 위조 없음)."""
import math
from dataclasses import replace

import numpy as np
import pytest
from helpers import DT, Loop, target_msg
from k1_teleop_real.bridge_app import healthy_rc


def engaged_loop(level="L1", delta=0.3, side="left", **kw):
    lp = Loop(level, "left" if side == "left" else "both", **kw)
    lp.arm_up()
    base = dict(lp.plant.q)
    lp.fe_msg = target_msg(lp, side, delta, base=base)
    lp.tick(30)
    assert lp.core.engaged[side], lp.core.events
    return lp


def kp_of(frame, n):
    return frame.kp[n]


# ---------------------------------------------------------------- T7
def test_t7_sync_and_ramp_no_jump():
    ready = Loop().core.ready_target
    start = {n: v + (0.08 if i % 2 else -0.08) for i, (n, v) in enumerate(ready.items())}   # 측정 ≠ ReadyPose
    lp = Loop(q_start=start)
    lp.arm_up()
    names = lp.reg.controller_joints
    # 1) 인수 구간까지: 위치=측정, kp=0, kd=3, ff=0
    pre = [f for f in lp.frames if f.state in ("WAIT_INPUTS", "CAPTURE", "HANDOVER")]
    assert all(max(abs(f.positions[n] - start[n]) for n in names) < 1e-9 for f in pre)
    assert all(max(f.kp.values()) == 0.0 and min(f.kd.values()) == 3.0 and max(f.ff.values()) == 0.0 for f in pre)
    # 2) 램프: kp 단조 증가 0→공식값, 소요 3.0 s ± 1 tick
    ramp = [f for f in lp.frames if f.state == "RAMP_GAINS"]
    kps = [f.kp["left_elbow_joint"] for f in ramp]
    assert kps[0] < 0.2 and all(b >= a for a, b in zip(kps, kps[1:])) and abs(max(kps) - 40.0) < 0.2
    assert abs(len(ramp) * DT - 3.0) <= 2 * DT
    # 3) 전 구간 틱당 목표 점프 0 (측정이 정지이므로 위치 변화는 측정 노이즈 0). 늘어짐 탈출 관절만 램프 중 v_max 이내로 이동
    rest = set(lp.core.lim.rest)
    assert all(abs(b.positions[n] - a.positions[n]) < lp.core.lv.v_max * DT
               for n in rest for a, b in zip(lp.frames, lp.frames[1:]))
    names = [n for n in names if n not in rest]
    jumps = [max(abs(b.positions[n] - a.positions[n]) for n in names) for a, b in zip(lp.frames, lp.frames[1:])]
    print(f"\nT7 max per-tick position change over sync+ramp = {max(jumps):.2e} rad; ramp ticks={len(ramp)}")
    assert max(jumps) < 1e-6
    # 4) 램프 후 팔 kp=40 kd=10, 하체 공식 ReadyPose 게인으로 측정각 고정
    f = lp.frames[-1]
    assert f.kp["left_knee_joint"] == pytest.approx(lp.core.kp_final["left_knee_joint"])
    assert f.positions["left_knee_joint"] == pytest.approx(start["left_knee_joint"])
    assert f.kp["right_wrist_roll_joint"] == pytest.approx(40.0) and f.kd["right_wrist_roll_joint"] == pytest.approx(10.0)


def test_t7_capture_rejects_moving_robot():
    lp = Loop()
    t = {"x": 0.0}

    orig = lp.plant.q_v_e

    def moving():
        q, v, e = orig()
        t["x"] += 1
        v = {n: 0.3 for n in v}                       # 움직이는 로봇 (캡처 거부 대상)
        return q, v, e
    lp.plant.q_v_e = moving
    lp.tick(300)
    assert lp.core.sm.state.value in ("WAIT_INPUTS", "CAPTURE") and lp.core.counters.get("capture_rejected", 0) >= 1
    assert max(lp.frames[-1].kp.values()) == 0.0


# ---------------------------------------------------------------- 동작
def test_speed_accel_range_clamps_l1():
    """멀리 있는 목표: 속도·범위·(작업공간 박스) 제한. 박스 차단 시 목표 동결은 즉시 정지(가속도 제한 대상 아님)."""
    lp = engaged_loop("L1", delta=2.0)               # 터무니없이 먼 목표
    lp.tick(500)
    fr = [f for f in lp.frames if f.state in ("ACTIVE",)]
    lv = lp.core.lv
    names = lp.reg.upper["left"]
    p = np.array([[f.positions[n] for n in names] for f in fr])
    v = np.diff(p, axis=0) / DT
    assert np.abs(v).max() <= lv.v_max + 1e-6
    for j, n in enumerate(names):
        lo, hi = lp.core.env[n]
        assert p[:, j].min() >= lo - 1e-9 and p[:, j].max() <= hi + 1e-9
    assert lp.core.counters.get("workspace_block", 0) > 0          # 박스(ReadyPose 손 ±0.10 m)가 먼저 걸림
    assert all(abs(f.positions["right_elbow_joint"] - fr[0].positions["right_elbow_joint"]) < 1e-9 for f in fr)   # 오른팔 정지
    print(f"\nL1 far-target: max|v|={np.abs(v).max():.4f} rad/s (limit {lv.v_max}); workspace_block={lp.core.counters['workspace_block']}")


def test_accel_limit_within_workspace():
    lp = engaged_loop("L1", delta=0.10)
    lp.tick(300)
    fr = [f for f in lp.frames if f.state == "ACTIVE"]
    lv = lp.core.lv
    n = lp.reg.upper["left"]
    p = np.array([[f.positions[x] for x in n] for f in fr])
    v = np.diff(p, axis=0) / DT
    a = np.diff(v, axis=0) / DT
    assert lp.core.counters.get("workspace_block", 0) == 0 and lp.core.counters.get("collision_block", 0) == 0
    assert np.abs(v).max() <= lv.v_max + 1e-6 and np.abs(a).max() <= lv.a_max * 1.25
    print(f"\nL1 in-box: max|v|={np.abs(v).max():.4f} (<= {lv.v_max}), max|a|={np.abs(a).max():.3f} (<= {lv.a_max}; 이산화로 정지 직전 최대 1.25배 허용)")


def test_one_arm_only_l1_and_epoch_and_release():
    lp = Loop("L1", "both")
    lp.arm_up()
    base = dict(lp.plant.q)
    reg = lp.reg

    def both():
        q = lp.plant.q
        return {"joints": {n: base[n] + 0.1 for n in reg.upper_all}, "grip": {"left": True, "right": True},
                "epoch": dict(lp.core.epoch), "seq": 0}
    lp.fe_msg = both
    lp.tick(60)
    assert sum(lp.core.engaged.values()) == 1 and lp.core.counters.get("engage_rejected", 0) >= 1   # 한 팔만
    side = [s for s, v in lp.core.engaged.items() if v][0]
    # 오래된 epoch 메시지는 무시(스냅 방지)
    stale_epoch = {"left": -1, "right": -1}
    lp.fe_msg = lambda: {"joints": {n: base[n] + 0.25 for n in reg.upper_all}, "grip": {"left": True, "right": True},
                         "epoch": stale_epoch, "seq": 0}
    before = {n: lp.frames[-1].positions[n] for n in reg.upper[side]}
    lp.tick(30)
    assert all(abs(lp.frames[-1].positions[n] - before[n]) < 1e-9 for n in reg.upper[side])
    # Grip 해제 즉시 동결
    lp.fe_msg = lambda: {"joints": {n: base[n] + 0.25 for n in reg.upper_all}, "grip": {"left": False, "right": False},
                         "epoch": dict(lp.core.epoch), "seq": 0}
    lp.tick(3)
    held = {n: lp.frames[-1].positions[n] for n in reg.upper_all}
    lp.tick(50)
    assert all(abs(lp.frames[-1].positions[n] - held[n]) < 1e-9 for n in reg.upper_all) and not any(lp.core.engaged.values())


def test_engage_first_frame_no_jump():
    lp = Loop("L1", "left")
    lp.arm_up()
    base = dict(lp.plant.q)
    prev = {n: lp.frames[-1].positions[n] for n in lp.reg.upper_all}
    lp.fe_msg = target_msg(lp, "left", 0.3, base=base)
    worst = 0.0
    for _ in range(60):
        f = lp.tick()
        worst = max(worst, max(abs(f.positions[n] - prev[n]) for n in lp.reg.upper_all))
        prev = dict(f.positions)
    assert worst <= lp.core.lv.v_max * DT + 1e-9


# ---------------------------------------------------------------- T5 장애 주입
def damp_checked(lp, expect_reason):
    f = lp.frames[-1]
    assert lp.core.sm.state.value == "DAMP_LATCH", (lp.core.sm.state, lp.core.sm.reason)
    assert expect_reason in lp.core.sm.reason, lp.core.sm.reason
    assert max(f.kp.values()) == 0.0 and min(f.kd.values()) == 3.0 and max(f.ff.values()) == 0.0
    # 래치는 입력이 복구되어도 해제되지 않는다
    lp.js_ok = lp.rc_ok = True
    lp.rc_override = None
    lp.fe_msg = None
    lp.tick(200)
    assert lp.core.sm.state.value == "DAMP_LATCH" and max(lp.frames[-1].kp.values()) == 0.0
    with pytest.raises(RuntimeError):
        lp.core.sm.to(__import__("k1_teleop_real.state_machine", fromlist=["State"]).State.IDLE_HOLD, 0.0)


def test_t5_frontend_loss_freeze_then_hold_latch():
    lp = engaged_loop()
    pos = {n: lp.frames[-1].positions[n] for n in lp.reg.upper_all}
    lp.fe_msg = None                                    # UDP 두절
    lp.tick(5)                                           # 0.05 s: 아직 정상
    lp.tick(10)                                          # 0.15 s > 0.1: 동결
    p1 = {n: lp.frames[-1].positions[n] for n in lp.reg.upper["left"]}
    lp.tick(5)
    assert all(abs(lp.frames[-1].positions[n] - p1[n]) < 1e-9 for n in p1) and lp.core.counters.get("freeze", 0) >= 1
    lp.tick(60)                                          # >0.5 s
    f = lp.frames[-1]
    assert lp.core.sm.state.value == "HOLD_LATCH" and not any(lp.core.engaged.values())
    assert f.kp["left_elbow_joint"] == pytest.approx(40.0) and f.kd["left_elbow_joint"] == pytest.approx(10.0)   # Damping 아님(팔 낙하 방지)


@pytest.mark.parametrize("stall,expect", [(0.12, "freeze"), (0.6, "damp")])
def test_t5_joint_states_stall(stall, expect):
    lp = engaged_loop()
    hold = {n: lp.frames[-1].positions[n] for n in lp.reg.upper["left"]}
    lp.js_ok = False
    lp.tick(int(stall / DT) + 1)
    if expect == "freeze":
        assert lp.core.counters.get("freeze", 0) >= 1 and lp.core.sm.state.value != "DAMP_LATCH"
        assert all(abs(lp.frames[-1].positions[n] - hold[n]) < 0.1 * lp.core.lv.v_max + 1e-9 for n in hold)
        lp.js_ok = True
        lp.tick(30)
        assert lp.core.sm.state.value in ("ACTIVE", "IDLE_HOLD")        # 자동 복귀
    else:
        damp_checked(lp, "joint_states_stale")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_t5_nan_inf_joint_state(bad):
    lp = engaged_loop()
    q, v, e = lp.plant.q_v_e()
    q["left_elbow_joint"] = bad
    lp.core.feed_joint_state(lp.t, q, v, e)
    lp.tick()
    damp_checked(lp, "joint_states_invalid")


def test_t5_nan_prearm_resets_not_latch():
    lp = Loop()
    lp.tick(50)
    q, v, e = lp.plant.q_v_e()
    v["left_elbow_joint"] = float("nan")
    lp.core.feed_joint_state(lp.t, q, v, e)
    lp.tick(1)
    assert lp.core.sm.state.value == "WAIT_INPUTS" and max(lp.frames[-1].kp.values()) == 0.0


@pytest.mark.parametrize("name,kw,reason", [
    ("estop", dict(estop_active=True, estop_released=False), "estop"),
    ("ch7_damping", dict(channels={7: 1000}), "rc_damping_switch"),
    ("link_bad", dict(rc_link_ok=False), "rc_link_bad"),
    ("input_unsafe", dict(is_control_input_safe=False), "rc_input_unsafe"),
    ("status_invalid", dict(status_data_valid=False), "rc_status_invalid")])
def test_t5_rc_faults(name, kw, reason):
    lp = engaged_loop()
    lp.rc_override = replace(healthy_rc(), **kw)
    lp.tick(3)
    damp_checked(lp, reason)


def test_t5_rc_stale_freeze_then_damp():
    lp = engaged_loop()
    lp.rc_ok = False
    lp.tick(int(0.2 / DT))
    assert lp.core.sm.state.value != "DAMP_LATCH" and lp.core.counters.get("freeze", 0) >= 1
    lp.tick(int(0.2 / DT))
    damp_checked(lp, "rc_stale")


def test_t5_estop_prearm_never_arms():
    lp = Loop()
    lp.rc_override = replace(healthy_rc(), estop_active=True, estop_released=False)
    lp.tick(1000)
    assert lp.core.sm.state.value == "WAIT_INPUTS" and max(max(f.kp.values()) for f in lp.frames) == 0.0


def test_t5_loop_overrun():
    lp = engaged_loop()
    lp.t += 0.05                                         # 50 ms 정지 (> 3 주기)
    lp.tick()
    damp_checked(lp, "loop_overrun")


def test_t5_tracking_error_trip_and_short_push_ok():
    lp = engaged_loop()
    for _ in range(5):                                   # 측정이 0.5 rad 벗어났다가(속도 0) 0.05 s 만에 복귀 → 래치 안 됨
        q, v, e = lp.plant.q_v_e()
        q["left_elbow_joint"] += 0.5
        lp.core.feed_joint_state(lp.t, q, v, e)
        lp.core.feed_rc(lp.t, healthy_rc())
        lp.frames.append(lp.core.step(lp.t))
        lp.t += DT
    lp.tick(20)
    assert lp.core.sm.state.value != "DAMP_LATCH", lp.core.sm.reason
    lp2 = engaged_loop()
    for _ in range(40):                                  # 측정이 0.5 rad 벗어난 채(속도 0) 0.4 s 지속 → 추적오류 래치
        q, v, e = lp2.plant.q_v_e()
        q["left_elbow_joint"] += 0.5
        lp2.core.feed_joint_state(lp2.t, q, v, e)
        lp2.core.feed_rc(lp2.t, healthy_rc())
        lp2.frames.append(lp2.core.step(lp2.t))
        lp2.t += DT
    damp_checked(lp2, "tracking_error")


def test_t5_velocity_trip():
    lp = engaged_loop()
    q, v, e = lp.plant.q_v_e()
    for _ in range(3):
        v["left_elbow_joint"] = 0.9                      # 1.5×0.3=0.45 초과
        lp.core.feed_joint_state(lp.t, q, v, e)
        lp.core.feed_rc(lp.t, healthy_rc())
        lp.frames.append(lp.core.step(lp.t))
        lp.t += DT
    assert lp.core.sm.state.value == "DAMP_LATCH" and "velocity_trip" in lp.core.sm.reason


def test_t5_soft_limit_exceeded():
    lp = engaged_loop()
    lo, hi = lp.lim_soft = lp.core.lim.soft["left_elbow_joint"]
    lp.plant.q["left_elbow_joint"] = hi + 0.2
    lp.tick(2)
    damp_checked(lp, "soft_limit_exceeded")


def test_t5_joint_name_mismatch_and_unsafe_frame():
    lp = engaged_loop()
    lp.core.report_fault("joint_names:누락 ['x']")
    lp.tick()
    damp_checked(lp, "joint_names")
    lp = engaged_loop()
    orig = lp.core._run

    def bad_run(now):
        f = orig(now)
        f.kp["left_elbow_joint"] = 400.0                 # 코어 버그를 가정한 불안전 프레임
        return f
    lp.core._run = bad_run
    f = lp.tick()
    damp_checked(lp, "frame_unsafe")
    assert f.kp["left_elbow_joint"] == 0.0               # 불안전 프레임은 절대 나가지 않고 Damping 으로 대체


def test_t5_collision_target_blocked_and_hold_latch():
    lp = Loop("L2", "left")
    lp.arm_up()
    lp.core.box = {}                                     # 충돌 게이트만 단독 시험 (작업공간 박스 비활성)
    reg, g = lp.reg, lp.core.guard
    q = dict(lp.plant.q)
    rng = np.random.default_rng(0)
    tgt = None
    for _ in range(4000):               # L2 가동범위 안에서 실제로 충돌(관통)하는 목표 탐색
        cand = dict(q)
        for n in reg.upper["left"]:
            lo, hi = lp.core.env[n]
            cand[n] = rng.uniform(lo, hi)
        if g.evaluate(cand)[0] < 0.0:
            tgt = cand
            break
    assert tgt is not None, "충돌 목표를 찾지 못함"
    lp.fe_msg = target_msg(lp, "left", 0.0, base=tgt)
    dmin_acc = []
    for _ in range(500):
        f = lp.tick()
        full = dict(lp.plant.q)
        full.update({n: f.positions[n] for n in reg.upper["left"]})
        dmin_acc.append(g.evaluate(full)[0])
    ev = lp.core.counters
    print(f"\n충돌 목표: collision_block={ev.get('collision_block', 0)} slow={ev.get('collision_slow', 0)} min accepted d={min(dmin_acc):.4f} m")
    assert ev.get("collision_block", 0) > 0 and min(dmin_acc) > 0.0       # 수락 목표는 절대 관통하지 않음
    # 수락 목표는 d_block 이상 거리에서 감속 → 정지(제논 접근) 하거나 HOLD_LATCH. 어느 쪽이든 관통·급정지 없음
    last = lp.frames[-1].positions
    prev = lp.frames[-2].positions
    settled = max(abs(last[n] - prev[n]) for n in reg.upper["left"]) < 1e-4
    assert settled or lp.core.sm.state.value == "HOLD_LATCH"
    assert min(dmin_acc) >= lp.core.c["collision"]["d_block"] - 1e-3
    f = lp.frames[-1]
    assert f.kp["left_elbow_joint"] == pytest.approx(40.0)               # 직전 안전 목표 유지(Damping 아님)


def test_damping_mode_fallback_A_option():
    lp = Loop(lower_mode="damping")
    lp.arm_up()
    f = lp.frames[-1]
    assert f.kp["left_knee_joint"] == 0.0 and f.kd["left_knee_joint"] == 3.0 and f.kp["left_elbow_joint"] == pytest.approx(40.0)
