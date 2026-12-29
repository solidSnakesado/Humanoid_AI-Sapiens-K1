"""Damping 자연 늘어짐 자세 수용(안 B): 실측 자세·최악 roll=0 재생, 램프 중 바깥 탈출, 충돌 게이트, 떨림 래치."""
from dataclasses import replace

import pytest
from helpers import DT, Loop, healthy_rc, target_msg
from k1_teleop_real.ros_command_publisher import RealCommandPublisher
from test_real_stage3 import FakeMsg, FakeNode

L, R = "left_shoulder_roll_joint", "right_shoulder_roll_joint"
# 실 K1 Damping 실측 (logs/bridge_20261229_171428.jsonl)
MEASURED = {
    "left_hip_pitch_joint": -0.19290, "left_hip_roll_joint": -0.13202, "left_hip_yaw_joint": 0.03758,
    "left_knee_joint": 0.33776, "left_ankle_pitch_joint": -0.16653, "left_ankle_roll_joint": 0.11514,
    "right_hip_pitch_joint": -0.21773, "right_hip_roll_joint": -0.08159, "right_hip_yaw_joint": 0.00968,
    "right_knee_joint": 0.48301, "right_ankle_pitch_joint": -0.26615, "right_ankle_roll_joint": 0.05244,
    "waist_yaw_joint": -0.06721, "left_shoulder_pitch_joint": 0.15627, L: 0.07814,
    "left_shoulder_yaw_joint": -0.01035, "left_elbow_joint": 1.06784, "left_wrist_roll_joint": 0.14582,
    "right_shoulder_pitch_joint": 0.12358, R: -0.12607, "right_shoulder_yaw_joint": 0.01438,
    "right_elbow_joint": 1.07225, "right_wrist_roll_joint": -0.14381,
}
POSES = {"measured": MEASURED, "worst_roll0": {**MEASURED, L: 0.0, R: 0.0}}


def jitter_tick(loop, fe=None):
    """1틱마다 전 관절이 ±0.0001 rad 떠는 측정값을 코어에 준다."""
    core = loop.core
    q, v, e = loop.plant.q_v_e()
    d = 0.0001 if loop.n % 2 else -0.0001
    core.feed_joint_state(loop.t, {n: x + d for n, x in q.items()}, v, e)
    core.feed_rc(loop.t, replace(healthy_rc(), realtime_tick=loop.n % 32768))
    if fe:
        core.feed_frontend(loop.t, fe())
    frame = core.step(loop.t)
    loop.plant.step(frame, DT)
    loop.t += DT
    loop.n += 1
    return frame


def arm_up(loop, max_s=8.0):
    frames = []
    while loop.t < max_s and loop.core.sm.state.value not in ("IDLE_HOLD", "DAMP_LATCH"):
        frames.append((loop.core.sm.state.value, jitter_tick(loop)))
    frames += [(loop.core.sm.state.value, jitter_tick(loop)) for _ in range(200)]
    return frames


@pytest.mark.parametrize("pose", POSES)
def test_rest_pose_arms_and_opens_outward_without_latch(pose):
    loop = Loop("L1", "left", q_start=POSES[pose])
    frames = arm_up(loop)
    core = loop.core
    assert core.sm.state.value == "IDLE_HOLD" and set(core.counters) == {"captured"}, core.counters
    for name, sign, target in ((L, 1, 0.25), (R, -1, -0.25)):
        path = [sign * f.positions[name] for s, f in frames if s in ("RAMP_GAINS", "IDLE_HOLD")]
        steps = [b - a for a, b in zip(path, path[1:])]
        assert min(steps) > -2e-4 and max(steps) < core.lv.v_max * DT       # 바깥으로만, L1 속도 이내
        assert frames[-1][1].positions[name] == pytest.approx(target)
        assert core.env[name] == pytest.approx((0.157, 0.55) if sign > 0 else (-0.55, -0.157), abs=1e-3)
    assert core.guard.evaluate(loop.plant.q)[0] >= core.c["collision"]["d_slow"]


def test_already_open_arm_is_not_pulled_in():
    loop = Loop("L1", "left", q_start={**MEASURED, L: 0.40, R: -0.40})
    frames = arm_up(loop)
    assert loop.core.sm.state.value == "IDLE_HOLD"
    assert frames[-1][1].positions[L] == pytest.approx(0.40, abs=2e-4)
    assert frames[-1][1].positions[R] == pytest.approx(-0.40, abs=2e-4)


@pytest.mark.parametrize("name,value", [(L, -0.05), (R, 0.05), ("left_knee_joint", 0.0)])
def test_relaxation_is_only_the_body_side_of_the_two_rolls(name, value):
    loop = Loop("L1", "left", q_start={**MEASURED, name: value})
    loop.tick(300)
    assert loop.core.sm.state.value in ("WAIT_INPUTS", "CAPTURE") and loop.core.counters["capture_rejected"] >= 1
    lim = loop.core.lim
    assert not lim.in_soft(L, 3.0) and not lim.in_soft(R, -3.0)     # 바깥쪽 soft 한계는 그대로
    assert lim.base_range(L)[0] == pytest.approx(0.157, abs=1e-3)   # 명령 가능 범위는 불변


def test_real_excursion_during_ramp_still_latches():
    loop = Loop("L1", "left", q_start=MEASURED)
    assert loop.run_until("RAMP_GAINS", 5.0)
    loop.tick(50)
    loop.plant.q["left_elbow_joint"] += 0.35        # 가동범위(시작각 ±0.30) 밖으로 밀림
    loop.tick(2)
    assert loop.core.sm.state.value == "DAMP_LATCH" and "envelope left_elbow" in loop.core.sm.reason


def test_inward_command_is_stopped_at_collision_margin():
    loop = Loop("L1", "left", q_start=POSES["worst_roll0"])
    arm_up(loop)
    for _ in range(5):
        jitter_tick(loop, target_msg(loop, "left", 0.0, grip=False))
    fe = target_msg(loop, "left", -0.3, base=dict(loop.plant.q))     # 왼팔 전 관절을 몸 쪽으로
    d_min = 1.0
    for _ in range(400):
        jitter_tick(loop, fe)
        d_min = min(d_min, loop.core.guard.evaluate(loop.plant.q)[0])
    assert d_min >= loop.core.c["collision"]["d_block"] == 0.02
    assert loop.core.counters.get("collision_slow") and loop.core.sm.state.value != "DAMP_LATCH"


@pytest.mark.parametrize("pose", POSES)
def test_real_publisher_accepts_whole_escape(pose):
    loop = Loop("L1", "left", q_start=POSES[pose])
    pub = RealCommandPublisher(FakeNode(), loop.reg, loop.core.kp_final, loop.core.c["kd_min"], loop.core.lv.delta_cmd,
                               loop.core.c["damping_kd"], msg_type=FakeMsg)
    for _ in range(800):
        frame = jitter_tick(loop)
        pub.publish(frame, loop.core.js[0])     # 거부되면 FrameRejected 로 실패
    assert loop.core.sm.state.value == "IDLE_HOLD" and pub.sent == 800


def test_dry_run_from_rest_pose_reports_contact_only():
    """발행이 없는 드라이런: 팔이 실제로 벌어지지 않으므로 measured_contact 는 정상, 그 밖의 결함은 없어야 한다."""
    loop = Loop("L1", "left", q_start=MEASURED)
    for _ in range(800):
        core = loop.core
        core.feed_joint_state(loop.t, *loop.plant.q_v_e())
        core.feed_rc(loop.t, replace(healthy_rc(), realtime_tick=loop.n % 32768))
        core.step(loop.t)
        loop.t += DT
        loop.n += 1
    assert set(loop.core.counters) == {"captured", "measured_contact"} and loop.core.sm.state.value == "HOLD_LATCH"
