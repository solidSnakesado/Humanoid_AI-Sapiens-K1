#!/usr/bin/env python3
"""T8: (a) 실시간 100 Hz 루프 타이밍(가상 로봇 폐루프, 한 팔 가동 중), (b) 입력 0~50 ms 지연/지터 주입, (c) 50 ms 루프 정지."""
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from helpers import DT, Loop  # noqa: E402
from k1_teleop_real.bridge_app import healthy_rc  # noqa: E402


def realtime(seconds=30.0):
    lp = Loop("L1", "left")
    core, plant = lp.core, lp.plant
    base = None
    period, comp = [], []
    t_next = time.monotonic()
    t0 = t_next
    prev = None
    state_log = set()
    n = 0
    while time.monotonic() - t0 < seconds:
        now = time.monotonic()
        if prev is not None:
            period.append(now - prev)
        prev = now
        c0 = time.perf_counter()
        core.feed_joint_state(now, *plant.q_v_e())
        core.feed_rc(now, replace(healthy_rc(), realtime_tick=n % 32768))
        if core.sm.state.value in ("IDLE_HOLD", "ACTIVE"):
            if base is None:
                base = dict(plant.q)
            ph = 0.04 * np.sin(2 * np.pi * 0.2 * (now - t0))
            core.feed_frontend(now, {"joints": {nm: base[nm] + ph for nm in lp.reg.upper_all},
                                     "grip": {"left": True, "right": False}, "epoch": dict(core.epoch), "seq": n})
        frame = core.step(now)
        comp.append(time.perf_counter() - c0)
        plant.step(frame, DT)
        state_log.add(frame.state)
        n += 1
        t_next += DT
        time.sleep(max(0.0, t_next - time.monotonic()))
    ms = lambda a, p: float(np.percentile(a, p) * 1e3)
    return {"seconds": seconds, "ticks": n, "period_ms": {"p50": ms(period, 50), "p95": ms(period, 95), "p99": ms(period, 99), "max": ms(period, 100)},
            "step_compute_ms": {"p50": ms(comp, 50), "p99": ms(comp, 99), "max": ms(comp, 100)},
            "periods_gt_30ms(overrun threshold)": int((np.array(period) > 0.03).sum()), "states_seen": sorted(state_log),
            "final_state": core.sm.state.value, "events": core.counters}


def delayed_inputs(seconds=30.0, max_delay=0.05, seed=0):
    """측정(/joint_states)·RC·프런트엔드 입력에 0~50 ms 무작위 지연(순서 유지) 주입 — 가짜 시간으로 결정적 실행"""
    rnd = random.Random(seed)
    lp = Loop("L1", "left")
    core, plant = lp.core, lp.plant
    qs, rcq, feq = [], [], []
    last_due = {"js": 0.0, "rc": 0.0, "fe": 0.0}

    def push(q, kind, item, t):
        due = max(t + rnd.uniform(0, max_delay), last_due[kind])   # FIFO 보존
        last_due[kind] = due
        q.append((due, item))
    base = None
    ticks = int(seconds / DT)
    for k in range(ticks):
        t = lp.t
        push(qs, "js", plant.q_v_e(), t)
        push(rcq, "rc", replace(healthy_rc(), realtime_tick=k % 32768), t)
        if core.sm.state.value in ("IDLE_HOLD", "ACTIVE"):
            if base is None:
                base = dict(plant.q)
            ph = 0.04 * np.sin(2 * np.pi * 0.2 * t)
            push(feq, "fe", {"joints": {nm: base[nm] + ph for nm in lp.reg.upper_all}, "grip": {"left": True, "right": False},
                              "epoch": dict(core.epoch), "seq": k}, t)
        for q, fn in ((qs, lambda i: core.feed_joint_state(t, *i)), (rcq, lambda i: core.feed_rc(t, i)),
                      (feq, lambda i: core.feed_frontend(t, i))):
            while q and q[0][0] <= t:
                fn(q.pop(0)[1])
        frame = plant_frame = core.step(t)
        plant.step(frame, DT)
        lp.t += DT
    return {"seconds": seconds, "max_input_delay_s": max_delay, "final_state": core.sm.state.value, "events": core.counters,
            "damp_latched": core.sm.state.value == "DAMP_LATCH", "engaged_left": core.engaged["left"]}


def stall_50ms():
    lp = Loop("L1", "left")
    lp.arm_up()
    lp.t += 0.05
    lp.tick()
    return {"loop_stall_s": 0.05, "state": lp.core.sm.state.value, "reason": lp.core.sm.reason}


def main():
    out = {"realtime_100hz": realtime(30.0), "input_delay_0_50ms": delayed_inputs(30.0), "loop_stall_50ms": stall_50ms()}
    p = Path.home() / "k1_real_ws/logs/verification"
    p.mkdir(parents=True, exist_ok=True)
    (p / "t8_timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
