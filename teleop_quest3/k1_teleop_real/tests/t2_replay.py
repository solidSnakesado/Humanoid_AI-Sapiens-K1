#!/usr/bin/env python3
"""T2: ~/k1_teleop_ws/data/episode_*.npz (시뮬 IK 출력)를 안전 코어에 통과시켜 제한 효과를 수치로 기록한다. (읽기 전용)"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from helpers import DT, Loop  # noqa: E402

DATA = Path.home() / "k1_teleop_ws/data"
OUT = Path.home() / "k1_real_ws/logs/verification"


def replay(path, level):
    z = np.load(path, allow_pickle=False)
    names = [str(n) for n in z["joint_names"]]
    act, gl, gr = z["action"].astype(float), z["grip_left"] & z["tracked_left"], z["grip_right"] & z["tracked_right"]
    n_s = len(act)
    lp = Loop(level, "both")
    lp.arm_up()
    guard, reg = lp.core.guard, lp.reg
    idx = {"i": 0}

    def msg():
        i = min(idx["i"], n_s - 1)
        return {"joints": {n: float(act[i, k]) for k, n in enumerate(names)},
                "grip": {"left": bool(gl[i]), "right": bool(gr[i])}, "epoch": dict(lp.core.epoch), "seq": i}
    lp.fe_msg = msg
    f0 = len(lp.frames)
    req_err, d_meas_min, disc = [], 1e9, []
    keys = ("workspace_block", "collision_block", "release", "engage", "block_persist", "freeze", "engage_rejected")
    for k in range(2 * n_s):
        idx["i"] = k // 2
        before = sum(lp.core.counters.get(x, 0) for x in keys)
        lp.tick()
        disc.append(sum(lp.core.counters.get(x, 0) for x in keys) != before)
        if lp.core.last_dmin is not None:
            d_meas_min = min(d_meas_min, lp.core.last_dmin)
        if any(lp.core.engaged.values()) and k % 10 == 0:
            f = lp.frames[-1]
            req_err.append(max(abs(f.positions[n] - act[idx["i"], j]) for j, n in enumerate(names)
                               if lp.core.engaged[reg.side_of[n]]))
    fr = lp.frames[f0:]
    damp_at = next((i for i, f in enumerate(fr) if f.state == "DAMP_LATCH"), None)   # DAMP 프레임(kp=0)은 위치 의미 없음: 이전까지만 평가
    if damp_at is not None:
        fr, disc = fr[:damp_at], disc[:damp_at]
    up = reg.upper_all
    p = np.array([[f.positions[n] for n in up] for f in fr])
    v = np.diff(p, axis=0) / DT
    a = np.diff(v, axis=0) / DT
    near = np.convolve(np.array(disc, dtype=float), np.ones(5), mode="same") > 0     # 이산 이벤트(차단 동결·Grip) ±2틱 제외
    a_ok = np.abs(a)[~near[1:-1]] if len(a) else np.zeros(1)
    env_viol = sum(int((p[:, j] < lp.core.env[n][0] - 1e-9).sum() + (p[:, j] > lp.core.env[n][1] + 1e-9).sum()) for j, n in enumerate(up))
    lv = lp.core.lv
    jump_viol = int((np.abs(np.diff(p, axis=0)).max(axis=1) > lv.v_max * DT + 1e-9).sum())
    # 게이트가 없었다면(= 시뮬 IK 원출력 그대로) 충돌 거리가 어땠는가: 원 요청 궤적의 최소 이격 (10샘플 간격)
    raw_d = []
    base = dict(lp.core.js[0])
    for i in range(0, n_s, 10):
        q = dict(base)
        q.update({n: float(act[i, k]) for k, n in enumerate(names)})
        raw_d.append(guard.evaluate(q)[0])
    raw_d = np.array(raw_d)
    return {"episode": path.name, "level": level, "samples_50hz": n_s, "ticks_100hz": len(fr),
            "engaged_ticks": int(sum(1 for f in fr if f.state == "ACTIVE")),
            "max_abs_vel_rad_s": float(np.abs(v).max()), "vel_limit": lv.v_max,
            "max_abs_acc_rad_s2": float(np.abs(a).max()), "acc_limit": lv.a_max,
            "max_abs_acc_excl_discrete_events": float(a_ok.max()) if len(a_ok) else 0.0,
            "damp_latch_reason": lp.core.sm.reason if damp_at is not None else None,
            "ticks_before_damp": len(fr) if damp_at is not None else None,
            "envelope_violations": env_viol, "per_tick_jump_violations(>v*dt)": jump_viol,
            "gate_counters": lp.core.counters, "final_state": lp.core.sm.state.value,
            "measured_min_clearance_m": float(d_meas_min),
            "raw_sim_ik_min_clearance_m": float(raw_d.min()),
            "raw_samples_penetrating": int((raw_d <= 0).sum()), "raw_samples_lt_2cm": int((raw_d < 0.02).sum()),
            "raw_samples_total": int(len(raw_d)),
            "request_vs_accepted_err_rad_mean": float(np.mean(req_err)) if req_err else None,
            "request_vs_accepted_err_rad_max": float(np.max(req_err)) if req_err else None}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(DATA.glob("episode_*.npz")):
        for level in ("L1", "L4"):
            t = time.time()
            r = replay(path, level)
            r["wall_s"] = round(time.time() - t, 1)
            rows.append(r)
            print(json.dumps({k: r[k] for k in ("episode", "level", "max_abs_vel_rad_s", "max_abs_acc_excl_discrete_events", "damp_latch_reason", "envelope_violations",
                                                "per_tick_jump_violations(>v*dt)", "final_state")} | {"gates": r["gate_counters"]}, ensure_ascii=False), flush=True)
    (OUT / "t2_replay.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
