#!/usr/bin/env python3
"""T6: 충돌 게이트 정확도 — 무작위 자세 vs 전체 mj_collision(진실값). 거짓 음성 0, p99 < 2 ms 확인."""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from helpers import make_core  # noqa: E402

N = 10000


def run(core, reg, lim, ranges, label, seed):
    g = core.guard
    mon = g.monitored_pair_names()
    base = dict(core.ready_target)
    rng = np.random.default_rng(seed)
    pos = fn = fn0 = fp = unmon = 0
    t_eval, t_gate = [], []
    d_block = core.c["collision"]["d_block"]
    for _ in range(N):
        q = dict(base)
        for n in reg.upper_all:
            lo, hi = ranges[n]
            q[n] = rng.uniform(lo, hi)
        truth = g.truth_contacts(q, 0.0)
        t0 = time.perf_counter()
        d, _, _ = g.evaluate(q)
        t_eval.append(time.perf_counter() - t0)
        t_pos = bool(truth & mon)
        if truth - mon:
            unmon += 1
        pos += t_pos
        fn += t_pos and d >= d_block
        fn0 += t_pos and d > 0.0
        fp += (not t_pos) and d < d_block
        # 게이트 1회분: 직전 목표 평가 + 후보 평가 + 5구간 스윕 (코어 _arm_update 와 동일 구성)
        q2 = dict(q)
        t0 = time.perf_counter()
        g.evaluate(q)
        g.evaluate(q2)
        g.swept_min(base, q2, 5)
        t_gate.append(time.perf_counter() - t0)
    ms = lambda a, p: float(np.percentile(a, p) * 1e3)
    return {"distribution": label, "poses": N, "truth_positive_monitored": int(pos), "false_negative_d_ge_dblock": int(fn),
            "false_negative_d_gt_0": int(fn0), "false_positive_d_lt_dblock_no_truth": int(fp),
            "poses_with_unmonitored_pair_contact": int(unmon),
            "evaluate_ms": {"p50": ms(t_eval, 50), "p99": ms(t_eval, 99), "max": ms(t_eval, 100)},
            "gate_per_arm_tick_ms(2 eval+5-seg sweep)": {"p50": ms(t_gate, 50), "p99": ms(t_gate, 99), "max": ms(t_gate, 100)}}


def main():
    core, reg, cfg = make_core("L4", "both")
    lim = core.lim
    soft = {n: lim.soft[n] for n in reg.upper_all}
    simr = {n: lim.base_range(n) for n in reg.upper_all}
    rows = [run(core, reg, lim, soft, "official_soft0.9_ranges", 1), run(core, reg, lim, simr, "soft0.9_cap_sim_override_ranges", 2)]
    out = Path.home() / "k1_real_ws/logs/verification"
    out.mkdir(parents=True, exist_ok=True)
    (out / "t6_collision_accuracy.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
