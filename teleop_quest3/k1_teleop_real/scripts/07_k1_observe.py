#!/usr/bin/env python3
"""실 K1 읽기 전용 관측 (T3 / T9). 발행자 0개 노드로 구독과 읽기 전용 파라미터 조회만 수행한다.

  07_k1_observe.py --duration 30                 # T3: 30초 구독 통계
  07_k1_observe.py --duration 60 --estop-watch   # T9: 물리 E-Stop/RC 스위치 변화를 실시간 출력 (사용자가 스위치 조작)
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from k1_teleop_real import paths  # noqa: E402
from k1_teleop_real.joint_registry import (four_way_check, load_mjcf_joint_names, load_robot_joint_order,  # noqa: E402
                                           load_upper_body)
from k1_teleop_real.ros_state_tap import (StateTap, safe_ros_shutdown, configure_zenoh_client, make_node, publisher_info,  # noqa: E402
                                          read_controller_joints)

LOCAL_HASH_JSON = Path.home() / "k1_real_ws/install/ai_sapiens_interfaces/share/ai_sapiens_interfaces/msg/JointImpedanceCommand.json"


def pct(a, p):
    return float(np.percentile(a, p))


def gap_stats(arr):
    t = np.asarray(arr, dtype=float)
    if len(t) < 3:
        return {"n": int(len(t))}
    g = np.diff(t) * 1000.0
    dur = t[-1] - t[0]
    return {"n": int(len(t)), "rate_hz": float(len(t) / dur) if dur > 0 else 0.0, "p50_ms": pct(g, 50),
            "p95_ms": pct(g, 95), "p99_ms": pct(g, 99), "max_ms": float(g.max()),
            "gaps_gt_20ms": int((g > 20).sum()), "gaps_gt_50ms": int((g > 50).sum()), "gaps_gt_100ms": int((g > 100).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--endpoint", default="192.168.10.80:7447")
    ap.add_argument("--estop-watch", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    configure_zenoh_client(args.endpoint)
    rclpy.init()
    node = make_node("k1_observe_readonly")
    ex = SingleThreadedExecutor()
    ex.add_node(node)

    def spin_until(fut, timeout):
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            ex.spin_once(timeout_sec=0.05)
        return fut.done()

    report = {"endpoint": args.endpoint, "duration_s": args.duration}
    try:
        joints = read_controller_joints(node, spin_until)
        report["controller_joints_source"] = "get_parameters(read-only)"
        report["controller_joints"] = joints
        pubs_before = publisher_info(node)
        tap = StateTap(node, joints, record=True)
        th = threading.Thread(target=ex.spin, daemon=True)
        th.start()
        t0 = time.monotonic()
        last = None
        while time.monotonic() - t0 < args.duration:
            time.sleep(0.05)
            if args.estop_watch and tap.rc_msgs:
                s = tap.rc_msgs[-1][1]
                key = (s.estop_active, s.estop_released, s.rc_link_ok, s.is_control_input_safe, s.channels.get(7), s.channels.get(8))
                if key != last:
                    last = key
                    print(f"[{time.monotonic() - t0:6.2f}s] estop_active={s.estop_active} estop_released={s.estop_released} "
                          f"rc_link_ok={s.rc_link_ok} control_safe={s.is_control_input_safe} CH7={s.channels.get(7)} "
                          f"CH8={s.channels.get(8)} tick={s.realtime_tick}", flush=True)
        pubs_after = publisher_info(node)
        report["publishers_before"], report["publishers_after"] = pubs_before, pubs_after
        local_hash = json.loads(LOCAL_HASH_JSON.read_text())["type_hashes"][0]["hash_string"]
        report["local_type_hash"] = local_hash
        report["hash_match"] = [p["hash"] == local_hash for p in pubs_after]
        recs = tap.record
        if not recs:
            raise SystemExit("/joint_states 수신 없음")
        names = recs[0][1]
        report["joint_states_names"] = names
        report["four_way"] = four_way_check(joints, names, load_robot_joint_order(paths.K1_CONFIG),
                                            load_mjcf_joint_names(paths.MJCF_K1))
        report["name_order_stable"] = all(r[1] == names for r in recs[:: max(1, len(recs) // 200)])
        report["arrays_complete"] = all(len(r[2]) == len(names) == len(r[3]) == len(r[4]) for r in recs[:: max(1, len(recs) // 200)])
        ts = [r[0] for r in recs]
        report["joint_states"] = gap_stats(ts)
        vel, eff = np.array([r[3] for r in recs]), np.array([r[4] for r in recs])
        upper = set(load_upper_body(paths.CONFIG_DIR / "upper_body_joints.yaml")["left"] + load_upper_body(paths.CONFIG_DIR / "upper_body_joints.yaml")["right"])
        report["per_joint"] = {n: {"vel_p99_abs": pct(np.abs(vel[:, i]), 99), "vel_max_abs": float(np.abs(vel[:, i]).max()),
                                   "effort_mean": float(eff[:, i].mean()), "effort_std": float(eff[:, i].std()),
                                   "effort_min": float(eff[:, i].min()), "effort_max": float(eff[:, i].max()),
                                   "effort_p99_abs": pct(np.abs(eff[:, i]), 99), "upper": n in upper}
                               for i, n in enumerate(names)}
        report["pos_range_during_obs_max_rad"] = float((np.array([r[2] for r in recs]).max(0) - np.array([r[2] for r in recs]).min(0)).max())
        rc = tap.rc_msgs
        report["rc_status"] = gap_stats(list(tap.rc_arrivals))
        if rc:
            snaps = [s for _, s in rc]
            fields = ["estop_active", "estop_released", "rc_link_ok", "is_control_input_safe", "status_data_valid", "crsf_failsafe",
                      "crsf_link_quality", "hardware_error_status"]
            report["rc_fields_unique"] = {f: sorted({getattr(s, f) for s in snaps}) for f in fields}
            chs = sorted({c for s in snaps for c in s.channels})
            report["rc_channels_us"] = {str(c): {"min": min(s.channels[c] for s in snaps if c in s.channels),
                                                  "max": max(s.channels[c] for s in snaps if c in s.channels),
                                                  "last": snaps[-1].channels.get(c)} for c in chs}
            report["rc_channels_valid_all"] = all(all(s.channel_valid.values()) for s in snaps)
            ticks = [s.realtime_tick for s in snaps]
            report["rc_tick_first_last"] = [ticks[0], ticks[-1]]
        report["mode_status"] = gap_stats(list(tap.mode_arrivals))
        report["mode_status_values"] = sorted({m[1:] for m in tap.mode_msgs})
        report["command_topic_publishers_before_after"] = [len(pubs_before), len(pubs_after)]
    finally:
        safe_ros_shutdown(node, ex, locals().get("th"))
    out = Path(args.out) if args.out else paths.LOG_DIR / f"t3_observe_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    js = report["joint_states"]
    print(f"[observe] joint_states n={js['n']} rate={js.get('rate_hz', 0):.1f}Hz p95={js.get('p95_ms', 0):.1f}ms "
          f"p99={js.get('p99_ms', 0):.1f}ms max={js.get('max_ms', 0):.1f}ms | 발행자 {report['command_topic_publishers_before_after']} | 리포트 {out}")


if __name__ == "__main__":
    main()
