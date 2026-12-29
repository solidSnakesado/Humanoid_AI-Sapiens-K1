"""격리 DDS: 실제 rclpy 컨텍스트 + 실제 RealCommandPublisher + run_bridge (입력만 가상). 인자: <mode> <tmpdir>"""
import os
import sys
import time
import types

from _iso_common import guard
guard()
from dataclasses import replace

mode, tmp = sys.argv[1], sys.argv[2]
from k1_teleop_real import paths, real_interlock as ri
from k1_teleop_real import bridge_app
from k1_teleop_real.bridge_app import build_core, healthy_rc, run_bridge
from k1_teleop_real.joint_registry import load_controller_joints_yaml
from k1_teleop_real.ros_state_tap import init_ros_no_signal, make_node, publisher_info, safe_ros_shutdown

CJ = load_controller_joints_yaml(paths.CONTROLLERS_YAML)
Q0 = build_core(CJ, "L1", "left")[0].ready_target
if mode == "real":
    ri.INTERLOCK_FILE = ri.Path(tmp) / ".il"          # 실제 무장 파일(~/k1_real_ws/.real_arm_interlock)은 건드리지 않는다
    ri.PRECHECK_GAP_S = 0.2
    os.environ[ri.ARM_ENV] = ri.ARM_VALUE
    ri.write_interlock()


class Tap:
    n = 0

    def poll_joint_state(self):
        z = {k: 0.0 for k in Q0}
        return time.monotonic(), dict(Q0), dict(z), dict(z)

    def poll_rc(self):
        self.n += 1
        return time.monotonic(), replace(healthy_rc(), realtime_tick=self.n % 32768)

    def poll_mode(self):
        return None


def factory(args):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    init_ros_no_signal()
    node = make_node("k1_iso_bridge")
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    rc = healthy_rc()

    def shutdown():
        print(f"HARNESS_CTX_SHUTDOWN rclpy.ok={rclpy.ok()}", flush=True)
        safe_ros_shutdown(node, ex, None)

    return {"joints": CJ, "tap": Tap(), "node": node, "js_names": list(CJ), "shutdown": shutdown,
            "pubs": lambda: len(publisher_info(node)), "rc": lambda: rc,
            "make_publisher": lambda reg, core: bridge_app.make_real_publisher(node, reg, core)}


args = types.SimpleNamespace(mode=mode, level="L1", arm="left", duration=0.0, endpoint="none", sim_plant=False,
                             dry_run_topic=None, log_dir=tmp, allow_yaml_joints=False, confirm_gantry=(mode == "real"))
run_bridge(args, factory)
print("HARNESS_DONE", flush=True)
