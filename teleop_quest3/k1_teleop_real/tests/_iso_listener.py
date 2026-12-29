"""격리 DDS: 명령 토픽 구독자. stdin 이 닫힐 때까지 수신 후 요약 JSON 출력"""
import json
import sys
import threading
import time

from _iso_common import guard
guard()
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from ai_sapiens_interfaces.msg import JointImpedanceCommand as Msg

rclpy.init()
node = rclpy.create_node("k1_iso_listener")
rows = []
node.create_subscription(Msg, "/joint_group_impedance_controller/commands",
                         lambda m: rows.append([max(m.kp), min(m.kd), max(abs(x) for x in m.feedforward), len(m.positions)]),
                         QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=5000))
done = threading.Event()
threading.Thread(target=lambda: (sys.stdin.readline(), done.set()), daemon=True).start()
print("READY", flush=True)
while not done.is_set():
    rclpy.spin_once(node, timeout_sec=0.05)
end = time.monotonic() + 0.7
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
print("ROWS " + json.dumps(rows), flush=True)
rclpy.shutdown()
