"""격리 DDS: GuardedNode 잠금, 발행자 QoS(RELIABLE/VOLATILE/depth 10), 메시지 수신, 발행자 수 질의"""
import time

from _iso_common import guard
guard()
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from ai_sapiens_interfaces.msg import JointImpedanceCommand as Msg
from k1_teleop_real import paths
from k1_teleop_real.bridge_app import build_core, make_real_publisher
from k1_teleop_real.dryrun_sink import ForbiddenTopicError
from k1_teleop_real.joint_registry import load_controller_joints_yaml
from k1_teleop_real.ros_state_tap import init_ros_no_signal, make_node, publisher_info, safe_ros_shutdown

TOPIC = "/joint_group_impedance_controller/commands"
init_ros_no_signal()
node = make_node("k1_iso_node_check")
try:
    node.create_publisher(Msg, TOPIC, 10)
    raise SystemExit("잠금 실패: 기본 노드가 명령 토픽 발행자를 만들었다")
except ForbiddenTopicError:
    pass
assert publisher_info(node) == []
core, reg, _ = build_core(load_controller_joints_yaml(paths.CONTROLLERS_YAML), "L1", "left")
got = []
node.create_subscription(Msg, TOPIC, got.append, QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=50))
pub = make_real_publisher(node, reg, core)
assert node.command_topic_unlocked is False
try:
    node.create_publisher(Msg, TOPIC, 10)       # 잠금이 다시 닫혔는지
    raise SystemExit("재잠금 실패")
except ForbiddenTopicError:
    pass
meas = core.ready_target
assert pub.publish_emergency_damping(meas) == 10
end = time.monotonic() + 5
while len(got) < 10 and time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
assert len(got) == 10, len(got)
assert all(len(m.positions) == 23 and set(m.kp) == {0.0} and set(m.kd) == {3.0} and set(m.feedforward) == {0.0} for m in got)
assert list(got[0].positions) == [meas[n] for n in reg.controller_joints]
time.sleep(0.5)
infos = publisher_info(node)
assert len(infos) == 1, infos
pi = node.get_publishers_info_by_topic(TOPIC)[0]
q = pi.qos_profile
# (rmw_fastrtps 의 그래프 질의는 history/depth 를 UNKNOWN/0 으로 보고하므로 depth 10 은 test_real_stage3 에서 생성 QoS 객체로 검증)
assert q.reliability == ReliabilityPolicy.RELIABLE and q.durability == DurabilityPolicy.VOLATILE, q
safe_ros_shutdown(node, None, None)
print("ISO_NODE_OK", flush=True)
