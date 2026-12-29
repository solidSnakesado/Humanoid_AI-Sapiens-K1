"""구독 전용 ROS 2 어댑터 (rclpy). 발행자 생성은 GuardedNode 가 토픽 이름을 검증한 뒤에만 허용한다.

허용되는 ROS 접근: /joint_states, /ai_sapiens_rc/status, /ai_sapiens/mode_status 구독,
컨트롤러 joints 파라미터 읽기 전용 조회, 명령 토픽 발행자 수 감시.
"""
import os
import time
from collections import deque

from .joint_registry import JointStateMapper
from .paths import COMMAND_TOPIC_FORBIDDEN
from .rc_status import snapshot_from_msg


def configure_zenoh_client(endpoint):
    """rmw_zenoh 를 클라이언트 모드로 Jetson 라우터에 연결 (rclpy.init 이전에 호출)."""
    os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"
    os.environ["ZENOH_CONFIG_OVERRIDE"] = f'mode="client";connect/endpoints=["tcp/{endpoint}"]'


def init_ros_no_signal():
    """rclpy 가 SIGINT 를 가로채 컨텍스트를 먼저 종료하지 못하게 한다. Ctrl+C 처리는 브리지의 신호 핸들러가 맡고,
    실기 모드에서는 Damping 10프레임 발행 → safe_ros_shutdown() 순서를 보장해야 하기 때문이다."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)


def make_node(name, allow_command_topic=False):
    """발행 능력이 제한된 노드. rclpy 는 표준 '/parameter_events' 발행자를 항상 만든다(파라미터를 설정하지 않으므로
    아무것도 발행되지 않음). 그 외 모든 발행자 생성은 /k1_teleop/ 접두사 토픽만 허용하고 나머지는 예외로 거부한다.
    allow_command_topic=True(3단계 --mode real, 인터락 통과 후)일 때만 실기 명령 토픽 1개를 추가로 허용한다."""
    from rclpy.node import Node
    from .dryrun_sink import assert_dryrun_topic

    class GuardedNode(Node):
        command_topic_unlocked = allow_command_topic   # 실기 브리지는 인터락 통과 직전에만 잠깐 True 로 연다

        def create_publisher(self, msg_type, topic, qos_profile, **kwargs):
            if topic != "/parameter_events" and not (self.command_topic_unlocked and topic == COMMAND_TOPIC_FORBIDDEN):
                assert_dryrun_topic(topic)
            return super().create_publisher(msg_type, topic, qos_profile, **kwargs)

    return GuardedNode(name, enable_rosout=False, start_parameter_services=False)


def safe_ros_shutdown(node=None, executor=None, thread=None):
    """Ctrl+C 시 rclpy 의 SIGINT 핸들러가 이미 컨텍스트를 종료했을 수 있다 → 중복 shutdown 오류를 무시하고 순서대로 정리."""
    import rclpy
    for step in (lambda: executor and executor.shutdown(), lambda: thread and thread.join(timeout=3.0),
                 lambda: node and node.destroy_node(), lambda: rclpy.ok() and rclpy.shutdown()):
        try:
            step()
        except Exception:   # 이미 종료된 컨텍스트/노드: 정리 목적이므로 무시
            pass


def read_controller_joints(node, executor_spin_until, timeout=8.0):
    """읽기 전용 get_parameters('joints') 호출. executor_spin_until(future, timeout) 로 완료를 기다린다."""
    from rcl_interfaces.srv import GetParameters
    cli = node.create_client(GetParameters, "/joint_group_impedance_controller/get_parameters")
    if not cli.wait_for_service(timeout_sec=timeout):
        raise TimeoutError("컨트롤러 get_parameters 서비스 없음")
    req = GetParameters.Request()
    req.names = ["joints"]
    fut = cli.call_async(req)
    if not executor_spin_until(fut, timeout):
        raise TimeoutError("joints 파라미터 조회 시간 초과")
    vals = fut.result().values
    if not vals or not list(vals[0].string_array_value):
        raise ValueError("joints 파라미터가 비어 있음")
    return list(vals[0].string_array_value)


def publisher_info(node, topic=COMMAND_TOPIC_FORBIDDEN):
    """명령 토픽 발행자 목록(읽기 전용 그래프 질의)"""
    out = []
    for p in node.get_publishers_info_by_topic(topic):
        th = getattr(p, "topic_type_hash", None)
        h = None
        if th is not None:   # rclpy 는 해시를 raw bytes 로 제공 -> 'RIHS01_<hex>' 문자열로 정규화
            h = f"RIHS{th.version:02d}_{bytes(th.value).hex()}" if isinstance(th.value, (bytes, bytearray)) else str(th)
        out.append({"node": p.node_name, "ns": p.node_namespace, "type": p.topic_type, "hash": h,
                    "reliability": str(p.qos_profile.reliability)})
    return out


class StateTap:
    """최신 메시지와 도착 시각(PC monotonic)만 보관한다. 헤더 stamp 는 신뢰하지 않는다."""

    def __init__(self, node, expected_names, record=False):
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        from ai_sapiens_interfaces.msg import ModeStatus, RcStatus
        self.mapper = JointStateMapper(expected_names)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self._js, self._js_t, self._js_seen = None, None, -1.0
        self.js_arrivals = deque(maxlen=400000)
        self.record = [] if record else None
        self.rc_arrivals, self.mode_arrivals = deque(maxlen=100000), deque(maxlen=100000)
        self._rc, self._rc_t, self._rc_seen = None, None, -1.0
        self._mode, self.mode_msgs = None, []
        self.rc_msgs = []
        node.create_subscription(JointState, "/joint_states", self._on_js, be)
        node.create_subscription(RcStatus, "/ai_sapiens_rc/status", self._on_rc, 10)
        node.create_subscription(ModeStatus, "/ai_sapiens/mode_status", self._on_mode, 10)

    def _on_js(self, msg):
        t = time.monotonic()
        self._js, self._js_t = msg, t
        self.js_arrivals.append(t)
        if self.record is not None:
            self.record.append((t, list(msg.name), list(msg.position), list(msg.velocity), list(msg.effort)))

    def _on_rc(self, msg):
        t = time.monotonic()
        self._rc, self._rc_t = msg, t
        self.rc_arrivals.append(t)
        if self.record is not None and len(self.rc_msgs) < 20000:
            self.rc_msgs.append((t, snapshot_from_msg(msg)))

    def _on_mode(self, msg):
        t = time.monotonic()
        self._mode = (t, msg.active_mode)
        self.mode_arrivals.append(t)
        if self.record is not None and len(self.mode_msgs) < 5000:
            self.mode_msgs.append((t, msg.active_mode, msg.authority, bool(msg.teleop_input_valid),
                                   bool(msg.api_heartbeat_valid), msg.last_transition_reason))

    def poll_joint_state(self):
        """새 메시지가 있으면 (도착시각, q, v, e) 이름 dict. 없으면 None. 이름 불일치는 JointMismatch."""
        msg, t = self._js, self._js_t
        if msg is None or t == self._js_seen:
            return None
        self._js_seen = t
        eff = list(msg.effort) if len(msg.effort) == len(msg.name) else [0.0] * len(msg.name)
        q, v, e = self.mapper.extract(list(msg.name), list(msg.position), list(msg.velocity), eff)
        return t, q, v, e

    def poll_rc(self):
        if self._rc is None or self._rc_t == self._rc_seen:
            return None
        self._rc_seen = self._rc_t
        return self._rc_t, snapshot_from_msg(self._rc)

    def latest_rc(self):
        """사전 점검용: 가장 최근 RC 상태 스냅샷(없으면 None)"""
        return None if self._rc is None else snapshot_from_msg(self._rc)

    def poll_mode(self):
        return self._mode
