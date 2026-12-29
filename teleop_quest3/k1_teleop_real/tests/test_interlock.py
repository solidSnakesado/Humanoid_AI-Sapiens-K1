"""능력 분리 인터락: 실기 명령 발행 코드가 2단계에 존재하지 않음을 검사"""
import re
from pathlib import Path

import pytest
from k1_teleop_real.dryrun_sink import ForbiddenTopicError, assert_dryrun_topic

SRC = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("topic", ["/joint_group_impedance_controller/commands", "/k1_teleop", "/k1_teleop/",
                                   "k1_teleop/x", "/k1_teleop//x", "/k1_teleop/../joint_states", "/ k1_teleop/x",
                                   "/k1_teleop/joint_group_impedance_controller/commands", "/joint_states",
                                   "/ai_sapiens_rc/status", "", "/k1_teleop/x y", None])
def test_forbidden_topics(topic):
    with pytest.raises(ForbiddenTopicError):
        assert_dryrun_topic(topic)


def test_allowed_topic():
    assert assert_dryrun_topic("/k1_teleop/dry_run_command") == "/k1_teleop/dry_run_command"


def test_command_publisher_only_lazily_imported_by_bridge():
    """3단계: 실기 발행 모듈은 존재하되, bridge_app 의 '함수 내부' 지연 import 로만 참조되어야 한다
    (모듈 최상단 import 가 있으면 dry-run 에서도 로드됨)."""
    assert (SRC / "k1_teleop_real/ros_command_publisher.py").exists()
    for f in list((SRC / "k1_teleop_real").glob("*.py")) + list((SRC / "scripts").glob("*.py")):
        txt = f.read_text()
        top = re.findall(r"^(?:from|import)\s+[^\n]*ros_command_publisher", txt, re.M)
        assert not top, f"{f.name}: 최상단 import 금지"
        if "ros_command_publisher" in txt and f.name not in ("ros_command_publisher.py", "real_interlock.py"):
            assert f.name in ("bridge_app.py", "paths.py"), f.name   # paths.py 는 주석 언급뿐


def test_only_guarded_publishers_in_source():
    """create_publisher 는 dryrun_sink(토픽 검증), ros_state_tap 의 GuardedNode, 3단계 ros_command_publisher 에서만 등장해야 한다."""
    users = {}
    for f in list((SRC / "k1_teleop_real").glob("*.py")) + list((SRC / "scripts").glob("*.py")):
        n = len(re.findall(r"create_publisher|ActionClient|create_client", f.read_text()))
        if n:
            users[f.name] = n
    assert set(users) <= {"dryrun_sink.py", "ros_state_tap.py", "ros_command_publisher.py"}, users


def test_bridge_refuses_real_mode():
    import types
    from k1_teleop_real.bridge_app import run_bridge
    with pytest.raises(SystemExit):
        run_bridge(types.SimpleNamespace(mode="real"))


def test_service_calls_limited_to_get_parameters():
    txt = (SRC / "k1_teleop_real/ros_state_tap.py").read_text()
    assert txt.count("create_client(") == 1 and "GetParameters" in txt
    assert "SetModeByName" not in txt and "set_mode" not in txt


def test_publish_calls_only_via_guarded_wrapper():
    """.publish( 는 DryRunPublisher(dryrun_sink)·그 호출부(bridge_app)·검증 후 발행하는 ros_command_publisher 에만 존재"""
    users = {f.name for f in list((SRC / "k1_teleop_real").glob("*.py")) + list((SRC / "scripts").glob("*.py"))
             if re.search(r"\.publish\(", f.read_text())}
    assert users <= {"dryrun_sink.py", "bridge_app.py", "ros_command_publisher.py"}, users


def test_safe_ros_shutdown_after_context_already_shut_down():
    """Ctrl+C 로 rclpy 컨텍스트가 이미 종료된 뒤에도 정리 함수가 예외 없이 끝나야 한다 (RCLError 재현 방지)."""
    import rclpy
    from k1_teleop_real.ros_state_tap import safe_ros_shutdown
    rclpy.init()
    node = rclpy.create_node("k1_shutdown_test")
    rclpy.shutdown()                       # SIGINT 핸들러가 먼저 종료한 상황
    safe_ros_shutdown(node, None, None)   # 예외 없이 통과해야 함
    safe_ros_shutdown(None, None, None)   # 다시 호출해도 안전
