"""격리 rclpy 시험 공통: K1(Zenoh/192.168.10.80)과 완전히 분리된 로컬 전용 DDS(ROS_LOCALHOST_ONLY, 별도 도메인)만 허용."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ISO_DOMAIN = "87"


def guard():
    """격리 환경이 아니면 즉시 중단 (실수로 실로봇 그래프에 붙는 것을 방지)"""
    assert os.environ.get("RMW_IMPLEMENTATION") == "rmw_fastrtps_cpp", "RMW 격리 실패"
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1" and os.environ.get("ROS_DOMAIN_ID") == ISO_DOMAIN
    assert not any(k.startswith("ZENOH") for k in os.environ), "Zenoh 환경변수 금지"
