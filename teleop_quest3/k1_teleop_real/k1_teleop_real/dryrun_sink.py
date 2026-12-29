"""드라이런 출력: 로컬 JSONL 로그가 기본, 선택적으로 /k1_teleop/ 접두사 토픽에만 발행 허용.

능력 분리: 이 파일에서 만들 수 있는 ROS 발행자는 '/k1_teleop/...' 토픽뿐이며
다른 이름(특히 실기 명령 토픽)은 예외로 거부한다.
"""
import json
import re
import time
from pathlib import Path

from .paths import COMMAND_TOPIC_FORBIDDEN, LOG_DIR

ALLOWED_PREFIX = "/k1_teleop/"


class ForbiddenTopicError(Exception):
    pass


def assert_dryrun_topic(topic):
    """드라이런 토픽 이름 검증: '/k1_teleop/' 접두사만 허용. 정규화 우회(//, .., 공백)도 거부."""
    if not isinstance(topic, str) or topic != topic.strip():
        raise ForbiddenTopicError(f"토픽 이름 형식 오류: {topic!r}")
    if "//" in topic or ".." in topic or re.search(r"[^A-Za-z0-9_/~]", topic):
        raise ForbiddenTopicError(f"허용되지 않는 문자/경로: {topic!r}")
    if "joint_group_impedance_controller" in topic or topic == COMMAND_TOPIC_FORBIDDEN:
        raise ForbiddenTopicError(f"실기 명령 토픽은 2단계에서 발행 불가: {topic!r}")
    if not topic.startswith(ALLOWED_PREFIX) or len(topic) <= len(ALLOWED_PREFIX):
        raise ForbiddenTopicError(f"'/k1_teleop/' 접두사 토픽만 허용: {topic!r}")
    return topic


class JsonlLogger:
    def __init__(self, directory=LOG_DIR, prefix="dryrun", every=5):
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.path = Path(directory) / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self._f = open(self.path, "a", buffering=1)
        self.every, self._n = max(1, every), 0

    def event(self, now, kind, detail=""):
        self._f.write(json.dumps({"t": round(now, 4), "ev": kind, "detail": detail}) + "\n")

    def frame(self, now, frame, status=None):
        self._n += 1
        if self._n % self.every:
            return
        self._f.write(json.dumps({"t": round(now, 4), "state": frame.state,
                                  "pos": {k: round(v, 5) for k, v in frame.positions.items()},
                                  "kp": {k: round(v, 3) for k, v in frame.kp.items()},
                                  "kd": {k: round(v, 3) for k, v in frame.kd.items()},
                                  "status": status}) + "\n")

    def close(self):
        self._f.close()


class DryRunPublisher:
    """선택 기능(기본 꺼짐): 같은 JointImpedanceCommand 를 /k1_teleop/ 토픽에 발행. 생성 시점에 토픽 이름을 검증한다."""

    def __init__(self, node, msg_type, registry, topic="/k1_teleop/dry_run_command"):
        self.topic = assert_dryrun_topic(topic)
        self.reg, self.msg_type = registry, msg_type
        self._pub = node.create_publisher(msg_type, self.topic, 10)

    def publish(self, frame, stamp=None):
        pos, ff, kp, kd = self.reg.build_arrays(frame.positions, frame.ff, frame.kp, frame.kd)
        msg = self.msg_type()
        msg.positions, msg.feedforward, msg.kp, msg.kd = pos, ff, kp, kd
        if stamp is not None:
            msg.header.stamp = stamp
        self._pub.publish(msg)
