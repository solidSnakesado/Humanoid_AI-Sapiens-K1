"""로컬 격리(ROS_LOCALHOST_ONLY=1, 도메인 87, rmw_fastrtps_cpp, Zenoh 없음) 실제 rclpy 시험.
K1(192.168.10.80)에는 어떤 연결도 하지 않는다. 각 시험은 별도 프로세스로 실행해 이 프로세스의 ROS 환경을 오염시키지 않는다."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"


def iso_env():
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("ZENOH", "RMW_", "ROS_DOMAIN", "ROS_LOCALHOST"))}
    return dict(keep, RMW_IMPLEMENTATION="rmw_fastrtps_cpp", ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID="87",
                PYTHONDONTWRITEBYTECODE="1")


class Proc:
    def __init__(self, args, env=None, stdin=False):
        self.p = subprocess.Popen([sys.executable, "-B", *map(str, args)], stdin=subprocess.PIPE if stdin else None,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env or iso_env())
        self.out, self.err = [], []
        for stream, buf in ((self.p.stdout, self.out), (self.p.stderr, self.err)):
            threading.Thread(target=lambda s=stream, b=buf: [b.append(line) for line in s], daemon=True).start()

    def wait_for(self, needle, timeout=60):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if any(needle in line for line in self.out):
                return True
            if self.p.poll() is not None:
                time.sleep(0.2)
                return any(needle in line for line in self.out)
            time.sleep(0.05)
        return False

    def finish(self, timeout=30):
        try:
            self.p.wait(timeout)
        except subprocess.TimeoutExpired:
            self.p.kill()
            raise
        time.sleep(0.2)
        return self.p.returncode, "".join(self.out), "".join(self.err)

    def cleanup(self):
        if self.p.poll() is None:
            self.p.kill()


@pytest.fixture
def procs():
    ps = []
    yield ps
    for p in ps:
        p.cleanup()


def test_iso_node_guard_qos_and_messages(procs):
    p = Proc([HERE / "_iso_node_check.py"])
    procs.append(p)
    rc, out, err = p.finish(90)
    assert rc == 0 and "ISO_NODE_OK" in out, out + err


@pytest.mark.parametrize("mode", ["real", "dry-run"])
def test_iso_sigint_end_to_end(procs, tmp_path, mode):
    """실제 rclpy 컨텍스트: 램프 중 SIGINT → (real) kp=0,kd=3,ff=0 Damping 10프레임이 컨텍스트 종료 '전에' 수신됨, exit 0, traceback 없음"""
    lis = Proc([HERE / "_iso_listener.py"], stdin=True)
    procs.append(lis)
    assert lis.wait_for("READY", 60), "".join(lis.err)
    br = Proc([HERE / "_iso_bridge.py", mode, tmp_path])
    procs.append(br)
    assert br.wait_for("시작 level=L1", 90), "".join(br.out) + "".join(br.err)
    time.sleep(3.3 if mode == "real" else 1.0)            # real: Capture→Handover→Ramp(kp>0) 구간까지 진행
    br.p.send_signal(signal.SIGINT)
    rc, out, err = br.finish(45)
    lis.p.stdin.write("\n")
    lis.p.stdin.flush()
    lrc, lout, lerr = lis.finish(30)
    assert rc == 0 and "Traceback" not in err and "HARNESS_DONE" in out, out + err
    rows = json.loads(next(line for line in lout.splitlines() if line.startswith("ROWS "))[5:])
    if mode == "dry-run":
        assert rows == [] and "ros_command_publisher" not in err
        return
    assert out.index("종료 Damping 프레임 10회") < out.index("HARNESS_CTX_SHUTDOWN rclpy.ok=True") < out.index("HARNESS_DONE")
    assert len(rows) >= 40 and all(r[3] == 23 and r[2] == 0.0 for r in rows)        # 전 프레임 길이 23, ff=0
    assert any(r[0] > 0.0 for r in rows[:-10]), "램프 중 kp>0 정상 프레임이 있어야 함"
    assert all(r[0] == 0.0 and r[1] == 3.0 for r in rows[-10:]), rows[-12:]            # 마지막 10개 = Damping
    assert not (tmp_path / ".il").exists()


def test_dry_run_sigint_sim_plant_exit0_no_traceback(procs, tmp_path):
    br = Proc([SCRIPTS / "06_k1_safety_bridge.py", "--sim-plant", "--log-dir", tmp_path])
    procs.append(br)
    assert br.wait_for("dry-run 시작", 60), "".join(br.out) + "".join(br.err)
    time.sleep(1.0)
    br.p.send_signal(signal.SIGINT)
    rc, out, err = br.finish(30)
    assert rc == 0 and "Traceback" not in err and "종료 ticks=" in out, out + err


def test_real_mode_cli_refused_without_interlock(procs, tmp_path):
    """실제 CLI: --mode real 이지만 인터락 미충족 → 즉시 거부(종료코드 1), ROS/발행자 접근 없음 (홈은 임시 디렉터리)"""
    env = dict(os.environ, HOME=str(tmp_path))
    env.pop("K1_REAL_ARM", None)
    p = Proc([SCRIPTS / "06_k1_safety_bridge.py", "--mode", "real", "--level", "L1", "--arm", "left", "--confirm-gantry",
              "--endpoint", "127.0.0.1:1", "--log-dir", tmp_path], env=env)
    procs.append(p)
    rc, out, err = p.finish(60)
    assert rc == 1 and "발행자를 만들지 않고" in err and "[2]" in err and "[3]" in err, out + err
