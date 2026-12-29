#!/usr/bin/env python3
"""안전 브리지 진입점 (Python 3.12 + rclpy + mujoco). 기본 모드는 dry-run (명령 발행 코드 미생성).

실행(권장: scripts/run_bridge.sh 래퍼):
  06_k1_safety_bridge.py --level L1 --arm left                 # 실 K1 구독 + Quest 프런트엔드 UDP
  06_k1_safety_bridge.py --sim-plant --duration 20             # 가상 로봇(ROS 없음)
  run_real_bridge.sh                                            # 3단계 실기(6중 인터락, arm_real_interlock.sh 로 무장 후)
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from k1_teleop_real.bridge_app import run_bridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="dry-run", choices=["dry-run", "real"], help="real: 3단계 실기 발행 (6중 인터락 필요, 기본 dry-run)")
    ap.add_argument("--confirm-gantry", action="store_true", help="갠트리 체결·E-Stop 대기 확인 (--mode real 인터락 4)")
    ap.add_argument("--level", default="L1", choices=["L1", "L2", "L3", "L4"])
    ap.add_argument("--arm", default="left", choices=["left", "right", "both"])
    ap.add_argument("--duration", type=float, default=0.0, help="초 (0=Ctrl+C 까지)")
    ap.add_argument("--endpoint", default="192.168.10.80:7447", help="Jetson rmw_zenohd (클라이언트 모드)")
    ap.add_argument("--sim-plant", action="store_true", help="ROS 없이 가상 로봇으로 폐루프")
    ap.add_argument("--dry-run-topic", default=None, help="선택: /k1_teleop/ 접두사 토픽에만 발행")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--allow-yaml-joints", action="store_true", help="joints 파라미터 조회 실패 시 YAML 대체(경고)")
    run_bridge(ap.parse_args())


if __name__ == "__main__":
    main()
