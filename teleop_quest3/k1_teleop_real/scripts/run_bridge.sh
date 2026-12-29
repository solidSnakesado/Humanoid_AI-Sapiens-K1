#!/usr/bin/env bash
# 안전 브리지(py3.12) 실행 래퍼: ROS Jazzy + 로컬 인터페이스 빌드 + venv312
source /opt/ros/jazzy/setup.bash
source "$HOME/k1_real_ws/install/setup.bash"
exec "$HOME/k1_real_ws/.venv312/bin/python" -B "$HOME/k1_real_ws/src/k1_teleop_real/scripts/06_k1_safety_bridge.py" "$@"
