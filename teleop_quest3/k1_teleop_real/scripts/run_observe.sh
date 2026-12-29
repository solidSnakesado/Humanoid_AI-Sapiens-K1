#!/usr/bin/env bash
# 읽기 전용 관측(T3/T9)
source /opt/ros/jazzy/setup.bash
source "$HOME/k1_real_ws/install/setup.bash"
exec "$HOME/k1_real_ws/.venv312/bin/python" -B "$HOME/k1_real_ws/src/k1_teleop_real/scripts/07_k1_observe.py" "$@"
