#!/usr/bin/env bash
# 3단계 실기 브리지 래퍼: --mode real --level L1 --arm left --confirm-gantry 만 감싼다.
# K1_REAL_ARM 과 10분 인터락 파일은 여기서 만들지 않는다 → 사용자가 arm_real_interlock.sh 로 명시적으로 무장해야 한다.
# (실제 검증은 파이썬 real_interlock 이 수행; 여기서는 친절한 조기 안내만 한다.)
set -euo pipefail
if [ "${K1_REAL_ARM:-}" != "I_CONFIRM_GANTRY_AND_ESTOP_READY" ] || [ ! -f "$HOME/k1_real_ws/.real_arm_interlock" ]; then
  echo "[거부] 먼저 scripts/arm_real_interlock.sh 로 무장하고 안내된 export K1_REAL_ARM=... 를 직접 실행하세요 (10분 유효)." >&2
  exit 1
fi
set +u   # ROS setup.bash 는 미설정 변수(AMENT_TRACE_SETUP_FILES 등)를 참조한다
source /opt/ros/jazzy/setup.bash
source "$HOME/k1_real_ws/install/setup.bash"
set -u
exec "$HOME/k1_real_ws/.venv312/bin/python" -B "$HOME/k1_real_ws/src/k1_teleop_real/scripts/06_k1_safety_bridge.py" \
  --mode real --level L1 --arm left --confirm-gantry "$@"
