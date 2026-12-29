#!/usr/bin/env bash
# 프런트엔드(py3.11, 시뮬 venv 재사용 — venv 는 수정하지 않음)
exec "$HOME/k1_teleop_ws/.venv/bin/python" -B "$HOME/k1_real_ws/src/k1_teleop_real/scripts/05_k1_frontend.py" "$@"
