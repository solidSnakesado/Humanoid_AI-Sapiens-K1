import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 시험은 어떤 경우에도 실 K1 그래프(Zenoh)에 붙지 않는다: 로컬 전용 DDS 강제, 셸의 실기 무장 변수 제거
os.environ.update(RMW_IMPLEMENTATION="rmw_fastrtps_cpp", ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID="87")
for _k in ("ZENOH_CONFIG_OVERRIDE", "K1_REAL_ARM"):
    os.environ.pop(_k, None)
