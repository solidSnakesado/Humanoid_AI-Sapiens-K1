"""읽기 전용 참조 경로 모음 (기존 저장소는 읽기만 하고 절대 수정하지 않는다)."""
from pathlib import Path

HOME = Path.home()
AI_SAPIENS = HOME / "k1_teleop_ws/ai_sapiens"
MJCF_K1 = AI_SAPIENS / "ai_sapiens_description/mujoco/k1_rev3/k1.xml"
K1_CONFIG = AI_SAPIENS / "ai_sapiens_sim2real/config/k1_config.yaml"
CONTROLLERS_YAML = AI_SAPIENS / "ai_sapiens_bringup/config/k1_rev1/k1_rev1_controllers.yaml"
PKG_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PKG_ROOT / "config"
LOG_DIR = HOME / "k1_real_ws/logs"
COMMAND_TOPIC_FORBIDDEN = "/joint_group_impedance_controller/commands"  # 드라이런은 이 토픽에 발행할 수 없다 (3단계 --mode real 의 ros_command_publisher 만 예외)
