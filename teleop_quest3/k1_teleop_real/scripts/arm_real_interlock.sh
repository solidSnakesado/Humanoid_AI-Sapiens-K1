#!/usr/bin/env bash
# 3단계 실기 인터락 무장 (사람이 직접 실행). 10분 유효 인터락 파일(~/k1_real_ws/.real_arm_interlock)만 만든다.
# 환경변수 K1_REAL_ARM 은 부모 셸에 설정할 수 없으므로 아래 안내대로 사용자가 직접 export 해야 한다.
#   arm_real_interlock.sh          무장 (확인 문구 입력 필요)
#   arm_real_interlock.sh disarm   인터락 파일 삭제
set -euo pipefail
PY="${K1_PY:-$HOME/k1_real_ws/.venv312/bin/python}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
if [ "${1:-arm}" = "disarm" ]; then exec "$PY" -m k1_teleop_real.real_interlock disarm; fi
cat <<MSG
[3단계 실기 무장] 아래를 모두 눈으로 확인했습니까?
  1) K1이 갠트리에 체결되어 있고, 한 사람이 물리 E-Stop 에 손을 대고 있다
  2) K1 이 Damping 이고, ai_sapiens_sim2real 이 중지되었다 (명령 토픽 발행자 0)
  3) 조종기 SC 스위치(CH7)가 가운데(1500)이다 (1000=Damping 이면 시작 거부됨)
MSG
read -r -p "계속하려면 I_CONFIRM_GANTRY_AND_ESTOP_READY 를 입력: " ans
[ "$ans" = "I_CONFIRM_GANTRY_AND_ESTOP_READY" ] || { echo "확인 문구 불일치: 무장하지 않음" >&2; exit 1; }
"$PY" -m k1_teleop_real.real_interlock arm
echo "다음 단계(직접 입력):  export K1_REAL_ARM=I_CONFIRM_GANTRY_AND_ESTOP_READY  &&  $HOME/k1_real_ws/src/k1_teleop_real/scripts/run_real_bridge.sh"
