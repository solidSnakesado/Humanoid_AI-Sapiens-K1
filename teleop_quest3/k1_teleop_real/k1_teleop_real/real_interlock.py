"""3단계 실기 발행 6중 안전 인터락. 하나라도 실패하면 명령 발행자 생성 전에 즉시 거부한다 (fail-closed).

정적 조건(1~5, ROS 접속 전에 검사):
  1) ros_command_publisher.py 존재 + 명시적 --mode real (+ L1, 한 팔, sim-plant/yaml 대체 불가)
  2) 환경변수 K1_REAL_ARM=I_CONFIRM_GANTRY_AND_ESTOP_READY
  3) 10분 유효 인터락 파일 (scripts/arm_real_interlock.sh 가 생성, 만료/위조/심볼릭링크 거부)
  4) CLI 플래그 --confirm-gantry
  5) config/safety_levels.yaml 의 SHA-256 == config/approved_safety_levels.sha256 (L1 승인 기준 고정)
런타임 조건(6, 구독 연결 후·발행자 생성 전):
  명령 토픽 기존 발행자 정확히 0 / 23관절 4자 이름 일치 / RC 정상 / CH7(SC) 이 Damping(1000±50) 이 아님
이 모듈은 표준 라이브러리만 쓴다(무장 스크립트가 시스템 python 으로도 실행 가능).
"""
import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path

from .paths import COMMAND_TOPIC_FORBIDDEN as COMMAND_TOPIC
from .paths import CONFIG_DIR, HOME, PKG_ROOT

ARM_ENV, ARM_VALUE = "K1_REAL_ARM", "I_CONFIRM_GANTRY_AND_ESTOP_READY"
INTERLOCK_FILE = HOME / "k1_real_ws/.real_arm_interlock"
INTERLOCK_TTL_S = 600.0
SAFETY_YAML = CONFIG_DIR / "safety_levels.yaml"
APPROVED_HASH_FILE = CONFIG_DIR / "approved_safety_levels.sha256"
PUBLISHER_MODULE = PKG_ROOT / "k1_teleop_real/ros_command_publisher.py"
ALLOWED_LEVELS, ALLOWED_ARMS = ("L1",), ("left", "right")   # 3단계: L1 + 한 팔 전용
EXPECTED_JOINTS = 23
PRECHECK_SAMPLES, PRECHECK_GAP_S = 3, 0.5   # 발행자 수 연속 표본 (그래프 발견 지연 대비)
S6_STOP_HINT = "K1 터미널에서: docker exec ai_sapiens /command/s6-svc -d /run/service/ai_sapiens_sim2real"
CH7_MSG = ("CH7(SC 스위치)가 Damping(1000)입니다. sim2real을 Damping에서 중지한 뒤 브리지 시작 전에 조종기 SC 스위치를 "
           "가운데(1500)로 옮겨 주세요. 비상 시 다시 1000으로 내리면 즉시 Damping 정지됩니다")


class InterlockRefused(SystemExit):
    """거부 사유(한글)를 stderr 로 출력하고 종료코드 1 로 끝난다."""


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_approved_hash(path=None):
    """승인 해시 파일 첫 토큰(64자 hex). 없거나 형식 오류면 None."""
    try:
        tok = Path(path or APPROVED_HASH_FILE).read_text().split()[0].lower()
    except (OSError, IndexError):
        return None
    return tok if re.fullmatch(r"[0-9a-f]{64}", tok) else None


def check_safety_hash(yaml_path=None, hash_path=None):
    """조건 5: 승인된 안전 레벨 파일과 바이트 단위로 동일한가. 문제 설명(없으면 None) 반환."""
    approved = read_approved_hash(hash_path)
    if approved is None:
        return f"승인 해시 파일이 없거나 형식 오류: {hash_path or APPROVED_HASH_FILE}"
    try:
        cur = sha256_file(yaml_path or SAFETY_YAML)
    except OSError as ex:
        return f"safety_levels.yaml 을 읽을 수 없음: {ex}"
    if cur != approved:
        return f"safety_levels.yaml SHA-256 불일치 (현재 {cur[:12]}… ≠ 승인 {approved[:12]}…): 승인되지 않은 안전 한계값 변경"
    return None


def write_interlock(path=None, now=None, yaml_path=None, hash_path=None):
    """무장 스크립트가 호출: 승인 해시가 맞을 때만 10분 유효 인터락 파일을 원자적으로 생성(0600)."""
    bad = check_safety_hash(yaml_path, hash_path)
    if bad:
        raise InterlockRefused(f"[인터락 무장 거부] {bad}")
    path, now = Path(path or INTERLOCK_FILE), time.time() if now is None else now
    body = {"v": 1, "created": now, "expires": now + INTERLOCK_TTL_S, "uid": os.getuid(),
            "yaml_sha256": sha256_file(yaml_path or SAFETY_YAML), "nonce": secrets.token_hex(8)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(body, f)
    os.replace(tmp, path)
    return body


def disarm(path=None):
    try:
        Path(path or INTERLOCK_FILE).unlink()
        return True
    except OSError:
        return False


def check_interlock_file(path=None, now=None, yaml_path=None):
    """조건 3: 유효한 인터락 파일인가. 문제 설명(없으면 None) 반환."""
    path, now = Path(path or INTERLOCK_FILE), time.time() if now is None else now
    try:
        st = os.lstat(path)
    except OSError:
        return f"인터락 파일 없음: scripts/arm_real_interlock.sh 로 무장하세요 ({path})"
    if not os.path.isfile(path) or os.path.islink(path):
        return "인터락 파일이 일반 파일이 아님(심볼릭 링크 등)"
    if st.st_uid != os.getuid() or st.st_mode & 0o022:
        return "인터락 파일 소유자/권한 이상(본인 소유, 그룹/타인 쓰기 금지)"
    try:
        d = json.loads(path.read_text())
        created, expires, sha = float(d["created"]), float(d["expires"]), str(d["yaml_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return "인터락 파일 형식 오류(위조/손상)"
    if not (created - 5.0 <= now) or expires - created > INTERLOCK_TTL_S + 1.0:
        return "인터락 파일 시각 이상(미래 생성 또는 유효기간 10분 초과)"
    if now > expires:
        return f"인터락 파일 만료됨({now - expires:.0f}초 전, 유효 10분): arm_real_interlock.sh 를 다시 실행하세요"
    if sha != sha256_file(yaml_path or SAFETY_YAML):
        return "인터락 파일이 다른 버전의 safety_levels.yaml 로 생성됨"
    return None


def check_static(args, env=None, now=None, *, module_path=None, interlock_path=None, yaml_path=None, hash_path=None):
    """조건 1~5. 실패 사유(한글) 목록 반환 (빈 목록이어야 통과). 모든 실패를 한 번에 알려준다."""
    env = os.environ if env is None else env
    g, fails = (lambda k, d=None: getattr(args, k, d)), []
    if not Path(module_path or PUBLISHER_MODULE).is_file():
        fails.append("[1] ros_command_publisher.py 가 없음")
    if g("mode") != "real":
        fails.append("[1] 명시적 --mode real 이 아님")
    if g("level") not in ALLOWED_LEVELS:
        fails.append(f"[1] 3단계 실기는 레벨 {ALLOWED_LEVELS} 만 허용 (요청: {g('level')})")
    if g("arm") not in ALLOWED_ARMS:
        fails.append(f"[1] 3단계 실기는 한 팔({'/'.join(ALLOWED_ARMS)})만 허용 (요청: {g('arm')})")
    if g("sim_plant") or g("dry_run_topic") or g("allow_yaml_joints"):
        fails.append("[1] 실기 모드에서는 --sim-plant/--dry-run-topic/--allow-yaml-joints 사용 불가")
    if env.get(ARM_ENV) != ARM_VALUE:
        fails.append(f"[2] 환경변수 {ARM_ENV}={ARM_VALUE} 가 설정되지 않음")
    bad = check_interlock_file(interlock_path, now, yaml_path)
    if bad:
        fails.append(f"[3] {bad}")
    if g("confirm_gantry") is not True:
        fails.append("[4] --confirm-gantry 플래그 없음 (갠트리 체결/E-Stop 대기 확인 필요)")
    bad = check_safety_hash(yaml_path, hash_path)
    if bad:
        fails.append(f"[5] {bad}")
    return fails


def check_runtime(*, publisher_counts, controller_joints, js_names, k1_order, mjcf_names, rc, damping_switch):
    """조건 6 (발행자 생성 전). publisher_counts: 연속 표본 목록. rc: RcSnapshot|None."""
    from .joint_registry import JointMismatch, four_way_check
    fails = []
    if not publisher_counts or any(c != 0 for c in publisher_counts):
        fails.append(f"[6] {COMMAND_TOPIC} 기존 발행자 수 {publisher_counts} (정확히 0 이어야 함): "
                     f"ai_sapiens_sim2real 중지 필요 → {S6_STOP_HINT}")
    if len(controller_joints) != EXPECTED_JOINTS:
        fails.append(f"[6] 컨트롤러 관절 수 {len(controller_joints)} != {EXPECTED_JOINTS}")
    try:
        four_way_check(controller_joints, js_names, k1_order, mjcf_names)
    except JointMismatch as ex:
        fails.append(f"[6] 4자 관절 이름 불일치: {ex}")
    if rc is None:
        return fails + ["[6] /ai_sapiens_rc/status 수신 없음"]
    for ok, why in ((rc.status_data_valid, "RC 상태 데이터 무효"), (not rc.estop_active, "E-Stop 활성(estop_active=True)"),
                    (rc.estop_released, "E-Stop 해제 안 됨(estop_released=False)"),
                    (rc.rc_link_ok, "RC 링크 불량(rc_link_ok=False)"),
                    (rc.is_control_input_safe, "제어 입력 불안전(is_control_input_safe=False)")):
        if not ok:
            fails.append(f"[6] {why}")
    ch, us = damping_switch["channel"], rc.channels.get(damping_switch["channel"])
    if us is None or not rc.channel_valid.get(ch, False):
        fails.append(f"[6] CH{ch} 값을 확인할 수 없음(무효/미수신)")
    elif abs(us - damping_switch["rc_us"]) <= damping_switch["tolerance"]:
        fails.append(f"[6] {CH7_MSG}")
    return fails


def refuse(fails):
    raise InterlockRefused("[실기 인터락 거부] 명령 발행자를 만들지 않고 종료합니다:\n  - " + "\n  - ".join(fails))


def require_static(args, **kw):
    fails = check_static(args, **kw)
    if fails:
        refuse(fails)


def main(argv=None):
    """python -m k1_teleop_real.real_interlock arm|disarm  (arm_real_interlock.sh 가 호출)"""
    import sys
    cmd = (argv if argv is not None else sys.argv[1:] or [""])[0]
    if cmd == "arm":
        body = write_interlock()
        print(f"인터락 파일 생성: {INTERLOCK_FILE} (유효 {INTERLOCK_TTL_S / 60:.0f}분, 만료 "
              f"{time.strftime('%H:%M:%S', time.localtime(body['expires']))})")
    elif cmd == "disarm":
        print("인터락 해제" if disarm() else "인터락 파일 없음")
    else:
        raise SystemExit("사용법: real_interlock arm|disarm")


if __name__ == "__main__":
    main()
