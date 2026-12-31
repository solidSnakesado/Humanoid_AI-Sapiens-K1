Stage 1 실물 K1 읽기 전용 VLA 드라이런 스크립트(src/real_k1_dryrun.py) 구현 및 CPU 단위 검증

## 최우선 준수 규칙 (GPU 학습 동시 실행 중!)
1. **GPU 0% / 저우선순위 CPU 전용**: 현재 5070 Ti GPU에서 `smolvla_k1_push_v3` 본 학습이 실행 중이다. 모든 파이썬·테스트 명령은 반드시 `CUDA_VISIBLE_DEVICES="" nice -n 15`로 실행하고, 멀티프로세싱·GPU 추론·MuJoCo 렌더링·Isaac Sim 기동을 절대 하지 말 것.
2. **작업 범위 격리**: 오직 `/home/snake/k1_vla_ws/src/real_k1_dryrun.py` **신규 1개 파일(250줄 이하, Ponytail full)** 만 작성한다. 기존 `src/{k1_vla_env,gen_demos,eval_mujoco,k1_isaac_env,eval_isaac}.py` 및 `~/k1_real_ws`, `~/k1_teleop_ws`, `~/k1_vla_ws/outputs/smolvla_k1_push_v3`는 **읽기 전용**이다.
3. **Git 쓰기 금지**: 어떤 Git 쓰기 명령도 실행하지 않는다.
4. **임의 수치 금지**: 모든 상수 바로 옆에 한글 출처 주석을 단다(`k1_intel_realsense_d436.md`, `k1_real_vla_bridge_design.md`, `upper_body_joints.yaml`, `k1.urdf`, `k1_vla_env.py`, `eval_mujoco.py`).
5. **실물 K1 접속 금지**: 테스트 중 `192.168.10.80` 등 실물 K1 IP에 실제 접속하지 않고, 로컬 모의 테스트만 수행한다.
6. **한글 전용**: 주석, CLI 도움말, 터미널 로그, 완료 보고 모두 한글로 작성한다.

## 사전 읽기 (필수)
- `/home/snake/k1_vla_ws/docs/k1_real_vla_bridge_design.md`
- `/home/snake/k1_vla_ws/src/eval_mujoco.py` (`parse_act`, `make_server` HTTP 계약 확인)
- `/home/snake/k1_vla_ws/src/eval_isaac.py` (`RemotePolicy` HTTP 클라이언트 확인)
- `/home/snake/k1_real_ws/src/k1_teleop_real/config/upper_body_joints.yaml`
- `/home/snake/k1_real_ws/src/k1_teleop_real/k1_teleop_real/ros_state_tap.py` (`configure_zenoh_client`, `GuardedNode`, QoS 참고)

## 구현 사양: `/home/snake/k1_vla_ws/src/real_k1_dryrun.py` (Python 3.12 + ROS 2 Jazzy, 250줄 이하)
1. **환경 점검 먼저 (읽기 전용)**:
   - `/opt/ros/jazzy/setup.bash` + 시스템 `/usr/bin/python3`(3.12)에서 `rclpy`, `rmw_zenoh_cpp`, `sensor_msgs`, `numpy`, `yaml`, `PIL` 또는 `cv2` 설치 여부를 확인하고, 실제 설치된 최소 의존성만 사용한다(새 패키지 설치 금지).
2. **발행 원천 차단 (`ReadOnlyNode`)**:
   - `rclpy.node.Node` 서브클래스에서 `create_publisher`를 오버라이드해 `topic != "/parameter_events"`인 모든 발행자 생성 시 즉시 `RuntimeError`를 발생시킨다(모터 명령 발행 경로 원천 차단).
3. **ROS 2 Zenoh 클라이언트 연결 & 구독 전용**:
   - `rclpy.init()` 전에 `RMW_IMPLEMENTATION=rmw_zenoh_cpp`, `ZENOH_CONFIG_OVERRIDE=f'mode="client";connect/endpoints=["tcp/{args.robot_ip}:{args.zenoh_port}"]'` 설정 (기본 `192.168.10.80`, `7447`, 출처: `k1_intel_realsense_d436.md`).
   - 구독 토픽 (`BEST_EFFORT`, `KEEP_LAST(5)`):
     - `/camera/camera/color/image_raw/compressed` (`sensor_msgs/msg/CompressedImage`)
     - `/joint_states` (`sensor_msgs/msg/JointState`)
     - `/imu_sensor_broadcaster/imu` (`sensor_msgs/msg/Imu`, 선택: 수신되면 쿼터니언에서 전방 기울기 `bow` 계산, 미수신 시 `bow=0.0` + `bow_src="zero"` 기록)
4. **영상 디코딩 + 이름 기반 10관절 매핑**:
   - JPEG 바이트 → RGB `uint8` → `(360, 640, 3)` 리사이즈 (`CAM_W=640, CAM_H=360`, 1280×720의 정확히 1/2 다운샘플, 16:9 비율 유지).
   - 관절 매핑: `upper_body_joints.yaml`의 `left`(5) + `right`(5) = 10개 관절 **이름**으로만 `JointState`에서 추출(인덱스 슬라이스 금지). 누락 또는 비유한(`NaN/Inf`) 관절이 있으면 추론을 건너뛰고 경고 카운트 증가.
5. **HTTP 추론 클라이언트 (기존 `eval_mujoco.py --serve` 100% 호환)**:
   - `--server http://127.0.0.1:8765` 지정 시 시작에 `GET /health`, `POST /reset` 호출, 매 스텝 `POST /act` (`eval_mujoco.parse_act`와 동일한 JSON/base64 형식, 한글 `--instruction` 기본값 `"빨간 블록을 초록 구역으로 밀어"` 또는 `--task touch|push` + `--color red|blue` 선택 지원).
   - `--observe-only` 플래그 지원: 추론 서버 없이도 D436 수신율·스냅샷·`/joint_states` 10관절 매핑만 단독 점검 가능.
6. **URDF 한계 대조 & 산출물 저장 (`--out`, 기본 `outputs/real_dryrun`)**:
   - 공식 `k1.urdf`(상대 경로 탐색, 환경변수 `K1_AI_SAPIENS_ROOT` 지원)에서 상체 10관절 `lower/upper`를 읽어 예측 행동이 유한하고 URDF 범위 안인지 검사 + `max_delta_rad = max(|pred_10 - meas_10|)` 계산.
   - `d436_snapshot_first.png`, `d436_snapshot_last.png` (`640×360` PNG — 시뮬 `preview_start.png`와 카메라 틸트 1:1 캘리브레이션용) 및 `dryrun_log.jsonl` 저장.
   - `--duration`(기본 `20.0`초) 또는 `Ctrl+C` 종료 시 한글 요약 출력: 수신 프레임 수, 카메라/관절 수신 Hz, 추론 지연 중앙값/p95(ms), 최대 `|pred-meas|`(rad), URDF 범위 초과/비유한 건수, 저장 경로.

## 필수 CPU 단위 검증 (`CUDA_VISIBLE_DEVICES="" nice -n 15`)
1. `wc -l /home/snake/k1_vla_ws/src/real_k1_dryrun.py` ≤ 250줄, 기존 5개 `src/*.py` sha256 불변 확인.
2. `/usr/bin/python3 -m py_compile /home/snake/k1_vla_ws/src/real_k1_dryrun.py` 통과.
3. 단위 assert 스크립트(임시 실행 후 삭제, 실물 K1 접속·GPU 없음):
   - `ReadOnlyNode` 발행 차단 assert (`/joint_group_impedance_controller/commands` 및 임의 토픽 → `RuntimeError`).
   - 합성 `1280×720` JPEG → `(360, 640, 3)` `uint8` 디코딩·리사이즈 및 PNG 저장 assert.
   - 23관절 셔플 `JointState` 이름 매핑 assert (`k1_vla_env.STATE_NAMES[1:]`와 10개 순서 일치) + 누락/NaN 거부 assert.
   - IMU 쿼터니언 → `bow` 전방 기울기 변환 부호/값 assert (`bow=0°`, `30°` 일치).
   - `eval_mujoco.parse_act`를 사용하는 로컬 모의 HTTP 서버와 왕복 통신해 payload 스키마·URDF 한계 판정·`dryrun_log.jsonl` 생성·한글 요약 출력 통과 확인.

## 완료 보고 형식 (한글)
- 5070 Ti Python 3.12 + ROS 2 Jazzy 패키지 확인 결과 (`rclpy`, `rmw_zenoh_cpp`, 이미지 라이브러리)
- `src/real_k1_dryrun.py` 줄 수 및 핵심 구현 요약
- CPU 단위 검증 결과 (5개 항목 통과 여부)
- 사용자가 추후 실물 K1 전원 ON 시 5070 Ti PC에서 실행할 명령어 2종:
  1) `--observe-only` 단독 D436/관절 점검 (추론 서버 불필요)
  2) 터미널 1 `eval_mujoco.py --serve` + 터미널 2 `real_k1_dryrun.py` 전체 드라이런
- 미확인 사항 1~2줄

Placement: this machine (local), the user named it.
