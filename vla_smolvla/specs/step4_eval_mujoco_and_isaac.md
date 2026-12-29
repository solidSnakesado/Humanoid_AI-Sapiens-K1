# Step 4 Worker Spec: MuJoCo 폐루프 평가 + Isaac Sim 5.1 Sim-to-Sim 평가 스크립트 작성 (CPU 전용 병행)

## 최우선 준수 규칙
1. **GPU·시뮬레이션 본 실행 절대 금지**: 현재 사용자 PC에서 3단계 SmolVLA GPU 학습(`RTX 5070 Ti`)이 동시에 실행 중이다. 반드시 **`CUDA_VISIBLE_DEVICES=""`** 환경변수로 CPU 전용 경량 검증만 수행하며, **GPU 연산, Isaac Sim `AppLauncher` 기동, MuJoCo 본 평가, GUI 창 열기를 절대 실행하지 않는다.** CPU 명령도 `nice -n 15`로 학습을 방해하지 않게 실행한다.
2. **작업 범위 격리**: 오직 `/home/snake/k1_vla_ws` 아래에서만 생성·수정한다. `/home/snake/k1_teleop_ws`, `/home/snake/k1_real_ws`, `/home/snake/Humanoid_AI-Sapiens-K1`, `/home/snake/isaac/k1_stand_squat`는 **읽기 전용**이다.
3. **Git 쓰기 금지**: 모든 Git 쓰기 명령을 절대 실행하지 않는다.
4. **한글 전용**: 워커의 모든 대화, 질문, 완료 보고(`worker_done`), 코드 주석, 터미널 출력 로그를 반드시 **한글**로 작성한다.
5. **Ponytail(full) 원칙**: 문제없이 작동하는 최소 코드(신규 파일 3개: `src/eval_mujoco.py`, `src/k1_isaac_env.py`, `src/eval_isaac.py`, 각 500줄 이하). 불필요한 추상화·래퍼·미사용 기능(예: Isaac 데이터 수집 모드)은 넣지 않는다. 단, K1 공식 안전·검증 코드는 절대 생략하지 않는다.
6. **엄격한 수치 근거 (임의 수치 0개)**: `docs/k1_official_params.md`, `docs/vla_param_basis.md`, `src/k1_vla_env.py`, 읽기 전용 `/home/snake/Humanoid_AI-Sapiens-K1/src/k1_cam_cfg.py`·`k1_squat_cfg.py`·`k1_walk_scene.py`의 공식·승인 수치만 사용하고 모든 수치 바로 옆에 한글 출처 주석을 단다.

---

## 작업 1: `/home/snake/k1_vla_ws/src/eval_mujoco.py` (`.venv` 실행용)
- **먼저 설치된 `lerobot 0.4.4` 소스 확인**: `PolicyProcessorPipeline.from_pretrained`, `SmolVLAPolicy.from_pretrained`, `lerobot_train.py`가 체크포인트를 저장하는 폴더 구조(`pretrained_model/` 안에 `config.json`, `model.safetensors`, `policy_preprocessor.json`, `policy_postprocessor.json` 등)와 `select_action()` 입출력 규격을 실제 설치 코드에서 직접 확인해 100% 정확히 맞춘다.
  - 특히 학습 시 사용한 `--rename_map='{"observation.images.head": "observation.images.camera1"}'`가 저장된 preprocessor에 이미 반영되어 있는지, 아니면 추론 입력 dict 키를 `observation.images.head`로 주면 자동 변환되는지 확인해 정확히 처리한다.
  - 입력 전처리: `image` `(360, 640, 3)` `uint8` → `(1, 3, 360, 640)` `float32 [0, 1]` (또는 preprocessor 규격 일치), `state` `(11,)` `float32`, `task` 문자열(`"Touch the red block"` / `"Touch the blue block"`).
  - `--action-steps` 옵션 지원 (미지정 시 체크포인트 설정값 `n_action_steps=50`, 지정 시 `policy.config.n_action_steps` 오버라이드 가능).
- **모드 1: MuJoCo 폐루프 평가 (기본)**
  - CLI: `--checkpoint <pretrained_model 경로>`, `--episodes 20`, `--seed 1000` *(학습 시드 0과 분리)*, `--max-steps 300` *(10초 @ 30fps)*, `--action-steps <옵션>`, `--out /home/snake/k1_vla_ws/outputs/eval_mujoco`, `--device cuda`
  - `K1VLAEnv`(`k1_vla_env.py`)와 `schedule()`(`gen_demos.py`)을 재사용해 색 50:50 · 좌우 50:50 · 높이 `0.65~0.80 m` 층화 + 매 에피소드 Visual DR 적용.
  - 성공 판정: 목표 색 실제 물리 접촉 발생 + 오접촉 0 + `env.reason` 없음 + 발목 항복 위반 0 + 토크/속도 한계 초과 0 (접촉 후 10프레임 유지까지 또는 즉시 접촉 성공 + 10프레임 안정 유지 판정).
  - 한글 결과 표 출력: 전체 성공률, 색별(red/blue), 팔별(left/right), 높이 구간별(`0.65~0.70 / 0.70~0.75 / 0.75~0.80 m`) 성공률 및 평균 최대 `bow`, 실패 사유 집계, 최대 발목 항복 사용률·`CoM_x` 편차.
  - 대표 영상(성공 첫 1건 + 실패 첫 1건, 또는 처음 2건)을 `av`(이미 `.venv`에 설치됨)로 MP4 저장.
- **모드 2: 경량 로컬 추론 서버 (`--serve`, `--host 127.0.0.1`, `--port 8765`)**
  - Python 표준 `http.server.ThreadingHTTPServer` (외부 라이브러리 추가 없음)로:
    - `GET /health` → `{"ok": true, "checkpoint": ...}`
    - `POST /reset` → `policy.reset()`, `{"ok": true}`
    - `POST /act` → JSON (`image_b64` 또는 raw RGB + `shape`, `state` 11리스트, `task` 문자열)을 받아 `{"action": [11 floats]}` 반환
  - 모의(mock) 검증을 위해 단위 테스트용으로 정책 주입이 가능하게 함수를 깔끔히 분리한다.

---

## 작업 2: `/home/snake/k1_vla_ws/src/k1_isaac_env.py` (`env_isaaclab` 실행용)
- **먼저 읽기 전용 참조 파일 확인**: `/home/snake/Humanoid_AI-Sapiens-K1/src/`의 `k1_cam_cfg.py`, `k1_squat_cfg.py`, `k1_walk_scene.py`, `k1_lift_env.py` 등을 읽어 **Isaac Sim 5.1 / Isaac Lab 2.3.2에서 검증된 정확한 API**(`InteractiveScene`, `ArticulationCfg`, `RigidObjectCfg`, `TiledCameraCfg`, `ContactSensorCfg`, `PinholeCameraCfg`, `sim_utils` 등)를 그대로 따른다.
- **씬·제어 규격 (`k1_vla_env.py`와 100% 동일 계약)**:
  - 공식 `~/isaac/k1_stand_squat/k1.usd` 로드(갠트리 없음, `num_envs=1`, 바닥 `GroundPlaneCfg` 마찰 `1.0` 공식 `cyclo_lab` 값).
  - 관절은 **반드시 이름 기준 매핑**(`k1_config.yaml` `robot_joint_order` ↔ USD `robot.joint_names` 인덱스 변환 테이블).
  - `head_link` 수평 D436 카메라: `TiledCameraCfg` (`data_types=["rgb"]`, `width=640, height=360`, `VISOR_OFFSET_POS=(0.08316, 0.0, 0.13150)`, `VISOR_OFFSET_QUAT=(1.0, 0.0, 0.0, 0.0)`, D436 실측 화각 `89.4° × 58.3°`로 핀홀 `fx, fy, cx, cy` 산출).
  - 가변 높이 테이블(`z_table ∈ [0.65, 0.80] m`, `kinematic_enabled=True` 강체 또는 위치 리셋 가능) + 빨강/파랑 `0.06 m` 큐브 2개(`mass=0.2 kg`, 마찰 `0.5`, 좌우 50:50 스왑, `x∈[0.40,0.48]`, `|y|∈[0.10,0.16]`).
  - Visual DR: `k1_vla_env.py`의 `blackbody_rgb`, `hsv_rgb` 수식(CIE `2700~6500 K` 조명 색온도·광도, 상반구 방향 `0~360° / 30~90°`, 저채도 테이블 색상)을 USD 조명/재질 속성에 적용.
  - 저수준 자립 협조: `k1_vla_env.py`와 동일한 `CoM_x=0` 균형 자세 + 정적 중력 보상 + 승인된 발목 CoM 피드백 `g=10` (PD 게인 `k1_config.yaml` 공식 `ready_pose` 불변, 토크 한계 `QC080 72.6 / QC060 30.0 N·m`, URDF 속도 한계, `k1_rev3.yaml` 발목 94구간 항복 토크 감시).
  - 시간 스텝: Isaac Sim 공식 `dt = 0.005 s` (200 Hz, `k1_squat_cfg.py` `SIM_DT`), 누적 스텝 `round((k+1)*200/30) - round(k*200/30)`으로 평균 정확히 `30.0 Hz` 진행.
  - 접촉 판정: `ContactSensorCfg`(또는 PhysX 필터링 접촉)로 손바닥 링크(`*_wrist_roll_rubber_hand`)와 `red_block`/`blue_block`의 **실제 물리 접촉** 판정 + 넘어짐/탁자 충돌/블록 이탈 감시.
  - `isaaclab` 임포트는 `AppLauncher` 이후에 실행되도록 지연 로드해, CPU 문법/수식 단위 점검이 `AppLauncher` 없이도 돌아가게 구성한다.

---

## 작업 3: `/home/snake/k1_vla_ws/src/eval_isaac.py` (`env_isaaclab` 실행용)
- CLI:
  - `--gate`: 추론 서버 없이 Isaac Sim에서 `z_table=0.65 / 0.80 m` 자립 숙임(`0° → 50°`) 안정성 점검 + `head_cam` 프리뷰 PNG 저장 (본 평가 전 1차 Isaac Sim 검증용)
  - 기본 평가 모드: `--server http://127.0.0.1:8765`, `--episodes 20`, `--seed 1000`, `--max-steps 300`, `--out /home/snake/k1_vla_ws/outputs/eval_isaac`
  - 화면 모드: 기본 `--headless` (GUI 없음), `--play` 지정 시에만 GUI 뷰포트 활성화
- Python 표준 `urllib.request`로 `--server`의 `/health`, `/reset`, `/act` 호출 (외부 패키지 의존성 없음).
- `eval_mujoco.py`와 동일한 한글 지표 표 출력 + 대표 영상 MP4(또는 `PIL` GIF / `imageio` — `env_isaaclab`에 설치된 패키지 확인 후 사용) 저장.

---

## 필수 CPU 전용 경량 검증 (`CUDA_VISIBLE_DEVICES=""` + `nice -n 15`, GPU·Isaac 기동 금지!)
1. 문법 검사(`py_compile`): `.venv`로 `eval_mujoco.py`, `env_isaaclab`으로 `k1_isaac_env.py`·`eval_isaac.py` 통과
2. `lerobot 0.4.4` 체크포인트 로드/전처리 경로 정적 검증 (실제 설치 코드 기준 `rename_map`·`PolicyProcessorPipeline` 호환 확인)
3. HTTP 추론 서버↔클라이언트 모의(mock) 왕복 테스트 (`eval_mujoco.py` 서버 핸들러 + `eval_isaac.py` 클라이언트 함수로 `(360,640,3) uint8` + `state(11)` + `task` 왕복 및 지연시간 측정, GPU 0%)
4. `k1_isaac_env.py`의 순수 CPU 함수(D436 핀홀 내부 파라미터, 흑체/HSV DR, 관절 이름 매핑, 발목 항복 토크 테이블, `CoM_x=0` / 중력 보상 수식) 단위 검증

## 완료 보고 (`worker_done`, 반드시 한글)
- 작성된 3개 파일 경로 및 줄 수
- CPU 경량 검증 결과 (문법, mock HTTP 왕복 지연, `lerobot 0.4.4` 로드 경로 확인 결과)
- 3단계 GPU 학습 완료 후 사용자가 직접 수동 실행할 명령어 3종:
  1. MuJoCo 폐루프 평가 명령어
  2. Isaac Sim 5.1 1차 `--gate` 점검 명령어
  3. Isaac Sim 5.1 Sim-to-Sim 평가 명령어 (터미널 1: `eval_mujoco.py --serve`, 터미널 2: `eval_isaac.py`)
- 특이사항·미확인 항목 (특히 `env_isaaclab` 실기동 전 미확인 사항) 1~2줄
