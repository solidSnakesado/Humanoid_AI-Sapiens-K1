# Step 1 Worker Spec: `~/k1_vla_ws` 환경 구축 및 K1 공식 수치 추출

## 최우선 준수 규칙
1. **작업 범위 격리**: 오직 `/home/snake/k1_vla_ws` 아래에서만 파일·폴더를 생성·수정한다. `/home/snake/k1_teleop_ws`, `/home/snake/k1_real_ws`, `/home/snake/Humanoid_AI-Sapiens-K1`은 **읽기 전용**이며 절대 수정·삭제하지 않는다.
2. **Git 쓰기 금지**: `git init/branch/checkout/add/commit/push/merge/reset` 등 모든 Git 쓰기 명령을 절대 실행하지 않는다. (읽기 전용 `git rev-parse` 등은 허용)
3. **GUI·GPU 학습 금지**: GUI 창을 띄우지 않고 GPU 학습을 실행하지 않는다. (`torch.cuda.is_available()` 및 오프스크린 렌더링 1프레임 테스트만 허용)
4. **Ponytail(full) 원칙**: 최소한의 변경·최소한의 코드·불필요한 래퍼나 추가 파일 생성 금지. 단, 안전 수치와 검증은 생략하지 않는다.
5. **임의 수치 0개 원칙**: 추출 문서에 임의 추정치를 적지 않는다. K1 공식 파일(`ai_sapiens`)에서 직접 읽거나 MuJoCo `mj_forward`로 공식 모델에서 실측한 값만 적고, 반드시 **원본 파일 경로·항목명·단위**를 함께 명시한다.

## 작업 1: Python 3.11 가상환경 구축 (`~/k1_vla_ws/.venv`)
- 로컬 시스템의 Python 3.11 바이너리(`/home/snake/k1_teleop_ws/.venv/bin/python`의 원본 Python 3.11 또는 `which python3.11`)를 확인해 `/home/snake/k1_vla_ws/.venv`를 생성한다. (Python 3.11이 없으면 `python3 --version`으로 3.12 호환 여부 확인 후 진행)
- 아래 패키지를 설치한다 (RTX 5070 Ti Blackwell `sm_120` 호환을 위해 CUDA 12.8 PyTorch 필수):
  1. `torch`, `torchvision`, `torchaudio` (`--index-url https://download.pytorch.org/whl/cu128`)
  2. `lerobot[smolvla]` (PyPI 설치 시 SmolVLA 정책 클래스 임포트가 되는지 확인; 만약 PyPI 판에 `smolvla`가 없거나 구버전이면 공식 `https://github.com/huggingface/lerobot.git`를 `~/k1_vla_ws/third_party/lerobot`에 클론(shallow `--depth 1`)해 `pip install -e ".[smolvla]"` 설치 — 단, `torch`가 CPU판으로 덮어씌워지지 않도록 설치 후 반드시 `torch.__version__`과 `torch.cuda.is_available()` 재확인!)
  3. `mujoco`, `mink`, `pyyaml`, `pillow`
- **필수 검증 (모두 통과해야 완료)**:
  - `python -c`로 `torch.__version__`, `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`, 실제 작은 CUDA 텐서 연산(`torch.randn(8,8,device='cuda') @ ...`) 통과 확인
  - `lerobot` 버전, `SmolVLAPolicy` / `SmolVLAConfig` 및 `LeRobotDataset` 임포트 경로·버전·시그니처 확인 (`lerobot-train --help` 또는 `lerobot.scripts.train` 존재 여부 포함)
  - `mujoco` 버전 + `mink` 임포트 + `MUJOCO_GL=egl` (또는 사용 가능한 오프스크린 백엔드)로 `scene_gantry.xml` 1프레임 `mujoco.Renderer` 오프스크린 RGB 렌더링 성공 여부 확인 (`shape`, `dtype`, 픽셀이 전부 0이 아닌지)

## 작업 2: K1 공식 저장소 수치 추출 (`~/k1_vla_ws/docs/k1_official_params.md`)
- 읽기 전용 소스: `/home/snake/k1_teleop_ws/ai_sapiens` (git 커밋 해시 기록)
- 아래 공식 수치를 빠짐없이 추출해 한글 마크다운 표로 정리한다 (모든 행에 출처 파일/키/단위 표기):
  1. `ai_sapiens_sim2real/config/k1_config.yaml`: 제어 주기(`dt`/Hz), `ready_pose` 전체 23관절 값 및 팔 10관절 이름·순서, PD 게인(`kp`, `kd`), 토크/속도/위치 제한 관련 항목
  2. `ai_sapiens_description/mujoco/k1_rev3/k1.xml` 및 `scene_gantry.xml`:
     - 전신 23-DOF 관절 이름·순서·`range`(rad), 액추에이터 `ctrlrange`/`forcerange`(N·m)
     - 갠트리 고정(`scene_gantry.xml`, `ready_pose` 적용 후 `mj_forward` 실측):
       - 베이스/골반(`pelvis` 등), 몸통(`torso_link`), 머리/얼굴 관련 바디/지옴의 월드 Z 높이 및 위치
       - 좌/우 어깨(`*_shoulder_roll_joint`), 팔꿈치(`*_elbow_link`), 손바닥(`*_wrist_roll_rubber_hand` + `0.1525 m` hand site)의 월드 좌표, 상완/전완 길이, 최대 전방·측방·하방 도달 범위 실측
       - 무릎(`*_knee_*`) 및 가슴 높이 월드 Z 좌표 (탁자 높이 배치 기준)
     - `ai_sapiens` 저장소 내 카메라(`camera`, `realsense`, `d435`, `d421`, `head`, `visor`) 관련 파일·정의 존재 여부 검색 결과
  3. 설치된 `lerobot` 내 `SmolVLAConfig`의 공식 기본 하이퍼파라미터 (`chunk_size`, `n_action_steps`, `resize_imgs_with_padding`, `vlm_model_name`, `optimizer_lr`, `batch_size`, `max_state_dim`, `max_action_dim` 등)를 실제 설치된 패키지 코드에서 직접 추출해 함께 기록

## 보고 형식 (완료 시 `worker_done`에 포함)
- 설치된 패키지 버전 및 CUDA/SmolVLA/MuJoCo 오프스크린 렌더링 검증 결과 요약
- 생성된 파일 경로 (`/home/snake/k1_vla_ws/docs/k1_official_params.md` 등)
- 발생한 경고/우회 사항 또는 미확인 항목 1~2줄
