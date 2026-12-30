# 5080 PC K1 VLA 환경 점검 및 가상환경(`.venv`) 구축

## 최우선 준수 규칙 (확정 6개 규칙 — 5080 PC에도 동일 적용)
1. **Git 쓰기 절대 금지**: `git clone`, `git init`, `git branch`, `git checkout`, `git add`, `git commit`, `git push`, `git merge`, `git reset` 등 모든 Git 쓰기 명령을 절대 실행하지 않는다. *(읽기 전용 `git --version`, `git config --list` 등은 허용. 필요한 `git clone`·브랜치 체크아웃 명령어는 완료 보고에 정리해 사용자에게 전달한다.)*
2. **작업 범위 격리**: 파일·폴더 생성은 오직 `/home/user/k1_vla_ws` 아래에만 수행한다. 다른 기존 폴더(Isaac Sim, 기존 프로젝트 등)는 읽기 전용으로만 확인한다.
3. **GUI·GPU 학습 금지**: GUI 창을 띄우지 않고 GPU 학습을 실행하지 않는다. (`torch.cuda.is_available()`, 작은 CUDA 텐서 곱 1회, MuJoCo EGL 오프스크린 1프레임 테스트만 허용)
4. **Ponytail(full) 원칙**: 최소한의 변경·불필요한 스크립트나 래퍼 파일 생성 금지. 단, 필수 검증은 생략하지 않는다.
5. **한글 전용**: 모든 대화, 질문, 완료 보고(`worker_done`), 터미널 출력 요약을 반드시 **한글**로 작성한다.
6. **임의 수치 금지**: 확인되지 않은 정보는 추정하지 말고 "미확인"으로 명시한다.

---

## 작업 1: 5080 PC 현재 환경 읽기 전용 점검
아래 항목을 확인해 완료 보고에 정확히 기록한다:
1. GPU 모델명·VRAM(`nvidia-smi`), RAM(`free -h`), 디스크 여유 공간(`df -h ~`), OS 버전
2. 설치된 Python 버전들(`which python3.11 python3.12 python3` 및 버전, `uv` 여부)
3. 기존 K1 / Isaac Sim 자산 존재 여부:
   - `~/isaac/env_isaaclab/bin/python` (Isaac Sim / Isaac Lab 설치 여부)
   - `~/isaac/k1_stand_squat/k1.usd` 또는 홈 아래 `k1.usd` 존재 여부
   - `~/k1_teleop_ws/ai_sapiens` 또는 홈 아래 `ai_sapiens` 존재 여부
   - `~/Humanoid_AI-Sapiens-K1*` 기존 클론 존재 여부
4. Git 환경 확인 (`git --version`, `gh auth status` 또는 SSH 키 존재 여부만 읽기 전용 확인 — 토큰/비밀키는 절대 출력 금지!)

## 작업 2: `/home/user/k1_vla_ws/.venv` 가상환경 구축 및 검증
- Python 3.11 바이너리로 `/home/user/k1_vla_ws/.venv`를 생성한다. *(만약 시스템에 Python 3.11이 없고 3.12만 있으면, `python3.11` 설치가 sudo를 요구하는지 확인하고 sudo 없이 가능한 Python 3.12 또는 기존 가상환경의 Python 3.11을 사용한다. 단, sudo 명령은 실행하지 말고 필요 시 질문한다.)*
- 5070 Ti PC와 동일한 호환 패키지 구성 설치 (RTX 5080 Blackwell `sm_120` 호환을 위해 CUDA 12.8 PyTorch 필수):
  1. `torch`, `torchvision`, `torchaudio` (`--index-url https://download.pytorch.org/whl/cu128`)
  2. `lerobot[smolvla]==0.4.4` *(만약 Python 3.12를 써야 해서 0.4.4가 안 맞으면 호환 버전을 확인해 보고. 설치 후 `torch`가 CPU판으로 덮어씌워지지 않았는지 반드시 재확인! `torchcodec`이 `libnppicc.so.12` 오류를 내면 CPU 빌드 `torchcodec`으로 교체해 `LeRobotDataset` 비디오 쓰기/읽기 통과시킬 것)*
  3. `mujoco==4.2.0`, `mink==1.5.0`, `pyyaml`, `pillow`
- 디렉토리 골격만 준비: `mkdir -p /home/user/k1_vla_ws/{data,outputs,.cache/hf}`
- **필수 검증 (모두 통과해야 완료)**:
  1. `torch.__version__`, `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`, 실제 작은 CUDA 텐서 곱 1회 통과
  2. `lerobot.__version__`, `SmolVLAPolicy`, `SmolVLAConfig`, `LeRobotDataset` import 및 `lerobot-train --help` 통과
  3. `mujoco`, `mink` import 및 `MUJOCO_GL=egl` 간단한 1프레임 오프스크린 렌더링(`MjModel.from_xml_string` 빈 큐브 씬 `360×640`) 통과
  4. 임시 폴더에서 소형 비디오 `LeRobotDataset` 1에피소드 쓰기/읽기 통과 후 임시 폴더 삭제

## 완료 보고 (`worker_done`, 반드시 한글)
1. 5080 PC 하드웨어·소프트웨어·기존 K1/Isaac 자산 점검 표
2. `/home/user/k1_vla_ws/.venv` 설치 패키지 버전 및 4가지 검증 결과
3. 사용자가 5080 PC에서 직접 수동 실행할 명령어 목록:
   - `Humanoid_AI-Sapiens-K1` 클론 및 `feat/k1-smolvla-touch` 체크아웃 명령어
   - `ai_sapiens` (커밋 `5e3857c14edf3efe6c06df5d7f8b816d3e45c7fb`)가 아직 없다면 수동 클론 명령어
   - `k1_vla_ws`와 저장소 `vla_smolvla` 연결 명령어
4. 특이사항 또는 미확인 항목 1~2줄

Placement: 5080 (environment 95ce287c-2317-4027-9e93-7e541090f3c1), the user named it.
