# Track B-1 Worker Spec: K1 언어 지시(한글) 색상 블록 목표 구역 밀기 (Push) 구현 및 게이트·스모크 검증

## 최우선 준수 규칙 (확정 6개 규칙)
1. **작업 범위 격리**: 오직 `/home/snake/k1_vla_ws` 아래만 수정한다. `/home/snake/k1_teleop_ws`, `/home/snake/k1_real_ws`, `/home/snake/Humanoid_AI-Sapiens-K1`, `/home/snake/isaac/k1_stand_squat`는 **읽기 전용**이다.
2. **Git 쓰기 금지**: 모든 Git 쓰기 명령을 절대 실행하지 않는다.
3. **Ponytail(full) 최소 변경 & 500줄 상한**: 신규 소스 파일을 만들지 않고 기존 5개 파일(`src/k1_vla_env.py`, `src/gen_demos.py`, `src/eval_mujoco.py`, `src/k1_isaac_env.py`, `src/eval_isaac.py`)만 최소 diff로 수정한다. **모든 파일은 반드시 500줄 이하**여야 한다(특히 `k1_isaac_env.py`는 현재 499줄이므로 불필요한 공백·중복 표현을 간결하게 정리해 500줄 이하 엄수).
4. **v1 `touch` 100% 하위 호환**: `--task` 기본값은 `touch`이며, 기존 v1 `touch` 씬(녹색 패드 미표시)·영어 문구·게이트·체크포인트 평가가 전혀 깨지지 않아야 한다.
5. **엄격한 수치 근거 (임의 수치 0개)**: 모든 추가 수치 바로 옆에 한글 출처 주석을 단다.
   - `GOAL_X = (BLOCK_X[0] + BLOCK_X[1]) / 2` (`0.44 m`, 기존 배치 중앙), `GOAL_Y = 0.0`
   - `GOAL_SIZE = 2 * BLOCK` (`0.12 m`, 반치수 `BLOCK = 0.06 m`, 사용자 승인 2026-12-30)
   - `HOLD_FRAMES = 10` (기존 승인값)
   - `push` 한글 명령어(SmolVLM2 토크나이저 `38/48` 토큰, `<unk>=0` 실측 확인, 사용자 지정 2026-12-30):
     - `red` → `"빨간 블록을 초록 구역으로 밀어"`
     - `blue` → `"파란 블록을 초록 구역으로 밀어"`
6. **본 실행 수동 위임 & 한글 전용**: 200에피소드 본 생성, GPU 학습, Isaac Sim 기동, GUI 창 열기를 절대 실행하지 않는다. 워커의 모든 대화·질문·완료 보고(`worker_done`)·코드 주석·터미널 로그를 **한글**로 작성한다.

---

## 작업 1: `src/k1_vla_env.py` (500줄 이하 유지)
- `K1VLAEnv(task_mode="touch")` 지원 (`"touch"` 또는 `"push"`).
- 공용 함수/상수:
  - `GOAL_X = (BLOCK_X[0] + BLOCK_X[1]) / 2`, `GOAL_SIZE = 2 * BLOCK`
  - `task_text(task_mode, color)`: `touch` → `f"Touch the {color} block"`, `push` → `"빨간 블록을 초록 구역으로 밀어"` / `"파란 블록을 초록 구역으로 밀어"`
- `task_mode == "push"`일 때만 테이블 `mocap` 바디에 충돌 없는 시각 전용 녹색 목표 패드 지옴(`green_zone`, `contype=0, conaffinity=0`, 크기 `[BLOCK, BLOCK, 0.0005]`, 위치 `[0, 0, BLOCK/2 + 0.0005]` 즉 테이블 윗면 바로 위, `rgba=[0.1, 0.8, 0.2, 1.0]`)을 추가한다. *(테이블과 함께 높이가 자동 이동하며, `touch` 모드에서는 생성하지 않아 v1 화면 100% 보존)*
- `in_goal(color)`: 해당 색 블록 중심 `(bx, by)`가 `abs(bx - GOAL_X) <= BLOCK and abs(by) <= BLOCK`인지 반환한다(임의 거리 수치 없음, 녹색 구역 기하 자체로 판정).

## 작업 2: `src/gen_demos.py` (500줄 이하 유지)
- `--task` (`touch` | `push`, 기본 `touch`) 인자 추가.
- `push` 모드 궤적 설계:
  - 직립(`0°`) → `bow_target` 숙임(블록과 중앙 녹색 구역이 모두 D436 시야에 잘 보이도록 확인) → 목표 블록 쪽 팔을 어깨 높이로 벌려 올림 → 탁자 앞끝 위 경유 → **목표 블록 바깥쪽 옆면(`y_block + sign*offset`, 탁자 충돌 없도록 손바닥 안전 높이 유지)**으로 하강 → **중앙 녹색 구역(`GOAL_X, 0.0`) 방향으로 수평 밀기**!
  - `push` 성공 조건: 목표 블록이 `env.in_goal(color)`에 들어가면 그 즉시 현재 명령을 유지해 `HOLD_FRAMES=10`프레임 연속으로 녹색 구역 안에 머물고(오접촉·탁자충돌·자기충돌·넘어짐·블록 추락·발목 항복 위반·토크/속도 초과 0건) 종료!
  - **중요**: 블록을 밀 때 다른 색 블록(반대편 `|y|≥0.10 m`)과 부딪히지 않고, 손바닥이 테이블 윗면을 긁지 않으며(`탁자 충돌` 0건), 마찰 `0.5`·질량 `0.2 kg` 조건에서 블록이 눕거나 구역을 지나쳐 반대편으로 날아가지 않도록 밀기 속도와 목표점을 안정적으로 설계할 것!
- 프리뷰 파일명: `touch`는 기존 `preview_*.png`, `push`는 `preview_push_start.png`, `preview_push_bow.png`, `preview_push_goal.png`, `preview_push_dr_grid.png` 저장(기존 v1 프리뷰 보존).
- `verify()`에서 한글 `task` 문자열이 `LeRobotDataset` 재로딩 후 그대로 복원되는지 확인.

## 작업 3: `src/eval_mujoco.py` (500줄 이하 유지)
- `--task` (`touch` | `push`, 기본 `touch`) 인자 추가.
- `run_episode(env, policy, color, max_steps, task_mode="touch")`:
  - `task_text(task_mode, color)`로 정책에 언어 명령 전달 (`push` 시 한글 문장!)
  - `touch` 모드: 기존과 동일(`color in touched` 후 `HOLD_FRAMES` 유지)
  - `push` 모드: `env.in_goal(color)`가 연속 `HOLD_FRAMES` 동안 유지되면 성공(유지 중 구역 밖으로 나가면 카운트 리셋, 시간 초과 시 실패 사유 `"목표 구역 미도달(시간 초과)"`)
- `evaluate()`에 `task_mode="touch"` 전달 및 `on_episode` 콜백 유지.

## 작업 4: `src/k1_isaac_env.py` (500줄 이하 엄수!) & `src/eval_isaac.py`
- `K1IsaacEnv(device="cuda:0", task_mode="touch")`:
  - `task_mode == "push"`일 때만 충돌 없는 시각 전용 녹색 패드(`green_zone`, `CuboidCfg`, `size=(2*BLOCK, 2*BLOCK, 0.001)`, `collision_props=None`, `rigid_props=None`, `PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.2))`)를 생성하고 `reset()` 시 테이블 윗면 `(GOAL_X, 0.0, z_table + 0.0005)`에 배치한다(USD `Xformable` 또는 `RigidObjectCfg(kinematic_enabled=True, collision_props=None)` 중 Isaac Lab 2.3.2에서 가장 안전하고 검증된 방식 사용 — `table`과 동일한 `RigidObjectCfg`는 `collision_props=None`이면 PhysX 강체 생성이 안 될 수 있으므로 `AssetBaseCfg` + USD `Xformable` 이동이 깔끔하고 충돌 0% 보장!).
  - `in_goal(color)` 추가 (`k1_vla_env.py`와 완전 동일 식).
  - **반드시 `wc -l src/k1_isaac_env.py <= 500` 확인!**
- `eval_isaac.py`:
  - `--task` (`touch` | `push`, 기본 `touch`) 추가 → `K1IsaacEnv(..., task_mode=args.task)` 및 `evaluate(..., task_mode=args.task)` 전달.
  - `TargetHUD` 제목: `f"EP {index + 1}/{episodes} | {task_mode.upper()} {color.upper()}"` (예: `EP 1/20 | PUSH RED`).

---

## 필수 검증 (모두 통과 필수, 200에피소드 본 생성 및 Isaac 기동 금지!)
1. **줄 수 확인**: 5개 파일 모두 500줄 이하 (`wc -l`)
2. **v1 하위 호환 게이트**: `.venv/bin/python src/gen_demos.py --task touch --gate` → **4/4 통과**
3. **v2 Push 게이트**: `.venv/bin/python src/gen_demos.py --task push --gate` → **4/4 통과** (넘어짐·탁자충돌·자기충돌·오접촉·발목 항복 위반 0건, 4건 모두 녹색 구역 진입 확인)
4. **v2 Push 배치 격자 점검**: `z ∈ {0.65, 0.725, 0.80} × x ∈ {0.40, 0.44, 0.48} × y ∈ {±0.10, ±0.13, ±0.16}` (54지점)에서 성공률 확인(목표 ≥ 95%, 이상 시 원인 해결)
5. **v2 Push 4에피소드 스모크**: `.venv/bin/python src/gen_demos.py --task push --episodes 4 --out /home/snake/k1_vla_ws/data/_smoke_push` → 저장·재로딩·한글 `task` 문자열 복원·프리뷰 PNG 4장 저장 확인
6. **평가 & Isaac CPU 검증**: 두 venv `py_compile`, `k1_isaac_env.py` CPU 자가 점검(`in_goal` 포함), `eval_mujoco.py` + `eval_isaac.py` 모의 정책 `push` 모드(한글 `task` HTTP 왕복) 단위 검증 통과

## 완료 보고 (`worker_done`, 반드시 한글)
- 수정된 5개 파일 줄 수 및 핵심 변경 요약
- v1 `touch` 게이트, v2 `push` 게이트(4/4), 54지점 격자 성공률, 4에피소드 스모크(한글 `task` 확인 포함) 및 프리뷰 경로
- 사용자가 직접 수동 실행할 **200에피소드 본 생성 명령어** (`--task push --episodes 200 --out /home/snake/k1_vla_ws/data/k1_push_blocks`)와 예상 소요 시간·용량
- 특이사항 또는 미확인 항목 1~2줄
