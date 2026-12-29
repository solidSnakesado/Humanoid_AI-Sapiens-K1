# Step 2 Worker Spec: K1 자립 직립·적응형 고관절 숙임 MuJoCo VLA 환경 및 100에피소드 자동 시연 생성

## 최우선 준수 규칙
1. **작업 범위 격리**: 오직 `/home/snake/k1_vla_ws` 아래에서만 파일·폴더를 생성·수정한다. `/home/snake/k1_teleop_ws`, `/home/snake/k1_real_ws`, `/home/snake/Humanoid_AI-Sapiens-K1`은 **읽기 전용**이며 절대 수정·삭제하지 않는다.
2. **Git 쓰기 금지**: 모든 Git 쓰기 명령(`init/branch/checkout/add/commit/push/merge/reset` 등)을 절대 실행하지 않는다.
3. **GUI·GPU 학습 금지**: GUI 창을 띄우지 않고 GPU 학습을 실행하지 않는다. (CPU + `MUJOCO_GL=egl` 오프스크린 렌더링만 허용)
4. **Ponytail(full) 원칙**: 문제없이 작동하는 최소 코드로 작성한다(신규 소스 파일 2개: `src/k1_vla_env.py`, `src/gen_demos.py`, 각 파일 500줄 이하, 한글 주석·로그, 불필요한 추상화·래퍼·미사용 옵션 금지). 단, K1 안전 한계와 검증 코드는 생략 금지.
5. **엄격한 수치 근거 (임의 수치 0개)**: `/home/snake/k1_vla_ws/docs/k1_official_params.md` 및 `/home/snake/k1_vla_ws/docs/vla_param_basis.md`를 먼저 읽고, 코드 내 모든 수치 바로 옆에 출처 주석을 단다. 근거가 없는 임의 숫자를 넣지 않는다.

---

## 필수 1차 검증 게이트 (80~100에피소드 생성 전 반드시 먼저 통과)
- **갠트리 없는 자립 직립(`k1.xml` + 바닥 `plane`, `gantry_weld` 절대 사용 금지!)** 동역학을 먼저 검증한다:
  - `ready_pose` (`bow = 0°`)에서 양발이 바닥에 안정 접지된 상태로 시작
  - `k1_bow_cfg.py`(`/home/snake/Humanoid_AI-Sapiens-K1/src/k1_bow_cfg.py`, 읽기 전용 참조)의 `CoM_x = 0` 균형 수식(`ankle_pitch = ready + ank`, `hip_pitch = ready - (bow + ank)`, 무릎 기립 `0.36 rad` 고정, 허리 `0.0`)으로 `bow = 0° → 60°`까지 부드럽게 숙임
  - 양 극단 테이블 높이(`z_table = 0.65 m`, `0.80 m`)에서 한 팔을 전방 테이블 위 블록(`x = 0.44 m`)까지 뻗어 실제 물리 접촉을 만들 때:
    1. 넘어지지 않음 (골반·몸통·무릎 바닥 접촉 0건, 바닥 기준 `torso` 비정상 기울기·발산 없음)
    2. `ai_sapiens_controllers/ai_sapiens_safety_controller/config/k1_rev3.yaml`의 발목 피치 94구간 항복 토크 위반 0건, 팔 토크 ≤ `30.0 N·m`, 하체 토크 ≤ `72.6 N·m`, 관절 속도 ≤ URDF 한계(`11.5 / 20.9 rad/s`)
- **주의 (팔 질량 이동 보정)**: 팔을 앞으로 뻗으면 전체 질량(`37.26 kg`)의 무게중심 `CoM_x`가 앞으로 1~2 cm 이동한다. `k1.xml` 공식 질량 분포 기반의 정적 `CoM_x = 0` 보정(`ank`에 현재 팔 자세까지 포함한 `CoM_x` 균형 반영)은 순수 물리식이므로 허용한다.
- **게이트 실패 시 행동**: 임의로 갠트리·용접을 추가하거나 PD 게인을 임의로 크게 바꾸어 우회하지 말고, **실패 원인과 실측 수치(최대 발목 토크, `CoM_x`, 기울기 각도 등)를 즉시 보고하고 작업을 중단**한다.

---

## 작업 1: `/home/snake/k1_vla_ws/src/k1_vla_env.py`
- **씬 구성 (`MjSpec`)**:
  - 읽기 전용 공식 `ai_sapiens_description/mujoco/k1_rev3/k1.xml` 로드 (갠트리 없음, 바닥 `plane` 추가)
  - `head_link`에 수평 `head_cam` 1대 부착:
    - 위치: `VISOR_OFFSET_POS = (0.08316, 0.0, 0.13150)` m (`k1_cam_cfg.py` K1 CAD 실측, 소유자 확정)
    - 방향: 수평 0° 정면 `+X` (MuJoCo 카메라 축 규칙 검증 필수: `-Z`가 `+X` 정면, `+Y`가 `+Z` 상단, `+X`가 `-Y` 우측이 되도록 정확히 설정하고 프리뷰 이미지로 정립/좌우 반전 없음 검증!)
    - 화각/해상도: D436 실측 수직 `fovy = 58.3` deg, 16:9 `width = 640, height = 360` (`1280×720`의 1/2 스케일, 수평 화각 `89.4°` 일치)
  - 가변 높이 테이블 (`mocap` 또는 `reset()` 시 위치 변경 가능한 정적 바디):
    - 윗면 높이 `z_table ∈ [0.65, 0.80] m` (G1 테이블탑 높이 적응 범위 `65~80 cm`, `VIRAL` `arXiv:2511.15200`, K1 승인 범위 `0.36~0.99 m`)
    - 앞쪽 끝은 K1이 숙였을 때 무릎/몸통과 부딪히지 않고 블록 배치 영역(`x ∈ [0.40, 0.48] m`, `|y| ∈ [0.10, 0.16] m`)을 충분히 받치도록 배치
  - 빨강(`red_block`)·파랑(`blue_block`) 큐브 2개 (`freejoint` 또는 물리 상호작용 가능한 물체, 한 변 `0.06 m`, G1 `BlockStacking` `4~6 cm` 상한).
    - 참고: 손이 닿을 때 블록이 살짝 밀리는 것은 자연스럽지만, 튕겨 날아가지 않도록 `k1_vla_env`에서 접촉 감지를 즉시 확인하고 질량·마찰 출처를 명시한다(기존 K1 승인 마찰 `0.5`, 무게 범위 `0.1~2.0 kg` 중 `0.2 kg` 등 출처 주석 필수).
- **시각 도메인 랜덤화 (Visual DR, `reset()` 시 매 에피소드 적용)**:
  - **조명 색온도**: CIE 실내 표준 `2700 K ~ 6500 K` 흑체 복사 표준 변환 RGB × 광도 스케일(`0.6 ~ 1.2`) (`VIRAL`, `Tobin et al. arXiv:1703.06907`)
  - **조명 각도**: 방위각 `0° ~ 360°`, 고도각 `30° ~ 90°` 상반구
  - **테이블 색상·반사**: HSV `H ∈ [0, 360)`, `S ∈ [0.0, 0.35]`, `V ∈ [0.25, 0.90]` + `specular` 변화 (고채도 빨강/파랑 블록과 색상 충돌 방지) + 바닥 명도 소폭 변화
  - **블록 배치**: 빨강·파랑 **좌우 50:50 스왑**, `x ∈ [0.40, 0.48] m`, `|y| ∈ [0.10, 0.16] m`
- **제어 & 안전 (`step(action_11)`)**:
  - `state` / `action`: `(11,)` `float32` = `[bow_rad, left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow, left_wrist_roll, right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow, right_wrist_roll]`
  - 저수준 하체 협조: `target_bow_rad` → `CoM_x = 0` 균형 `ankle_pitch`/`hip_pitch`, 무릎 `0.36 rad` 고정, 허리 `0.0`
  - PD 게인: `k1_config.yaml` 공식 `ready_pose` `kp`/`kd` 그대로 사용
  - 안전 클램핑/감시: `k1.xml` 관절 범위, URDF 최대 속도(`11.5 / 20.9 rad/s`), 보수 토크 한계(팔 `30.0 N·m`, 하체 `72.6 N·m`), `k1_rev3.yaml` 발목 피치 94구간 항복 토크 클램핑 및 위반 카운트 기록
  - 시간 스텝: 공식 `opt.timestep = 0.002 s` (500 Hz), 프레임 `k`당 `round((k+1)*500/30) - round(k*500/30)` 서브스텝으로 **평균 정확히 `30.0 Hz`** 진행
- **접촉 판정 (`touched_block()`)**:
  - MuJoCo `data.contact`에서 `left_wrist_roll_rubber_hand` / `right_wrist_roll_rubber_hand` 지옴과 `red_block` / `blue_block` 지옴의 실제 물리 접촉 여부 반환 (임의 거리 수치 0개).

---

## 작업 2: `/home/snake/k1_vla_ws/src/gen_demos.py`
- **100에피소드 자동 시연 생성** (`"Touch the red block"` 50 + `"Touch the blue block"` 50):
  - 테이블 높이 `z_table ∈ [0.65, 0.80] m` 균등 커버(층화 샘플링 또는 균일 랜덤), 좌우 스왑 50:50 균등, 매 에피소드 Visual DR 적용
  - **동작 흐름**:
    1. 직립(`bow = 0°`) `ready_pose` 시작
    2. **적응형 고관절 숙임**: D436 카메라 광축(수평 `head_cam` 정면)이 테이블 위 목표 블록 중심 부근을 조준하는 각도 `bow_target`을 기하학적으로 산출해(높은 `0.80 m`는 ~`42°`, 낮은 `0.65 m`는 ~`58°`로 테이블 높이에 따라 자연스럽게 변화), `0° → bow_target`으로 부드럽게 숙임
    3. **팔 이동 & 터치**: 목표 블록이 왼쪽(`y > 0`)이면 왼팔, 오른쪽(`y < 0`)이면 오른팔만 IK(현재 숙여진 상체 자세의 `torso_link` 기준으로 `mink` IK 또는 `k1_ik` 로직 재사용, 팔꿈치 역꺾임 방지 한계 `elbow ≤ 1.45 rad` 유지)로 블록 앞 경유 → 블록까지 이동해 **실제 물리 접촉(`touched_block`) 발생 후 10프레임(~0.33초) 유지**하고 종료 (반대 팔은 `ready_pose` 유지)
    4. 접촉 실패, 잘못된 색 블록 접촉, 넘어짐, 발목 항복 토크 위반, NaN이 발생한 에피소드는 저장하지 않고 카운트 기록(실패 시 재시도하되 실패율이 5% 초과하면 원인을 파악해 수정)
- **LeRobot 데이터셋 저장**:
  - 경로: `/home/snake/k1_vla_ws/data/k1_touch_blocks` (`fps = 30`, `lerobot 0.4.4` `LeRobotDataset.create` API 사용)
  - Features:
    - `observation.images.head`: `dtype="video"`, `shape=(360, 640, 3)`, `names=["height", "width", "channels"]`
    - `observation.state`: `dtype="float32"`, `shape=(11,)`, `names=["bow_rad", ...10 arm joints...]`
    - `action`: `dtype="float32"`, `shape=(11,)`, `names=["bow_rad", ...10 arm joints...]`
    - `task`: `"Touch the red block"` 또는 `"Touch the blue block"`
- **자동 사후 검증 (Self-check, 모두 통과 필수)**:
  1. 100/100 저장 에피소드 모두 **목표 색 실제 물리 접촉 성공**, 오접촉 0건, 넘어짐 0건, 발목 항복 토크 위반 0건, NaN 0건
  2. `LeRobotDataset`으로 다시 로드해 `num_episodes == 100`, 첫/마지막 샘플의 `shape`·`dtype`·값 범위 확인
  3. 육안 확인용 프리뷰 PNG 4장 저장:
     - `/home/snake/k1_vla_ws/data/preview_start.png` (직립 시작 시점)
     - `/home/snake/k1_vla_ws/data/preview_bow.png` (숙여서 블록 포착 시점)
     - `/home/snake/k1_vla_ws/data/preview_touch.png` (손이 목표 블록에 닿은 시점)
     - `/home/snake/k1_vla_ws/data/preview_dr_grid.png` (서로 다른 테이블 높이·조명·테이블 색 4개 에피소드의 포착 시점 2×2 모음)

## 완료 보고 (`worker_done`)
- 1차 자립 동역학 게이트 실측 결과 (넘어짐 수, 최대 발목 항복 토크 사용률 %, `CoM_x` 편차)
- 100에피소드 생성 통계 (총 프레임 수, 평균 에피소드 길이, 높이별 평균 `bow` 각도, 성공률, 재시도/실패 수)
- 생성된 파일 경로 및 `LeRobotDataset` 재로딩 검증 결과
- 특이사항 또는 미확인 항목 1~2줄
