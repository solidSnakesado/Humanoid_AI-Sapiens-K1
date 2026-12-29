# K1 VLA 파이프라인 통합 수치 근거 표

본 문서는 `~/k1_vla_ws`에서 사용하는 모든 수치의 출처를 **1순위 K1 공식 → 2순위 G1 논문(7편)·SmolVLA 공식 → 3순위 사용자 승인 필요 항목**으로 분류합니다.

---

## 1. K1 공식 저장소 근거 (`ai_sapiens` 커밋 `5e3857c`)
상세 실측 원문: `/home/snake/k1_vla_ws/docs/k1_official_params.md`

| 항목 | 확정 값 | 단위 | 출처 |
|---|---|---|---|
| 물리 타임스텝 (`opt.timestep`) | `0.002` (500 Hz) | s | `scene_gantry.xml` 컴파일 기본값 (`LEGS` arXiv:2606.01458도 MuJoCo 500 Hz) |
| 정책 제어 주기 (`step_dt`) | `0.02` (50 Hz) | s | `ai_sapiens_sim2real/assets/k1/**/params/sim2real.yaml` |
| 초기 자세 (`ready_pose`) | 23관절 공식 값 | rad | `ai_sapiens_sim2real/config/k1_config.yaml` |
| 팔 10관절 순서 | L(pitch,roll,yaw,elbow,wrist) + R(동일) | - | `k1_config.yaml` `robot_joint_order` #13–22 (`k1_recorder.py`와 일치) |
| 팔 PD 게인 (`kp` / `kd`) | `40.0` / `10.0` | N·m/rad, N·m·s/rad | `k1_config.yaml` `state_behaviors.ready_pose` |
| 팔 관절 위치 범위 | `k1.xml` 각 관절 `range` | rad | `ai_sapiens_description/mujoco/k1_rev3/k1.xml` |
| 팔 최대 속도 한계 | `20.9` | rad/s | `ai_sapiens_description/urdf/k1_rev3/k1.urdf` |
| 팔 최대 토크 한계 (안전 보수 기준) | `30.0` *(MJCF 47.277, 공식 문서 QC060 30.0 중 최소값)* | N·m | ROBOTIS K1 공식 하드웨어 문서 (`AGENTS.md` 기준) |
| 손바닥 중심점 오프셋 | `0.1525` | m | `k1.xml` `*_wrist_roll_rubber_hand` `inertial pos` x (`0.15247/0.15248 m`) 및 `k1_ik.py` |
| 갠트리 기준 어깨(`shoulder_roll`) 높이 | `1.1157` | m | `scene_gantry.xml` + `ready_pose` `mj_forward` 실측 |
| 갠트리 기준 팔 최대 직선거리 | `0.4164` *(전방 x≤`0.4119`, 하방 z≥`0.7041`)* | m | `k1.xml` 관절 범위 수치 실측 |
| 갠트리 기준 무릎 높이 | `0.3633` | m | `scene_gantry.xml` + `ready_pose` `mj_forward` 실측 |
| 머리 전면 검은 띠(`head_link_mat_18`) | 중심 `(0.0348, 0.0002, 1.2880)`, 전면 x=`0.0559` | m | `scene_gantry.xml` + `ready_pose` `mj_forward` 실측 |
| **탑재 카메라 (실물 K1 확정)** | **Intel RealSense D436** — RGB `1280×720 @ 30 fps` (`RGB8`), 실측 화각 **`89.4° × 58.3°`** / Depth `848×480 @ 30 fps` (`Z16`), `89.5° × 58.6°` | px, fps, deg | 사용자 전달 실기 문서 `/home/snake/Downloads/k1_intel_realsense_d436.md` *(단, 물리 장착 각도·오프셋은 문서 미기재)* |

---

## 2. Unitree G1 관련 논문 (7편) 및 SmolVLA 공식 근거

### 참조 논문 목록 (G1 7편 + SmolVLA 1편)
1. **SmolVLA** (`arXiv:2506.01844`, Shukor et al., 2025) + 설치된 `lerobot 0.4.4` `SmolVLAConfig` / `TrainPipelineConfig`
2. **GR00T N1** (`arXiv:2503.14734`, NVIDIA, 2025) — G1 테이블탑 조작
3. **HOMIE** (`arXiv:2502.13013`, 2025) — G1 상체/전신 테이블탑 조작
4. **Open-TeleVision** (`arXiv:2407.01512`, 2024) — 휴머노이드 상체 테이블탑 조작
5. **VIRAL** (`arXiv:2511.15200`, He et al., 2025) — G1 RGB 테이블탑 Sim-to-Real
6. **Modality-Augmented Fine-Tuning on GR1 & G1** (`arXiv:2512.01358`, Park et al., 2025) — G1 시뮬레이션 IK 자동 시연
7. **Active Stereo-Camera in ACT on Unitree G1** (`arXiv:2603.28422`, Kühn et al., 2026) — G1 + LeRobot 블록/큐브 공간 일반화
8. **LEGS** (`arXiv:2606.01458`, Kim et al., 2026) — G1 텔레옵 없는 VLA 파인튜닝 (MuJoCo 500 Hz)
*(참고 데이터셋: Unitree 공식 `G1_Dex3_BlockStacking_Dataset`)*

### 추출된 설계·학습 수치

| 항목 | 제안 값 | 출처 근거 | K1 적용 주의 |
|---|---|---|---|
| 카메라 해상도 | `480 × 640` (H×W, VGA) | G1 논문 ③·⑤ (`640×480`), SmolVLA ① 표준 입력 → 내부 `(512, 512)` 패딩 리사이즈 | K1 공식 카메라 미정의 |
| 정책 청크 (`chunk_size` / `n_action_steps`) | `50` / `50` *(평가 시 반응성 튜닝 가능)* | `lerobot 0.4.4` `SmolVLAConfig` & ① `arXiv:2506.01844` | 동일 적용 가능 |
| 학습률·스케줄러 | `lr=1e-4`, `warmup=1000`, `decay=30000`, `decay_lr=2.5e-6` | `lerobot 0.4.4` `SmolVLAConfig` 기본값 | 동일 적용 가능 |
| 배치 크기 (`batch_size`) | `8` | `lerobot 0.4.4` `TrainPipelineConfig` 기본값 (12GB VRAM 적합) | GPU 메모리 확인 후 조정 |
| 초기 파인튜닝 에피소드 수 | `60` *(명령 2종 × 30)* | ① SmolVLA 공식 권장 시작 규모 `~50` 에피소드 | 자동 생성이므로 확장 용이 |
| 탁자 높이 범위 | `0.70 ~ 0.80 m` | G1 논문 ③ HOMIE(`~0.70 m`), G1 `BlockStacking`(`0.70~0.80 m`), 기존 K1 승인 범위(`0.36~0.99 m`) | **K1 기구학 실측 검증 필수** (아래 3항) |
| 블록(큐브) 크기 | `0.06 m` (6 cm 한 변) | G1 `BlockStacking` (`4~6 cm`) 상한 | K1은 손가락 없는 고무 손 → 터치/식별 적합 |

---

## 3. 공식 자료 미정의 — 2단계 착수 전 사용자 승인 필요 항목

| 항목 | 제안 값 | 선정 근거 (임의 설정 방지) | 상태 |
|---|---|---|---|
| **탁자 윗면 높이** | `0.80 m` | G1 범위(`0.70~0.80 m`) 상한 + K1 기존 승인 범위(`0.36~0.99 m`). K1 실측 어깨 z=`1.1157 m`, 팔 최대 길이 `0.4164 m`에서 전방 `x=0.22~0.30 m` 도달 가능 최저 z가 `0.78~0.83 m`이므로 `0.80 m` 탁자 + `0.06 m` 블록(윗면 `0.86 m`)이 기구학적으로 안전 도달 | **사용자 승인 필요** |
| **가상 카메라 배치 (D436 기준)** | ① `head_cam`: D436 실측 수직 FOV **`58.3°`**, 16:9 비율(`640×360` 또는 원본 `1280×720`), `head_link_mat_18` 전면 `(0.056, 0, 1.288 m)` 배치 — *주의: 수평(0°) 장착 시 `z=0.80 m` 탁자는 `x ≥ 0.93 m`부터 보여 팔 앞(`x=0.22~0.35 m`)이 사각지대*<br>② `table_cam`: 탁자 전방 3인칭 고정 뷰 (16:9) | D436 화각·비율·30fps는 실기 문서 확정. **장착 틸트 각도 및 3인칭 카메라 사용 여부 확인 필요** | **사용자 확인·승인 필요** |
| **데이터셋 기록 FPS** | **`30 Hz`** *(실물 D436 `30 fps` & SmolVLA/G1 표준 일치)* 또는 **`25 Hz` / `50 Hz`** *(K1 `step_dt=0.02 s` 정수 배수)* | 실물 D436은 `30 fps` 구동. MuJoCo `30 Hz`는 물리 타임스텝 `1/480 s` × 16스텝(또는 `0.002 s` × 17스텝≈29.4 Hz)으로 구성 가능 | **사용자 선택 필요** |
| **성공 판정 기준** | MuJoCo 물리 엔진에서 **해당 팔 손(`*_wrist_roll_rubber_hand`)과 목표 블록의 실제 접촉 발생** *(임의 거리 임계값 0개)* | 임의 거리 수치 배제, 물리 접촉 직접 판정 | **사용자 승인 필요** |

---

## 4. 자립 직립·가변 테이블·시각 도메인 랜덤화(Visual DR) 확정 기준

| 항목 | 적용 범위 | 근거 출처 |
|---|---|---|
| **자립 직립 + 적응형 고관절 숙임 (`11-DOF`)** | `bow = 0°` 직립 시작 → VLA가 `bow_rad` + 팔 `10-DOF` 출력, 저수준은 `k1_bow_cfg.py` `CoM_x = 0` 수식(`ankle_pitch += ank`, `hip_pitch -= bow+ank`, 무릎 `0.36 rad` 고정) + 정적 중력 보상(`qfrc_bias / kp`, PD 게인 불변) + 시뮬레이션 자립 모사용 발목 CoM 피드백 **`g = 10`** *(사용자 승인 2026-12-29, K1 실물 미검증)* | `k1_bow_cfg.py` + `k1.xml` 실측, G1 2계층 구조(`HOMIE` `arXiv:2502.13013`, `LEGS` `arXiv:2606.01458`, `GR00T N1` `arXiv:2503.14734`), 사용자 승인(2026-12-29) |
| **가변 테이블 높이** | `z_table ∈ [0.65, 0.80] m` 연속 랜덤 | G1 테이블탑 높이 적응 범위(`65~80 cm`), `VIRAL` (`arXiv:2511.15200`), 기존 K1 승인 범위(`0.36~0.99 m`) |
| **조명 색상 (색온도)** | 실내 표준 흑체 색온도 **`2700 K` (전구색) ~ `6500 K` (주광색 D65)** → 표준 색온도-RGB 변환 + 광도 배율 | CIE 표준 광원(Illuminant A `2856 K` ~ D65 `6504 K`), `VIRAL` (`arXiv:2511.15200`), `Tobin et al.` (`arXiv:1703.06907`) |
| **조명 각도** | 방위각 **`0° ~ 360°`**, 고도각 **`30° ~ 90°`** (천장 직하 ~ 측면 실내등 상반구) | `VIRAL` (`arXiv:2511.15200`), `Tobin et al.` (`arXiv:1703.06907`) |
| **테이블·배경 색상** | 테이블: 현실적 무채색/우드/저채도 표면(HSV `H∈[0,360)`, `S∈[0.0,0.35]`, `V∈[0.25,0.90]`, 반사율 변화) — 고채도 빨강/파랑 블록과 색상 충돌 방지 | `VIRAL` (`arXiv:2511.15200`), `Tobin et al.` (`arXiv:1703.06907`) |
