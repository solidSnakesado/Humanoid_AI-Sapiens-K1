5080 PC Push 앞 모서리 여유 개선, 고무 손 허용 원복, 한글 VLM 분별력 점검

## 배경
5080 PC 30K 재평가(`8/20 = 40%`)에서 확인된 사실:
1. 고무 손 탁자 접촉을 허용하자 탁자 반력으로 `bow`가 `67~74°`까지 폭주해 자기 충돌(3건)·넘어짐(1건)이 발생 → 고무 손 접촉 허용을 원복하고 엄격한 탁자 충돌 차단을 유지해야 함.
2. `0.75~0.80 m` 높은 탁자 4건(`#9, #14, #16, #18`)이 모두 `right_wrist_roll_rubber_hand(비손)`의 앞 모서리(`dx=+0.0 cm`) 충돌로 실패(`0/7`) → 현재 `push_path`의 `z=0.80 m` 전완-탁자 최소 여유가 `0.74 cm`뿐이고 손끝이 `18°` 들려 전완이 내려가기 때문.
3. `다른 색 접촉` 4건(`blue 2/10`) → 영어 중심 `SmolVLM2`를 얼려둔(`train_expert_only=True`) 상태에서 38토큰 한글 문장의 색상 분별력이 약할 가능성 점검 필요.

## 작업 1: 고무 손 탁자 접촉 허용 원복 (MuJoCo·Isaac 판정 일치)
- `/home/user/k1_vla_ws/src/k1_vla_env.py` (500줄 이하):
  - `failure()`에서 `push` 모드의 고무 손 예외를 제거해 `touch`/`push` 모두 로봇 어떤 지옴이든 탁자에 닿으면 즉시 `"탁자 충돌"` + `self.table_hit` 기록.
  - `stats["hand_table_frames"]` 제거 (더 이상 불필요).
- `/home/user/k1_vla_ws/src/k1_isaac_env.py` (500줄 이하):
  - `_failure()`에서 `forces["table_touch"]` 전체로 `"탁자 충돌"` 판정 원복 (`touch`/`push` 동일).

## 작업 2: 높은 탁자(`z=0.80 m`) 전완 앞 모서리 여유(`0.74 cm`) 개선 탐색 및 검증
- **목표**: 54지점 격자(`z ∈ {0.65, 0.725, 0.80} × x ∈ {0.40, 0.44, 0.48} × y ∈ {±0.10, ±0.13, ±0.16}`) **54/54 (100%)** 와 무작위 200조건 **200/200 (100%)** (탁자충돌·자기충돌·오접촉·블록끼리충돌·블록이탈·넘어짐·한계초과 모두 0건)를 유지하면서, `z=0.80 m`에서의 **전완(`collision_1`)·고무 손(`collision_0`)과 탁자 사이 최소 여유**를 현재 `0.74 cm`에서 최대한(목표 ≥ 2.0 cm) 끌어올리는 기하·IK 해법을 찾는다.
- **탐색 후보 (임의 숫자 금지, 근거 있는 비율·물리/기하 기준만 비교)**:
  1. `HAND_LEVEL_COST` (`k1_vla_env.py`, 현재 `0.1` → `0.5`, `1.0` 등 `position_cost=1.0` 기준 비율) — 손끝 들림(`18°`) 억제 시 전완 최소 여유 및 54지점 성공률 비교.
  2. `arm_path`에서 손 수평 목표를 월드 수평(`SE3.from_translation`) 대신 **약간 아래쪽 피치 또는 손목 롤/자세 자유도(`lm_damping`, `posture` 비용, `orientation_cost`의 축별 가중치)** 로 줄 때 전완이 들리고 손끝이 블록을 미는 효과 비교.
  3. `bow` 각도(`AIM_BELOW_AXIS` / 높은 탁자에서 덜 숙이거나 더 숙일 때 어깨 높이와 전완 각도 변화) 및 `push_path` 경유점(탁자 앞끝 통과 높이, 시작/끝 x 위치) 비교.
- **반영 규칙**:
  - 전완 최소 여유가 뚜렷하게 개선되고 `54/54` + `200/200` + `touch` 게이트 `4/4` + `push` 게이트 `4/4` + 4에피소드 스모크가 모두 통과하는 **최소 변경안(근거 주석 포함)** 만 코드에 반영한다.
  - 만약 어떤 후보도 `54/54`를 유지하면서 여유를 유의미하게 개선하지 못하면, 코드를 억지로 바꾸지 말고 비교 표와 K1 5-DOF 기구학 한계를 보고한다. (임의의 근거 없는 숫자 삽입 금지 — 공식 근거 없는 수치가 필요하면 반영 전 `ask` 또는 후보만 보고)

## 작업 3: SmolVLM2 한글 분별력 & `train_expert_only=false` 점검 (CPU 전용, GPU 미사용)
1. 5080 PC 캐시(`/home/user/k1_vla_ws/.cache/hf`)의 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` 모델(CPU 로드)로 아래 문장 쌍의 토큰 수, 차이 토큰 수, 마지막 층 텍스트 hidden state 평균 벡터 코사인 유사도와 L2 거리를 실측 비교:
   - 현재 한글: `"빨간 블록을 초록 구역으로 밀어"` vs `"파란 블록을 초록 구역으로 밀어"`
   - 짧은 한글(참고): `"빨간 블록 밀어"` vs `"파란 블록 밀어"`
   - 영어(참고): `"Push the red block to the green zone"` vs `"Push the blue block to the green zone"`
   - v1 영어(참고): `"Touch the red block"` vs `"Touch the blue block"`
2. `lerobot 0.4.4` `SmolVLAConfig`에서 `train_expert_only=False` + `freeze_vision_encoder=True` 설정 시:
   - 총 파라미터 수 / 학습 가능 파라미터 수(`num_learnable_params`) 확인 (기존 `100M` 대비 증가량)
   - `lerobot-train` CLI 인자 `--policy.train_expert_only=false` 파싱 가능 여부 확인
   - AdamW fp32/bf16 기준 RTX 5080 16 GB VRAM 적재 가능 여부 이론 추산 보고 (GPU 학습 실행 금지!)

## 작업 4: 방금 생성된 Isaac 게이트 프리뷰 확인 (읽기 전용)
- `/home/user/k1_vla_ws/outputs/eval_isaac_push/gate_z0.65_bow50.png`, `gate_z0.80_bow50.png` 파일 존재 여부와 이미지 내 녹색 구역(초록 우세 화소 분포 및 중심 좌표)이 정상 렌더링됐는지 간단히 확인해 1줄 보고.

## 필수 제약
1. 한글 전용 (주석, 로그, 완료 보고 모두 한글).
2. Ponytail (`full`) 원칙, 5개 `.py` 파일 모두 **500줄 이하** 엄수.
3. 임의의 숫자 금지 (근거 주석 필수, 공식 근거 없는 수치가 필요하면 반영 대신 제안/보고).
4. Git 쓰기 금지.
5. GPU 평가·학습, 400에피소드 본 생성, Isaac Sim 실기동 금지 (`CUDA_VISIBLE_DEVICES=""` CPU 검증만).

## 필수 CPU 검증 (`CUDA_VISIBLE_DEVICES=""`)
- `wc -l src/*.py` ≤ 500, `py_compile`(두 venv)
- `touch` 게이트 4/4, `push` 게이트 4/4, 54지점 격자, 무작위 200조건, `k1_isaac_env.py` CPU 자가 점검(두 venv)
- 원복 확인: `push`와 `touch` 모두 고무 손 포함 모든 로봇 지옴/링크의 탁자 접촉이 `"탁자 충돌"`을 반환하는지 assert

## 완료 보고 형식 (한글)
1. 원복 및 `push` 앞 모서리 여유 개선 결과 (후보별 54지점 성공률 + 전완/고무손 최소 여유 비교표, 반영 여부 및 수정 파일 줄 수)
2. SmolVLM2 한글 vs 영어 분별력 실측표 + `train_expert_only=false` 파라미터 수·VRAM 추산·CLI 옵션 확인 결과
3. Isaac 게이트 프리뷰(`eval_isaac_push/gate_*_bow50.png`) 녹색 구역 렌더링 확인 1줄
4. 다음 단계 권장 명령어 또는 사용자 결정이 필요한 항목 (있다면 선택지 제시)
5. 미확인 사항 1~2줄

Placement: 5080 (environment 95ce287c-2317-4027-9e93-7e541090f3c1), the user named it.
