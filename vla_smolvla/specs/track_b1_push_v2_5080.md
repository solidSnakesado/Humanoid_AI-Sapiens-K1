5080 PC Track B-1 Push 2단계 개선: 고무 손 상판 접촉 허용 및 앞 모서리 여유 보강

## 배경 (5080 PC 진단 평가 결과)
`outputs/eval_mujoco_push_diag` 20회 평가 결과 `8/20 (40%)` 실패 원인이 다음 3가지로 확정되었습니다:
1. `탁자 충돌` 8건 중 **6건(75%)**은 고무 손(`*_wrist_roll_rubber_hand_collision_0`)이 블록 밀기 막바지(`f=170~201`, `dx=+14~19 cm`, `dz=0.0 cm`)에 탁자 상판을 `F=1.3~3.2 N`으로 가볍게 스쳐 즉시 종료됨.
2. `탁자 충돌` 8건 중 **2건(25%, `#9 z=0.770`, `#12 z=0.761`)**은 같은 링크 안의 손목/전완부 충돌 지옴(`collision_1`, `비손`)이 높은 탁자 앞 모서리(`dx=+0.0 cm, dz=0.0 cm`)에 `F=5.3~10.9 N`으로 걸림.
3. 나머지 4건(`다른 색 접촉 3`, `시간 초과 1`) + 오른팔 편차는 200에피소드·30K 스텝 데이터·학습량 부족 영향으로, 5080 PC에서 400에피소드·50K 스텝 보강 학습 예정.

## 편집 대상 (5080 PC `/home/user/k1_vla_ws/src/`, 모두 500줄 이하 엄수)

### 1. `src/k1_vla_env.py` (500줄 이하)
- `failure()`에서 `self.task_mode == "push"`일 때 **`b in self.hand_geoms`(고무 손 `collision_0`)의 탁자 접촉은 허용**한다(임의의 힘 임계값 숫자 추가 금지).
- 다음은 **100% 기존대로 엄격 유지**:
  - `task_mode == "touch"`의 판정 기준 일체 불변 (고무 손 포함 모든 탁자 접촉 즉시 실패)
  - `push`에서도 고무 손 이외 모든 로봇 지옴(`collision_1` 손목부·팔꿈치·어깨·몸통 등 `b not in self.hand_geoms`)의 탁자 접촉은 즉시 `"탁자 충돌"` + `self.table_hit` 기록
  - K1 공식 토크 한계(`TORQUE_QC060`/`TORQUE_QC080`), 속도 한계, 발목 항복 토크 한계, 자기 충돌, 블록끼리 충돌, 블록 이탈, 넘어짐 판정 불변
- 진단 편의를 위해 `push`에서 고무 손이 탁자에 닿은 프레임 수(`hand_table_frames`) 또는 여부 정도만 원하면 `stats`에 남기되 불필요한 복잡화는 피할 것(Ponytail).

### 2. `src/k1_isaac_env.py` (500줄 이하 엄수! 현재 500줄)
- `_failure(self, forces)`에서 `self.task_mode == "push"`일 때 `forces["table_touch"][len(HANDS):]`(고무 손 링크 제외, 비손 링크만)로 `"탁자 충돌"`을 판정한다.
- `task_mode == "touch"`는 기존과 100% 동일(`forces["table_touch"]` 전체).
- **반드시 최종 줄 수 ≤ 500줄 확인 (`wc -l src/k1_isaac_env.py`).**

### 3. `src/gen_demos.py` (`push_path` 앞 모서리 여유 진단 및 필요 시 최소 보강, 500줄 이하)
- **주의 (기하 검증 먼저!)**: 6 cm 블록(`BLOCK=0.06 m`, 중심 `3.0 cm`)을 밀 때 손 충돌 메시 하단은 손바닥 기준점 아래 `4.4 cm`입니다. 무조건 높이를 `1.5 * BLOCK`(`9.0 cm`, 손 하단 `4.6 cm`)으로 올리면 블록 윗부분 `1.4 cm`만 밀어 블록이 넘어지거나 빗나갈 위험이 있습니다.
- 따라서 **먼저 현재 `push_path()`에서 54지점 격자(`z ∈ {0.65, 0.725, 0.80} × x ∈ {0.40, 0.44, 0.48} × y ∈ {±0.10, ±0.13, ±0.16}`)의 `collision_1`(`비손` 손목부)과 탁자(`table`) 사이 최소 거리(특히 `z=0.80 m` 및 `TABLE_FRONT` 위)**를 실측하세요.
- 그다음 `push_path()`에서 블록을 안정적으로 밀면서도(블록 넘어짐·이탈·미도달 0건, 54/54 격자 100%, 무작위 200조건 200/200) **`collision_1`과 탁자 앞 모서리(`TABLE_FRONT`) 사이 최소 여유를 최대화할 수 있는지** 검토하세요:
  - 예: 손목이 탁자 앞 모서리 위에 걸리지 않도록 접근 경유점이나 `back`(실측 손 x중심 `+5.4 cm` 대비) 또는 블록 배수 기반 높이(`1.25 * BLOCK` vs `4/3 * BLOCK` 등 — 단 **임의 소수 금지, 블록/메시 실측 기반 비율만**, 시연 중에는 고무 손 포함 탁자 충돌도 가능하면 0건 또는 최소 유지).
  - 만약 `1.25 * BLOCK`보다 높은 값이 블록 넘어짐/빗나감을 유발하거나 `collision_1` 여유 개선이 미미하다면, `push_path`를 억지로 바꾸지 말고 **실측 여유 수치와 판단 근거**를 보고하세요.
  - 반대로 확실히 안전하게 `collision_1` 앞 모서리 여유가 늘고 54/54 + 무작위 200/200 + 4에피소드 스모크가 100% 통과한다면 `push_path`에 최소 diff로 반영하고, 변경 전/후 최소 여유 비교 수치를 보고하세요.

## 필수 제약 (반드시 준수)
1. 한글 전용: 코드 주석, 로그, 완료 보고 모두 한글.
2. Ponytail (`full`) 원칙: 최소 변경, 모든 파일 500줄 이하, 불필요한 옵션·추상화 금지.
3. 임의의 숫자 금지: 모든 수치는 K1 공식/메시 실측/`BLOCK` 배수 등 근거 주석 필수.
4. Git 쓰기 금지: 어떤 Git 쓰기 명령도 실행 금지.
5. GPU 평가·400에피소드 본 생성·GPU 학습·Isaac Sim 실기동 금지: CPU-only 검증(`CUDA_VISIBLE_DEVICES=""`)만 수행.

## 필수 CPU 검증 (`CUDA_VISIBLE_DEVICES=""`)
1. `wc -l src/*.py` → 5개 파일 모두 **500줄 이하**
2. `.venv/bin/python -m py_compile src/*.py` 통과
3. v1 하위 호환: `.venv/bin/python src/gen_demos.py --task touch --gate` → **4/4 통과**
4. v2 `push` 게이트: `.venv/bin/python src/gen_demos.py --task push --gate` → **4/4 통과** (넘어짐·비손 탁자충돌·자기충돌·오접촉·발목항복 위반·토크/속도 초과 0건)
5. v2 `push` 54지점 격자(54/54) + 렌더링 없는 무작위 200조건(200/200) 성공률 및 `collision_1` 최소 여유(cm) 보고
6. v2 `push` 4에피소드 스모크(`/home/user/k1_vla_ws/data/_smoke_push_v2`) 저장·재로딩·한글 `task` 복원 확인 (검증 후 임시 `_smoke_push_v2` 삭제해도 무방, 프리뷰는 갱신)
7. `k1_isaac_env.py` CPU 자가 점검 (`.venv` & `/home/user/isaac/env_isaaclab/bin/python src/k1_isaac_env.py`) 통과 + `push`와 `touch`에서 `_failure()`의 손/비손 분기 단위 assert 통과

## 완료 보고 형식 (한글)
- 수정 파일별 최종 줄 수와 핵심 변경 요약
- `collision_1` 앞 모서리 최소 여유 실측 결과 (변경 전 vs 후) 및 `push_path` 조정 여부·근거
- CPU 검증 결과 요약 (`touch` 게이트, `push` 게이트, 54지점, 무작위 200조건, 4에피소드 스모크, Isaac CPU 자가 점검)
- 사용자가 5080 PC에서 순서대로 직접 실행할 명령어:
  1) (1분 빠른 확인) 기존 `030000` 체크포인트 20회 재평가 (`--out outputs/eval_mujoco_push_v2_ckpt30k`)
  2) (30초) Isaac Sim 5.1 `push` 게이트 (`eval_isaac.py --task push --gate`)
  3) (약 25~30분) 400에피소드 본 생성 (`--task push --episodes 400 --out /home/user/k1_vla_ws/data/k1_push_blocks_400`)
  4) (약 1.5~2시간) 5080 본 학습 (`steps=50000`, `batch_size=8`, `--policy.scheduler_decay_steps=50000`, `save_freq=10000`, `output_dir=/home/user/k1_vla_ws/outputs/smolvla_k1_push_v2`)
- 미확인 사항 1~2줄

Placement: 5080 (environment 95ce287c-2317-4027-9e93-7e541090f3c1), the user named it.
