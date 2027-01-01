# 작업 명세서: Stage 3-C 팔 속도 L3 표준 고속화 (`1.50 / 0.65 rad/s`) 및 Jetson 경량 IK 최적화

## 1. 목표 및 수정 범위 (Ponytail `full` — 최소 변경)
실물 K1의 1회 큐브 밀기 시간(`51.2 s`, `PUSH_MOVE` 중 Jetson IK 지연 `+24 ms` + 전 구간 `0.45 rad/s` 일괄 제한)을 오케스트레이터가 MuJoCo + `v1` RL 24배치(`24/24`, 평균 `8.46 s`, 충돌·낙상 `0`)로 사전 검증한 **L3 표준 고속(`공중 1.50 / 탁자근접 0.65 rad/s`) + 경량 IK(5회) + RL↔IK 짝/홀수 틱 교차**로 단축한다.

### 수정 허용 파일 (이 3개만 수정)
1. **수정**: `/home/snake/k1_vla_ws/src/desk_push.py` (**400줄 이하 엄수**, top-level import는 기존과 동일하게 표준 라이브러리 + `numpy` + `desk_gaze`만 허용)
2. **문서 갱신**: `/home/snake/k1_vla_ws/docs/stage2_standing_bow_real_design.md` (7.2·7.4절에 L3 표준 고속화 및 경량 IK·틱 교차 변경 이력 반영)
3. **번들 재생성**: `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` (`.venv/bin/python src/real_k1_bow.py --pack /home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz`)

### 절대 미수정 파일 (9개 Python 파일 SHA-256 불변 검증 필수)
- `src/bow_rl.py`: `af894278625eb6cc3cd06573f78cc18b3b020a9d6235a9edfca9bf21c83ac9e9`
- `src/desk_gaze.py`: `17c89a5374bacf1950181470d8bd45e047892a1c75d3aba3826576719c863772`
- `src/eval_isaac.py`: `89431298cf4387fa76d70bb9b1624e6e7993b9e8e7a323d48acc68416deab8ae`
- `src/eval_mujoco.py`: `3a5216c9d5e0c74fd191c136c79eefe10d80b436df1895b2620de28490ea931a`
- `src/gen_demos.py`: `3eca599db02ac395404f224d4661fa74e10bd9405792a8dc0562e69ef81e77ca`
- `src/k1_isaac_env.py`: `f9daa5f1c9b11fa1a633e644353a00bddf4b83da3dafac70dd6bca4941dbdce0`
- `src/k1_vla_env.py`: `9ab9eed61e8f79035547287446b15ddf51f7c8a9bad68dc4fd986c98dbfeef3a`
- `src/real_k1_bow.py`: `601b671dec3b7398f745232bcf45e2abf79d6055d03406a7fbe099efc20dfe69`
- `src/real_k1_dryrun.py`: `677cb33e6e46e01f3478943be75ed6a6cd5b3b7ef1610a622658b371bc8adbe1`

### 절대 제약
- Git 쓰기(`git add/commit/push/checkout/reset`), GPU 사용(`CUDA_VISIBLE_DEVICES=""` 전용), Isaac Sim, Docker, 실물 로봇(`ssh k1`) 접속 절대 금지.
- 모든 신규/수정 상수에 한글 출처·근거 주석 필수, 모든 로그·주석·문서 한글 작성.

---

## 2. 오케스트레이터 확정 변경 명세 (`src/desk_push.py`)

### 2.1 구간별 속도 분리 (`safety_levels.yaml` L3 준수 + PD 지연 보호)
1. **확정 상수**:
   - `ARM_RATE_AIR = 1.50` (`[rad/s] safety_levels.yaml L3 v_max = 1.50 rad/s, 공중 구간(들기·접근·상승·복귀) 속도 상한, 조정자 24/24 MuJoCo 검증 및 사용자 승인 2026-12-31`)
   - `ARM_RATE_PUSH = 0.65` (`[rad/s] 탁자 근접 구간(WP2 하강·WP3 수평 밀기) 속도 상한: 팔 PD 시정수 kd/kp=10/40=0.25 s로 0.85 이상에서 탁자 스침, 0.65에서 24/24 무충돌, 조정자 검증 2026-12-31`)
   - `IK_ITERS = 5` (`warm-start 5회: 8회 대비 Jetson ARM CPU 부하 절감, 24/24 MuJoCo 검증 2026-12-31`)
   - 기존 `Z_PUSH_ABOVE = 0.025`, `MIN_TABLE_CLEAR_M = 0.012`, `W_ROT = np.array([0.35, 0.15, 0.03])`, `W_POST = 0.02`, `IK_DAMPING = 0.3` 는 그대로 유지한다.
2. **`PushController` 웨이포인트 시간 및 구간별 속도**:
   - `PUSH_LIFT`: `("PUSH_LIFT", "joint", lift, 0.0, ARM_RATE_AIR)`
   - `PUSH_MOVE` 6개 웨이포인트:
     - `WP0`: `(hover, 0.46, ARM_RATE_AIR)`
     - `WP1`: `(pre + [0, 0, 0.12], 0.34, ARM_RATE_AIR)`
     - `WP2`: `(pre, 0.64, ARM_RATE_PUSH)` ← 탁자 근접 하강
     - `WP3`: `(end, 1.30, ARM_RATE_PUSH)` ← 수평 밀기
     - `WP4`: `(end + [0, s * 0.07, 0.14], 0.34, ARM_RATE_AIR)`
     - `WP5`: `(hover, 0.38, ARM_RATE_AIR)`
   - `PUSH_RETURN`: `("PUSH_RETURN", "joint", lift, 0.53, ARM_RATE_AIR)`, `("PUSH_RETURN", "joint", self.ready5, 1.05, ARM_RATE_AIR)`
   - `abort()`:
     - `PUSH_LIFT` 중: `[("PUSH_RETURN", "joint", self.ready5, 1.05, ARM_RATE_AIR)]`
     - `PUSH_MOVE` 중: `[("PUSH_RETURN", "cart", up, 0.34, ARM_RATE_AIR), ("PUSH_RETURN", "joint", self.lift, 0.53, ARM_RATE_AIR), ("PUSH_RETURN", "joint", self.ready5, 1.05, ARM_RATE_AIR)]`
   - `step(self, q, grav)`에서 각 큐 항목의 5번째 값 `vmax`를 `joint` 구간 duration 하한과 `cart` 구간 속도 비례 스케일 `k = min(1.0, vmax * PUSH_DT / max(|move|, 1e-9))`에 사용한다.

### 2.2 Jetson ARM CPU 경량 FK + 경량 IK (`ik_step_5dof` 시그니처 100% 유지)
- 기존 `ik_step_5dof(kin, q, grav, side, target, r_des, seed, posture, z_floor)` 시그니처는 그대로 유지한다 (`real_k1_bow.py` 번들 격리 점검 및 외부 호출 호환성).
- 내부에 `kin` 객체별 경량 캐시(예: `id(kin)` 기준 `trunk` 조상 관절 목록 — `left_ankle_roll_link`, `right_ankle_roll_link`, 좌/우 어깨 부모 링크의 조상만 추출해 `kin.fk`의 미사용 링크 및 전체 링크 `sub` CoM 재귀 계산을 생략 — 및 좌/우 `arm_chain` 사전 추출)를 둔다.
- `rodrigues`는 `np.eye + sin*k + (1-cos)*k@k` 행렬곱 대신 직접 3×3 원소식으로 계산하고, `ik_step_5dof` 내부에서 `np.vstack`/`np.concatenate` 대신 사전 할당한 `J(6, 5)`와 정규방정식 `H = J.T @ J; H[diag] += lam2 + wp2`, `g = J.T @ err + wp2 * (posture - a)`로 푼다.
- `contact()`도 같은 경량 FK를 재사용해도 된다.

### 2.3 RL ↔ IK 짝/홀수 틱 교차 실행 (`PushSession.tick`)
- `real_k1_bow.py`를 수정하지 않고 `desk_push.py`의 `PushSession.tick(self, machine, link, now, q, grav)`에서 기존 `self.ticks += 1; if self.ticks % 2:` 대신 **`if machine.ctrl.since < PUSH_DT - 1e-9:`** 일 때만 `machine.arm = self.push.step(q, grav)`를 호출한다.
- 이유: `real_k1_bow.py`에서 `session.tick()`은 `machine.step()` 직전에 불린다. `machine.ctrl.since >= 0.02 - 1e-9`인 틱에서는 `machine.step()`이 50 Hz RL 추론(`Controller._infer`)을 수행하고, `machine.ctrl.since < 0.02 - 1e-9`인 반대 틱에서는 RL 추론을 하지 않으므로, 50 Hz RL 추론과 50 Hz IK 연산이 항상 서로 다른 10 ms 틱에 교차 배치되어 Jetson 단일 틱 지연을 크게 줄인다.

---

## 3. 완료 증거 (모두 `CUDA_VISIBLE_DEVICES=""` CPU 전용 통과 필수)
1. **줄 수 및 미수정 9파일 SHA-256 검증**:
   - `wc -l /home/snake/k1_vla_ws/src/desk_push.py` ≤ 400줄, 전체 `src/*.py` 모두 ≤ 500줄.
   - 미수정 9개 Python 파일(`bow_rl.py`, `desk_gaze.py`, `eval_isaac.py`, `eval_mujoco.py`, `gen_demos.py`, `k1_isaac_env.py`, `k1_vla_env.py`, `real_k1_bow.py`, `real_k1_dryrun.py`) `sha256sum` 100% 불변.
2. **두 venv 컴파일 + `desk_push.py --self-check` + `desk_gaze.py --self-check`**:
   - `.venv` 및 `~/isaac/env_isaaclab` 양쪽 `py_compile`, `desk_push.py --self-check` (`ik_step_5dof` 1스텝 `< 1.0 ms` 및 기존 전체 FK 8회 해와의 일치 확인 포함), `desk_gaze.py --self-check` 통과.
3. **`real_k1_bow.py --self-check` 전체 1~9 통과 (`.venv`) + 5파일 번들 재생성·격리 검증**:
   - `.venv/bin/python src/real_k1_bow.py --pack /home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` 로 번들 재생성.
   - `.venv/bin/python src/real_k1_bow.py --self-check` 점검 1~9 모두 통과 (`점검 9` 6/6 성공 + `stand` 중단 2건 통과 + 밀기 1회 소요시간 `8~10 s` 출력 확인 + 5파일 번들 격리 점검 통과).
   - `~/isaac/env_isaaclab/bin/python src/real_k1_bow.py --self-check` (mujoco 의존 5·7·9 제외) 통과.
4. **확장 24배치(6조합 × 4시드) 확인**:
   - 임시 스크립트(실행 후 삭제) 또는 CPU 검증으로 24배치 성공률(기대 `24/24`, 탁자 충돌·낙상 `0`), 평균 밀기 소요시간(`8~10 s`)을 보고서에 기록.

Placement: this machine (local), the user named it.
