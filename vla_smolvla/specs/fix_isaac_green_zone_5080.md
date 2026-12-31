5080 PC k1_isaac_env.py 녹색 구역(green_zone) z_table 이동 버그 수정

## 배경
5080 PC의 Isaac Sim 5.1 `push` 게이트 프리뷰 확인 결과:
- `outputs/eval_isaac_push/gate_z0.65_bow50.png`: 녹색 구역 정상 (9,544화소, 중심 (320, 318))
- `outputs/eval_isaac_push/gate_z0.80_bow50.png`: 녹색 구역 **0화소로 누락** (두 번째 reset에서 패드가 `z=0.65 m`에 남아 `0.80 m` 탁자 속에 파묻힌 것으로 추정).

## 편집 대상 (5080 PC `/home/user/k1_vla_ws/src/k1_isaac_env.py` 단독, 500줄 이하 엄수!)
1. **원인 확인 (읽기 전용)**:
   - `/home/user/isaac/env_isaaclab`에 설치된 `XformPrimView.set_world_poses` (및 `InteractiveScene.reset` / `AssetBaseCfg`) 소스를 읽어 왜 첫 `reset(z=0.65)`에서는 보이고 두 번째 `reset(z=0.80)`에서는 안 보이는지 정확히 확인한다.
   - 특히 `self.scene.reset()` 또는 Fabric/USD 동기화(`xformOp:translate` vs Fabric pose vs `MakeMatrixXform`)의 동작 차이를 확인한다.
2. **최소 수정 (`k1_isaac_env.py`, 500줄 이하 엄수)**:
   - `reset()`에서 `self.task_mode == "push"`일 때 `/World/envs/env_0/green_zone` 위치 `(self.origin + [V.GOAL_X, V.GOAL_Y, z_table + 0.0005])`가 **매 회차 reset마다 USD와 Fabric/RTX 렌더러 양쪽에 확실히 반영**되도록 수정한다 (예: `UsdGeom.Xformable(...).MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(...))` 또는 기존 `xformOp:translate` 직접 갱신 + 필요 시 `set_world_poses` 동시 갱신, 또는 원인이 다른 곳이면 그 근본 원인 수정).
   - `touch` 모드 및 다른 4개 파일(`k1_vla_env.py`, `gen_demos.py`, `eval_mujoco.py`, `eval_isaac.py`)은 **절대 건드리지 않는다** (사용자가 `gen_demos.py` 400에피소드 생성과 학습을 병행 실행 중일 수 있음!).
   - **`wc -l src/k1_isaac_env.py` ≤ 500줄 엄수!**

## 필수 제약
1. 한글 전용 (주석, 로그, 완료 보고 모두 한글).
2. Ponytail (`full`) 원칙: 최소 변경, `k1_isaac_env.py` 500줄 이하.
3. 임의의 숫자 금지.
4. Git 쓰기 금지.
5. Isaac Sim 실기동·GPU 사용 금지 (`CUDA_VISIBLE_DEVICES=""` CPU 검증만 수행; 실기동 게이트 재확인은 사용자가 수동 실행).

## 필수 CPU 검증 (`CUDA_VISIBLE_DEVICES=""`)
1. `wc -l /home/user/k1_vla_ws/src/k1_isaac_env.py` ≤ 500줄 확인
2. `/home/user/isaac/env_isaaclab/bin/python -m py_compile src/k1_isaac_env.py src/eval_isaac.py` 통과
3. `/home/user/isaac/env_isaaclab/bin/python src/k1_isaac_env.py` 및 `.venv/bin/python src/k1_isaac_env.py` CPU 자가 점검 모두 통과
4. `pxr.Usd` / `pxr.UsdGeom` (env_isaaclab에 설치된 경우) 메모리 스테이지로 `green_zone` 위치 갱신 함수를 `z=0.65` → `z=0.80` → `z=0.70` 연속 호출해 USD 변환 행렬/translate의 z값이 정확히 바뀌는지 assert 검증

## 완료 보고 형식 (한글)
- 확인된 정확한 누락 원인 (설치된 Isaac Lab/Sim 코드 근거)
- `k1_isaac_env.py` 수정 요약 및 최종 줄 수
- CPU 검증 결과 (메모리 USD 스테이지 연속 이동 assert 포함)
- 사용자가 5080 PC에서 수동 실행할 Isaac `push` 게이트 재검증 명령어 + `gate_z0.80_bow50.png` 녹색 화소 확인 1줄 명령어
- 미확인 사항 1~2줄

Placement: 5080 (environment 95ce287c-2317-4027-9e93-7e541090f3c1), the user named it.
