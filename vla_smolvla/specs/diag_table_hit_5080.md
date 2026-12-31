5080 PC에서 MuJoCo 탁자 충돌 원인 진단 로깅 추가 (판정 기준 불변)

## 목표
5080 PC(`/home/user/k1_vla_ws/src/`)의 `k1_vla_env.py`와 `eval_mujoco.py`에 `탁자 충돌` 발생 시 충돌 부위·위치·접촉력을 기록하는 최소 진단 로깅만 추가합니다.
기존 물리, 제어, 성공/실패 판정 기준, `touch`/`push` 동작 및 `eval_isaac.py` 호환성은 일절 변경하지 않습니다.

## 편집 대상 (5080 PC `/home/user/k1_vla_ws/src/`)
1. `/home/user/k1_vla_ws/src/k1_vla_env.py` (500줄 이하 유지)
   - `reset()`에서 `self.table_hit = None` 초기화.
   - `failure()`에서 `self.d.contact`를 순회할 때 `table`과 로봇 지옴(`b`)의 첫 접촉을 감지하면 `self.table_hit`에 아래 정보를 dict로 저장하고 기존과 동일하게 `"탁자 충돌"`을 반환:
     - `body`: `self.m.body(self.m.geom_bodyid[b]).name` (충돌 링크명)
     - `is_hand`: `bool(b in self.hand_geoms)` (고무 손 지옴 여부)
     - `force_n`: `mujoco.mj_contactForce(self.m, self.d, idx, buf)`의 수직력 `float(buf[0])` [N]
     - `pos`: `[float(x) for x in contact.pos]` (월드 좌표 `[x, y, z]` [m])
     - `dx_front`: `float(contact.pos[0] - TABLE_FRONT)` [m] (탁자 앞 모서리 대비 전방 거리)
     - `dz_top`: `float(contact.pos[2] - self.z_table)` [m] (탁자 상판 높이 대비 수직 거리)
     - `frame`: `int(self.frame)`
2. `/home/user/k1_vla_ws/src/eval_mujoco.py` (500줄 이하 유지)
   - `run_episode()` 반환 dict에 `table_hit = getattr(env, "table_hit", None)`이 있으면 `"table_hit": table_hit` 추가 (`K1IsaacEnv` 호환을 위해 `getattr` 사용).
   - `evaluate()`의 회차별 터미널 출력에서 `result.get("table_hit")`가 있을 때만 한 줄 꼬리에 `| 충돌=<body명>(손/비손) F=<force_n:.1f>N dx=<dx_front*100:+.1f>cm dz=<dz_top*100:+.1f>cm f=<frame>` 형식으로 한글 출력.
   - `report()`에서는 `table_hit`가 있는 회차가 있으면 `실패 사유` 아래에 1줄 요약(예: `탁자 충돌 상세: 고무 손 N건 / 비손 M건, 부위={...}`) 추가.

## 필수 제약 (반드시 준수)
1. 한글 전용: 코드 주석, 로그, 완료 보고 모두 한글로 작성.
2. Ponytail (`full`) 원칙: 최소 변경(두 파일 합쳐 25줄 내외), 불필요한 옵션·추상화·임계값 추가 금지.
3. 임의의 숫자/임계값 추가 금지: 순수 관측/진단 로깅만 추가하며 실패 판정 로직을 바꾸지 말 것.
4. Git 쓰기 금지: `git add/commit/push/checkout` 등 어떤 Git 쓰기 명령도 실행 금지.
5. GPU·전체 평가·Isaac Sim 실행 금지: `CUDA_VISIBLE_DEVICES=""` CPU 환경에서만 문법·단위 점검 수행. 20회 평가와 Isaac Sim 게이트는 사용자가 직접 실행할 명령어로 보고.

## 검증 (CPU 전용, GPU 미사용)
1. `/home/user/k1_vla_ws/.venv/bin/python -m py_compile src/k1_vla_env.py src/eval_mujoco.py src/gen_demos.py src/k1_isaac_env.py src/eval_isaac.py` 통과.
2. CPU-only 짧은 단위 점검 (`CUDA_VISIBLE_DEVICES=""`, 렌더링 없음):
   - `K1VLAEnv(task_mode="push", render=False)`를 리셋한 뒤, 로봇을 강제로 탁자에 닿게 하거나 짧은 팔 하강으로 `"탁자 충돌"`을 유도해 `env.table_hit`에 `body`, `is_hand`, `force_n`, `pos`, `dx_front`, `dz_top`, `frame`이 모두 유한한 값으로 기록되는지 assert 확인.
   - `eval_mujoco.report()`가 `table_hit`가 있는 경우와 없는 경우(`K1IsaacEnv` 결과 등) 모두 예외 없이 포맷되는지 assert 확인.
   - `k1_isaac_env.py` CPU 자가 점검 (`/home/user/isaac/env_isaaclab/bin/python src/k1_isaac_env.py`) 통과 및 `assets/k1.usd` 경로 자동 인식 여부 확인.

## 완료 보고 형식 (한글)
- 수정 파일과 최종 줄 수
- CPU 단위 검증 결과 및 `assets/k1.usd` 인식 여부
- 사용자가 5080 PC에서 직접 실행할 명령어 2개:
  1) MuJoCo `push` 20회 진단 평가 (`--task push --action-steps 15 --episodes 20 --out /home/user/k1_vla_ws/outputs/eval_mujoco_push_diag`)
  2) Isaac Sim 5.1 `push` 게이트 (`/home/user/isaac/env_isaaclab/bin/python src/eval_isaac.py --task push --gate`)
- 미확인 사항 1~2줄

Placement: 5080 (environment 95ce287c-2317-4027-9e93-7e541090f3c1), the user named it.
