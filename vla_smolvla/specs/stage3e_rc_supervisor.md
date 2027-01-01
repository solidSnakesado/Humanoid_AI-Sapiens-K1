# 작업 명세서: Stage 3-E K1 조종기 트리거 온보드 감독 모듈 (`k1_bow_supervisor.py`), 숙임 시 자동 3D 스캔 기본화, 음성 `"이러나"` 보강

## 1. 목표 및 수정 범위 (Ponytail `full` — 최소 변경, 추가 패키지 설치 금지)
제어 PC 터미널 입력 없이 **K1 조종기(RadioMaster Pocket)만으로 `Velocity(직립)` 진입 → 지정 스위치 ON → 온보드 감독 모듈이 `ai_sapiens_sim2real` 중지 후 `< 60 ms` 무충격으로 `real_k1_bow --auto-desk` 인계 → 자동 테이블 숙임 및 자동 1회 3D 스캔 → 제어 PC 오프라인 음성 `"파란색"`/`"빨간색"`/`"일어나"` 실행 → 스위치 OFF 직립 유지 / `CH7=1000(Damping)` 종료 시 `sim2real` 자동 복구** 전 주기를 구현하고, 실물 접속 없이 로컬 모의 ROS + MuJoCo `v1` RL로 전 주기 검증을 통과한다.

### 수정 허용 파일 (이 5개만 생성/수정)
1. **신규 생성**: `/home/snake/k1_vla_ws/src/k1_bow_supervisor.py` (**350줄 이하 엄수**, top-level은 표준 라이브러리 + `numpy` + `real_k1_bow`/`desk_gaze`/`desk_push`만 import; `mujoco`, `PIL`, `cv2`, `torch`, `rclpy` top-level import 금지)
2. **수정**: `/home/snake/k1_vla_ws/src/real_k1_bow.py` (**500줄 이하 엄수**, 현재 483줄 → 아래 2.2 최소 변경만 반영)
3. **수정**: `/home/snake/k1_vla_ws/src/k1_voice_cmd.py` (**350줄 이하 엄수**, 현재 350줄 → `STOP_WORDS`에 `"이러나"` 추가 및 `parser_check` 테스트 추가)
4. **문서 갱신**: `/home/snake/k1_vla_ws/docs/stage2_standing_bow_real_design.md` (9장 `Stage 3-E: 조종기 트리거 온보드 감독 모듈 (k1_bow_supervisor.py)` 추가 및 8장 자동 스캔·`"이러나"` 반영)
5. **배포 번들 재생성**: `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` (**6개 파일**: `k1_bow_exec/{real_k1_bow.py, desk_gaze.py, desk_push.py, k1_bow_supervisor.py, policy_weights.npz, sim2real_bow.yaml}`)

### 절대 미수정 파일 (9개 Python 파일 SHA-256 불변 검증 필수)
- `src/bow_rl.py`: `af894278625eb6cc3cd06573f78cc18b3b020a9d6235a9edfca9bf21c83ac9e9`
- `src/desk_gaze.py`: `17c89a5374bacf1950181470d8bd45e047892a1c75d3aba3826576719c863772`
- `src/desk_push.py`: `1a996adfde8e86e48fe5acdbe778eb1dbb21f020f13fc06bcae091b6527c3e46`
- `src/eval_isaac.py`: `89431298cf4387fa76d70bb9b1624e6e7993b9e8e7a323d48acc68416deab8ae`
- `src/eval_mujoco.py`: `3a5216c9d5e0c74fd191c136c79eefe10d80b436df1895b2620de28490ea931a`
- `src/gen_demos.py`: `3eca599db02ac395404f224d4661fa74e10bd9405792a8dc0562e69ef81e77ca`
- `src/k1_isaac_env.py`: `f9daa5f1c9b11fa1a633e644353a00bddf4b83da3dafac70dd6bca4941dbdce0`
- `src/k1_vla_env.py`: `9ab9eed61e8f79035547287446b15ddf51f7c8a9bad68dc4fd986c98dbfeef3a`
- `src/real_k1_dryrun.py`: `677cb33e6e46e01f3478943be75ed6a6cd5b3b7ef1610a622658b371bc8adbe1`

### 절대 제약
- `pip install` 금지, Git 쓰기(`git add/commit/push/checkout/reset`) 금지, GPU 사용(`CUDA_VISIBLE_DEVICES=""` 전용), Isaac Sim, Docker, 실물 로봇(`ssh k1`) 접속 절대 금지.
- 모든 상수에 한글 출처·근거 주석 필수, 모든 로그·CLI 도움말·문서 한글 작성.

---

## 2. 오케스트레이터 확정 설계 명세

### 2.1 `src/k1_voice_cmd.py` 1줄 보강 (**350줄 이하 유지**)
- `STOP_WORDS`에 `"이러나"` 추가: `("일어나", "이러나", "직립", "그만", "멈춰", "스톱", "중지", "정지")` (실음성 테스트에서 `"일어나"`가 `"이러나"`로 받아쓰인 사례 반영).
- `parser_check()`에 `"이러나": "stand"` 추가.

### 2.2 `src/real_k1_bow.py` 최소 확장 (**500줄 이하 엄수**)
1. **상체 숙임 시 자동 1회 3D 스캔 기본화**:
   - `run()`에서 `session = P.PushSession(kin, say, (args.push or "all") if real else None) if machine.desk else None`으로 변경한다 (`--auto-desk` 실기 모드에서 `HOLD_DESK` 수렴 `1.0 s` 후 팔 움직임 없이 자동으로 1회 3D 스캔 및 `push_scan_*.png` 저장 실행; `--push red|blue` 지정 시 기존처럼 즉시 해당 색 밀기).
   - `apply_input("auto", ...)` 재탐색 시 `if session and session.auto is None: session.auto = "all"`로 재고정 뒤에도 자동 1회 스캔을 다시 수행한다.
2. **`Velocity` (`CH7=2000`) 초고속 무충격 인계 지원 (오케스트레이터 MuJoCo 0~150 ms 인계 검증 완료)**:
   - 확정 상수:
     - `CH7_WORK = 2000` (`[us] radiomaster_pocket.yaml CH7=2000 Velocity/Mimic 영역`)
     - `START_Q_VEL = 0.55` (`[rad] walk_natural/params/sim2real.yaml 무릎 기본 0.63 vs ready 0.36 차 0.27 rad + 균형 여유, MuJoCo 0~150 ms 인계 실측 |q-ready|max=0.39 rad`)
     - `FAST_WATCH_S, FAST_PUB_WAIT_S = 0.01, 0.5` (`[s] Velocity 인계 시 명령 발행자 0 확인 10 ms×3회=30 ms, 최대 대기 0.5 s — 자립 낙상 한계 200 ms 이내`)
   - `Sensors.on_rc(m)`: `ch = {int(c.rc_channel): int(c.rc_us) for c in m.channels if c.valid}`를 `rc.ch`에 함께 저장한다(`ch7 = ch.get(7)`).
   - `runtime_fails(io, kin, auto_desk=False, from_velocity=False)`:
     - `from_velocity=True`일 때:
       - `io.pubs() == 0`이 연속 `PRECHECK_N(3)`회(`FAST_WATCH_S=0.01 s` 간격) 확인될 때까지 최대 `FAST_PUB_WAIT_S(0.5 s)` 대기 후 실패 시 `[3]` 반환 (기존 `WATCH_S=0.5 s×2 = 1.0 s` 대기하면 자립 로봇이 넘어짐!).
       - `CH7`은 `CH7_READY(1500±50)` 또는 `CH7_WORK(2000±50)` 허용(`CH7_DAMPING=1000`은 여전히 즉시 거부!).
       - 관절 허용 편차는 `START_Q_VEL(0.55 rad)` 적용.
     - `from_velocity=False`(기본값)는 기존 Stage 3-A/B/C 인터락 100% 불변.
   - `run(args, kin, ctrl, make_io, on_tick=None, keep_io=False)`:
     - `on_tick(s, machine, session, now)` 선택 콜백을 매 루프 틱(`s.voice` 처리 직후)에 호출한다(감독 모듈이 트리거 스위치 OFF→`stand`, `HOLD_STAND` 중 재ON→`auto` 처리).
     - `keep_io=True`일 때는 `finally:`에서 `io.close()`를 호출하지 않고(발행자만 해제, `io.drop_publisher()`가 있으면 호출) 감독 모듈이 예열된 `RosIO` 구독·카메라 프로세스를 재사용해 `STANDBY`로 복귀하게 한다!
     - `RosIO.make_publisher`에서 생성한 발행자를 `self._pub`에 저장하고 `drop_publisher()`로 `node.destroy_publisher(self._pub)`(예외 무시)를 제공해 `STANDBY` 복귀 시 `CMD_TOPIC` 발행자 수를 정확히 `0`으로 되돌린다.
   - `parse_args()`: `--from-velocity` (`action="store_true"`, `"Velocity(CH7=2000) 직립 인계 모드: 30 ms 빠른 발행자 확인 + 0.55 rad 관절 허용"`) 추가.
   - `pack()`: 6개 파일(`real_k1_bow.py`, `desk_gaze.py`, `desk_push.py`, `k1_bow_supervisor.py`, `policy_weights.npz`, `sim2real_bow.yaml`) 포함, `self_check` 점검 6·8 번들 파일 목록 및 `import k1_bow_supervisor` 무의존성 검증 갱신.

### 2.3 `src/k1_bow_supervisor.py` (**350줄 이하 엄수**)
1. **역할**: Jetson `ai_sapiens` 컨테이너 안에서 상시 실행되어 `Kin`, `Controller`, `RosIO`(+ `/ai_sapiens/mode_status` 구독), `desk_gaze --ros-worker`를 미리 예열해 둔 채 `STANDBY`(발행자 `0`)로 대기하다가, 조종기 트리거 스위치로 `ai_sapiens_sim2real` ↔ `real_k1_bow`를 무충격(`~30~60 ms`) 인계한다.
2. **확정 상수 (공식 `radiomaster_pocket.yaml` · `ai_sapiens_sim2real` 근거)**:
   - `MODE_TOPIC = "/ai_sapiens/mode_status"` (`ai_sapiens_interfaces/msg/ModeStatus`, `ai_sapiens_sim2real/README.md`)
   - `SIM2REAL_SVC = "/run/service/ai_sapiens_sim2real"` (`s6-svc`)
   - `DEFAULT_TRIGGER_CH, DEFAULT_TRIGGER_US, TRIGGER_TOL = 6, 1500, 50` (`radiomaster_pocket.yaml`: `CH6(SB)=1500` 빈 중립 단, `switch_match_tolerance: 50`; CLI `--trigger-ch`, `--trigger-us`로 `CH8=2000` 등 임의 스위치 변경 가능)
   - `STICK_CHS, STICK_CENTER, STICK_TOL = (1, 3, 4), 1500, 80` (`radiomaster_pocket.yaml`: `CH1=angular_z, CH3=linear_x, CH4=linear_y`, 중립 `1500±80 us`)
   - `DEBOUNCE_S, MODE_FRESH_S, MAX_START_QD = 0.2, 0.5, 1.5` (`[s, s, rad/s]` 스위치 채터링 방지, 모드 신선도, 정지 직립 관절속도 상한)
   - `S6_STOP_CMD = ["/command/s6-svc", "-wD", "-T", "2000", "-d", SIM2REAL_SVC]`
   - `S6_START_CMD = ["/command/s6-svc", "-u", SIM2REAL_SVC]`
3. **진입 안전 게이트 (`entry_fails`) — `s6-svc -d` 호출 전 모두 통과 필수**:
   - **상승 에지 필수**: 시작 시 스위치가 이미 ON이면 `armed_edge=False`로 차단(한 번 OFF가 관측되어야 무장).
   - ON 상태가 `DEBOUNCE_S(0.2 s)` 지속 시 아래 모두 검사:
     1) `mode_status` 수신 `<= MODE_FRESH_S(0.5 s)` 및 `active_mode == "Velocity"` (`--allow-ready` 지정 시 `"ReadyPose"`도 허용),
     2) `joint_states`, `IMU`, `RC` 수신 `<= FRESH_S(0.1 s)`, D436 깊이 수신 `<= D.FRESH_DEPTH_S(0.5 s)`,
     3) `rc.valid`, `not rc.estop`, `rc.released`, `rc.link`, `CH7 == 2000±50` (`--allow-ready` 시 `1500±50`도 허용, `CH7=1000` 절대 거부),
     4) 보행 스틱 중립: `CH1, CH3, CH4` 모두 `1500±80 us` 이내 (미존재 채널은 거부),
     5) 로봇 직립·정지: `|bow| <= 15°`, `|side| <= 0.20`, `max |qd| <= 1.5 rad/s`, `max |q - ready| <= 0.55 rad`.
   - 하나라도 실패하면 한글 사유(`[감독][거부] ...`) 출력 후 `STANDBY` 유지(스위치 OFF→ON 재시도 필요).
4. **실행 모드 및 상태 전이**:
   - `--mode dry-run`(기본값): 게이트 통과 시 `s6-svc` 호출 `0`, 명령 발행 `0`으로 `[드라이런][감독] 진입 조건 통과: 실기였다면 sim2real 중지 → real_k1_bow --auto-desk 인계`만 출력(실물 K1에서 조종기 스위치 테스트용!).
   - `--mode real --confirm-sling-estop`:
     - 시작 시 `K1_BOW_REAL_ARM == I_CONFIRM_SLING_AND_ESTOP_READY` 확인.
     - 게이트 통과 시 `real_k1_bow.arm_interlock()` 생성 → `stop_sim2real()` 실행 → 예열된 `io`로 `real_k1_bow.run(bow_args, kin, ctrl, lambda: io, on_tick=..., keep_io=True)` 즉시 실행!
     - `on_tick` 동작:
       - `CH7 != 1000` 상태에서 트리거 스위치 **ON → OFF**(`DEBOUNCE_S` 0.2 s) 감지 시 `R.apply_input("stand", machine, bow_args.hold_s, session)` 호출(밀기 중이면 안전 회수 후 `0° HOLD_STAND` 직립 유지!) 및 안내 출력.
       - `HOLD_STAND` 상태에서 트리거 스위치 **OFF → ON**(`0.2 s`) 재감지 시 `R.apply_input("auto", machine, bow_args.hold_s, session)` 호출(테이블 재탐색 + 자동 1회 3D 스캔!).
     - `real_k1_bow.run()` 종료 후(예: `SC(CH7)=1000 Damping` 또는 비상 래치):
       - `io.drop_publisher()`로 명령 발행자 완전 제거 확인.
       - `CH7 == 1000±50` 확인 시(또는 `CH7=1000`이 될 때까지 대기? → 아니, 종료 직후 `CH7==1000±50`이면 즉시 `start_sim2real()` 호출해 `Damping` 대기로 안전 복구; 다른 사유로 종료된 경우 `CH7=1000`이 된 뒤 복구하거나 `sim2real`이 `Damping`에서 시작함을 명시하고 `start_sim2real()`은 **`CH7 == 1000±50`일 때만 자동 호출**해 의도치 않은 재기동 방지!).
       - `armed_edge = False`로 초기화하고 `STANDBY` 복귀.
   - `CLI`: `--mode {dry-run, real}`, `--confirm-sling-estop`, `--trigger-ch` (기본 `6`), `--trigger-us` (기본 `1500`), `--trigger-tol` (기본 `50`), `--allow-ready`, `--max-bow-deg`, `--weights`, `--log-dir`, `--urdf`, `--k1-config`, `--safety-config`, `--self-check`.

---

## 3. 완료 증거 (모두 `CUDA_VISIBLE_DEVICES=""` CPU 전용 통과 필수)
1. **줄 수 및 미수정 9파일 SHA-256 검증**:
   - `wc -l src/k1_bow_supervisor.py` ≤ 350줄, `src/real_k1_bow.py` ≤ 500줄, `src/k1_voice_cmd.py` ≤ 350줄, 전체 `src/*.py` ≤ 500줄.
   - 미수정 9개 Python 파일 `sha256sum` 100% 불변.
2. **세 Python 환경 컴파일 통과**:
   - `.venv/bin/python`, `~/isaac/env_isaaclab/bin/python`, `/usr/bin/python3` 모두 `py_compile` 통과(`src/k1_bow_supervisor.py`, `src/real_k1_bow.py`, `src/k1_voice_cmd.py`).
3. **`CUDA_VISIBLE_DEVICES="" .venv/bin/python src/k1_bow_supervisor.py --self-check` 통과**:
   - **점검 1 (진입 게이트 거부 8종)**: 시작 시 스위치 이미 ON(상승 에지 없음), `active_mode="ReadyPose"`(`--allow-ready` 없음), 보행 스틱 이탈(`CH3=1800`), `CH7=1000 Damping`, 기울기 `20°`, 높은 관절 속도 `2.0 rad/s`, D436 깊이 두절, 디바운스 미달(`0.1 s`) → 모두 거부, `stop_sim2real` 호출 `0`, 명령 발행 `0`.
   - **점검 2 (드라이런 모드)**: 정상 `Velocity` + `CH6=1500` 상승 에지에서 `stop_sim2real` 호출 `0`, 명령 발행 `0`, 드라이런 로그 출력 확인.
   - **점검 3 (MuJoCo + `v1` RL + 모의 `ModeStatus`/`RcStatus`/`s6-svc` 전 주기 E2E)**:
     - K1을 **`walk_natural` `Velocity` 직립 자세(`knee=0.63`, `|q - ready| ≈ 0.38 rad`)** 로 초기화, `active_mode="Velocity"`, `CH7=2000`, `CH6=1000`에서 `STANDBY` 시작.
     - `CH6 → 1500` 트리거 ON → `stop_sim2real` 1회 호출 + `< 60 ms` 인계(낙상 0) → `DESK_SEARCH → HOLD_DESK` → **별도 `scan` 입력 없이 자동 1회 3D 스캔(`push_scan_*.png` 생성) 확인!**
     - `/k1_bow/voice_cmd` `"push blue"` 주입 → 왼팔 L3 고속 밀기로 파란 큐브 초록 구역 안착(`env.in_goal("blue") == True`, 낙상·충돌·타색 0)!
     - 트리거 OFF(`CH6 → 1000`) → `BOW_UP → HOLD_STAND(0°)` 직립 복귀 및 RL 균형 유지 확인!
     - 트리거 재ON(`CH6 → 1500`) → `HOLD_STAND → DESK_SEARCH → HOLD_DESK` 재숙임 + 자동 3D 스캔 재실행 확인!
     - `CH7 → 1000 (Damping)` → Damping 10회 발행 + 명령 발행자 `0` 해제 + `start_sim2real` 1회 자동 복구 + `STANDBY` 복귀 확인!
   - **점검 4 (`CH8=2000` 대체 스위치 확인)**: `--trigger-ch 8 --trigger-us 2000` 설정으로도 트리거 인식이 동일 동작함을 검증.
4. **기존 회귀 점검 및 6파일 번들 재생성·격리 검증**:
   - `.venv/bin/python src/real_k1_bow.py --pack /home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` 로 **6파일 번들** 재생성.
   - `CUDA_VISIBLE_DEVICES="" .venv/bin/python src/k1_voice_cmd.py --self-check` 통과(`"이러나"` 포함 20건).
   - `CUDA_VISIBLE_DEVICES="" .venv/bin/python src/real_k1_bow.py --self-check` 점검 1~9 + **6파일 번들 격리 점검** 통과.
   - `CUDA_VISIBLE_DEVICES="" ~/isaac/env_isaaclab/bin/python src/real_k1_bow.py --self-check` (5·7·9 제외) 통과.
   - `docs/stage2_standing_bow_real_design.md` 9장 갱신 확인.

Placement: this machine (local), the user named it.
