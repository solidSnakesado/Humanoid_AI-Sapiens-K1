# 작업 명세서: Stage 3-D 제어 PC 100% 오프라인 한국어 음성 명령 (`k1_voice_cmd.py`) 및 `real_k1_bow.py` ROS 2 토픽 연동

## 1. 목표 및 수정 범위 (Ponytail `full` — 추가 패키지 설치 금지, 최소 변경)
제어 PC 마이크(`pw-record` / `arecord`)와 이미 설치된 `.venv`의 `transformers` + 로컬 캐시 완료된 `openai/whisper-small`(외부 API·API 키·인터넷 불필요, CPU 추론 ~`400 ms`)으로 한국어 음성(`"파란색"`, `"빨간색"`, `"스캔"`, `"일어나"`)을 인식하고, `/usr/bin/python3`(ROS 2 Jazzy) 자식 프로세스를 통해 `/k1_bow/voice_cmd`(`std_msgs/msg/String`)로 발행한다. K1 온보드 실행기 `real_k1_bow.py`는 이 토픽을 구독해 기존 터미널 입력(`push blue`, `push red`, `scan`, `stand`)과 동일한 안전 경로로 실행한다.

### 수정 허용 파일 (이 4개만 생성/수정)
1. **신규 생성**: `/home/snake/k1_vla_ws/src/k1_voice_cmd.py` (**350줄 이하 엄수**, 추가 `pip install` 절대 금지 — 표준 라이브러리 + `numpy` + `torch`/`transformers`(`.venv`에 이미 설치됨), `--ros-pub` 자식 모드는 `/usr/bin/python3`에서 `rclpy` + `std_msgs.msg.String`만 import)
2. **수정**: `/home/snake/k1_vla_ws/src/real_k1_bow.py` (**500줄 이하 엄수**, 현재 467줄 → `/k1_bow/voice_cmd` 구독 및 안전 소비 로직만 최소 추가, Jetson 5파일 번들 `mujoco`/`PIL`/`cv2`/`torch` 무의존성 유지)
3. **문서 갱신**: `/home/snake/k1_vla_ws/docs/stage2_standing_bow_real_design.md` (8장 `Stage 3-D: 제어 PC 100% 오프라인 한국어 음성 명령 (k1_voice_cmd.py)` 추가)
4. **배포 번들 재생성**: `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` (`k1_bow_exec/{real_k1_bow.py, desk_gaze.py, desk_push.py, policy_weights.npz, sim2real_bow.yaml}` 5파일)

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

### 2.1 `src/k1_voice_cmd.py` (**350줄 이하**)
1. **확정 상수 및 프로토콜**:
   - `VOICE_TOPIC = "/k1_bow/voice_cmd"` (`std_msgs/msg/String`, `RELIABLE`, `depth=10`)
   - `ZENOH_PORT = 7447` (`k1_intel_realsense_d436.md` 4장)
   - `MODEL_ID = "openai/whisper-small"` (로컬 캐시 완료, 241.7M 파라미터, 개발 PC CPU 실측 `~400 ms`)
   - `SAMPLE_RATE = 16000` (`WhisperProcessor` 고정 입력 샘플레이트), `CHUNK_MS = 50` (`800`샘플)
   - `CALIB_S = 0.6`, `SILENCE_END_S = 0.45`, `MIN_UTTER_S = 0.25`, `MAX_UTTER_S = 3.2`, `RMS_FLOOR_MIN = 0.015`, `RMS_MULT = 2.8`, `COOLDOWN_S = 3.0` (모두 한글 근거 주석 명시)
   - `PROMPT_KO = "파란색, 빨간색, 스캔, 일어나"` (Whisper 디코더 한국어 키워드 유도 프롬프트)
2. **한국어 키워드 파서 (`parse_voice_command(text)`)**:
   - 공백·문장부호 정리 후 다음 우선순위로 판정한다:
     1) **안전 정지/직립 최우선**: `("일어나", "직립", "그만", "멈춰", "스톱", "중지", "정지")` 중 하나라도 포함되면 색상과 무관하게 즉시 `"stand"` 반환.
     2) **색상 충돌 차단**: `blue` 키워드(`"파란"`, `"파랑"`, `"블루"`, `"퍼런"`)와 `red` 키워드(`"빨간"`, `"빨강"`, `"레드"`, `"붉은"`)가 **같은 발화에 동시에 포함되면** 모호하므로 `None` 반환 (`ambiguous` 사유 로그 출력).
     3) `blue` 키워드 포함 → `"push blue"`.
     4) `red` 키워드 포함 → `"push red"`.
     5) `scan` 키워드(`"스캔"`, `"확인"`, `"검색"`, `"봐봐"`) 포함 → `"scan"`.
     6) 그 외(일상어·무음 환각 `"그리고"` 등) → `None`.
3. **중복 방지 쿨다운 (`CooldownFilter`)**:
   - `"stand"`는 안전 우선이므로 쿨다운 `0.0 s`(항상 즉시 통과).
   - 그 외 동일 명령(`"push blue"`, `"push red"`, `"scan"`)은 직전 발행 후 `COOLDOWN_S(3.0 s)` 이내 재발행을 차단한다.
4. **오디오 입력 (`pw-record` 우선, `arecord` 폴백) + 순수 NumPy 에너지 VAD**:
   - `pw-record --format=s16 --rate=16000 --channels=1 -` 우선 실행, 명령 미존재 시 `arecord -q -f S16_LE -r 16000 -c 1 -t raw -` 폴백.
   - 시작 후 `CALIB_S(0.6 s)` 동안 주변 소음 RMS 중앙값을 측정해 임계값 `thr = max(noise_floor * RMS_MULT, RMS_FLOOR_MIN)`(단 `--threshold` 지정 시 그 값) 결정.
   - 캘리브레이션 중 최대 RMS `< 1e-6`이면 한글 경고 출력: `"[경고] 마이크 입력이 무음(0.0000)입니다. PC 마이크 음소거 해제를 확인하세요: wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0"`.
   - 발화 조각은 `np.float32 / 32768.0`으로 변환해 `WhisperProcessor(..., sampling_rate=16000, return_tensors="pt", return_attention_mask=True)` + `model.generate(input_features, attention_mask=attention_mask, language="ko", task="transcribe", prompt_ids=prompt_ids, max_new_tokens=16)`으로 추론한다(`local_files_only=True` 우선 로드, 캐시 누락 시에만 일반 로드).
5. **ROS 2 발행 자식 프로세스 (`--ros-pub` 모드)**:
   - 본 스크립트 자체가 `--ros-pub [--robot-ip IP] [--topic /k1_bow/voice_cmd]` 인자를 받으면 `rclpy` + `std_msgs.msg.String` 퍼블리셔로 동작하며, `stdin`에서 줄 단위 명령(`push blue`, `push red`, `scan`, `stand`)을 읽어 즉시 발행한다(`stdin` EOF 시 정상 종료).
   - 부모(`.venv` Python 3.11)는 `--dry-run`이 아닐 때 `bash -lc "source /opt/ros/jazzy/setup.bash && exec /usr/bin/python3 <이 파일> --ros-pub ..."`로 자식을 띄운다.
   - `--robot-ip` 지정 시 `RMW_IMPLEMENTATION=rmw_zenoh_cpp` 및 `ZENOH_CONFIG_OVERRIDE='mode="client";connect/endpoints=["tcp/<IP>:7447"]'` 설정(`real_k1_dryrun.py`와 동일). `--local-ros` 지정 시 로컬 ROS 2 도메인(현재 환경 그대로)으로 발행.
   - **CLI 인터페이스**:
     - `--dry-run` (마이크·음성 인식·명령 파싱만 확인, ROS 2 발행 안 함)
     - `--local-ros` (로컬 ROS 2 토픽 발행)
     - `--robot-ip <IP>` (실물 K1 Zenoh 라우터로 토픽 발행)
     - `--wav <파일.wav>` (16 kHz PCM WAV 파일 1회 오프라인 추론·파싱·선택 발행 후 종료)
     - `--device {cpu,auto,cuda}` (기본 `cpu`), `--threshold <float>`, `--model <id>` (기본 `openai/whisper-small`), `--self-check`

### 2.2 `src/real_k1_bow.py` 연동 (**500줄 이하 엄수**)
1. **상수 및 구독**:
   - `VOICE_TOPIC = "/k1_bow/voice_cmd"`, `VOICE_FRESH_S = 1.5`, `VOICE_CMDS = frozenset(("scan", "push red", "push blue", "red", "blue", "0", "stand", "auto"))`.
   - `Sensors`에 `self.voice = None`과 `on_voice(self, m)` 추가(`text = m.data.strip()`, `text in VOICE_CMDS`일 때만 `(self.clock(), text)` 저장).
   - `RosIO.__init__`에 `from std_msgs.msg import String` 및 `self.node.create_subscription(String, VOICE_TOPIC, self.sensors.on_voice, 10)` 추가(읽기 전용 구독이므로 `GuardedNode` 발행 차단 정책 100% 유지).
2. **명령 적용 및 안전 필터**:
   - 기존 `poll_bow_input`의 명령 실행 부분을 공통 함수 `apply_input(line, machine, hold_s, session)`으로 분리해 터미널 입력과 ROS 음성 입력이 **100% 동일한 경로**를 타게 한다.
   - 매 제어 루프 틱에서 `s.voice`를 확인·즉시 소비(`s.voice = None`):
     - `now - stamp > VOICE_FRESH_S`이면 폐기.
     - `not real`(드라이런)이면 모터 명령 없이 `f"[드라이런][음성 수신] {cmd}"`만 로그 출력.
     - `real`이면서 `machine.phase in ("HOLD_STAND", "HOLD_DESK")`이면 `f"[음성] 명령 수신: {cmd}"` 출력 후 `apply_input(cmd, machine, args.hold_s, session)` 호출.
     - `real`이면서 `HANDOVER`/`DESK_SEARCH`/`BOW_DOWN`/`BOW_UP` 중이면 `f"[음성] 무시({machine.phase}): {cmd}"` 출력 후 폐기(지연 발화 방지).
   - `FakeIO`에 외부에서 음성 메시지를 주입할 수 있게 `self.sensors.on_voice(NS(data=...))`가 그대로 동작하도록 유지한다.
   - 번들(`real_k1_bow_exec.tar.gz`)은 기존 5파일 그대로(`k1_voice_cmd.py`는 제어 PC 전용이므로 Jetson 번들에 넣지 않는다!).

---

## 3. 완료 증거 (모두 `CUDA_VISIBLE_DEVICES=""` CPU 전용 통과 필수)
1. **줄 수 및 미수정 9파일 SHA-256 검증**:
   - `wc -l /home/snake/k1_vla_ws/src/k1_voice_cmd.py` ≤ 350줄, `src/real_k1_bow.py` ≤ 500줄, 전체 `src/*.py` ≤ 500줄.
   - 미수정 9개 Python 파일(`bow_rl.py`, `desk_gaze.py`, `desk_push.py`, `eval_isaac.py`, `eval_mujoco.py`, `gen_demos.py`, `k1_isaac_env.py`, `k1_vla_env.py`, `real_k1_dryrun.py`) `sha256sum` 100% 불변.
2. **두 venv + 시스템 `/usr/bin/python3` 컴파일 통과**:
   - `.venv/bin/python -m py_compile src/k1_voice_cmd.py src/real_k1_bow.py`
   - `~/isaac/env_isaaclab/bin/python -m py_compile src/k1_voice_cmd.py src/real_k1_bow.py`
   - `/usr/bin/python3 -m py_compile src/k1_voice_cmd.py src/real_k1_bow.py`
3. **`CUDA_VISIBLE_DEVICES="" .venv/bin/python src/k1_voice_cmd.py --self-check` 통과**:
   - ① 한국어 키워드 파서 15개 이상 테스트(정상 `"파란색"`, `"빨간색"`, `"파란 큐브 밀어"`, `"스캔해"`, `"일어나"`, 안전 최우선 `"파란색 멈춰"`→`"stand"`, 색상 충돌 `"빨간색 파란색"`→`None`, 잡담/환각 `"그리고"`/`"안녕하세요"`→`None`).
   - ② 에너지 VAD 분할 테스트(합성 무음→발화→무음 1조각 검출, 순수 무음 0조각) + 쿨다운 테스트(`push blue` 3초 차단, `stand` 즉시 통과).
   - ③ 로컬 캐시 `openai/whisper-small` 오프라인(`local_files_only=True`) 로드 + CPU 추론 `< 2000 ms` + attention_mask 경고 없음 확인 + `--wav` 임시 WAV 추론 경로 확인.
   - ④ 격리 ROS 2(`ROS_DOMAIN_ID=77`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` 또는 로컬 기본 RMW)에서 `--ros-pub`(`/usr/bin/python3`) → 별도 `/usr/bin/python3` 구독자로 `"push blue"`, `"push red"`, `"scan"`, `"stand"` 4건 실제 송수신 확인.
   - ⑤ **MuJoCo + `v1` RL + `real_k1_bow` E2E 음성 폐루프 검증**:
     - `HANDOVER` 중 주입된 `"push blue"`는 무시됨 확인.
     - `HOLD_DESK` 수렴 후 `io.sensors.on_voice(NS(data="push blue"))` 주입 → 왼팔 `L3` 고속 밀기로 파란 큐브 초록 구역 안착(`env.in_goal("blue") == True`, 낙상·충돌·타색 0) 확인!
     - 밀기 도중 `io.sensors.on_voice(NS(data="stand"))` 주입 → 팔 안전 회수 후 `HOLD_STAND(0°)` 직립 복귀 확인!
     - 드라이런 모드에서 `on_voice(NS(data="push red"))` 주입 시 명령 발행 `0` 확인!
4. **기존 회귀 점검 및 번들 갱신**:
   - `.venv/bin/python src/real_k1_bow.py --pack /home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` 재생성.
   - `CUDA_VISIBLE_DEVICES="" .venv/bin/python src/real_k1_bow.py --self-check` 점검 1~9 + 5파일 번들 격리 점검 모두 통과.
   - `CUDA_VISIBLE_DEVICES="" ~/isaac/env_isaaclab/bin/python src/real_k1_bow.py --self-check` (5·7·9 제외) 통과.
   - `docs/stage2_standing_bow_real_design.md` 8장 갱신 확인.

Placement: this machine (local), the user named it.
