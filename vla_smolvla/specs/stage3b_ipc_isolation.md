# 후속 작업 명세서: Stage 3-B 실시간 격리 패치 (`desk_gaze.py --ros-worker` 별도 프로세스 분리)

## 1. 실물 Jetson 드라이런 진단 결과 및 원인 (오케스트레이터 확정)
방금 실물 K1(`ai_sapiens` 컨테이너) 8초 읽기 전용 드라이런에서 D436 수신 자체는 `8초 동안 깊이 247회(30.9 Hz) + camera_info 정상 수신`으로 확인됐으나, 같은 Python 프로세스의 `SingleThreadedExecutor`가 30 Hz `sensor_msgs/Image`(`814 KB`) + `CompressedImage` 역직렬화 중 GIL을 점유하면서:
- 카메라 미수신 시: `8초 = 727틱 (~91 Hz), 루프최대 = 41.6 ms`
- 같은 프로세스 내 카메라 구독 시: **`8초 = 255틱 (31.9 Hz), 루프최대 = 167.1 ms`** (50 Hz RL 제어 주기 훼손 및 200 ms Damping 임계 근접)

## 2. 확정 해결 아키텍처 (프로세스 격리: `real_k1_bow.py` 100 Hz 제어 ↔ `desk_gaze.py --ros-worker` 별도 OS 프로세스)

### 핵심 설계
1. **제어 프로세스 (`src/real_k1_bow.py`, 500줄 이하 엄수)**:
   - `RosIO`는 **카메라 토픽(`Image`, `CameraInfo`, `CompressedImage`)을 절대 직접 구독하지 않는다** (`JointState`, `Imu`, `RcStatus` 3개만 구독하여 검증된 91~100 Hz·루프최대 ~40 ms 복원).
   - `args.auto_desk`일 때만 `RosIO`가 자식 프로세스 `subprocess.Popen([sys.executable, "-u", str(Path(D.__file__).resolve()), "--ros-worker", "--urdf", str(urdf_path), "--k1-config", str(cfg_path), "--safety-config", str(safety_path), "--log-dir", str(args.log_dir), "--max-bow-deg", str(args.max_bow_deg)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)` 를 띄운다 (`rclpy.init()` 전에 띄우거나 `subprocess.Popen` exec로 완전히 독립된 `rclpy` 컨텍스트·GIL·CPU 코어 사용; `os.fork` 단독 사용 금지).
   - 부모-자식 파이프는 **양방향 비차단(`os.set_blocking(fd, False)`) 줄 단위 JSON (`< 400 bytes < PIPE_BUF`)** 으로 통신해 100 Hz 제어 루프가 단 1 µs도 블로킹되지 않게 한다:
     - **부모 → 자식 (`stdin`, 최대 20 Hz = `LOOK_S` 간격 또는 저장 요청 시)**:
       `{"q": [...23 floats...], "grav": [gx, gy, gz], "x_edge": float, "save": "locked" | "dryrun" | null}\n` (`BlockingIOError`/`BrokenPipeError` 무시).
     - **자식 → 부모 (`stdout`, 첫 깊이 수신 즉시 1회 + 이후 최대 10~15 Hz = `0.08 s` 간격)**:
       `{"seq": n_depth, "intr": intr_source, "det": null | {"z_m": ..., "x_near_m": ..., "x_front_m": ..., "x_far_m": ..., "x_aim_m": ..., "bow_goal_rad": ..., "n_inliers": ...}, "saved": png_path_or_null}\n` (`mask` 배열은 파이프로 보내지 않고 자식 프로세스 안에서 직접 `save_view`로 저장하므로 디스크 I/O·PNG 압축도 100 Hz 제어 프로세스 밖에서 수행됨!).
   - 부모는 매 틱 비차단 `os.read`로 자식 `stdout` 줄들을 비워 최신 `seq`가 오면 `(io.now(), det)` 시각(부모 `monotonic` 시계 기준)과 `n_depth`, `intr_source`, `saved`를 갱신한다.
   - `RosIO.__init__` 대기 및 `runtime_fails` 인터락 `[7]`: 자식으로부터 `seq >= 1` 수신 시각(`depth_stamp`)이 최근 `FRESH_DEPTH_S(0.5 s)` 이내인지로 기존과 동일하게 검사한다 (`real` 모드는 미수신 시 발행자 생성 전 거부, `dry-run`은 최대 2초 추가 대기 후 없어도 계속 진행).
   - `dry-run` 종료 시: `n_depth > 0`이면 자식에게 `{"q": ..., "grav": ..., "x_edge": ..., "save": "dryrun"}\n`을 보내고 최대 `0.3 s` 동안 `saved` 응답을 기다려 `[드라이런] 깊이 수신 N회, 내부 파라미터 ..., z_desk=..., 저장 ...` 요약을 출력한다.
   - `RosIO.close()`: 자식 프로세스 `stdin` 닫기 → `terminate()` → `wait(timeout=1.5)` → 미종료 시 `kill()` 보장(좀비·고아 프로세스 0).

2. **카메라 인식 워커 프로세스 (`src/desk_gaze.py`, 330줄 이하, 여전히 전체 `src/*.py` 500줄 이하 엄수)**:
   - 기존 top-level 순수 `stdlib + numpy` 원칙 유지 (`rclpy`와 `Kin` 로딩은 `--ros-worker` 실행 함수 내부에서만 지연 import!).
   - `--ros-worker` 모드:
     - 발행자 생성을 차단한 읽기 전용 `rclpy` 노드(`k1_desk_gaze`)로 `DEPTH_TOPIC`, `DEPTH_INFO_TOPIC`, `COLOR_TOPIC`만 `BEST_EFFORT`(depth 1) 구독.
     - `on_depth` 콜백 부하 최소화: `n_depth += 1`은 매 프레임 세되, `decode_depth_mm` + `detect_desk`는 이전 처리 시각으로부터 **`0.08 s`(약 12.5 Hz)** 이상 지났거나 첫 프레임일 때, 또는 `save` 요청이 대기 중일 때만 실행한다! 첫 유효 깊이 프레임이 도착하면 아직 `stdin` 자세가 없어도 즉시 `{"seq": n_depth, "intr": intr_source, "det": null, "saved": null}\n`을 출력해 부모의 초기 수신 대기를 통과시킨다.
     - 비차단 `stdin`에서 가장 최신 `(q, grav, x_edge)`를 유지하고 `save` 요청(`"locked"` → `desk_locked_<ts>.png`+`.jpg`, `"dryrun"` → `desk_dryrun_depth.png`+`desk_dryrun_rgb.jpg`)은 누락 없이 처리해 `"saved": str(png_path)`로 회신한다.
   - `--mock-worker` 모드(또는 테스트용 주입 옵션): ROS 없이도 동일한 `stdin`/`stdout` JSON 파이프 프로토콜로 합성 깊이를 흘려보내 부모 프로세스의 파이프 비차단 통신·스냅샷 요청·정상 종료를 오프라인 CPU `--self-check`에서 실제 `subprocess.Popen`으로 검증할 수 있게 한다!

3. **기존 FakeIO / MuJoCo 점검 호환 및 추가 점검**:
   - 기존 `desk_gaze.py --self-check` 및 `real_k1_bow.py --self-check`(점검 1~8) 모두 그대로 통과해야 한다.
   - **신규 점검 추가**: 실제 `subprocess.Popen` 자식 프로세스(`--mock-worker`)와 비차단 파이프로 왕복 통신하며 ① 첫 `seq` 수신, ② `HOLD_DESK` 수렴 및 자식 프로세스의 `desk_locked_*.png` 저장 회신, ③ `dry-run` `desk_dryrun_depth.png` 저장, ④ `close()` 후 `proc.poll() is not None`(자식 프로세스 완전 종료) 및 부모 틱당 파이프 폴링 시간 `< 0.5 ms`를 assert로 검증한다!
   - `docs/stage2_standing_bow_real_design.md` 6장에 별도 프로세스 격리 구조(`real_k1_bow.py` 100 Hz 제어 ↔ `desk_gaze.py --ros-worker` 카메라 프로세스, 실기 드라이런 167.1 ms GIL 병목 해결 근거)를 반영하고, `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` 번들을 재생성·검증한다.

## 3. 제약 재확인
- 수정 허용 파일: `src/desk_gaze.py`(330줄 이하), `src/real_k1_bow.py`(500줄 이하 엄수), `docs/stage2_standing_bow_real_design.md`, `outputs/real_k1_bow_exec.tar.gz`.
- 나머지 `src/*.py` 7개 파일 SHA-256 해시 불변 검증 필수.
- 두 venv(`k1_vla_ws/.venv`, `~/isaac/env_isaaclab`) 모두 `CUDA_VISIBLE_DEVICES=""` CPU 컴파일·자가점검 통과 필수.
- Git 쓰기, GPU, Isaac Sim, Docker, `ssh k1` 실행 금지.
