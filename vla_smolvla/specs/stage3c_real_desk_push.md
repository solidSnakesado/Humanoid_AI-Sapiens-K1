# 작업 명세서: Stage 3-C 온보드 D436 3D(`RGB+Depth`) 큐브·초록구역 인식 및 실측 자세 실시간 `SE(3)` IK 자립 밀기 (`desk_push.py`)

## 1. 목표 및 산출물
실물 자립 K1이 `HOLD_DESK`(온보드 `0°` 수평 D436으로 책상을 인식해 상판이 보이도록 숙인 상태)에서 **테이블 위 빨간/파란 큐브와 중앙 초록색 테이프(목표 구역)의 3D 좌표를 `RGB + Depth`로 직접 인식**하고, **현재 실측 전신 자세(`q_meas, grav`) 위에서 실시간 `SE(3)` 역기구학과 50 Hz 저수준 자립 균형 RL(`v1`/`v2`)을 동시 구동해 지정한 색 큐브를 중앙 초록 구역 안으로 안전하게 밀어 넣은 뒤 팔을 `ready`로 복귀**시키는 모듈을 구현·검증한다.

### 산출물 및 수정 허용 파일
1. **신규 생성**: `/home/snake/k1_vla_ws/src/desk_push.py` (**400줄 이하**, top-level은 순수 표준 라이브러리 + `numpy` + `desk_gaze`만 import; `mujoco`, `torch`, `PIL`, `cv2`, `rclpy` top-level import 금지)
2. **수정**: `/home/snake/k1_vla_ws/src/desk_gaze.py` (**450줄 이하**) — 자식 카메라 프로세스(`--ros-worker` / `--mock-worker`)에 온디맨드 1프레임 비압축 컬러(`/camera/camera/color/image_raw`, `rgb8`/`bgr8`) 스캔 및 3D 물체 인식 파이프 응답 추가
3. **수정**: `/home/snake/k1_vla_ws/src/real_k1_bow.py` (**500줄 이하 엄수** — 줄 수 확보를 위해 기존의 `desk_tick`·`desk_report`·`desk_dryrun_summary` 보조 로직 일부를 `desk_gaze.py` 또는 `desk_push.py`로 옮겨도 됨)
4. **문서 갱신**: `/home/snake/k1_vla_ws/docs/stage2_standing_bow_real_design.md` (7장 `Stage 3-C: 온보드 D436 3D 큐브·초록구역 인식 및 실시간 IK 자립 밀기` 추가)
5. **배포 번들 갱신**: `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` (`k1_bow_exec/{real_k1_bow.py, desk_gaze.py, desk_push.py, policy_weights.npz, sim2real_bow.yaml}` 5개 파일 포함)
6. **절대 미수정 파일 (SHA-256 해시 불변 검증 필수)**:
   `src/bow_rl.py`, `src/k1_vla_env.py`, `src/k1_isaac_env.py`, `src/eval_mujoco.py`, `src/eval_isaac.py`, `src/gen_demos.py`, `src/real_k1_dryrun.py`

### 절대 제약
- Git 쓰기(`git add/commit/push/checkout/reset`), GPU 사용(`CUDA_VISIBLE_DEVICES=""` 전용), Isaac Sim, Docker, 실물 로봇(`ssh k1`) 접속 절대 금지.
- 모든 상수에 한글 출처 주석 필수, 모든 로그·문서·CLI 도움말 한글 작성, 모든 `src/*.py` **500줄 이하 엄수**.

---

## 2. 오케스트레이터 확정 알고리즘 및 기하 수식 (MuJoCo + `v1` RL 폐루프 검증 완료)

### 2.1 온보드 3D(`RGB + Depth`) 큐브·초록구역 검출 (`desk_push.py`)
1. **비압축 컬러 토픽 및 내부 파라미터 (`PIL`/`cv2` 무의존)**:
   - `RAW_COLOR_TOPIC = "/camera/camera/color/image_raw"` (`k1_intel_realsense_d436.md` 3장, `1280×720`, `rgb8` 또는 `bgr8`), `COLOR_INFO_TOPIC = "/camera/camera/color/camera_info"`.
   - `COLOR_W, COLOR_H, COLOR_FOV_X, COLOR_FOV_Y = 1280, 720, 89.4, 58.3` (`k1_intel_realsense_d436.md` 1장; `CameraInfo` 미수신 시 폴백).
   - **실시간 부하 0 설계**: `desk_gaze.py --ros-worker`는 평상시 `RAW_COLOR_TOPIC`을 구독하지 않는다(`2.76 MB × 30 Hz` GIL 점유 방지). 부모가 파이프로 `"scan": "red" | "blue" | "all"`을 요청할 때만 `RAW_COLOR_TOPIC` 일회성 구독을 열어 **신선한 1프레임(`rgb8`/`bgr8`)을 받자마자 즉시 `destroy_subscription`** 한다 (`decode_rgb`: `step >= width * 3` 검증 후 `(H, W, 3)` `uint8` RGB 반환, `bgr8`이면 채널 역순).
2. **조명 강건 HSV 색 분할 (`COLOR_STRIDE = 4`, `1280×720 → 320×180`, `< 1.5 ms`)**:
   - 흰색 책상·회색 그림자·검은 조종기를 배제하기 위해 채도·명도 하한 적용:
     - `red`: `(H_deg <= 22.0 or H_deg >= 338.0) & (S >= 0.38) & (V >= 0.20)`
     - `blue`: `(190.0 <= H_deg <= 260.0) & (S >= 0.38) & (V >= 0.20)`
     - `green` (초록/연두 테이프·색종이 포괄): `(72.0 <= H_deg <= 168.0) & (S >= 0.28) & (V >= 0.18)`
3. **3D 바닥 좌표(`origin` = 양발 발목 중앙 접지면) 복원 (`detect_objects`)**:
   - 먼저 최신 깊이로 `detect_desk`의 상판 높이 `z_desk`를 확보한다 (`z_desk`가 없으면 실패 사유 `"테이블 상판 미감지"` 반환).
   - **초록 구역(`green`, 두께 ~0 mm 평면 테이프)**:
     초록 화소 `(u_c, v_c)`의 카메라 광선 `r_w = r_cam @ [1, -(u_c - cx_c)/fx_c, -(v_c - cy_c)/fy_c]`과 상판 평면 `z = z_desk`의 교차점 `p = p_cam + ((z_desk - p_cam[2]) / r_w[2]) * r_w` (`r_w[2] < -1e-3`) 중 작업 테이블 영역(`0.28 <= x <= 0.75`, `|y| <= 0.36`) 안에 드는 점(`>= 20`개)의 중앙값 `(median(x), median(y))`을 `green_xy`로 결정한다 (깊이 구멍·반사 테이프에도 무관).
   - **빨간/파란 큐브(`red`, `blue`, 상판 위 돌출 물체)**:
     1) **1순위 (Depth 3D 돌출 점군 융합)**: 컬러 화소 비율 `(u_c / W_c, v_c / H_c)`에 대응하는 깊이 화소(`848×480`, 화각 차 `0.3°` 이내 일치 — `k1_intel_realsense_d436.md` 1장)의 3D 바닥 좌표 `P_d` 중 상판 위로 돌출(`0.015 <= P_d[:, 2] - z_desk <= 0.14`)되고 `0.28 <= x <= 0.75`, `|y| <= 0.36`인 점이 `>= 8`개이면, 가장 큰 군집(중앙값 주변 `±8 cm` 인라이어)의 `(median(x) + 0.012, median(y))` (전면 가시 표면 → 큐브 중심 `+1.2 cm` 보정) 및 실측 상단 높이 `z_top = percentile(z, 85)` 사용.
     2) **2순위 (광선-중심평면 교차 폴백)**: 유광 소형 큐브 등으로 돌출 깊이 점이 `< 8`개이되 컬러 화소가 `>= 12`개이면, 큐브 반높이 평면 `z = z_desk + 0.030` (`k1_vla_env.py BLOCK/2 = 3 cm`)과의 광선 교차점 중앙값(중앙값 주변 `±8 cm` 인라이어)으로 `(x, y)`를 복원한다.
   - **시각 진단 이미지 저장 (`write_push_png`)**:
     스캔 때마다 `log_dir / f"push_scan_{ts}.png"`(`320×180` 순수 `zlib` RGB PNG)에 원본 축소 컬러 영상 위 검출된 `green`/`red`/`blue` 중심 십자선(각각 초록/빨강/하늘색 테두리)을 그려 저장한다.
4. **사거리·충돌 사전 게이트 (`validate_push`)**:
   - 실물 K1(`bow ≈ 53°`) 팔 도달 검증 범위: **`PUSH_X_RANGE = (0.33, 0.57)` m**, **`PUSH_Y_MAX = 0.28` m** (`real_desk_gaze` 실측 최대 손바닥 `0.594 m` 대비 `2.4 cm` 여유).
   - 대상 큐브나 초록 구역이 미검출이거나 위 범위를 벗어나면 팔을 움직이지 않고 구체적 한글 사유(예: `"[거부] 빨간 큐브 거리 초과: x=0.68m (가능 범위 0.33~0.57m)"`)를 반환한다.
   - 이미 목표 구역 안(`max(|cube_xy - green_xy|) <= 0.05` m)이면 `"[완료] 이미 초록 구역 안"` 반환.
   - 반대 색 큐브가 검출되어 있고 밀기 직선 경로 `cube_xy → green_xy`로부터 수직 거리 `< 0.055` m 안에 끼어 있으면 `"[거부] 경로에 다른 색 큐브 간섭"`으로 사전 차단한다.

### 2.2 실측 자세 기반 실시간 50 Hz `SE(3)` 역기구학 자립 밀기 (`PushController`)
오케스트레이터가 MuJoCo + `v1` RL 정책에서 충돌 `0`·타색 접촉 `0`·`z=0.66~0.78 m` 전 구간 안착을 검증한 아래 확정 식을 그대로 구현한다:
1. **확정 상수 및 출처**:
   - `CONTACT_LOCAL(s) = np.array([0.195, -0.0433 * s, -0.028])` (`[m] k1.urdf wrist_roll_rubber_hand 충돌 STL 실측: x ∈ [0.1273, 0.2851] 중앙부, 안쪽 손바닥 y = ∓0.0433, 최하단 z = -0.0439 대비 +1.59 cm 위`)
   - `HAND_BOTTOM_Z = -0.044` (`[m] 고무손 충돌 STL 최하단 로컬 z`)
   - `Z_PUSH_ABOVE = 0.042` (`[m] 접촉점 목표 높이 = z_desk + 4.2 cm → 고무손 최하단이 상판 위 +2.6 cm 안전 여유 유지`)
   - `MIN_TABLE_CLEAR_M = 0.012` (`[m] 매 스텝 FK 안전 하한: 고무손 최하단이 z_desk + 1.2 cm 미만이면 목표 z를 즉시 상향 보정`)
   - `W_ROT = np.array([0.35, 0.35, 0.03])`, `W_POST = 0.02` (`수평 roll·pitch 가중치 0.35 [k1_vla_env.py HAND_LEVEL_COST=0.1 제곱근], 수평면 yaw 0.03 자유도 확보로 y=0 정중앙 도달`)
   - `ARM_RATE_MAX = 0.45` (`[rad/s] safety_levels.yaml L2 v_max = 0.50 rad/s 이내 팔 관절 속도 상한`)
2. **팔 선택 및 웨이포인트**:
   - `side = "left" if cube_xy[1] >= green_xy[1] else "right"`, `s = +1.0` (`left`) / `-1.0` (`right`).
   - 준비 들기 자세 `lift5`: `kin.ready[idx]`에서 `lift5[0] = clip(lift5[0] - bow_meas - 0.25, lo[0], hi[0])`, `lift5[1] = clip(s * 1.45, lo[1], hi[1])` (`elbow`는 `ready`의 `+0.96 rad`를 유지해 안쪽 스윕 지렛대 확보).
   - 목표 손 자세 `r_des = rot_z(-s * radians(10.0)) @ rot_y(-radians(4.0))` (손끝 `4°` 상향으로 긴 고무손 앞끝 상판 스침 원천 차단).
   - 밀기 단위벡터 `u_push = (green_xy - cube_xy) / max(||green_xy - cube_xy||, 1e-4)`, `z_push = z_desk + Z_PUSH_ABOVE`.
   - `p_pre = [*(cube_xy - u_push * 0.085), z_push]`, `p_end = [green_xy[0] + 0.018 + u_push[0] * 0.028, green_xy[1] + u_push[1] * 0.028, z_push]`, `x_safe = max(0.30, min(cube_xy[0], green_xy[0]) - 0.10)`.
   - 단계:
     1) `PUSH_LIFT`: 현재 팔 각도 → `lift5` 관절 보간 (`<= ARM_RATE_MAX`)
     2) `PUSH_MOVE` (매 50 Hz 스텝마다 **실시간 측정 `(q_meas, grav)`** 기준으로 `ik_step_5dof` 8회 감쇠 최소제곱 풀이 → 상체 균형 미세 이동 자동 보상!):
        - `WP0`: `([x_safe, p_pre[1] + s * 0.04, z_desk + 0.22], 1.1 s)`
        - `WP1`: `(p_pre + [0, 0, 0.12], 0.8 s)`
        - `WP2`: `(p_pre, 0.8 s)`
        - `WP3`: `(p_end, 1.9 s)` ← 수평 밀기
        - `WP4`: `(p_end + [0, s * 0.07, 0.14], 0.8 s)` ← 밀어 넣은 큐브 회피 상승
        - `WP5`: `([x_safe, p_pre[1] + s * 0.04, z_desk + 0.22], 0.9 s)`
     3) `PUSH_RETURN`: `WP5` → `lift5` (`1.5 s`) → `kin.ready[arm]` (`3.0 s`, `<= ARM_RATE_MAX`) 복귀 후 `HOLD_DESK` 유지!
   - **숙임각 잠금**: 팔이 `ready`를 벗어나 밀기 동작 중인 동안에는 `DeskTracker`의 목표 숙임각 갱신을 잠가(`bow_cmd` 고정) 팔 움직임 중 상체 피치가 흔들리지 않게 한다.
   - **양손·자가 간섭 및 테이블 하한 보호**: 비활성 반대쪽 팔은 `kin.ready`로 고정하고, 매 `ik_step_5dof` 결과에서 활성 손 최저점(`ph + rh @ [0.24, 0, HAND_BOTTOM_Z] - origin` 및 `ph + rh @ [0.13, 0, HAND_BOTTOM_Z] - origin`)의 `z < z_desk + MIN_TABLE_CLEAR_M` 이면 `tgt_z`를 차이만큼 올려 재풀이한다.

---

## 3. `real_k1_bow.py` CLI 및 대화형 명령 연동 (**500줄 이하 엄수**)

1. **CLI 인자 추가**:
   - `--push` (`choices=("red", "blue"), default=None`, `"--auto-desk 고정 후 해당 색 큐브를 중앙 초록 구역으로 밀기 (드라이런은 3D 좌표 스캔만 수행)"`)
   - `--scan-desk` (`action="store_true"`, `"드라이런/고정 시 초록 구역 및 빨강·파랑 큐브 3D 좌표 스캔 실행"`)
2. **드라이런(`--mode dry-run --auto-desk [--scan-desk | --push red|blue]`)**:
   - 모터 명령 발행 `0` 그대로 유지. 종료 전(또는 `HOLD_DESK` 시) 자식 카메라 프로세스에 `"scan": "all"`을 요청해 검출된 `z_desk`, `green_xy`, `red_xy`, `blue_xy`, 사거리 판정(`가능`/`거부 사유`), 저장된 `push_scan_*.png` 경로를 한글로 출력한다.
3. **실기(`--mode real --confirm-sling-estop --auto-desk [--push red|blue]`)**:
   - `--push red|blue`가 지정됐으면 `HOLD_DESK` 수렴(`|bow - bow_cmd| <= 2.0°`) 후 `1.0 s` 안정화 뒤 자동으로 1회 스캔 → 검증 통과 시 밀기 실행 → 팔 `ready` 복귀 → `HOLD_DESK` 유지(실패/사거리 초과 시 팔을 움직이지 않고 사유 출력 후 `HOLD_DESK` 유지).
   - **`HOLD_DESK` 중 비차단 터미널 입력(`poll_bow_input`) 확장**:
     - `scan` → 팔을 움직이지 않고 현재 테이블 위 `초록 구역 / 빨간 큐브 / 파란 큐브` 3D 좌표 및 사거리 판정 출력 + `push_scan_*.png` 저장
     - `push red` 또는 `red` → 빨간 큐브 스캔 및 중앙 초록 구역 밀기 실행
     - `push blue` 또는 `blue` → 파란 큐브 스캔 및 중앙 초록 구역 밀기 실행
     - `0` 또는 `stand` → (밀기 중이면 즉시 현재 위치에서 위로 들어 `lift5 → ready`로 안전 회수한 뒤!) `0°` 직립 복귀(`BOW_UP → HOLD_STAND`)
     - `auto` → 테이블 재탐색

---

## 4. 완료 증거 (모두 CPU `CUDA_VISIBLE_DEVICES=""`로 통과 필수)

1. **줄 수 및 미수정 해시 검증**:
   - `wc -l /home/snake/k1_vla_ws/src/*.py` → **모든 파일 500줄 이하** (`real_k1_bow.py <= 500`, `desk_gaze.py <= 450`, `desk_push.py <= 400`).
   - 미수정 7개 파일(`bow_rl.py`, `k1_vla_env.py`, `k1_isaac_env.py`, `eval_mujoco.py`, `eval_isaac.py`, `gen_demos.py`, `real_k1_dryrun.py`) `sha256sum` 100% 불변.
2. **두 venv 컴파일 + `desk_push.py --self-check` 통과**:
   - `.venv` 및 `~/isaac/env_isaaclab` 양쪽 `py_compile` 및 `desk_push.py --self-check` 통과:
     - 합성 `1280×720` 흰색 책상 RGB(`rgb8` 및 `bgr8` 패딩 포함) + `848×480` D436 깊이(유효 깊이 있는 경우와 깊이 구멍 폴백 두 경우 모두!)에서 `green` 테이프·`red` 큐브·`blue` 큐브 3D 좌표 복원 오차 `< 1.5 cm` 검증!
     - 사거리 초과(`x = 0.70 m`), 경로상 타색 큐브 간섭, 이미 목표 안인 경우 각각 정확한 한글 거부/완료 사유 반환 검증!
     - `push_scan_*.png` 생성 확인 및 `ik_step_5dof` 1스텝 연산 시간 `< 2.0 ms` 확인!
3. **`desk_gaze.py --self-check` 통과**:
   - 기존 점검 + 자식 프로세스(`--mock-worker`) 파이프 `"scan": "all"` 왕복으로 `green`/`red`/`blue` 3D 좌표 회신 및 `push_scan_*.png` 저장 검증!
4. **MuJoCo 전신 자립 폐루프 `real_k1_bow.py --self-check` 통과 (신규 점검 9번 추가)**:
   - 기존 점검 1~8 모두 통과.
   - **점검 9 (`FakeIO` 합성 `1280×720` RGB + `848×480` Depth + MuJoCo 물리 + `v1` RL 정책 전신 자립 밀기 폐루프)**:
     - 실제 카메라 화소로부터 `z_desk`, `green_xy`, `cube_xy`를 인식해(시뮬 진실 좌표 직접 주입 금지 — 반드시 합성 RGB+Depth 영상 인식 결과를 거쳐야 함!) `0° 직립 → DESK_SEARCH → HOLD_DESK → 큐브 밀기 → 팔 ready 복귀 → HOLD_DESK 유지` 전 주기를 실행.
     - 최소 6개 조합(높이 `0.66 m / 0.71 m / 0.78 m` × `red / blue` × `왼팔 / 오른팔`, 테이블 위 반대 색 큐브 동시 배치 포함!)에서 **성공률 `6/6 (100%)`** (`env.in_goal(color) == True`, 낙상 `0`, 탁자 충돌 `0`, 자기 충돌 `0`, 다른 색 접촉 `0`, 종료 시 팔 `|q_arm - ready| < 0.05 rad`) assert 통과!
   - **번들 격리 점검**: 재생성된 `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` (5개 파일) 압축 해제 후 `mujoco`, `PIL`, `cv2`, `torch`를 모두 차단한 상태에서 `real_k1_bow`, `desk_gaze`, `desk_push` 단독 import·3D 물체 검출·IK 1스텝·PNG 저장 통과!
