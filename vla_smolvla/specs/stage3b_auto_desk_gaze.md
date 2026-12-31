# 작업 명세서: Stage 3-B 온보드 D436 기반 자율 테이블 인식 및 테이블 상판 시야 유지 숙임 (`desk_gaze.py` + `real_k1_bow.py --auto-desk`)

## 1. 목표 및 산출물
수동 각도 입력이나 3초 뒤 즉시 직립 복귀 없이, 실물 자립 K1(`ai_sapiens` 컨테이너)이 **온보드 `0°` 수평 D436 깊이 카메라로 전방 책상(테이블)을 스스로 인식해 테이블 위(상판 작업면과 위 물체)가 카메라 시야 중앙~하단에 들어오도록 숙임각을 자율 결정하고, 숙인 채 두 발 자립 균형과 테이블 시야를 계속 유지(`HOLD_DESK`)** 하는 독립 모듈과 실행기를 구현·검증한다. 다른 모듈에서도 재사용할 수 있도록 순수 NumPy 모듈 `desk_gaze.py`로 분리하고 `real_k1_bow.py` 및 배포 번들에 통합한다.

### 산출물 및 수정 허용 범위
1. **신규 생성**: `/home/snake/k1_vla_ws/src/desk_gaze.py` (**250줄 이하**, 순수 표준 라이브러리 + `numpy`만 top-level import; `mujoco`, `torch`, `PIL`, `cv2`, `rclpy` import 절대 금지)
2. **수정**: `/home/snake/k1_vla_ws/src/real_k1_bow.py` (**500줄 이하 엄수**)
3. **문서 갱신**: `/home/snake/k1_vla_ws/docs/stage2_standing_bow_real_design.md` (6장 `Stage 3-B: 온보드 D436 자율 테이블 인식 및 상판 시야 유지 숙임` 추가)
4. **배포 번들 갱신**: `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz` (`--pack` 실행으로 `k1_bow_exec/{real_k1_bow.py, desk_gaze.py, policy_weights.npz, sim2real_bow.yaml}` 4개 파일 포함)
5. **절대 미수정 파일 (SHA-256 해시 불변 검증 필수)**:
   `src/bow_rl.py`, `src/k1_vla_env.py`, `src/k1_isaac_env.py`, `src/eval_mujoco.py`, `src/eval_isaac.py`, `src/gen_demos.py`, `src/real_k1_dryrun.py`

### 절대 제약 (위반 금지)
- **오케스트레이터 설계 고정**: 아래 2~3장의 기하 식·상수·상태 전이를 임의 변경하거나 매직넘버를 추가하지 않는다. 모든 상수에는 한글 출처 주석을 단다.
- **Ponytail (`full`)**: 요청하지 않은 기능·추상화·의존성 추가 금지. 모든 `src/*.py` 500줄 이하(`desk_gaze.py` 250줄 이하).
- **금지 명령**: Git 쓰기(`git add/commit/push/checkout/reset`), GPU 사용(`CUDA_VISIBLE_DEVICES=""`로만 점검), Isaac Sim 기동, Docker 실행, 실물 로봇(`ssh k1`/Zenoh 원격 접속) 절대 금지.
- **한글 원칙**: 모든 주석, CLI 도움말, 로그, 오류 메시지, 문서는 한글로 작성하고 사용자 홈 고정 절대경로 하드코딩을 금지한다.

---

## 2. `src/desk_gaze.py` 확정 수식·상수 명세 (오케스트레이터 MuJoCo 폐루프 검증 완료)

### 2.1 확정 상수 및 출처
- `DEPTH_TOPIC = "/camera/camera/depth/image_rect_raw"` (`k1_intel_realsense_d436.md` 3장, `16UC1` mm)
- `DEPTH_INFO_TOPIC = "/camera/camera/depth/camera_info"` (`k1_intel_realsense_d436.md` 3장)
- `COLOR_TOPIC = "/camera/camera/color/image_raw/compressed"` (`k1_intel_realsense_d436.md` 3장, JPEG 스냅샷 선택 저장용)
- `CAM_POS = (0.08316, 0.0, 0.13150)` (`[m] head_link 기준 바이저 전면 D436 원점, k1_cam_cfg.py VISOR_OFFSET_POS·k1_vla_env.py CAM_POS`)
- `SOLE_Z = -0.0635` (`[m] ankle_roll_link 기준 발바닥 접지면 최하단 z, ai_sapiens_description/meshes/k1_rev3/collision/left_ankle_roll_link.stl 실측`)
- `DEPTH_W, DEPTH_H, DEPTH_FOV_X, DEPTH_FOV_Y = 848, 480, 89.5, 58.6` (`[px, deg] D436 Depth 기본 구동 해상도·실측 화각, k1_intel_realsense_d436.md 1장; CameraInfo 미수신 폴백`)
- `DEPTH_RANGE_M = (0.20, 1.50)` (`[m] D436 고신뢰 근거리 깊이 범위, 사용자 승인 2026-12-30·k1_vla_env.py DEPTH_MAX_M=1.5`)
- `DESK_X_M, DESK_Y_HALF_M, DESK_Z_M = (0.25, 1.15), 0.40, (0.45, 1.05)` (`[m] 발목 중앙 바닥 좌표계 기준 전방 테이블 탐색 영역: 조작 거리 0.25~1.15 m, 좌우 ±0.40 m, 바닥 제외 테이블 높이 0.45~1.05 m`)
- `STRIDE = 8` (`848×480 → 106×60 격자, CPU 약 0.45 ms/frame`)
- `NORMAL_Z_MIN, EDGE_STEP_SQ = 0.90, 0.015` (`수평 상판 단위법선 z성분 하한 cos 25.8° [사람·벽·20° 경사 의자 등받이 배제], 2격자 유한차분 연속면 거리제곱 상한 [m^2]`)
- `MIN_INLIERS, MIN_SPAN_X, MIN_SPAN_Y = 30, 0.05, 0.10` (`최소 수평 인라이어 점 수, 전후 폭 5 cm·좌우 폭 10 cm 하한`)
- `HAND_MASK_R, HAND_TIP_X = 0.16, 0.08` (`[m] 자기 팔꿈치·손목·고무손 깊이 점 제외 반경, k1_vla_env.py HAND_SITE=0.1525 포괄`)
- `AIM_BELOW_AXIS = math.radians(18.0)` (`[rad] 테이블 작업면이 카메라 광축 아래에 놓이는 조준각 18.0°, k1_vla_env.py AIM_BELOW_AXIS`)
- `TABLE_NEAR_M, WORK_INSET_M = 0.36, 0.12` (`[m] k1_vla_env.py TABLE_FRONT(0.34)+2cm 여유 및 GOAL_SIZE(0.12): 합 WORK_MIN_X=0.48 m = BLOCK_X[1]`)
- `BOW_MAX_DEG = 58.0` (`[deg] bow_rl.py PLAY_BOWS 최대 검증 숙임각 58.0°, Isaac 64/64·MuJoCo 낙상 0`)
- `FRESH_DEPTH_S = 0.5` (`[s] 깊이 영상 신선도 상한, real_k1_dryrun.py STALE_S=0.5`)
- `LOCK_FRAMES, LOST_S, NO_DESK_HOLD_S = 3, 2.0, 1.5` (`연속 3프레임 확정, 상판 소실 2.0 s 자동 직립 복귀, 최대 탐색각 미감지 1.5 s 직립 복귀`)
- `EMA_ALPHA, DEADBAND_RAD = 0.20, math.radians(0.8)` (`목표 숙임각 지수평활 0.20 및 수렴 후 미세 떨림 차단 불감대 0.8°`)

### 2.2 확정 함수 및 알고리즘
1. `decode_depth_mm(encoding, width, height, step, is_bigendian, data) -> np.ndarray | None`:
   - `encoding in ("16UC1", "mono16")`, `width > 0`, `height > 0`, `step >= width * 2`, `len(data) >= height * step` 검증.
   - `np.frombuffer(data, dtype=np.uint8)[:height * step].reshape(height, step)[:, :width * 2].view(">u2" if is_bigendian else "<u2").copy()` 반환 (부적합 시 `None`).
2. `intrinsics_of(width, height, cam_info=None) -> tuple[float, float, float, float, str]`:
   - `cam_info = (iw, ih, fx, fy, cx, cy)`가 유한 양수면 `(fx * width / iw, fy * height / ih, cx * width / iw, cy * height / ih, "camera_info")` 반환.
   - 없으면 `DEPTH_FOV_X, DEPTH_FOV_Y`에서 `(width / 2) / tan(fov_x/2)`, `(height / 2) / tan(fov_y/2)`, `(width - 1) / 2`, `(height - 1) / 2`, `"d436_fov"` 반환.
3. `pelvis_rot(grav) -> np.ndarray`:
   - 단위 중력 벡터 `g = grav / norm(grav)`에 대해 `roll = asin(clip(-g[1], -1.0, 1.0))`, `pitch = atan2(g[0], -g[2])`.
   - **순서 엄수**: `rot_x(roll) @ rot_y(pitch)` 반환 (`R.T @ [0, 0, -1] == g`가 임의 pitch·roll에서 `1e-12` 이내 일치해야 함).
4. `cam_pose_ground(kin, q, grav, sole_z=SOLE_Z) -> tuple[np.ndarray, np.ndarray, np.ndarray]`:
   - `frames, _, _ = kin.fk(q, pelvis_rot(grav))`.
   - 양발 `("left_ankle_roll_link", "right_ankle_roll_link")` 중심 `foot_mid_xy`와 접지면 `z_floor = min((frames[f][1] + frames[f][0] @ [0, 0, sole_z])[2] ...)`으로 바닥 원점 `origin = [foot_mid_xy[0], foot_mid_xy[1], z_floor]` 정의.
   - `r_h, p_h = frames["head_link"]`; `p_cam = p_h + r_h @ CAM_POS - origin`, `r_cam = r_h`.
   - `arm_pts`: 좌·우 `elbow_link`, `wrist_roll_rubber_hand`, 그리고 `wrist_roll_rubber_hand` 끝(`p + r @ [HAND_TIP_X, 0, 0]`) 총 6개 점의 바닥 기준 좌표 `(6, 3)` 반환.
5. `detect_desk(depth_mm, intrinsics, p_cam, r_cam, arm_pts=None, max_bow_rad=math.radians(BOW_MAX_DEG)) -> dict | None`:
   - `d = depth_mm[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE].astype(np.float32) * 1e-3`, 격자 픽셀 좌표 `us, vs` (`STRIDE // 2` 시작, `STRIDE` 간격).
   - `ok = (d >= DEPTH_RANGE_M[0]) & (d <= DEPTH_RANGE_M[1])`; 유효 화소 `< 60`이면 `None`.
   - 광학축(`+Z_opt = +X_head`, `+X_opt(우) = -Y_head`, `+Y_opt(하) = -Z_head`) 역투영:
     `P = np.stack([d, -(us - cx) * d / fx, -(vs - cy) * d / fy], -1) @ r_cam.T + p_cam`.
   - `arm_pts`가 주어지면 `((P[..., None, :] - arm_pts) ** 2).sum(-1).min(-1) < HAND_MASK_R ** 2` 인 격자점을 `ok = False` 처리(자기 팔·손 가림 배제).
   - 2격자 유한차분 법선:
     `du = P[:-2, 2:] - P[:-2, :-2]`, `dv = P[2:, :-2] - P[:-2, :-2]`,
     `cont = ok[:-2, :-2] & ok[:-2, 2:] & ok[2:, :-2] & ((du * du).sum(-1) < EDGE_STEP_SQ) & ((dv * dv).sum(-1) < EDGE_STEP_SQ)`,
     `nrm = np.cross(dv, du)`, `nz = np.abs(nrm[..., 2]) / np.maximum(1e-6, np.linalg.norm(nrm, axis=-1))`.
   - `P0 = P[:-2, :-2]`; `flat = cont & (nz >= NORMAL_Z_MIN) & (DESK_X_M[0] <= P0[..., 0]) & (P0[..., 0] <= DESK_X_M[1]) & (np.abs(P0[..., 1]) <= DESK_Y_HALF_M) & (DESK_Z_M[0] <= P0[..., 2]) & (P0[..., 2] <= DESK_Z_M[1])`.
   - `cand = P0[flat]`; `len(cand) < MIN_INLIERS`이면 `None`.
   - `bins = np.linspace(DESK_Z_M[0], DESK_Z_M[1], 61)` (1 cm 간격), 3 cm 슬라이딩 합 `win = hist[:-2] + hist[1:-1] + hist[2:]` 최댓값 구간 `k`: `win[k] < MIN_INLIERS`이면 `None`.
   - `z_rough = DESK_Z_M[0] + (k + 1.5) * 0.01`, `inlier_mask = flat & (np.abs(P0[..., 2] - z_rough) <= 0.025)`, `inliers = P0[inlier_mask]`.
   - `len(inliers) < MIN_INLIERS`이면 `None`; `x_near, x_far = np.percentile(inliers[:, 0], [5, 95])`, `y_lo, y_hi = np.percentile(inliers[:, 1], [10, 90])`; `(x_far - x_near) < MIN_SPAN_X` 또는 `(y_hi - y_lo) < MIN_SPAN_Y`이면 `None`.
   - `z_desk = float(np.median(inliers[:, 2]))`.
   - **하단 시야 잘림 연속 보정(`x_bot`)**:
     최하단 유효 행 `v_bot = depth_mm.shape[0] - 1.5 * STRIDE`의 중앙 광선 `d_bot = r_cam @ [1.0, 0.0, -(v_bot - cy) / fy]`.
     `x_bot = p_cam[0] + ((z_desk - p_cam[2]) / d_bot[2]) * d_bot[0] if d_bot[2] < -1e-3 else 9.9`.
     `x_front = max(TABLE_NEAR_M, float(x_near) - 0.06) if x_near <= x_bot + 0.02 else float(x_near)`.
     `x_aim = float(max(TABLE_NEAR_M + WORK_INSET_M, min(x_front + WORK_INSET_M, 0.5 * (x_front + x_far))))`.
     `dep = math.atan2(p_cam[2] - z_desk, max(0.10, x_aim - p_cam[0]))`, `bow_goal = float(np.clip(dep - AIM_BELOW_AXIS, 0.0, max_bow_rad))`.
   - 반환: `dict(z_m=z_desk, x_near_m=float(x_near), x_far_m=float(x_far), x_aim_m=x_aim, bow_goal_rad=bow_goal, n_inliers=int(len(inliers)), mask=inlier_mask)`.
6. `write_depth_png(path, depth_mm, inlier_mask=None)`:
   - `PIL`/`cv2` 없이 순수 `struct` + `zlib`만으로 격자(또는 2배 확대 `212×120`) 8-bit RGB `.png` 저장 (`0.2~1.5 m` 깊이 회색조, 무효 화소 검정, `inlier_mask` 참인 테이블 상판 화소는 초록 `(40, 230, 80)` 강조).
7. `DeskTracker`:
   - 외부 모듈이나 `real_k1_bow.py`에서 호출하는 상태 추적기 (`DESK_SEARCH` / `HOLD_DESK` / `BOW_UP`).
   - `DESK_SEARCH` 중 연속 `LOCK_FRAMES=3`회(`|Δz| <= 0.05 m`) 감지 시 즉시 `HOLD_DESK` 전이 및 `goal = det["bow_goal_rad"]` 설정.
   - `HOLD_DESK` 중 새 감지마다 `cand_goal = (1 - EMA_ALPHA) * goal + EMA_ALPHA * det["bow_goal_rad"]`; `|cand_goal - goal| > DEADBAND_RAD`일 때만 `goal` 갱신(정지 책상에서 목표각 떨림 0.00° 보장, 책상 높이·거리 변경 시 자율 추종).
   - `HOLD_DESK` 중 **깊이 프레임은 신선하게 들어오는데** 연속 `LOST_S=2.0 s` 동안 책상이 미감지되면(책상 치움) `BOW_UP`(`goal = 0.0`, 사유 `"테이블 사라짐"`)으로 전이. 반대로 깊이 프레임 자체가 끊기면(`now - depth_stamp > FRESH_DEPTH_S`) 마지막 `goal`을 동결 유지하고 경고만 남긴다(갑작스러운 움직임 금지).
   - `DESK_SEARCH` 중 `bow_cmd >= max_bow_rad - 1e-3` 도달 후 `NO_DESK_HOLD_S=1.5 s` 동안 미감지면 `BOW_UP`(`goal = 0.0`, 사유 `"전방 테이블 미감지"`)으로 전이.

---

## 3. `src/real_k1_bow.py` 연동 명세 (**500줄 이하 엄수**)

1. **기존 수동 모드 100% 호환 유지**: `--auto-desk`를 주지 않으면 기존 `HANDOVER → BOW_DOWN → HOLD_BOW → BOW_UP → HOLD_STAND` 수동 숙임이 기존과 동일하게 동작한다. `LIMITS["bow_deg"]` 상한만 `58.0`으로 확장(`bow_rl.py` `PLAY_BOWS` 58.0° 근거).
2. **자율 테이블 모드 플래그**:
   - `--auto-desk` (`action="store_true"`): `HANDOVER(2.0 s, 0°) → DESK_SEARCH → HOLD_DESK` (3초 뒤 복귀하지 않고 **테이블 시야를 계속 유지**).
   - `--max-bow-deg` (`type=float, default=58.0`, 범위 `0.0~58.0` 검사): 자율 탐색·추종 최대 숙임각.
3. **ROS 2 카메라 구독(`RosIO` & `Sensors`)**:
   - `args.auto_desk`일 때 `sensor_msgs.msg`의 `Image`, `CameraInfo`, `CompressedImage`를 `BEST_EFFORT`(depth 2)로 추가 구독 (`DEPTH_TOPIC`, `DEPTH_INFO_TOPIC`, `COLOR_TOPIC`).
   - `on_depth`: `decode_depth_mm`로 유효한 `uint16` 배열일 때만 `(clock(), depth_mm)` 저장.
   - `on_cam_info`: `m.width > 0 and m.height > 0 and m.k[0] > 0 and m.k[4] > 0`일 때 `(clock(), (m.width, m.height, float(m.k[0]), float(m.k[4]), float(m.k[2]), float(m.k[5])))` 저장.
   - `on_color`: `len(m.data) > 0`일 때 `(clock(), bytes(m.data))` 저장 (온보드 JPEG 디코딩 비용 0).
   - `RosIO.__init__`: `args.auto_desk`이고 `args.mode == "real"`이면 `WAIT_S` 안에 `s.depth`까지 수신되어야 통과; `dry-run`이면 최대 `2.0 s`만 깊이 첫 프레임을 추가 대기하고 없어도 진단 로그를 찍으며 진행.
   - `runtime_fails`: `args.auto_desk`일 때 최근 `FRESH_DEPTH_S(0.5 s)` 이내 `s.depth`가 없으면 `[7] D436 깊이 수신 없음`으로 발행자 생성 전 거부!
4. **루프 실행·시각 증거 저장·대화형 제어**:
   - `args.auto_desk`에서는 새 깊이 프레임(`depth_stamp != last_depth_stamp`, 최대 20 Hz = 5틱 간격)이 있을 때만 `cam_pose_ground` + `detect_desk`(~0.45 ms)를 호출해 100 Hz 제어 루프 지연을 유발하지 않는다.
   - `HOLD_DESK` 진입 후 `|bow_meas - bow_cmd| <= math.radians(2.0)`에 처음 수렴하면 `log_dir` 아래에 `desk_locked_<ts>.png`(`write_depth_png`, 초록 상판 오버레이)와 `s.color`가 있으면 `desk_locked_<ts>.jpg`(원본 D436 컬러 JPEG), 그리고 `desk_state.json`(`{phase, z_desk_m, x_near_m, x_aim_m, bow_cmd_deg, bow_meas_deg, intr_source}`)을 저장하고 `[고정] 테이블 시야 확보 완료 ...` 안내를 출력한다 (`desk_state.json`은 `HOLD_DESK` 동안 2초 상태 보고 때마다 갱신해 다른 모듈이 읽을 수 있게 한다).
   - `dry-run` + `--auto-desk`: `HOLD_STAND`/`HOLD_DESK`에서 조기 종료하지 않고 `args.duration` 동안 실행하며, 깊이 프레임이 1장이라도 수신됐으면 종료 시 `desk_dryrun_depth.png`(및 `s.color` 있으면 `desk_dryrun_rgb.jpg`)를 `log_dir`에 저장하고 깊이 수신 횟수·내부 파라미터 출처·감지된 `z_desk`를 출력한다.
   - 표준입력(`poll_bow_input`): `HOLD_STAND`뿐 아니라 **`HOLD_DESK`에서도** 비차단 입력을 받아, `0` 또는 `stand` 입력 시 `BOW_UP → HOLD_STAND`(0° 직립 복귀), `auto` 입력 시 `DESK_SEARCH` 재탐색, 숫자 각도(`0~58`) 입력 시 해당 각도로 전환 가능하게 한다.
5. **번들(`pack`)**:
   - `real_k1_bow.py`, `desk_gaze.py`, `policy_weights.npz`, `sim2real_bow.yaml` 4개 파일을 `k1_bow_exec/` 아래로 묶고 `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz`를 재생성한다.

---

## 4. 완료 증거 (모두 CPU `CUDA_VISIBLE_DEVICES=""`로 실행·통과 필수)

1. **줄 수 및 해시 검증**:
   - `wc -l /home/snake/k1_vla_ws/src/*.py` → 모든 파일 500줄 이하 (`desk_gaze.py` 250줄 이하).
   - 미수정 7개 파일(`bow_rl.py`, `k1_vla_env.py`, `k1_isaac_env.py`, `eval_mujoco.py`, `eval_isaac.py`, `gen_demos.py`, `real_k1_dryrun.py`) `sha256sum` 작업 전후 100% 동일.
2. **두 Python 환경 컴파일 및 `desk_gaze.py --self-check`**:
   - `.venv/bin/python -m py_compile src/desk_gaze.py src/real_k1_bow.py` 및 `/home/snake/isaac/env_isaaclab/bin/python -m py_compile src/desk_gaze.py src/real_k1_bow.py` 통과.
   - `CUDA_VISIBLE_DEVICES="" .venv/bin/python src/desk_gaze.py --self-check` 및 `env_isaaclab` 동일 실행 통과:
     - `pelvis_rot(grav).T @ [0, 0, -1] == grav` (`1e-12` 이내, 다중 pitch·roll)
     - `decode_depth_mm` (`step` 패딩·엔디안 검증) 및 `write_depth_png` PNG 시그니처·크기 검증
     - 오검출 0건 검증: ① 벽+바닥만(`None`), ② 전방 사람 원통(`x=0.68 m, R=0.22 m, z=0~1.65 m` → `None`), ③ 20° 경사 의자 등받이(`None`), ④ FOV 안 자기 팔·손(`arm_pts` 마스킹 → `None`)
     - 프레임당 `detect_desk` 연산 시간 출력(`< 3.0 ms`).
3. **MuJoCo 폐루프 `real_k1_bow.py --self-check` (기존 6개 점검 + 신규 점검 7번 추가)**:
   - 기존 점검 1~6 모두 통과 + `[7] --auto-desk 깊이 미수신 시 실기 인터락 거부` 포함.
   - **점검 7 (`FakeIO`에 합성 848×480 D436 깊이 센서 연결 + MuJoCo 물리 + `v1` RL 정책 폐루프)**:
     - ① 높이별 자율 숙임각 적응 및 상판 시야 프레이밍 검증: 낮은 탁자 `z=0.65 m`, 표준 책상 `z=0.73 m`(위 `+12 cm` 물체 포함), 높은 작업대 `z=0.85 m`, 조금 먼 책상(`x=0.58~1.10 m, z=0.73 m`) 모두 사용자 각도 입력 없이 `HOLD_DESK`에 고정 유지(3초 뒤 복귀 안 함!), 낙상 `0`, 측정 `|z_desk - 실제| < 0.02 m`, `bow(0.65) > bow(0.73) > bow(0.85)`(각 5° 이상 차이), 수렴 후 `HOLD_DESK` 목표각 떨림 표준편차 `< 0.3°`, 앞 작업 상판 및 상판 위(`+10 cm`) 물체 픽셀 세로 위치가 모두 카메라 화면 `[25%, 92%]` 안에 들어옴을 assert로 증명!
     - ② 동적 높이 변경 및 테이블 제거 복귀 검증: `z=0.65 m` 고정 중 `z=0.85 m`로 책상이 높아지면 스스로 숙임각을 줄여 재고정하고, 이후 책상이 사라지면 `2.0 s` 뒤 스스로 `BOW_UP → HOLD_STAND`(`0°` 직립)로 복귀하며 낙상 `0`!
     - ③ 책상 없음(`None`): `58.0°` 탐색 후 `1.5 s` 뒤 스스로 `0°` `HOLD_STAND` 복귀, 낙상 `0`!
     - ④ `desk_locked_*.png` 및 `desk_state.json` 생성 확인.
   - **점검 8 (번들 단독 격리 실행)**:
     - 재생성된 `/home/snake/k1_vla_ws/outputs/real_k1_bow_exec.tar.gz`를 임시 폴더에 풀고 `mujoco`, `PIL`, `cv2`, `torch`를 모두 차단(`sys.modules[...] = None`)한 상태에서 `real_k1_bow` + `desk_gaze` 단독 import·추론·깊이 테이블 검출·PNG 저장 통과!

Placement: this machine (local), the user named it.
