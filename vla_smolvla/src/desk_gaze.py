"""온보드 D436 깊이로 전방 테이블 상판을 찾아 '상판이 시야 중앙~하단에 오는 숙임각'을 정한다 (순수 NumPy, ROS·영상 라이브러리 없음).
  CPU 점검: python3 src/desk_gaze.py --self-check   |  카메라 프로세스(real_k1_bow.py가 띄움): --ros-worker (ROS 없이는 --mock-worker)
바닥 좌표계: 원점 = 양발 발목 중앙의 접지면, +x 전방, +y 왼쪽, +z 위. 머리(카메라) 축: +x 광축, +y 왼쪽, +z 위.
"""
import json, math, os, signal, struct, subprocess, sys, tempfile, time, zlib
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
DEPTH_TOPIC = "/camera/camera/depth/image_rect_raw"  # k1_intel_realsense_d436.md 3장, 16UC1 mm
DEPTH_INFO_TOPIC = "/camera/camera/depth/camera_info"  # k1_intel_realsense_d436.md 3장
COLOR_TOPIC = "/camera/camera/color/image_raw/compressed"  # k1_intel_realsense_d436.md 3장 (JPEG 스냅샷 선택 저장용)
CAM_POS = (0.08316, 0.0, 0.13150)  # [m] head_link 기준 바이저 전면 D436 원점 (k1_cam_cfg.py VISOR_OFFSET_POS, k1_vla_env.py CAM_POS)
SOLE_Z = -0.0635  # [m] ankle_roll_link 기준 발바닥 접지면 최하단 z (k1_rev3/collision/left_ankle_roll_link.stl 실측)
DEPTH_W, DEPTH_H, DEPTH_FOV_X, DEPTH_FOV_Y = 848, 480, 89.5, 58.6  # [px, deg] D436 Depth 기본 해상도·실측 화각 (realsense_d436.md 1장, CameraInfo 미수신 폴백)
DEPTH_RANGE_M = (0.20, 1.50)  # [m] D436 고신뢰 근거리 범위 (사용자 승인 2026-12-30, k1_vla_env.py DEPTH_MAX_M=1.5)
DESK_X_M, DESK_Y_HALF_M, DESK_Z_M = (0.25, 1.15), 0.40, (0.45, 1.05)  # [m] 전방 테이블 탐색 영역: 조작 거리, 좌우, 바닥 제외 높이
STRIDE = 8  # 848×480 → 106×60 격자
NORMAL_Z_MIN, EDGE_STEP_SQ = 0.90, 0.015  # 상판 단위법선 z 하한 cos 25.8° (사람·벽·의자 등받이 배제), 2격자 차분 연속면 거리제곱 상한 [m^2]
MIN_INLIERS, MIN_SPAN_X, MIN_SPAN_Y = 30, 0.05, 0.10  # 최소 인라이어 점 수, 전후 폭·좌우 폭 하한 [m]
HAND_MASK_R, HAND_TIP_X = 0.16, 0.08  # [m] 자기 팔꿈치·손목·고무손 점 제외 반경 (k1_vla_env.py HAND_SITE=0.1525 포괄)
AIM_BELOW_AXIS = math.radians(18.0)  # [rad] 작업면이 광축 아래에 놓이는 조준각 (k1_vla_env.py AIM_BELOW_AXIS)
TABLE_NEAR_M, WORK_INSET_M = 0.36, 0.12  # [m] k1_vla_env.py TABLE_FRONT(0.34)+2 cm, GOAL_SIZE(0.12): 합 0.48 = BLOCK_X[1]
BOW_MAX_DEG = 58.0  # [deg] bow_rl.py PLAY_BOWS 최대 검증 숙임각 (Isaac 64/64, MuJoCo 낙상 0)
FRESH_DEPTH_S = 0.5  # [s] 깊이 영상 신선도 상한 (real_k1_dryrun.py STALE_S)
LOCK_FRAMES, LOST_S, NO_DESK_HOLD_S = 3, 2.0, 1.5  # 연속 프레임 확정, 상판 소실 복귀 [s], 최대 탐색각 미감지 복귀 [s]
EMA_ALPHA, DEADBAND_RAD = 0.20, math.radians(0.8)  # 목표 숙임각 지수평활, 미세 떨림 차단 불감대
LOOK_S, CONVERGED_RAD = 0.05, math.radians(2.0)  # [s] 자세 송신 최대 20 Hz (100 Hz 루프 5틱), [rad] 숙임 수렴 판정 (작업 지시 Stage 3-B)
WORKER_PERIOD_S, SCAN_TIMEOUT_S = 0.08, 3.0  # [s] 카메라 프로세스 검출 간격 (후속 작업 지시), 비압축 컬러 1프레임 대기 상한 (30 fps의 90프레임)
RAW_COLOR_TOPIC = "/camera/camera/color/image_raw"  # k1_intel_realsense_d436.md 3장, rgb8·bgr8. 스캔 때만 1프레임 구독 (2.76 MB × 30 Hz 상시 구독 금지)
COLOR_INFO_TOPIC = "/camera/camera/color/camera_info"  # k1_intel_realsense_d436.md 3장
COLOR_W, COLOR_H, COLOR_FOV_X, COLOR_FOV_Y, COLOR_STRIDE = 1280, 720, 89.4, 58.3, 4  # [px, deg] D436 RGB 해상도·실측 화각 (1장), 320×180 분할 간격
SYNTH_RGB = dict(desk=(215, 215, 210), green=(40, 165, 80), red=(200, 35, 35), blue=(35, 70, 200), dark=(30, 30, 30))  # 점검용 합성 영상 색
MOCK_SCENE = [(((0.48, 0.0, 0.8505), (0.06, 0.06, 0.0005), None), "green"), (((0.66, 0.0, 0.835), (0.30, 0.45, 0.015), None), "desk"),  # 점검용 0.85 m 책상
              (((0.46, 0.13, 0.88), (0.03, 0.03, 0.03), None), "red"), (((0.46, -0.13, 0.88), (0.03, 0.03, 0.03), None), "blue")]
def say(text):  # SSH가 끊겨 출력이 실패해도 균형 루프를 멈추지 않는다 (정지는 조종기 CH7).
    try: print(text, flush=True)
    except OSError: pass
def decode_depth_mm(encoding, width, height, step, is_bigendian, data):
    if encoding not in ("16UC1", "mono16") or width <= 0 or height <= 0 or step < width * 2 or len(data) < height * step: return None
    return np.frombuffer(data, dtype=np.uint8)[:height * step].reshape(height, step)[:, :width * 2].view(">u2" if is_bigendian else "<u2").copy()
def intrinsics_of(width, height, cam_info=None, fov=(DEPTH_FOV_X, DEPTH_FOV_Y)):  # (fx, fy, cx, cy, 출처). cam_info = (iw, ih, fx, fy, cx, cy)
    if cam_info and all(math.isfinite(v) and v > 0 for v in cam_info):
        iw, ih, fx, fy, cx, cy = cam_info; return fx * width / iw, fy * height / ih, cx * width / iw, cy * height / ih, "camera_info"
    fx, fy = (n / 2 / math.tan(math.radians(fov) / 2) for n, fov in zip((width, height), fov)); return fx, fy, (width - 1) / 2, (height - 1) / 2, "d436_fov"
def rot_y(a): return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
def pelvis_rot(grav):  # 골반 좌표계 중력 → 월드(yaw 0) 골반 자세. 순서 rot_x(roll) @ rot_y(pitch)라야 R.T @ [0,0,-1] == grav
    g = np.asarray(grav, float) / np.linalg.norm(grav); roll, pitch = math.asin(float(np.clip(-g[1], -1.0, 1.0))), math.atan2(g[0], -g[2]); c, s = math.cos(roll), math.sin(roll)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ rot_y(pitch)
def ground_frames(kin, q, grav, sole_z=SOLE_Z):  # 골반 원점 FK와 바닥 원점(양발 발목 중앙 접지면). +x는 양발 전방
    frames = kin.fk(q, pelvis_rot(grav))[0]
    fwd = sum(frames[f"{s}_ankle_roll_link"][0][:, 0] for s in ("left", "right")); yaw = math.atan2(fwd[1], fwd[0]); c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # 발 기준 방위: 골반 yaw 0 규약은 숙인 채 roll이 변하면 좌표계가 roll·tan(bow)만큼 돌아 목표가 흔들린다
    frames = {n: (turn @ r, turn @ p) for n, (r, p) in frames.items()}; feet = [frames[f"{s}_ankle_roll_link"] for s in ("left", "right")]
    return frames, np.array([*np.mean([p[:2] for _, p in feet], axis=0), min((p + r @ [0, 0, sole_z])[2] for r, p in feet)])
def cam_pose_ground(kin, q, grav, sole_z=SOLE_Z):  # 바닥 좌표계의 카메라 위치·자세와 자기 팔 6점
    frames, origin = ground_frames(kin, q, grav, sole_z); (r_h, p_h), arm_pts = frames["head_link"], []
    for side in ("left", "right"):
        r, p = frames[f"{side}_wrist_roll_rubber_hand"]; arm_pts += [frames[f"{side}_elbow_link"][1], p, p + r @ [HAND_TIP_X, 0, 0]]
    return p_h + r_h @ CAM_POS - origin, r_h, np.array(arm_pts) - origin
def detect_desk(depth_mm, intrinsics, p_cam, r_cam, arm_pts=None, max_bow_rad=math.radians(BOW_MAX_DEG), x_edge=TABLE_NEAR_M):
    fx, fy, cx, cy = intrinsics[:4]; d = depth_mm[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE].astype(np.float32) * 1e-3; ok = (d >= DEPTH_RANGE_M[0]) & (d <= DEPTH_RANGE_M[1])
    if min(d.shape) < 3 or ok.sum() < 60: return None
    us, vs = STRIDE // 2 + STRIDE * np.arange(d.shape[1]), STRIDE // 2 + STRIDE * np.arange(d.shape[0])[:, None]
    P = np.stack([d, -(us - cx) * d / fx, -(vs - cy) * d / fy], -1) @ r_cam.T + p_cam  # 광축 +Z = 머리 +x, 우 +X = -y, 하 +Y = -z
    if arm_pts is not None: ok &= ((P[..., None, :] - arm_pts) ** 2).sum(-1).min(-1) >= HAND_MASK_R ** 2  # 자기 팔·손 배제
    du, dv = P[:-2, 2:] - P[:-2, :-2], P[2:, :-2] - P[:-2, :-2]; cont = ok[:-2, :-2] & ok[:-2, 2:] & ok[2:, :-2] & ((du * du).sum(-1) < EDGE_STEP_SQ) & ((dv * dv).sum(-1) < EDGE_STEP_SQ)
    nrm = np.cross(dv, du); nz = np.abs(nrm[..., 2]) / np.maximum(1e-6, np.linalg.norm(nrm, axis=-1)); P0 = P[:-2, :-2]
    flat = cont & (nz >= NORMAL_Z_MIN) & (DESK_X_M[0] <= P0[..., 0]) & (P0[..., 0] <= DESK_X_M[1]) & (np.abs(P0[..., 1]) <= DESK_Y_HALF_M) \
        & (DESK_Z_M[0] <= P0[..., 2]) & (P0[..., 2] <= DESK_Z_M[1])
    cand = P0[flat]
    if len(cand) < MIN_INLIERS: return None
    hist = np.histogram(cand[:, 2], bins=np.linspace(*DESK_Z_M, 61))[0]  # 1 cm 간격
    win = hist[:-2] + hist[1:-1] + hist[2:]; k = int(win.argmax())
    if win[k] < MIN_INLIERS: return None
    mask = flat & (np.abs(P0[..., 2] - (DESK_Z_M[0] + (k + 1.5) * 0.01)) <= 0.025); inliers = P0[mask]
    if len(inliers) < MIN_INLIERS: return None
    x_near, x_far = np.percentile(inliers[:, 0], [5, 95]); y_lo, y_hi = np.percentile(inliers[:, 1], [10, 90])
    if x_far - x_near < MIN_SPAN_X or y_hi - y_lo < MIN_SPAN_Y: return None
    z_desk = float(np.median(inliers[:, 2])); # 하단 2행에 상판이 닿으면 앞끝이 화면 밖: 마지막으로 본 앞끝 x_edge를 유지하고, 3 cm(깊이 잡음 채터링 여유)보다 가까이 보일 때만 당긴다 (조정자 확정 2026-12-31)
    x_front = (min(float(x_near), TABLE_NEAR_M) if x_near < x_edge - 0.03 else float(x_edge)) if mask[-2:].any() else float(x_near)
    x_aim = float(max(TABLE_NEAR_M + WORK_INSET_M, min(x_front + WORK_INSET_M, 0.5 * (x_front + x_far)))); dep = math.atan2(p_cam[2] - z_desk, max(0.10, x_aim - p_cam[0]))
    return dict(z_m=z_desk, x_near_m=float(x_near), x_front_m=x_front, x_far_m=float(x_far), x_aim_m=x_aim,
                bow_goal_rad=float(np.clip(dep - AIM_BELOW_AXIS, 0.0, max_bow_rad)), n_inliers=int(len(inliers)), mask=mask)
def write_depth_png(path, depth_mm, inlier_mask=None):  # 212×120 RGB: 가까울수록 밝은 회색, 무효 검정, 상판 초록
    d = depth_mm[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE].astype(np.float32) * 1e-3; lo, hi = DEPTH_RANGE_M
    rgb = np.repeat(np.where((d >= lo) & (d <= hi), 255 - (d - lo) / (hi - lo) * 200, 0).astype(np.uint8)[..., None], 3, -1)
    if inlier_mask is not None: rgb[:inlier_mask.shape[0], :inlier_mask.shape[1]][inlier_mask] = (40, 230, 80)
    write_png(path, rgb.repeat(2, 0).repeat(2, 1))
def write_png(path, rgb):  # (H, W, 3) uint8 → PNG (순수 zlib)
    chunk = lambda tag, body: struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", rgb.shape[1], rgb.shape[0], 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in rgb))) + chunk(b"IEND", b""))
def save_view(png, depth_mm, det=None, color=None, jpg=None):  # 상판 오버레이 PNG와 원본 컬러 JPEG
    write_depth_png(png, depth_mm, det and det["mask"])
    if color: Path(jpg or Path(png).with_suffix(".jpg")).write_bytes(color)
class DeskEyes:  # 카메라 쪽: 영상 콜백과 자세 요청을 받아 검출·저장하고 회신 dict를 emit한다
    depth = cam_info = color = color_info = want = pose = intr = det = None; n_depth = 0  # want = (요청 번호, 마감 시각)
    def __init__(self, kin, log_dir, max_bow_rad, clock, emit):
        self.kin, self.log_dir, self.max, self.clock, self.emit, self.done, self.todo = kin, Path(log_dir), max_bow_rad, clock, emit, -math.inf, []
    def on_depth(self, m):  # 프레임은 모두 세되, 해석·검출은 WORKER_PERIOD_S마다(저장 대기 중이면 즉시)
        self.n_depth, now = self.n_depth + 1, self.clock()
        if now - self.done < WORKER_PERIOD_S - 1e-9 and not self.todo: return
        d = decode_depth_mm(m.encoding, m.width, m.height, m.step, m.is_bigendian, m.data)
        if d is None: return
        self.depth, self.done = d, now; self.det = self.detect(); self.reply(self.det); self.save()
    def on_cam_info(self, m):
        if m.width > 0 and m.height > 0 and m.k[0] > 0 and m.k[4] > 0: self.cam_info = (m.width, m.height, float(m.k[0]), float(m.k[4]), float(m.k[2]), float(m.k[5]))
    def on_color(self, m):
        if len(m.data) > 0: self.color = bytes(m.data)
    def on_color_info(self, m):
        if m.width > 0 and m.height > 0 and m.k[0] > 0 and m.k[4] > 0: self.color_info = (m.width, m.height, float(m.k[0]), float(m.k[4]), float(m.k[2]), float(m.k[5]))
    def on_rgb(self, m):  # 요청받은 동안의 첫 비압축 프레임 1장만 쓴다
        if not self.want: return
        import desk_push as P
        rgb = P.decode_rgb(m.encoding, m.width, m.height, m.step, m.data)
        if rgb is None: return self.answer(f"컬러 영상 형식 오류: {m.encoding} {m.width}×{m.height}")
        if self.depth is None or self.clock() - self.done > FRESH_DEPTH_S: return self.answer("깊이 영상 수신 없음")
        self.answer(**P.scan_scene(self.kin, rgb, self.depth, self.cam_info, self.color_info, self.pose, self.max, self.log_dir))
    def answer(self, error=None, z_desk=None, png=None, green=None, red=None, blue=None):
        self.emit(dict(seq=0, saved=None, scan=dict(id=self.want[0], error=error, z_desk=z_desk, png=png, green=green, red=red, blue=blue))); self.want = None
    def tick(self):
        if self.want and self.clock() > self.want[1]: self.answer(f"컬러 영상 수신 없음 ({SCAN_TIMEOUT_S:.0f} s): {RAW_COLOR_TOPIC}")
    def detect(self):
        if self.pose is None: return None
        p_cam, r_cam, arm_pts = cam_pose_ground(self.kin, self.pose["q"], self.pose["grav"]); *intr, self.intr = intrinsics_of(self.depth.shape[1], self.depth.shape[0], self.cam_info)
        return detect_desk(self.depth, intr, p_cam, r_cam, arm_pts, self.max, self.pose["x_edge"])
    def reply(self, det, saved=None):  # mask는 보내지 않는다. epoch는 어느 요청(재탐색 전·후)의 자세로 검출했는지 알린다
        self.emit(dict(seq=self.n_depth, epoch=self.pose and self.pose["epoch"], intr=self.intr, det=det and {k: round(v, 4) for k, v in det.items() if k != "mask"}, saved=saved))
    def request(self, msg):
        self.pose = msg
        if msg.get("scan"): self.want = (msg["scan_id"], self.clock() + SCAN_TIMEOUT_S)
        if msg["save"]: self.todo.append(msg["save"])
        self.save()
    def save(self):
        while self.todo and self.depth is not None and self.pose:
            kind, det = self.todo.pop(0), self.det or self.detect(); png = self.log_dir / ("desk_dryrun_depth.png" if kind == "dryrun" else f"desk_locked_{time.strftime('%Y%m%d_%H%M%S')}.png")
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True); save_view(png, self.depth, det, self.color, png.with_name("desk_dryrun_rgb.jpg") if kind == "dryrun" else None)
            except OSError as ex: print(f"[경고] 테이블 증거 저장 실패: {ex!r}", file=sys.stderr)
            else: self.reply(det, str(png))
class DeskLink:  # 제어 쪽 끝: 자식 프로세스와 비차단 파이프(cmd), 점검용은 같은 프로세스의 local(DeskEyes). 어느 호출도 막히지 않는다.
    stamp = det = intr = saved = scan = epoch = proc = local = None; seq, buf = 0, b""
    def __init__(self, clock, cmd=None):
        self.clock = clock
        if cmd:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)  # 터미널 신호는 부모만 받는다
            for pipe in (self.proc.stdin, self.proc.stdout): os.set_blocking(pipe.fileno(), False)
    def send(self, msg):
        if not self.proc: return self.local.request(msg) or True
        try: os.write(self.proc.stdin.fileno(), (json.dumps(msg) + "\n").encode())
        except (OSError, ValueError): return False  # 파이프 가득·자식 종료: 다음 틱에 다시
        return True
    def feed(self, reply):  # stamp = 새 깊이 회신을 받은 제어 쪽 시각
        if reply.get("scan"): self.scan = reply["scan"]
        if reply["saved"]: self.saved = (reply["saved"], reply["det"])
        if reply["seq"] > self.seq: self.seq, self.stamp, self.det, self.epoch, self.intr = reply["seq"], self.clock(), reply["det"], reply["epoch"], reply["intr"]
    def poll(self):
        if not self.proc: return
        try: chunk = os.read(self.proc.stdout.fileno(), 65536)
        except (OSError, ValueError): return
        *lines, self.buf = (self.buf + chunk).split(b"\n")
        for line in lines:
            try: self.feed(json.loads(line))
            except (ValueError, KeyError, TypeError): pass
    def sleep(self, seconds):  # 10 ms마다 파이프를 비우며 잔다 (수신 시각이 밀려 낡은 영상이 새것으로 보이지 않게)
        end = time.monotonic() + seconds
        while True:
            self.poll()
            if (left := end - time.monotonic()) <= 0: return
            time.sleep(min(left, 0.01))
    def close(self):  # stdin EOF → SIGTERM → 1.5 s → SIGKILL: 좀비·고아 없음
        if not self.proc: return
        self.proc.stdin.close(); self.proc.terminate()
        try: self.proc.wait(1.5)
        except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.proc.stdout.close()
class DeskTracker:  # DESK_SEARCH → HOLD_DESK → BOW_UP. send()는 매 틱, step()은 탐색·유지 중 매 틱 부른다.
    def __init__(self, max_bow_rad=math.radians(BOW_MAX_DEG)):
        self.max, self.used, self.sent, self.ask, self.epoch = max_bow_rad, 0, -math.inf, None, 0; self.reset()
    def reset(self):
        self.state, self.goal, self.why, self.det, self.last, self.epoch = "DESK_SEARCH", self.max, None, None, None, self.epoch + 1
        self.hits, self.z, self.lost_from, self.stale, self.saved, self.x_edge = 0, None, None, False, False, TABLE_NEAR_M
    def send(self, now, link, q, grav, save=None):  # 최신 자세를 LOOK_S 간격으로(저장 요청은 즉시) 카메라 쪽에 보낸다
        self.ask = save or self.ask
        if not self.ask and now - self.sent < LOOK_S - 1e-9: return
        msg = dict(q=np.round(q, 5).tolist(), grav=np.round(grav, 5).tolist(), x_edge=round(self.x_edge, 4), epoch=self.epoch, save=self.ask)
        if link.send(msg): self.sent, self.ask = now, None
    def step(self, now, bow_cmd, link):  # 재탐색(reset) 뒤의 자세로 검출한 새 회신만 반영한다
        new, self.used = link.seq != self.used and link.epoch == self.epoch, link.seq
        if new:
            self.det = link.det
            if self.det: self.last, self.x_edge = self.det, self.det["x_front_m"]
        return self.update(now, bow_cmd, link.stamp, new)
    def report(self, log_dir, phase, bow_cmd, bow_meas, intr, refresh):
        """첫 수렴 때 증거 영상 저장을 요청하고, 다른 모듈이 읽는 desk_state.json을 갱신한다."""; path = Path(log_dir) / "desk_state.json"
        if phase == "HOLD_DESK" and not self.saved and self.det and abs(bow_meas - bow_cmd) <= CONVERGED_RAD and abs(self.goal - bow_cmd) <= 1e-6:  # 명령 이동도 끝난 화면
            self.saved, self.ask = True, "locked"
        elif not (refresh and self.last and (phase == "HOLD_DESK" or path.exists())): return
        body = dict(phase=phase, z_desk_m=self.last["z_m"], x_near_m=self.last["x_near_m"], x_aim_m=self.last["x_aim_m"],
                    bow_cmd_deg=math.degrees(bow_cmd), bow_meas_deg=math.degrees(bow_meas), intr_source=intr)
        path.with_suffix(".tmp").write_text(json.dumps(body)); path.with_suffix(".tmp").replace(path)  # 읽는 쪽이 반쪽 파일을 보지 않게
    def update(self, now, bow_cmd, depth_stamp, new_frame=False):  # new_frame이면 직전 look() 결과를 반영한다
        if self.state == "BOW_UP": return self.state
        self.stale = depth_stamp is None or now - depth_stamp > FRESH_DEPTH_S
        if self.stale:  # 깊이 두절: 마지막 목표 동결 (탐색 중이면 지금 각도에서 멈춘다)
            self.hits, self.lost_from = 0, None
            if self.state == "DESK_SEARCH": self.goal = bow_cmd
            return self.state
        det = self.det if new_frame else None
        if self.state == "DESK_SEARCH":
            self.goal = self.max
            if det:
                self.hits = self.hits + 1 if self.hits and abs(det["z_m"] - self.z) <= 0.05 else 1; self.z, self.lost_from = det["z_m"], None
                if self.hits >= LOCK_FRAMES: self.state, self.goal = "HOLD_DESK", det["bow_goal_rad"]
                return self.state
            if new_frame: self.hits = 0
            if self.hits or bow_cmd < self.max - 1e-3: return self.state
            limit, why, new_frame = NO_DESK_HOLD_S, "전방 테이블 미감지", True
        elif det:
            if abs(det["bow_goal_rad"] - self.goal) > DEADBAND_RAD: self.goal = (1 - EMA_ALPHA) * self.goal + EMA_ALPHA * det["bow_goal_rad"]
            self.lost_from = None; return self.state
        else: limit, why = LOST_S, "테이블 사라짐"
        if self.lost_from is None: self.lost_from = now if new_frame else None
        elif now - self.lost_from >= limit - 1e-9: self.state, self.goal, self.why = "BOW_UP", 0.0, why
        return self.state
def synth_depth(p_cam, r_cam, boxes=(), cylinders=(), floor=True):
    """점검용 합성 848×480 깊이 [mm]. STRIDE 격자 광선만 계산해 블록으로 채운다. boxes=(중심, 반크기, 회전|None), cylinders=(x, y, r, z0, z1)."""; fx, fy, cx, cy, _ = intrinsics_of(DEPTH_W, DEPTH_H)
    us, vs = np.meshgrid(np.arange(STRIDE // 2, DEPTH_W, STRIDE), np.arange(STRIDE // 2, DEPTH_H, STRIDE))
    ray, best = np.stack([np.ones(us.shape), -(us - cx) / fx, -(vs - cy) / fy], -1) @ r_cam.T, np.full(us.shape, np.inf)  # 광축 성분 1 → t = 깊이
    hit = lambda t, ok: np.minimum(best, np.where(ok & (t > 0), t, np.inf), out=best)
    with np.errstate(divide="ignore", invalid="ignore"):
        if floor: hit(-p_cam[2] / ray[..., 2], ray[..., 2] < 0)
        for center, half, rot in boxes:
            rot = np.eye(3) if rot is None else rot; o, v = (p_cam - center) @ rot, ray @ rot; t1, t2 = (-np.asarray(half) - o) / v, (np.asarray(half) - o) / v
            near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1); hit(near, near <= far)
        for x, y, r, z0, z1 in cylinders:
            ox, oy = p_cam[0] - x, p_cam[1] - y; a, b = (ray[..., :2] ** 2).sum(-1), 2 * (ox * ray[..., 0] + oy * ray[..., 1])
            t = (-b - np.sqrt(b * b - 4 * a * (ox * ox + oy * oy - r * r))) / (2 * a); z = p_cam[2] + t * ray[..., 2]
            hit(t, (z >= z0) & (z <= z1))
    mm = np.where(best < 60.0, best * 1000.0, 0).astype(np.uint16)
    return mm.repeat(STRIDE, 0).repeat(STRIDE, 1)
def synth_rgb(p_cam, r_cam, items):
    """점검용 합성 1280×720 RGB. items = [(상자, 색)], 면 방향에 따라 명암을 준다. 겹친 거리면 앞 항목이 이긴다."""
    fx, fy, cx, cy, _ = intrinsics_of(COLOR_W, COLOR_H, fov=(COLOR_FOV_X, COLOR_FOV_Y)); step = COLOR_STRIDE
    us, vs = np.meshgrid(np.arange(step // 2, COLOR_W, step), np.arange(step // 2, COLOR_H, step))
    ray, best, img = np.stack([np.ones(us.shape), -(us - cx) / fx, -(vs - cy) / fy], -1) @ r_cam.T, np.full(us.shape, np.inf), np.full((*us.shape, 3), 90, np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        for (center, half, rot), color in items:
            rot = np.eye(3) if rot is None else rot; o, v = (p_cam - center) @ rot, ray @ rot; t1, t2 = (-np.asarray(half) - o) / v, (np.asarray(half) - o) / v
            enter = np.minimum(t1, t2); near, far = enter.max(-1), np.maximum(t1, t2).min(-1); ok = (near <= far) & (near > 0) & (near < best)
            img[ok], best[ok] = (np.array(color) * np.array([0.7, 0.55, 1.0])[enter.argmax(-1)[ok]][:, None]).astype(np.uint8), near[ok]
    return img.repeat(step, 0).repeat(step, 1)
def feed_synth(eyes, p_cam, r_cam, items):  # 점검용: 합성 깊이·CameraInfo·JPEG 표지, 스캔 요청 중이면 비압축 컬러까지 넣는다
    info = lambda w, h, fov: NS(width=w, height=h, k=(lambda f: [f[0], 0, f[2], 0, f[1], f[3], 0, 0, 1])(intrinsics_of(w, h, fov=fov)))
    eyes.on_depth(NS(encoding="16UC1", width=DEPTH_W, height=DEPTH_H, step=2 * DEPTH_W, is_bigendian=0, data=synth_depth(p_cam, r_cam, [box for box, _ in items]).tobytes()))
    eyes.on_cam_info(info(DEPTH_W, DEPTH_H, (DEPTH_FOV_X, DEPTH_FOV_Y))); eyes.on_color(NS(data=b"\xff\xd8\xff\xd9"))
    if eyes.want:
        eyes.on_color_info(info(COLOR_W, COLOR_H, (COLOR_FOV_X, COLOR_FOV_Y)))
        eyes.on_rgb(NS(encoding="rgb8", width=COLOR_W, height=COLOR_H, step=3 * COLOR_W, data=synth_rgb(p_cam, r_cam, items).tobytes()))
def desk_tick(cam, machine, now, q, grav, locked=False):  # 자세를 카메라 프로세스에 보내고, 회신의 목표·상태를 숙임 단계에 반영한다.
    desk = machine.desk; desk.send(now, cam, q, grav)
    if cam.saved:
        (png, det), cam.saved = cam.saved, None; say(f"[고정] 테이블 시야 확보 완료: 상판 {det and det['z_m']} m, 숙임 {math.degrees(math.atan2(grav[0], -grav[2])):.1f}° ({png}). stand=직립, auto=재탐색")
    if locked or machine.phase not in ("DESK_SEARCH", "HOLD_DESK"): return  # 밀기 중에는 숙임 목표를 갱신하지 않는다
    was_stale, state = desk.stale, desk.step(now, machine.bow_cmd, cam); machine.goal = desk.goal
    if desk.stale and not was_stale: say("[경고] D436 깊이 두절: 마지막 목표각 동결")
    if state != machine.phase:
        machine.phase, machine.t = state, 0.0
        if desk.why: say(f"[자율] {desk.why} → 직립 복귀")
def desk_report(cam, machine, log_dir, bow, refresh):  # 저장 실패로 균형 루프를 멈추지 않는다.
    try: machine.desk.report(log_dir, machine.phase, machine.bow_cmd, bow, cam.intr, refresh)
    except OSError as ex: say(f"[경고] 테이블 증거 저장 실패: {ex!r}")
def desk_dryrun_summary(io, desk, dt):
    s, cam = io.sensors, io.sensors.cam
    if not cam.seq: return say("[드라이런] D436 깊이 수신 0회 (토픽·QoS를 확인하세요)")
    cam.saved, end, save = None, io.now() + 0.3, "dryrun"  # [s] 저장 회신 대기 (후속 작업 지시)
    while not (cam.saved and cam.saved[0].endswith("desk_dryrun_depth.png")) and io.now() < end: desk.send(io.now(), cam, s.js[1], s.imu[2], save); io.sleep(dt); save = None
    png, det = cam.saved or ("응답 없음", None); say(f"[드라이런] 깊이 수신 {cam.seq}회, 내부 파라미터 {cam.intr}, z_desk={det['z_m'] if det else '미감지'}, 저장 {png}")
def desk_check(attempt, B, tmp, dt):  # 점검 7: MuJoCo 물리 + v1 RL + 합성 D436 깊이 폐루프. 상자는 바닥 좌표계.
    top = lambda z, x0=0.36, x1=0.96: [(((x0 + x1) / 2, 0.0, z - 0.015), ((x1 - x0) / 2, 0.45, 0.015), None)]; fy, cy = intrinsics_of(DEPTH_W, DEPTH_H)[1::2]
    def closed_loop(name, desk, end, change=lambda io, t: None):
        (env := B.V.K1VLAEnv("push")).reset(B.V.TABLE_Z[0], True, np.random.default_rng(0)); inject = lambda io, t: signal.raise_signal(signal.SIGINT) if abs(t - end) < dt / 2 else change(io, t)
        result, _ = attempt(["--auto-desk", "--log-dir", str(tmp / name)], inject, env=env, desk=desk); assert not isinstance(result, str) and env.reason is None and result.why is None, (name, result, env.reason)
        return env, result, [json.loads(line) for line in Path(result.log).read_text().splitlines()]
    bows = {}
    for name, z, x0, x1, extra in (("낮은 탁자", 0.65, 0.36, 0.96, []), ("표준 책상", 0.73, 0.36, 0.96, [((0.62, -0.15, 0.79), (0.03, 0.03, 0.06), None)]),
                                   ("높은 작업대", 0.85, 0.36, 0.96, []), ("먼 책상", 0.73, 0.58, 1.10, [])):
        env, result, rows = closed_loop(name, top(z, x0, x1) + extra, 20.0); hold, state = [r for r in rows if r["phase"] == "HOLD_DESK"], json.loads((tmp / name / "desk_state.json").read_text())
        jitter, bows[name] = math.degrees(np.std([r["goal"] for r in hold if r["t"] > 15.0])), math.degrees(rows[-1]["bow"])
        head = env.d.body("head_link"); r_h = head.xmat.reshape(3, 3); eye = head.xpos + r_h @ CAM_POS - [env.ankle_x, 0, 0]
        rows_v = [(cy - fy * cam[2] / cam[0]) / DEPTH_H for cam in (r_h.T @ (np.array(point) - eye) for point in ((x0 + WORK_INSET_M, 0, z), (x0 + WORK_INSET_M, 0, z + 0.10)))]
        print(f"[점검 7-①] {name} z={z:.2f}: 측정 {state['z_desk_m']:.3f} m, 숙임 {bows[name]:.1f}°, 목표 떨림 {jitter:.2f}°, 화면 세로 상판 {rows_v[0]:.0%} / 물체(+10 cm) {rows_v[1]:.0%}")
        assert result.phase == "HOLD_DESK" and rows[-1]["phase"] == "HOLD_DESK" and hold[-1]["t"] - hold[0]["t"] > 10 and abs(state["z_desk_m"] - z) < 0.02 and jitter < 0.3, (name, state)
        assert all(0.25 <= v <= 0.92 for v in rows_v) and list((tmp / name).glob("desk_locked_*.png")) and list((tmp / name).glob("desk_locked_*.jpg")), (name, rows_v)
    assert bows["낮은 탁자"] - bows["표준 책상"] >= 4.5 and bows["표준 책상"] - bows["높은 작업대"] >= 4.5, bows; change = lambda io, t: setattr(io, "desk", top(0.65) if t < 14 else top(0.85) if t < 24 else [])
    env, result, rows = closed_loop("동적", top(0.65), 38.0, change); low, high = (math.degrees([r for r in rows if a < r["t"] < b][-1]["bow"]) for a, b in ((0, 14), (0, 24)))
    up = next(r["t"] for r in rows if r["phase"] == "BOW_UP")
    assert low - high >= 5 and {r["phase"] for r in rows if 14 < r["t"] < 24} == {"HOLD_DESK"} and 25.8 < up < 26.4 and result.phase == "HOLD_STAND" and abs(rows[-1]["bow_cmd"]) < 1e-9, (low, high, up, result)
    print(f"[점검 7-②] 책상 0.65→0.85 m: 숙임 {low:.1f}°→{high:.1f}° 재고정, 24 s에 책상 제거 → {up:.1f} s BOW_UP → HOLD_STAND, 낙상 0"); env, result, rows = closed_loop("없음", [], 17.0)
    peak, up = max(r["bow_cmd"] for r in rows), next(r["t"] for r in rows if r["phase"] == "BOW_UP")
    assert abs(math.degrees(peak) - BOW_MAX_DEG) < 0.05 and result.phase == "HOLD_STAND" and "HOLD_DESK" not in {r["phase"] for r in rows} and abs(rows[-1]["bow_cmd"]) < 1e-9, (peak, result)
    print(f"[점검 7-③] 책상 없음: {math.degrees(peak):.1f}° 탐색 → {up:.1f} s BOW_UP → HOLD_STAND, 낙상 0\n[점검 7-④] desk_locked_*.png/.jpg, desk_state.json 생성 확인")
def self_check():
    for pitch, roll in ((p, r) for p in np.radians([-20, 0, 25, 58, 80]) for r in np.radians([-15, 0, 7, 30])):
        g = np.array([math.sin(pitch) * math.cos(roll), -math.sin(roll), -math.cos(pitch) * math.cos(roll)])
        assert np.abs(pelvis_rot(g).T @ [0, 0, -1] - g).max() <= 1e-12
    for big, dtype in ((0, "<u2"), (1, ">u2")):
        raw = np.array([[1, 500, 65535], [7, 8, 9]], dtype)
        data = b"".join(row.tobytes() + b"\xee\xee" for row in raw)  # step 패딩 2바이트
        assert np.array_equal(decode_depth_mm("16UC1", 3, 2, 8, big, data), raw)
        assert decode_depth_mm("32FC1", 3, 2, 8, big, data) is None and decode_depth_mm("16UC1", 3, 2, 8, big, data[:-1]) is None
    intr, p = intrinsics_of(DEPTH_W, DEPTH_H), np.array([0.045, 0.0, 1.277])  # 직립 K1 카메라 위치 (URDF 순기구학)
    look = lambda bow, arms=None, **scene: detect_desk(synth_depth(p, rot_y(math.radians(bow)), **scene), intr, p, rot_y(math.radians(bow)), arms)
    top = [((0.66, 0.0, 0.715), (0.30, 0.45, 0.015), None)]
    found = look(30, boxes=top)
    assert found and abs(found["z_m"] - 0.73) < 0.02, found
    wall, person = [((1.02, 0.0, 1.0), (0.02, 2.0, 1.0), None)], [(0.68, 0.0, 0.22, 0.0, 1.65)]
    chair = [((0.75, 0.0, 0.72), (0.02, 0.25, 0.30), rot_y(math.radians(20)))]  # 수직에서 20° 젖힌 등받이
    arms = np.array([(x, s * y, 0.80) for s in (1, -1) for x, y in ((0.30, 0.19), (0.45, 0.20), (0.53, 0.20))])
    hands = [((0.45, s * 0.20, 0.79), (0.10, 0.05, 0.01), None) for s in (1, -1)]
    for bow in (0, 15, 30, 45):
        assert look(bow, boxes=wall) is None and look(bow, cylinders=person) is None and look(bow, boxes=chair) is None, bow
    assert look(30, boxes=hands) is not None and look(30, arms, boxes=hands) is None  # 마스크가 없으면 손이 상판으로 잡히는 장면
    with tempfile.TemporaryDirectory() as name:
        write_depth_png(Path(name) / "d.png", synth_depth(p, rot_y(0.5), boxes=top), found["mask"])
        png = (Path(name) / "d.png").read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (212, 120)
    depth, start = synth_depth(p, rot_y(math.radians(30)), boxes=top), time.perf_counter()
    for _ in range(100): detect_desk(depth, intr, p, rot_y(math.radians(30)), arms)
    ms = (time.perf_counter() - start) * 10
    assert ms < 3.0, ms
    print(f"[desk_gaze 점검] 통과: 중력 왕복 1e-12, 깊이 해석·PNG, 상판 z={found['z_m']:.3f} 검출, 벽·사람·의자 등받이·자기 손 오검출 0, detect_desk {ms:.2f} ms/frame")
def worker_cmd(mode, files, log_dir, max_bow_deg):  # files = (urdf, k1_config, safety_config)
    flags = [x for flag, path in zip(("--urdf", "--k1-config", "--safety-config"), files) for x in (flag, str(path))]
    return [sys.executable, "-u", str(Path(__file__).resolve()), mode, *flags, "--log-dir", str(log_dir), "--max-bow-deg", str(max_bow_deg)]
def worker(argv, mock):  # 카메라 프로세스: stdin 자세 요청 → stdout 검출 회신 (줄 단위 JSON, 양방향 비차단). stdin EOF면 끝난다.
    from real_k1_bow import Kin
    opt, late, buf = dict(zip(argv[::2], argv[1::2])), [], [b""]
    out = os.dup(1); os.dup2(2, 1)  # 라이브러리 출력이 프로토콜에 섞이지 않게 fd 1은 stderr로
    os.set_blocking(out, False); os.set_blocking(0, False)
    def emit(reply):  # 파이프가 차면 검출 회신은 버리고 저장 회신만 남긴다
        late.append(reply)
        while late:
            try: os.write(out, (json.dumps(late[0]) + "\n").encode())
            except BlockingIOError: late[:] = [r for r in late if r["saved"] or r.get("scan")]; return
            late.pop(0)
    kin = Kin(opt["--urdf"], opt["--k1-config"], opt["--safety-config"])
    eyes = DeskEyes(kin, opt["--log-dir"], math.radians(float(opt["--max-bow-deg"])), time.monotonic, emit)
    def drain():  # False = 부모가 파이프를 닫았다
        try: chunk = os.read(0, 65536)
        except BlockingIOError: return True
        *lines, buf[0] = (buf[0] + chunk).split(b"\n")
        for line in lines: eyes.request(json.loads(line))
        return bool(chunk)
    if mock:
        while drain():
            pose = eyes.pose or dict(q=kin.ready, grav=[0, 0, -1])
            feed_synth(eyes, *cam_pose_ground(kin, pose["q"], pose["grav"])[:2], [(box, SYNTH_RGB[c]) for box, c in MOCK_SCENE])
            time.sleep(1 / 30)
        return
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    class ReadOnlyNode(Node):
        def create_publisher(self, msg_type, topic, *a, **k):
            if topic != "/parameter_events": raise RuntimeError(f"발행자 생성 차단: {topic}")
            return super().create_publisher(msg_type, topic, *a, **k)
    rclpy.init()
    node, executor = ReadOnlyNode("k1_desk_gaze", enable_rosout=False, start_parameter_services=False), SingleThreadedExecutor()
    qos, raw = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=1), None
    for kind, topic, callback in ((Image, DEPTH_TOPIC, eyes.on_depth), (CameraInfo, DEPTH_INFO_TOPIC, eyes.on_cam_info), (CompressedImage, COLOR_TOPIC, eyes.on_color),
                                  (CameraInfo, COLOR_INFO_TOPIC, eyes.on_color_info)):
        node.create_subscription(kind, topic, callback, qos)
    executor.add_node(node)
    try:
        while rclpy.ok() and drain():
            executor.spin_once(timeout_sec=0.02); eyes.tick()
            if eyes.want and raw is None: raw = node.create_subscription(Image, RAW_COLOR_TOPIC, eyes.on_rgb, qos)
            elif raw is not None and not eyes.want: node.destroy_subscription(raw); raw = None  # 1프레임 받으면 바로 해제
    except ExternalShutdownException: pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
def balanced_q(kin, bow):  # 점검용: CoM이 발 위에 오는 실제 균형 자세 (명령값 command_v1·v2는 보상 토크가 섞여 카메라가 앞으로 나간다)
    a0, a1, f0, arms = 0.0, 0.05, kin.pose(bow, kin.ready[kin.arm], 0.0)[0], kin.ready[kin.arm]
    for _ in range(20):
        f1, q = kin.pose(bow, arms, a1)[:2]
        if abs(f1) < 1e-6 or f1 == f0: break
        a0, a1, f0 = a1, a1 - f1 * (a1 - a0) / (f1 - f0), f1
    return q
def pipe_check():  # 실제 자식 프로세스(--mock-worker)와 비차단 파이프 왕복
    from real_k1_bow import FILES, Kin, find_official
    files = [find_official(key) for key in FILES]
    kin, tracker, bow, cost = Kin(*files), DeskTracker(), 0.0, []
    with tempfile.TemporaryDirectory() as name:
        link, end = DeskLink(time.monotonic, worker_cmd("--mock-worker", files, name, BOW_MAX_DEG)), time.monotonic() + 30
        def tick(save=None):
            q, grav = balanced_q(kin, bow), [math.sin(bow), 0, -math.cos(bow)]  # 순기구학은 파이프 시간에서 뺀다
            start, now = time.perf_counter(), time.monotonic()
            link.poll()
            tracker.send(now, link, q, grav, save)
            cost.append(time.perf_counter() - start)
            time.sleep(0.01)
        try:
            while not link.seq and time.monotonic() < end: link.sleep(0.01)
            assert link.seq >= 1 and link.det is None, "자세를 보내기 전에도 첫 깊이 회신이 와야 한다"
            while not link.saved and time.monotonic() < end:
                tick()
                state = tracker.step(time.monotonic(), bow, link)
                bow += min(max(tracker.goal - bow, -0.002), 0.0025)  # 100 Hz에서 0.20·0.25 rad/s
                tracker.report(name, state, bow, bow, link.intr, False)
            png = Path(link.saved[0])
            assert tracker.state == "HOLD_DESK" and png.name.startswith("desk_locked_") and png.exists() and png.with_suffix(".jpg").exists(), (tracker.state, link.saved)
            z, link.saved, end = link.saved[1]["z_m"], None, time.monotonic() + 0.3
            tick("dryrun")
            while not link.saved and time.monotonic() < end: tick()
            assert link.saved and Path(link.saved[0]).name == "desk_dryrun_depth.png" and (Path(name) / "desk_dryrun_rgb.jpg").exists(), link.saved
            msg, end = dict(q=np.round(balanced_q(kin, bow), 5).tolist(), grav=[math.sin(bow), 0, -math.cos(bow)], x_edge=tracker.x_edge, epoch=tracker.epoch, save=None, scan="all", scan_id=7), time.monotonic() + 5
            assert link.send(msg)
            while not link.scan and time.monotonic() < end: link.sleep(0.01)
            scan = link.scan
            assert scan and scan["id"] == 7 and not scan["error"] and Path(scan["png"]).name.startswith("push_scan_") and Path(scan["png"]).exists(), scan
            off = {c: math.dist(scan[c][:2], next(box[0][:2] for box, name in MOCK_SCENE if name == c)) for c in ("green", "red", "blue")}
            assert max(off.values()) < 0.015, off
            os.kill(link.proc.pid, signal.SIGSTOP)  # 자식이 멈춰 파이프가 가득 차도 부모는 막히지 않아야 한다
            tracker.ask = None
            full = [link.send(dict(q=[0.0] * 23, grav=[0, 0, -1], x_edge=0.36, epoch=1, save=None)) for _ in range(2000)]
            tick()
        finally: link.close()  # 멈춘 자식은 SIGTERM에 답하지 않으므로 SIGKILL 경로까지 확인한다
        assert not all(full) and link.proc.poll() is not None and np.percentile(cost, 99) < 0.5e-3 and abs(z - 0.85) < 0.005, (link.proc.poll(), max(cost), z)
    print(f"[desk_gaze 점검] 자식 프로세스 파이프: 첫 회신, HOLD_DESK(z={z:.3f}) 저장, dryrun 저장, scan all 3D 오차 최대 {max(off.values()) * 100:.1f} cm·PNG, 파이프 포화 비차단, 종료 확인, 틱당 파이프 처리 99% {np.percentile(cost, 99) * 1e3:.3f} ms·최대 {max(cost) * 1e3:.3f} ms")
if __name__ == "__main__":
    if sys.argv[1:2] in (["--ros-worker"], ["--mock-worker"]): worker(sys.argv[2:], sys.argv[1] == "--mock-worker")
    elif sys.argv[1:] == ["--self-check"]: self_check(), pipe_check()
    else: raise SystemExit("사용법: python3 desk_gaze.py --self-check | --ros-worker ... | --mock-worker ...")
