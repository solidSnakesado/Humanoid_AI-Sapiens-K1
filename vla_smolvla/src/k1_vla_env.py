"""K1 자립 직립·고관절 숙임 MuJoCo VLA 환경 (갠트리 없음).

행동/상태 11차원 = [상체 숙임각 bow, 왼팔 5, 오른팔 5] [rad]. 다리는 이 파일의 저수준 제어가 맡는다.
수치 근거: docs/k1_official_params.md, docs/vla_param_basis.md (아래 '공식'은 ai_sapiens 커밋 5e3857c).
"""

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # 오프스크린 렌더링 전용 (GUI 없음)
import mink
import mujoco
import numpy as np
import yaml

WS = Path(__file__).resolve().parents[1]  # 작업 폴더 기준 상대 경로
_pick = lambda env, *cands: Path(os.environ[env]) if env in os.environ else next((p for p in cands if p.exists()), cands[-1])
ROOT = _pick("K1_AI_SAPIENS_DIR", WS / "assets/ai_sapiens", WS.parent / "k1_teleop_ws/ai_sapiens", Path.home() / "k1_teleop_ws/ai_sapiens")  # 읽기 전용 공식 저장소
SCENE = ROOT / "ai_sapiens_description/mujoco/k1_rev3/scene.xml"  # 공식 k1.xml + 바닥 plane (갠트리 없음)
CONFIG = ROOT / "ai_sapiens_sim2real/config/k1_config.yaml"
URDF = ROOT / "ai_sapiens_description/urdf/k1_rev3/k1.urdf"
SAFETY = ROOT / "ai_sapiens_controllers/ai_sapiens_safety_controller/config/k1_rev3.yaml"

FPS = 30  # D436 RGB 30 fps (vla_param_basis.md 1장)
CAM_POS = (0.08316, 0.0, 0.13150)  # head_link 기준 바이저 전면 [m] (k1_cam_cfg.py VISOR_OFFSET_POS, K1 CAD 실측)
CAM_FOVY = 58.3  # D436 RGB 실측 수직 화각 [deg] (k1_intel_realsense_d436.md)
CAM_W, CAM_H = 640, 360  # D436 1280x720의 1/2
DEPTH_MAX_M = 1.5  # [m] 사용자 승인 2026-12-30: 실물 D436 고신뢰 0.20~1.50 m, K1 조작 거리 0.30~1.15 m

TORQUE_QC080 = 72.6  # [N·m] K1 공식 하드웨어 문서 (Humanoid AGENTS.md 3장)
TORQUE_QC060 = 30.0  # [N·m] 위와 동일
ELBOW_MAX = 1.45  # [rad] 팔꿈치 역꺾임 방지 (k1_ik.py)
# 어깨 pitch/roll/yaw 작업 범위 [rad] (k1_ik.py, 왼팔 기준. 오른팔은 roll·yaw 부호 반전)
SHOULDER_RANGE = {"pitch": (-3.0, 0.6), "roll": (0.0, 1.50), "yaw": (-1.80, 0.35)}
BOW_MAX = np.radians(60.0)  # 게이트 검증 범위 상한 (작업 지시 2단계)
BALANCE_GAIN = 10.0  # 발목 CoM 피드백 g: 시뮬레이션 자립 모사용, 사용자 승인 2026-12-29. K1 실물에서 미검증
# 블록이 광축 아래에 보일 각도: 지시 예시(x=0.44에서 0.80 m→42°, 0.65 m→58°)의 실측 20.0°·16.1° 평균
AIM_BELOW_AXIS = np.radians(18.0)
TILT_FAILSAFE = 2.0  # [rad] 공식 sim2real 자세 이탈 failsafe (mode_controller.cpp limit_angle)

BLOCK = 0.06  # 블록 한 변 [m] (G1 BlockStacking 4~6 cm 상한, vla_param_basis.md)
BLOCK_MASS = 0.2  # [kg] K1 승인 무게 범위 0.1~2.0 kg (작업 지시 2단계)
FRICTION = 0.5  # K1 승인 마찰 (작업 지시 2단계)
TABLE_Z = (0.65, 0.80)  # 윗면 높이 [m] (vla_param_basis.md 4장)
BLOCK_X, BLOCK_Y = (0.40, 0.48), (0.10, 0.16)  # 블록 배치 x, |y| [m] (작업 지시 2단계)
# 탁자 크기는 배치 영역 + 블록 한 변 여유로 유도
TABLE_FRONT, TABLE_BACK, TABLE_HALF_Y = BLOCK_X[0] - BLOCK, BLOCK_X[1] + BLOCK, BLOCK_Y[1] + BLOCK
HAND_SITE = (0.1525, 0.0, 0.0)  # 손바닥 중심 [m] (k1_ik.py, 손 inertial x)

SIDES = ("left", "right")
ARM_JOINTS = [f"{s}_{j}_joint" for s in SIDES
              for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
STATE_NAMES = ["bow_rad", *ARM_JOINTS]
COLORS = ("red", "blue")
GOAL_X = (BLOCK_X[0] + BLOCK_X[1]) / 2  # 녹색 목표 구역 중심 x = 블록 배치 중앙 0.44 m (작업 지시 Track B-1)
GOAL_Y = 0.0  # 몸 중심선 (작업 지시 Track B-1)
GOAL_SIZE = 2 * BLOCK  # 목표 구역 한 변 0.12 m (사용자 승인 2026-12-30)
PUSH_TEXT = {"red": "빨간 블록을 초록 구역으로 밀어", "blue": "파란 블록을 초록 구역으로 밀어"}  # 사용자 지정 2026-12-30
HAND_LEVEL_COST = 0.1  # 밀기 IK의 손 수평·전방 자세 비중 (위치 1.0 대비, 54지점 밀기 격자로 선택)


def task_text(task_mode, color):
    """정책에 주는 언어 명령."""
    return PUSH_TEXT[color] if task_mode == "push" else f"Touch the {color} block"


def encode_depth(depth_m):
    """2D 깊이 [m] → 3채널 uint8 (가까울수록 밝게). d<=0, d>=DEPTH_MAX_M, NaN/Inf는 0(검정).

    3채널 그레이스케일이라 yuv420p 영상 저장에서 색 번짐이 없다.
    """
    d = np.asarray(depth_m, float)
    valid = np.isfinite(d) & (d > 0) & (d < DEPTH_MAX_M)
    v = np.rint((DEPTH_MAX_M - np.where(valid, d, DEPTH_MAX_M)) / DEPTH_MAX_M * 255).astype(np.uint8)
    return np.repeat(v[..., None], 3, axis=2)


def in_goal_xy(x, y):
    """블록 중심이 녹색 구역 안인지 (구역 기하 그대로 판정)."""
    return bool(abs(x - GOAL_X) <= GOAL_SIZE / 2 and abs(y - GOAL_Y) <= GOAL_SIZE / 2)


def blackbody_rgb(kelvin):
    """흑체 색온도 → sRGB (최대 채널 1). Planck 궤적 근사 Kang et al. 2002, 행렬 IEC 61966-2-1."""
    t = float(kelvin)
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    matrix = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    lin = np.clip(matrix @ [x / y, 1.0, (1 - x - y) / y], 0, None)
    lin /= lin.max()
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def hsv_rgb(h, s, v):
    k = (np.array([5, 3, 1]) + h / 60) % 6
    return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)


def build_model(task_mode="touch"):
    spec = mujoco.MjSpec.from_file(str(SCENE))
    cam = spec.body("head_link").add_camera(name="head_cam", pos=CAM_POS, fovy=CAM_FOVY)
    # MuJoCo 카메라 축: 영상 오른쪽 +X = 월드 -Y, 위 +Y = 월드 +Z, 시선 -Z = 월드 +X (수평 0도)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.array([0, 0, -1, -1, 0, 0, 0, 1, 0], float))
    cam.quat = quat
    for side in SIDES:
        spec.body(f"{side}_wrist_roll_rubber_hand").add_site(name=f"{side}_hand_site", pos=HAND_SITE, group=4)
    spec.add_material(name="table_mat")
    table = spec.worldbody.add_body(name="table", mocap=True, pos=[(TABLE_FRONT + TABLE_BACK) / 2, 0, TABLE_Z[0]])
    table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, material="table_mat",
                   size=[(TABLE_BACK - TABLE_FRONT) / 2, TABLE_HALF_Y, BLOCK / 2], friction=[FRICTION, 0.005, 0.0001])
    if task_mode == "push":  # 충돌 없는 시각 전용 녹색 패드: 탁자 윗면 위 (탁자 중심 x = GOAL_X), 탁자와 함께 이동
        table.add_geom(name="green_zone", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK, BLOCK, 0.0005],  # 두께 1 mm
                       pos=[0, GOAL_Y, BLOCK / 2 + 0.0005], contype=0, conaffinity=0, rgba=[0.1, 0.8, 0.2, 1.0])
    for color, rgba in zip(COLORS, ([1, 0, 0, 1], [0, 0, 1, 1])):
        body = spec.worldbody.add_body(name=f"{color}_block", pos=[BLOCK_X[0], 0, TABLE_Z[1]])
        body.add_freejoint(name=f"{color}_free")
        # priority=1: 블록의 모든 접촉에 승인 마찰을 적용 (마찰 나머지 2값은 MuJoCo 기본값)
        body.add_geom(name=f"{color}_block", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK / 2] * 3, rgba=rgba,
                      mass=BLOCK_MASS, friction=[FRICTION, 0.005, 0.0001], priority=1)
    return spec.compile()


class K1VLAEnv:
    def __init__(self, task_mode="touch", low_level=None):
        if task_mode not in ("touch", "push"):
            raise ValueError(f"task_mode는 touch 또는 push입니다: {task_mode}")
        self.task_mode, self.rl = task_mode, None
        if low_level:  # 저수준 자립 숙임 RL 가중치(.npz): BALANCE_GAIN·정적 균형 명령을 대체
            from bow_rl import BowRLController
            self.rl = BowRLController(low_level)
        m = self.m = build_model(task_mode)
        self.d, self.plan = mujoco.MjData(m), mujoco.MjData(m)  # plan: 목표 자세 계산용
        cfg = yaml.safe_load(CONFIG.read_text())
        self.names = cfg["robot_joint_order"]
        ready = cfg["state_behaviors"]["ready_pose"]
        flat = lambda key: np.array([v for row in ready[key]["values"] for v in row], float)
        self.ready, self.kp, self.kd = flat("target_position"), flat("stiffness"), flat("damping")
        assert [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)] == self.names
        jid = [m.joint(n).id for n in self.names]
        self.jid, self.qadr, self.vadr = np.array(jid), m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        index = {n: i for i, n in enumerate(self.names)}
        self.arm = np.array([index[n] for n in ARM_JOINTS])
        self.ankle = [index[f"{s}_ankle_pitch_joint"] for s in SIDES]
        self.legs = [i for i, n in enumerate(self.names) if "hip" in n or "knee" in n or "ankle" in n]
        limits = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint")}
        self.vmax = np.array([float(limits[n].get("velocity")) for n in self.names])
        qc060 = np.array([float(limits[n].get("effort")) < 50 for n in self.names])  # URDF effort 47.3=QC060
        self.tmax = np.where(qc060, TORQUE_QC060, TORQUE_QC080)
        safety = yaml.safe_load(SAFETY.read_text())["/**"]["safety_controller"]["ros__parameters"]
        self.yield_nm = np.minimum(np.array(safety["yield_limits_nm"]) * safety["safety_factor"],
                                   safety["max_torque_nm"])
        self.first_bin, self.bin_width = safety["first_bin_deg"], safety["bin_width_deg"]

        # PD를 액추에이터에 그대로 구현(implicitfast 적분) → forcerange가 총 토크를 제한
        m.actuator_gainprm[:, 0] = self.kp
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = -self.kp, -self.kd
        m.actuator_ctrllimited[:] = 0
        m.actuator_forcerange[:] = np.stack([-self.tmax, self.tmax], 1)

        self.lo, self.hi = m.jnt_range[jid].T.copy()
        for side, sign in zip(SIDES, (1, -1)):
            for part, (a, b) in SHOULDER_RANGE.items():
                i = index[f"{side}_shoulder_{part}_joint"]
                self.lo[i], self.hi[i] = sorted((a, b) if part == "pitch" else (sign * a, sign * b))
            self.hi[index[f"{side}_elbow_joint"]] = ELBOW_MAX
        self.ik_model = copy.copy(m)
        self.ik_model.jnt_range[jid] = np.stack([self.lo, self.hi], 1)

        self.pelvis = m.body("pelvis").id
        self.mass = m.body_subtreemass[self.pelvis]
        self.g = -m.opt.gravity[2]
        self.feet = [m.body(f"{s}_ankle_roll_link").id for s in SIDES]
        self.robot_geom = m.body_rootid[m.geom_bodyid] == self.pelvis
        self.foot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.feet and m.geom_contype[g]]
        self.floor, self.table = m.geom("floor").id, m.geom("table").id
        self.hand_geoms = {m.geom(f"{s}_wrist_roll_rubber_hand_collision_0").id for s in SIDES}
        self.block_geoms = {m.geom(f"{c}_block").id: c for c in COLORS}
        self.floor_rgba = m.mat_rgba[m.material("groundplane").id].copy()
        self.renderer = mujoco.Renderer(m, CAM_H, CAM_W)

        # 직립(pelvis x=0) 기준 발목 x와 발바닥 앞뒤 범위
        self.plan.qpos[:] = m.qpos0
        self.plan.qpos[self.qadr] = self.ready
        mujoco.mj_forward(m, self.plan)
        self.ankle_x = np.mean([self.plan.xpos[b][0] for b in self.feet])
        sole = self._foot_vertices(self.plan)
        self.sole_x = (sole[:, 0].min() - self.ankle_x, sole[:, 0].max() - self.ankle_x)

    def _foot_vertices(self, d):
        m, out = self.m, []
        for g in self.foot_geoms:
            mesh = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.vstack(out)

    def _pose(self, bow, arms, ank):
        """발바닥이 평평하게 바닥에 닿은 자세를 plan에 넣고 CoM_x - 발목_x를 돌려준다 (k1_bow_cfg.py 식)."""
        m, d = self.m, self.plan
        q = self.ready.copy()
        q[self.arm] = arms
        for side in SIDES:
            q[self.names.index(f"{side}_ankle_pitch_joint")] += ank
            q[self.names.index(f"{side}_hip_pitch_joint")] -= bow + ank
        d.qpos[:] = m.qpos0
        d.qpos[:7] = [0, 0, 1, np.cos(bow / 2), 0, np.sin(bow / 2), 0]
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        d.qpos[2] -= self._foot_vertices(d)[:, 2].min()
        d.qpos[0] += self.ankle_x - np.mean([d.xpos[b][0] for b in self.feet])
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return d.subtree_com[self.pelvis][0] - self.ankle_x, q

    def target_pose(self, bow, arms):
        """정적 CoM_x=0 자세(팔 포함, 할선법)를 푼다. plan.qpos와 23관절 목표를 남긴다."""
        a0, a1 = 0.0, 0.05  # 할선법 초기값 [rad] (수렴값에 영향 없음)
        f0 = self._pose(bow, arms, a0)[0]
        f1, q = self._pose(bow, arms, a1)
        for _ in range(20):
            if abs(f1) < 1e-6 or f1 == f0:
                break
            a0, a1, f0 = a1, a1 - f1 * (a1 - a0) / (f1 - f0), f1
            f1, q = self._pose(bow, arms, a1)
        return q

    def command(self, bow, arms):
        """목표각 + 정적 중력 보상 τ/kp (PD 게인 불변, 사용자 승인 2026-12-29)."""
        q = self.target_pose(bow, arms)
        m, d = self.m, self.plan
        mujoco.mj_forward(m, d)
        tau = d.qfrc_bias[self.vadr].copy()  # 팔·허리: 말단 방향이 자유이므로 중력항이 곧 필요 토크
        # 다리: 두 발 지면반력(CoM 아래, 좌우 정역학 분배)과 관절 아래쪽 부분의 중력 모멘트 평형
        com = d.subtree_com[self.pelvis]
        yl, yr = (d.xpos[b][1] for b in self.feet)
        share = {self.feet[0]: (com[1] - yr) / (yl - yr)}
        share[self.feet[1]] = 1 - share[self.feet[0]]
        for i in self.legs:
            j = self.jid[i]
            body = m.jnt_bodyid[j]
            foot = self.feet[0] if self.names[i].startswith("left") else self.feet[1]
            grf = np.array([com[0], d.xpos[foot][1], 0.0]) - d.xanchor[j]
            distal = d.subtree_com[body] - d.xanchor[j]
            moment = np.cross(grf, [0, 0, self.mass * self.g * share[foot]])
            moment += np.cross(distal, [0, 0, -m.body_subtreemass[body] * self.g])
            tau[i] = -moment @ d.xaxis[j]
        return q + tau / self.kp

    def reset(self, z_table, red_left, rng):
        """직립(bow=0) 시작. 블록 좌우·위치와 시각 도메인 랜덤화를 적용한다."""
        m, d = self.m, self.d
        self.frame = 0
        if self.rl:
            self.rl.reset()
        self.reason, self.robot_touched = None, set()  # 물리 스텝마다 누적하는 실패 이유·로봇이 건드린 블록
        self.table_hit = None  # 탁자 충돌 진단 기록 (판정에는 쓰지 않는다)
        self.stats = dict(ankle_use=0.0, ankle_violation=0, limit_violation=0, max_com_dev=0.0, max_tau=np.zeros(m.nu))
        self.bow_cmd, self.arm_cmd = 0.0, self.ready[self.arm].copy()
        self.target_pose(0.0, self.arm_cmd)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.plan.qpos
        self.z_table = z_table
        d.mocap_pos[0] = [(TABLE_FRONT + TABLE_BACK) / 2, 0, z_table - BLOCK / 2]
        self.block_start = {}
        for color in COLORS:
            sign = 1 if (color == "red") == red_left else -1
            pos = [rng.uniform(*BLOCK_X), sign * rng.uniform(*BLOCK_Y), z_table + BLOCK / 2]
            adr = m.joint(f"{color}_free").qposadr[0]
            d.qpos[adr:adr + 7] = [*pos, 1, 0, 0, 0]
            self.block_start[color] = np.array(pos)
        self._randomize(rng)
        mujoco.mj_forward(m, d)

    def _randomize(self, rng):
        """조명 색온도·광도·방향, 탁자 색·반사, 바닥 색·격자 간격 (vla_param_basis.md 4장, 5.6)."""
        m = self.m
        rgb = blackbody_rgb(rng.uniform(2700, 6500))  # [K] CIE 실내 표준 광원 범위
        power = rng.uniform(0.6, 1.2)  # 광도 배율 (작업 지시 2단계)
        az, el = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(30, 90))  # 상반구
        m.light_dir[0] = [-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)]
        m.light_diffuse[0] = np.clip(0.6 * power * rgb, 0, 1)  # 0.6, 0.3: 공식 scene.xml headlight 값
        m.vis.headlight.diffuse[:] = 0
        m.vis.headlight.ambient[:] = np.clip(0.3 * power * rgb, 0, 1)
        mat = m.material("table_mat").id
        m.mat_rgba[mat] = [*hsv_rgb(rng.uniform(0, 360), rng.uniform(0, 0.35), rng.uniform(0.25, 0.90)), 1]
        m.mat_specular[mat] = rng.uniform(0.08, 0.78)  # 공식 k1.xml 재질 specular 범위
        floor = m.material("groundplane").id
        m.mat_rgba[floor] = self.floor_rgba * [*hsv_rgb(rng.uniform(0, 360), rng.uniform(0, 0.35), rng.uniform(0.6, 1.4)), 1]  # 저채도 바닥 색조·밝기 확장 (Isaac 배경 포괄)
        m.mat_texrepeat[floor] = rng.uniform(1.0, 5.0)  # 격자 간격 1.0 m(Isaac theGrid) ~ 0.2 m(공식 scene.xml 5x5)

    def state(self):
        xmat = self.d.xmat[self.pelvis]
        bow = np.arctan2(xmat[2], xmat[8])  # 골반 전방 기울기 (실물은 IMU)
        return np.array([bow, *self.d.qpos[self.qadr][self.arm]], np.float32)

    def render(self):
        self.renderer.update_scene(self.d, camera="head_cam")
        return self.renderer.render()

    def render_depth(self):
        """head_cam 깊이를 encode_depth 형식으로. RGB 렌더 상태는 항상 되돌린다."""
        self.renderer.enable_depth_rendering()
        try:
            depth = self.render()
        finally:
            self.renderer.disable_depth_rendering()
        return encode_depth(depth)

    def in_goal(self, color):
        return in_goal_xy(*self.d.body(f"{color}_block").xpos[:2])

    def block_pixel(self, color):
        """head_cam 분할 영상에서 블록(color="green_zone"이면 목표 패드) 화소의 평균 (열, 행). 안 보이면 None."""
        self.renderer.enable_segmentation_rendering()
        seg = self.render()[:, :, 0]
        self.renderer.disable_segmentation_rendering()
        rows, cols = np.nonzero(seg == self.m.geom(f"{color}_block" if color in COLORS else color).id)
        return (cols.mean(), rows.mean()) if len(cols) else None

    def step(self, action):
        """행동 11차원을 1프레임(평균 정확히 30 Hz) 실행. 이번 프레임에 손이 닿은 블록 색 집합을 돌려준다."""
        action = np.asarray(action, float)
        step_max = self.vmax[self.arm] / FPS  # URDF 최대 속도로 명령 변화 제한
        bow_step = self.vmax[self.names.index("left_hip_pitch_joint")] / FPS
        self.bow_cmd += np.clip(np.clip(action[0], 0, BOW_MAX) - self.bow_cmd, -bow_step, bow_step)
        arms = np.clip(action[1:], self.lo[self.arm], self.hi[self.arm])
        self.arm_cmd += np.clip(arms - self.arm_cmd, -step_max, step_max)
        ctrl = None if self.rl else self.command(self.bow_cmd, self.arm_cmd)

        m, d, st = self.m, self.d, self.stats
        n = round((self.frame + 1) / (FPS * m.opt.timestep)) - round(self.frame / (FPS * m.opt.timestep))
        self.frame += 1
        touched = set()
        for _ in range(n):
            com = d.subtree_com[self.pelvis]
            ankle_x = np.mean([d.xpos[b][0] for b in self.feet])
            height = com[2] - np.mean([d.xpos[b][2] for b in self.feet])
            if self.rl:  # 온보드 센서(IMU 각속도·중력, 엔코더)만 사용. com·ankle_x는 아래 통계 전용
                d.ctrl[:] = self.rl.step_substep(m.opt.timestep, d.qvel[3:6], -d.xmat[self.pelvis].reshape(3, 3)[2],
                                                 self.bow_cmd, self.arm_cmd, d.qpos[self.qadr], d.qvel[self.vadr])
            else:
                d.ctrl[:] = ctrl
                d.ctrl[self.ankle] += BALANCE_GAIN * (com[0] - ankle_x) / height
            limit = self.tmax.copy()
            for i in self.ankle:  # 발목 pitch 각도별 항복 토크 (공식 torque_guard.cpp 구간 인덱스)
                bin_ = (np.degrees(d.qpos[self.qadr[i]]) - self.first_bin) / self.bin_width
                nm = self.yield_nm[int(np.clip(bin_, 0, len(self.yield_nm) - 1))]
                limit[i] = min(limit[i], nm)
                m.actuator_forcerange[i] = [-limit[i], limit[i]]
            demand = np.abs(self.kp * (d.ctrl - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr])
            st["ankle_violation"] += int(np.sum(demand[self.ankle] > limit[self.ankle]))
            st["ankle_use"] = max(st["ankle_use"], float(np.max(demand[self.ankle] / limit[self.ankle])))
            st["limit_violation"] += int(np.sum(demand > self.tmax) + np.sum(np.abs(d.qvel[self.vadr]) > self.vmax))
            mujoco.mj_step(m, d)
            st["max_tau"] = np.maximum(st["max_tau"], np.abs(d.actuator_force))
            st["max_com_dev"] = max(st["max_com_dev"], abs(com[0] - ankle_x))
            touched |= self.touched_block()
            self.robot_touched |= {self.block_geoms[b] for a, b in self._contacts()
                                   if self.robot_geom[a] and b in self.block_geoms}  # 전완·팔꿈치 접촉 포함
            self.reason = self.reason or self.failure()
        return touched

    def _contacts(self):
        for c in self.d.contact:
            yield from ((c.geom1, c.geom2), (c.geom2, c.geom1))

    def touched_block(self):
        """손 지옴과 블록 지옴의 실제 물리 접촉 (거리 임계값 없음)."""
        return {self.block_geoms[b] for a, b in self._contacts() if a in self.hand_geoms and b in self.block_geoms}

    def failure(self):
        """넘어짐·발산·탁자/자기 충돌·블록 이탈을 판정해 이유를 돌려준다 (정상이면 None)."""
        d = self.d
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            return "NaN"
        for i, (a, b) in enumerate(self._contacts()):
            if a == self.floor and self.robot_geom[b] and b not in self.foot_geoms:
                return "넘어짐(바닥 접촉)"
            # 고무 손도 차단: 접촉을 허용하면 탁자 반력으로 bow가 67~74°까지 폭주 (30K 평가: 자기 충돌 3, 넘어짐 1)
            if a == self.table and self.robot_geom[b]:
                c, force = d.contact[i // 2], np.zeros(6)  # _contacts()는 접촉 1건당 순서쌍 2개
                mujoco.mj_contactForce(self.m, d, i // 2, force)
                self.table_hit = dict(
                    body=self.m.body(self.m.geom_bodyid[b]).name, is_hand=bool(b in self.hand_geoms),
                    force_n=float(force[0]), pos=[float(x) for x in c.pos], dx_front=float(c.pos[0] - TABLE_FRONT),
                    dz_top=float(c.pos[2] - self.z_table), frame=int(self.frame))
                return "탁자 충돌"
            if self.robot_geom[a] and self.robot_geom[b]:
                return "자기 충돌"
            if a in self.block_geoms and b in self.block_geoms:
                return "블록끼리 충돌"
        com = d.subtree_com[self.pelvis][0] - np.mean([d.xpos[b][0] for b in self.feet])
        if not self.sole_x[0] <= com <= self.sole_x[1]:
            return "넘어짐(CoM 지지면 이탈)"
        if np.arccos(np.clip(d.body("torso_link").xmat[8], -1, 1)) > TILT_FAILSAFE:
            return "넘어짐(기울기)"
        if any(d.body(f"{c}_block").xpos[2] < self.z_table for c in COLORS):
            return "블록 이탈"
        return None

    def bow_target(self, block):
        """블록 중심이 수평 head_cam 광축 아래 조준각(touch는 AIM_BELOW_AXIS)에 오는 숙임각 (이분법, 0~60도)."""
        lo, hi, aim = 0.0, BOW_MAX, AIM_BELOW_AXIS
        if self.task_mode == "push":  # 위 지시 예시의 실측 두 점을 탁자 높이로 보간: 0.80 m 전완 여유 0.74→1.35 cm
            aim = np.radians(np.interp(block[2] - BLOCK / 2, TABLE_Z, (16.1, 20.0)))
        cam = self.m.camera("head_cam").id
        for _ in range(20):
            mid = (lo + hi) / 2
            self.target_pose(mid, self.ready[self.arm])
            mujoco.mj_camlight(self.m, self.plan)
            eye = self.plan.cam_xpos[cam]
            needed = np.arctan2(eye[2] - block[2], block[0] - eye[0])
            lo, hi = (mid, hi) if needed - mid > aim else (lo, mid)
        return lo

    def arm_path(self, side, bow, arms0, waypoints, frames, hand_level=False):
        """arms0(팔 10관절)에서 출발해 손바닥 중심이 waypoints를 잇는 직선을 따라가도록 한 팔 5관절을 연속으로 푼다 (mink IK).

        hand_level이면 손 좌표계를 월드에 정렬(손끝 전방·수평)하도록 유도한다. 직전 해에서 이어 풀어 해의 분기가 없다.
        반환: 프레임별 팔 10관절 목표 목록.
        """
        ready = self.ready[self.arm]
        self.target_pose(bow, arms0)
        config = mink.Configuration(self.ik_model, self.plan.qpos.copy())
        offset = 0 if side == "left" else 5
        mine = self.vadr[self.arm][offset:offset + 5]
        qmine = self.qadr[self.arm][offset:offset + 5]
        hand = mink.FrameTask(f"{side}_hand_site", "site", position_cost=1.0,
                              orientation_cost=HAND_LEVEL_COST if hand_level else 0.0, lm_damping=1.0)
        posture = mink.PostureTask(self.ik_model, cost=1e-2)  # 비용·감쇠·dt는 k1_ik.py 값
        rest = config.q.copy()
        rest[self.qadr[self.arm]] = arms0  # 팔꿈치를 바깥·위로 유지해 탁자 앞끝을 피한다
        posture.set_target(rest)
        freeze = mink.DofFreezingTask(self.ik_model, [v for v in range(self.m.nv) if v not in mine])
        limits = [mink.ConfigurationLimit(self.ik_model)]
        mujoco.mj_forward(self.m, self.plan)
        start = self.plan.site(f"{side}_hand_site").xpos.copy()
        path = []
        for goal in waypoints:
            for k in range(1, frames + 1):
                hand.set_target(mink.SE3.from_translation(start + (goal - start) * (0.5 - 0.5 * np.cos(np.pi * k / frames))))
                for _ in range(30):  # 프레임당 IK 반복 (k1_ik.py dt 0.02 s 기준 0.6 s 분량이면 수렴)
                    vel = mink.solve_ik(config, [hand, posture], 0.02, "daqp", damping=1e-3,
                                        limits=limits, constraints=[freeze])
                    config.integrate_inplace(vel, 0.02)
                arms = np.array(arms0, float)
                arms[offset:offset + 5] = config.q[qmine]
                path.append(arms)
            start = goal
        return path
