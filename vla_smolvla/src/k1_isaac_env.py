"""K1 VLA 평가용 Isaac Sim 5.1 / Isaac Lab 2.3.2 단일 환경 (k1_vla_env.py와 같은 장면·제어 계약).

상수·DR 공식은 k1_vla_env.py에서 그대로 가져온다. env_isaaclab에는 mujoco·mink가 없으므로
직립 균형·중력 보상은 공식 URDF를 numpy로 계산한다. isaaclab은 K1IsaacEnv 생성 시점에만 import한다.
CPU 자가 점검: python src/k1_isaac_env.py
"""

import importlib.util
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

for _name in ("mujoco", "mink"):  # k1_vla_env의 상수·순수 함수만 쓰므로 없는 모듈은 빈 모듈로 대체
    if _name not in sys.modules and importlib.util.find_spec(_name) is None:
        sys.modules[_name] = types.ModuleType(_name)
import k1_vla_env as V  # noqa: E402

USD = V._pick("K1_USD_PATH", V.WS / "assets/k1.usd", V.WS.parent / "isaac/k1_stand_squat/k1.usd", Path.home() / "isaac/k1_stand_squat/k1.usd")  # 공식 USD, 읽기 전용 (k1_squat_cfg.py)
MJCF = V.SCENE.with_name("k1.xml")  # 로터 관성(armature) 출처
D436_HFOV = 89.4  # [deg] D436 RGB 실측 수평 화각 (k1_intel_realsense_d436.md)
G = 9.81  # [m/s^2] MuJoCo·Isaac Lab 기본 중력
SIM_DT = 0.005  # [s] K1 공식 200 Hz (k1_squat_cfg.py SIM_DT)
SOLVER_POS_ITERS, SOLVER_VEL_ITERS = 8, 4  # (k1_squat_cfg.py, cyclo_lab K1_rev1.py)
MAX_LIN_VEL, MAX_ANG_VEL, MAX_DEPEN_VEL = 100.0, 200.0, 1.0  # (k1_squat_cfg.py)
GPU_PATCHES = 10 * 2**15  # (k1_squat_cfg.py GPU_MAX_RIGID_PATCH_COUNT)
LIGHT_INTENSITY, SKY_INTENSITY = 600.0, 200.0  # (3000,1000)의 1/5: RTX 기본 노출 대비 5.9배 과노출(포화 21.3%)을 MuJoCo(scene.xml 0.6/0.3) 단위 이득 1.0으로 정합
SELF_CONTACT_N = 1.0  # [N] 비허용 접촉 임계 (k1_squat_cfg.py UNDESIRED_CONTACT_THRESH)
ENV_SPACING = 2.5  # [m] (k1_squat_cfg.py ENV_SPACING)
FLOOR_RGB = (0.15, 0.25, 0.35)  # 공식 scene.xml checker rgb1 (0.2,0.3,0.4)·rgb2 (0.1,0.2,0.3)의 평균
RERENDERS = 3  # 리셋 뒤 RTX 영상 갱신용 재렌더 횟수 (물리와 무관)
HANDS = tuple(f"{s}_wrist_roll_rubber_hand" for s in V.SIDES)
FEET = tuple(f"{s}_ankle_roll_link" for s in V.SIDES)


def intrinsics(width=V.CAM_W, height=V.CAM_H):
    """D436 화각 → 핀홀 (fx, fy, cx, cy). Omniverse는 정사각 픽셀만 지원해 초점거리를 평균한다 (k1_cam_cfg.py)."""
    fx = width / (2 * np.tan(np.radians(D436_HFOV) / 2))
    fy = height / (2 * np.tan(np.radians(V.CAM_FOVY) / 2))
    f = (fx + fy) / 2
    return float(f), float(f), width / 2, height / 2


def sample_dr(rng):
    """k1_vla_env.K1VLAEnv._randomize와 같은 난수 순서·범위의 시각 DR 값."""
    rgb = V.blackbody_rgb(rng.uniform(2700, 6500))  # [K]
    power = rng.uniform(0.6, 1.2)  # 광도 배율
    az, el = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(30, 90))  # 상반구
    sun_dir = (-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el))
    table = V.hsv_rgb(rng.uniform(0, 360), rng.uniform(0, 0.35), rng.uniform(0.25, 0.90))
    specular = rng.uniform(0.08, 0.78)
    return dict(rgb=rgb, power=power, sun_dir=sun_dir, table_rgb=table, specular=specular, floor=V.hsv_rgb(rng.uniform(0, 360), rng.uniform(0, 0.35), rng.uniform(0.6, 1.4)), grid=rng.uniform(1.0, 5.0))


def joint_map(config_names, usd_names):
    """k1_config.yaml 순서의 각 관절이 USD 관절 목록에서 갖는 번호 (이름 기준)."""
    if sorted(config_names) != sorted(usd_names):
        raise ValueError(f"관절 이름 불일치: {sorted(set(config_names) ^ set(usd_names))}")
    return np.array([list(usd_names).index(n) for n in config_names])


_vec = lambda text: np.array(text.split(), float)
place_pad = lambda stage, z: stage.GetPrimAtPath("/World/envs/env_0/green_zone").GetAttribute("xformOp:translate").Set((V.GOAL_X, V.GOAL_Y, z + 0.0005))


def _rot(axis, angle):
    """축-각 회전행렬 (Rodrigues)."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _rpy(rpy):
    """URDF 고정축 roll-pitch-yaw → 회전행렬."""
    return _rot((0, 0, 1), rpy[2]) @ _rot((0, 1, 0), rpy[1]) @ _rot((1, 0, 0), rpy[0])


def _stl_vertices(path):
    """이진 STL 꼭짓점."""
    tri = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    data = path.read_bytes()
    if (len(data) - 84) % tri.itemsize:
        raise ValueError(f"이진 STL이 아닙니다: {path}")
    return np.frombuffer(data, tri, offset=84)["v"].reshape(-1, 3).astype(float)


class K1Kinematics:
    """공식 URDF·설정 기반 순수 CPU 계산: 균형 자세, 정적 중력 보상, 관절·토크 한계."""

    def __init__(self):
        cfg = yaml.safe_load(V.CONFIG.read_text())
        self.names = cfg["robot_joint_order"]
        ready = cfg["state_behaviors"]["ready_pose"]
        flat = lambda key: np.array([v for row in ready[key]["values"] for v in row], float)
        self.ready, self.kp, self.kd = flat("target_position"), flat("stiffness"), flat("damping")
        root = ET.parse(V.URDF).getroot()
        self.mass_of, self.com_of, meshes = {}, {}, {}
        for link in root.findall("link"):
            name, inertial = link.get("name"), link.find("inertial")
            self.mass_of[name] = float(inertial.find("mass").get("value")) if inertial is not None else 0.0
            self.com_of[name] = _vec(inertial.find("origin").get("xyz")) if inertial is not None else np.zeros(3)
            if link.find("collision") is not None:
                meshes[name] = link.find("collision/geometry/mesh")
        self.joints, limits, pending = [], {}, root.findall("joint")
        children = {j.find("child").get("link") for j in pending}
        (self.root_link,) = set(self.mass_of) - children
        placed = {self.root_link}
        while pending:  # 부모가 먼저 오도록 정렬
            for j in [j for j in pending if j.find("parent").get("link") in placed]:
                origin, axis, limit = j.find("origin"), j.find("axis"), j.find("limit")
                name, child = j.get("name"), j.find("child").get("link")
                self.joints.append((name, j.find("parent").get("link"), child, _vec(origin.get("xyz")),
                                    _rpy(_vec(origin.get("rpy", "0 0 0"))),
                                    None if j.get("type") == "fixed" else _vec(axis.get("xyz"))))
                if limit is not None:
                    limits[name] = limit
                placed.add(child)
                pending.remove(j)
        self.collision_links = [*HANDS, *(n for n in meshes if n not in HANDS)]  # 손 2개가 앞
        self.vmax = np.array([float(limits[n].get("velocity")) for n in self.names])
        qc060 = [float(limits[n].get("effort")) < 50 for n in self.names]  # URDF effort 47.3=QC060
        self.tmax = np.where(qc060, V.TORQUE_QC060, V.TORQUE_QC080)
        self.lo, self.hi = (np.array([float(limits[n].get(k)) for n in self.names]) for k in ("lower", "upper"))
        index = {n: i for i, n in enumerate(self.names)}
        for side, sign in zip(V.SIDES, (1, -1)):
            for part, (a, b) in V.SHOULDER_RANGE.items():
                i = index[f"{side}_shoulder_{part}_joint"]
                self.lo[i], self.hi[i] = sorted((a, b) if part == "pitch" else (sign * a, sign * b))
            self.hi[index[f"{side}_elbow_joint"]] = V.ELBOW_MAX
        self.arm = np.array([index[n] for n in V.ARM_JOINTS])
        self.ankle, self.hip = ([index[f"{s}_{j}_pitch_joint"] for s in V.SIDES] for j in ("ankle", "hip"))
        self.legs = {n for n in self.names if "hip" in n or "knee" in n or "ankle" in n}
        safety = yaml.safe_load(V.SAFETY.read_text())["/**"]["safety_controller"]["ros__parameters"]
        self.yield_nm = np.minimum(np.array(safety["yield_limits_nm"]) * safety["safety_factor"], safety["max_torque_nm"])
        self.first_bin, self.bin_width = safety["first_bin_deg"], safety["bin_width_deg"]
        mj = ET.parse(MJCF).getroot()
        armature = {d.get("class"): float(d.find("joint").get("armature")) for d in mj.iter("default")
                    if d.get("class") and d.find("joint") is not None and d.find("joint").get("armature")}
        motor = {j.get("name"): j.get("class") for j in mj.iter("joint") if j.get("name") and j.get("class")}
        self.armature = np.array([armature[motor[n]] for n in self.names])
        self.mass = sum(self.mass_of.values())
        self.soles = {f: _stl_vertices(V.ROOT / meshes[f].get("filename").removeprefix("package://")) for f in FEET}
        frames, _ = self.fk(self.ready, np.eye(3))
        self.ankle_x = np.mean([frames[f][1][0] for f in FEET])
        sole = np.vstack([frames[f][1] + self.soles[f] @ frames[f][0].T for f in FEET])
        self.sole_x = (sole[:, 0].min() - self.ankle_x, sole[:, 0].max() - self.ankle_x)

    def fk(self, q, base_rot):
        """골반 원점 기준 순기구학. ({링크: (R, p)}, {관절: (자식 링크, 기준점, 축)})"""
        angle = dict(zip(self.names, q))
        frames, axes = {self.root_link: (base_rot, np.zeros(3))}, {}
        for name, parent, child, xyz, rpy, axis in self.joints:
            r, p = frames[parent]
            p, r = p + r @ xyz, r @ rpy
            if axis is not None:
                axes[name] = (child, p, r @ axis)
                r = r @ _rot(axis, angle[name])
            frames[child] = (r, p)
        return frames, axes

    def subtrees(self, frames):
        """링크별 (아래쪽 전체 질량, 질량×CoM 합)."""
        total = {n: (self.mass_of[n], self.mass_of[n] * (p + r @ self.com_of[n])) for n, (r, p) in frames.items()}
        for _, parent, child, *_ in reversed(self.joints):
            total[parent] = (total[parent][0] + total[child][0], total[parent][1] + total[child][1])
        return total

    def pose(self, bow, arms, ank):
        """발바닥이 평평한 자세의 CoM_x - 발목_x와 관절각 (k1_vla_env.K1VLAEnv._pose)."""
        q = self.ready.copy()
        q[self.arm] = arms
        q[self.ankle] += ank
        q[self.hip] -= bow + ank
        frames, axes = self.fk(q, _rot((0, 1, 0), bow))
        mass, moment = self.subtrees(frames)[self.root_link]
        return moment[0] / mass - np.mean([frames[f][1][0] for f in FEET]), q, frames, axes

    def target_pose(self, bow, arms):
        """정적 CoM_x=0 자세를 할선법으로 푼다."""
        a0, a1 = 0.0, 0.05  # 할선법 초기값 [rad] (수렴값에 영향 없음)
        f0 = self.pose(bow, arms, a0)[0]
        result = self.pose(bow, arms, a1)
        for _ in range(20):
            f1 = result[0]
            if abs(f1) < 1e-6 or f1 == f0:
                break
            a0, a1, f0 = a1, a1 - f1 * (a1 - a0) / (f1 - f0), f1
            result = self.pose(bow, arms, a1)
        return result

    def command(self, bow, arms):
        """목표각 + 정적 중력 보상 τ/kp (PD 게인 불변, 사용자 승인 2026-12-29)."""
        _, q, frames, axes = self.target_pose(bow, arms)
        sub = self.subtrees(frames)
        com = sub[self.root_link][1] / sub[self.root_link][0]
        yl, yr = (frames[f][1][1] for f in FEET)
        left = (com[1] - yr) / (yl - yr)  # 좌우 정역학 하중 분배
        tau = np.zeros(len(self.names))
        for i, name in enumerate(self.names):
            child, anchor, axis = axes[name]
            mass, moment = sub[child]
            total = np.cross(moment / mass - anchor, [0, 0, -mass * G])
            if name in self.legs:  # 다리: CoM 아래 지면반력의 모멘트를 더한다
                foot, share = (FEET[0], left) if name.startswith("left") else (FEET[1], 1 - left)
                grf = np.array([com[0], frames[foot][1][1], frames[foot][1][2]]) - anchor
                total += np.cross(grf, [0, 0, self.mass * G * share])
            tau[i] = -total @ axis
        return q + tau / self.kp

    def stand(self, arms):
        """직립(bow=0) 관절각과 골반 위치 (발바닥 z=0, 발목 x = 직립 기준)."""
        _, q, frames, _ = self.target_pose(0.0, arms)
        low = min((frames[f][1] + self.soles[f] @ frames[f][0].T)[:, 2].min() for f in FEET)
        return q, np.array([self.ankle_x - np.mean([frames[f][1][0] for f in FEET]), 0.0, -low])

    def rate_limit(self, bow_cmd, arm_cmd, action):
        """URDF 속도 한계·작업 범위로 명령을 제한한다 (k1_vla_env.K1VLAEnv.step)."""
        bow_step = self.vmax[self.hip[0]] / V.FPS
        bow_cmd += np.clip(np.clip(action[0], 0, V.BOW_MAX) - bow_cmd, -bow_step, bow_step)
        step = self.vmax[self.arm] / V.FPS
        arm_cmd = arm_cmd + np.clip(np.clip(action[1:], self.lo[self.arm], self.hi[self.arm]) - arm_cmd, -step, step)
        return float(bow_cmd), arm_cmd

    def torque_limits(self, q):
        """현재 관절각의 토크 한계. 발목 pitch는 각도별 항복 토크 (공식 torque_guard.cpp 구간 인덱스)."""
        limit = self.tmax.copy()
        for i in self.ankle:
            bin_ = (np.degrees(q[i]) - self.first_bin) / self.bin_width
            limit[i] = min(limit[i], self.yield_nm[int(np.clip(bin_, 0, len(self.yield_nm) - 1))])
        return limit


class K1IsaacEnv:
    """K1VLAEnv와 같은 인터페이스: reset, step, render, render_depth, state, in_goal, reason, robot_touched, stats. AppLauncher 뒤 생성."""

    def __init__(self, device="cuda:0", task_mode="touch", use_depth=False, low_level=None):
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg

        if not USD.is_file():
            raise FileNotFoundError(f"K1 USD가 없습니다: {USD}")
        kin = self.kin = K1Kinematics()
        self.torch, self.task_mode, self.use_depth, self.rl = torch, task_mode, use_depth, None
        if low_level:  # 저수준 자립 숙임 RL 가중치(.npz): BALANCE_GAIN·정적 균형 명령을 대체
            from bow_rl import BowRLController
            self.rl = BowRLController(low_level, kin)
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=SIM_DT, device=device, physx=sim_utils.PhysxCfg(gpu_max_rigid_patch_count=GPU_PATCHES)))

        material = lambda f, mode: sim_utils.RigidBodyMaterialCfg(static_friction=f, dynamic_friction=f, friction_combine_mode=mode)
        def cuboid(size, rgb, mass=None, kinematic=False):
            return sim_utils.CuboidCfg(
                size=size, activate_contact_sensors=True, collision_props=sim_utils.CollisionPropertiesCfg(),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=kinematic, max_depenetration_velocity=MAX_DEPEN_VEL,
                    solver_position_iteration_count=SOLVER_POS_ITERS, solver_velocity_iteration_count=SOLVER_VEL_ITERS),
                mass_props=sim_utils.MassPropertiesCfg(mass=mass) if mass else None,
                physics_material=material(V.FRICTION, "min"),  # MuJoCo 블록 priority=1(승인 마찰 0.5)의 근사
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb))

        by_name = lambda values: {n: float(v) for n, v in zip(kin.names, values)}
        cfg = InteractiveSceneCfg(num_envs=1, env_spacing=ENV_SPACING)
        cfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(color=FLOOR_RGB, physics_material=material(1.0, "max")))  # 바닥 마찰 1.0 (cyclo_lab), MuJoCo max 결합
        cfg.sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=LIGHT_INTENSITY))
        cfg.dome = AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=SKY_INTENSITY))
        cfg.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(USD), activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(max_linear_velocity=MAX_LIN_VEL,
                    max_angular_velocity=MAX_ANG_VEL, max_depenetration_velocity=MAX_DEPEN_VEL),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,
                    solver_position_iteration_count=SOLVER_POS_ITERS,
                    solver_velocity_iteration_count=SOLVER_VEL_ITERS)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=by_name(kin.ready)),
            actuators={"all": ImplicitActuatorCfg(
                joint_names_expr=[".*"], stiffness=by_name(kin.kp), damping=by_name(kin.kd),
                effort_limit_sim=by_name(kin.tmax), velocity_limit_sim=by_name(kin.vmax),
                armature=by_name(kin.armature))})
        cfg.table = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Table", spawn=cuboid((V.TABLE_BACK - V.TABLE_FRONT, 2 * V.TABLE_HALF_Y, V.BLOCK), FLOOR_RGB, kinematic=True))  # 색은 DR이 덮음
        if task_mode == "push":  # 충돌·강체 속성이 없는 시각 전용 녹색 패드 (K1VLAEnv의 green_zone)
            cfg.green_zone = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/green_zone", spawn=sim_utils.CuboidCfg(
                size=(V.GOAL_SIZE, V.GOAL_SIZE, 0.001), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.2), roughness=1.0)))  # 두께 1 mm
        for color, rgb, y in zip(V.COLORS, ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), (1, -1)):
            setattr(cfg, f"{color}_block", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{color}_block", spawn=cuboid((V.BLOCK,) * 3, rgb, mass=V.BLOCK_MASS),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(V.BLOCK_X[0], y * V.BLOCK_Y[0], V.TABLE_Z[1]))))
        fx, fy, cx, cy = intrinsics()
        cfg.camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/head_link/VisorCamera", data_types=["rgb", "distance_to_image_plane"][:1 + use_depth], width=V.CAM_W, height=V.CAM_H,
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0], width=V.CAM_W, height=V.CAM_H, clipping_range=(0.01, 1e6)),  # k1_cam_cfg.py USD_CLIP_RANGE_M
            offset=TiledCameraCfg.OffsetCfg(pos=V.CAM_POS, rot=(1.0, 0.0, 0.0, 0.0), convention="world"))
        links = [f"{{ENV_REGEX_NS}}/Robot/{n}" for n in kin.collision_links]
        for name, body in (("red_touch", "red_block"), ("blue_touch", "blue_block"), ("table_touch", "Table")):
            setattr(cfg, name, ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/{body}", filter_prim_paths_expr=list(links)))
        cfg.body_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*")

        self.scene = InteractiveScene(cfg)
        self.sim.reset()
        self.robot, self.camera = self.scene["robot"], self.scene["camera"]
        self.ids, bodies = joint_map(kin.names, self.robot.joint_names).tolist(), self.robot.body_names
        self.torso, self.feet = bodies.index("torso_link"), [bodies.index(f) for f in FEET]
        self.link_rows = [self.scene["body_forces"].body_names.index(n) for n in kin.collision_links]
        self.masses = self.robot.root_physx_view.get_masses()[0].numpy().astype(float)
        print(f"[Isaac] 로봇 질량 USD {self.masses.sum():.2f} kg / URDF {kin.mass:.2f} kg", flush=True)
        self.origin = self.scene.env_origins[0].cpu().numpy()

    def _np(self, tensor):
        return tensor[0].detach().cpu().numpy().astype(float)
    def _tensor(self, values):
        return self.torch.tensor(np.asarray(values)[None], dtype=self.torch.float32, device=self.sim.device)
    def _place(self, asset, pos, quat=(1.0, 0.0, 0.0, 0.0), velocity=True):
        asset.write_root_pose_to_sim(self._tensor([*(np.asarray(pos) + self.origin), *quat]))
        if velocity:
            asset.write_root_velocity_to_sim(self._tensor(np.zeros(6)))

    def reset(self, z_table, red_left, rng):
        """직립(bow=0) 시작. 블록 배치·DR 난수 순서는 K1VLAEnv.reset과 같다."""
        kin, self.frame, self.reason, self.robot_touched, self._rendered = self.kin, 0, None, set(), None
        self.stats = dict(ankle_use=0.0, ankle_violation=0, limit_violation=0, max_com_dev=0.0)
        self.bow_cmd, self.arm_cmd, self.z_table = 0.0, kin.ready[kin.arm].copy(), z_table
        q, root = kin.stand(self.arm_cmd)
        if self.rl: self.rl.reset()
        self.scene.reset()
        self._place(self.robot, root)
        self.robot.write_joint_state_to_sim(self._tensor(q), self._tensor(np.zeros(len(q))), joint_ids=self.ids)
        self.robot.set_joint_position_target(self._tensor(q), joint_ids=self.ids)
        self.robot.write_joint_effort_limit_to_sim(self._tensor(kin.torque_limits(q)), joint_ids=self.ids)
        self._place(self.scene["table"], [(V.TABLE_FRONT + V.TABLE_BACK) / 2, 0, z_table - V.BLOCK / 2], velocity=False)
        if self.task_mode == "push": place_pad(self.scene.stage, z_table)  # USD 직접 갱신: set_world_poses는 Fabric에만 씀
        for color in V.COLORS:
            sign = 1 if (color == "red") == red_left else -1
            pos = [rng.uniform(*V.BLOCK_X), sign * rng.uniform(*V.BLOCK_Y), z_table + V.BLOCK / 2]
            self._place(self.scene[f"{color}_block"], pos)
        self._apply_dr(sample_dr(rng))
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)  # 리셋 상태를 센서·버퍼에 반영
        for _ in range(RERENDERS):
            self.sim.render()

    def _apply_dr(self, dr):
        import isaaclab.sim as sim_utils
        from pxr import Gf, UsdGeom
        stage = sim_utils.get_current_stage()
        def put(path, name, value):
            attr = stage.GetPrimAtPath(path).GetAttribute(name)
            if not attr.IsValid():
                raise RuntimeError(f"DR 속성이 없습니다: {path} {name}")
            attr.Set(value)

        vec = lambda values: Gf.Vec3f(*map(float, values))
        for path, intensity in (("/World/sun", LIGHT_INTENSITY), ("/World/dome", SKY_INTENSITY)):
            put(path, "inputs:color", vec(dr["rgb"]))
            put(path, "inputs:intensity", float(intensity * dr["power"]))
        UsdGeom.Xformable(stage.GetPrimAtPath("/World/sun")).MakeMatrixXform().Set(Gf.Matrix4d().SetRotate(
            Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*map(float, dr["sun_dir"])))))  # 원거리광은 -Z로 비춘다
        shader = "/World/envs/env_0/Table/geometry/material/Shader"
        put(shader, "inputs:diffuseColor", vec(dr["table_rgb"]))
        put(shader, "inputs:roughness", float(1 - dr["specular"]))  # PreviewSurface에는 specular가 없어 거칠기로 대응
        put("/World/ground/Looks/theGrid/Shader", "inputs:diffuse_tint", vec(np.multiply(FLOOR_RGB, dr["floor"])))

    def state(self):
        w, x, y, z = self._np(self.robot.data.root_quat_w)
        bow = np.arctan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y))  # 골반 전방 기울기
        return np.array([bow, *self._np(self.robot.data.joint_pos)[self.ids][self.kin.arm]], np.float32)

    def render(self):
        self.sim.render()
        self.camera.update(0.0, force_recompute=True)
        self._rendered = self.frame
        return self.camera.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
    def render_depth(self):
        if self._rendered != self.frame: self.render()  # 같은 프레임에 render()를 했으면 다시 렌더하지 않는다
        return V.encode_depth(self.camera.data.output["distance_to_image_plane"][0].cpu().numpy().reshape(V.CAM_H, V.CAM_W))
    def _com(self):
        com = self.masses @ self._np(self.robot.data.body_com_pos_w) / self.masses.sum()
        return com, self._np(self.robot.data.body_pos_w)[self.feet].mean(0)
    def in_goal(self, color):
        return V.in_goal_xy(*(self._np(self.scene[f"{color}_block"].data.root_pos_w) - self.origin)[:2])

    def step(self, action):
        """행동 11차원 1프레임(평균 30 Hz). 이번 프레임에 손이 닿은 블록 색 집합을 돌려준다."""
        kin, st = self.kin, self.stats
        self.bow_cmd, self.arm_cmd = kin.rate_limit(self.bow_cmd, self.arm_cmd, np.asarray(action, float))
        command = None if self.rl else kin.command(self.bow_cmd, self.arm_cmd)
        n = round((self.frame + 1) / (V.FPS * SIM_DT)) - round(self.frame / (V.FPS * SIM_DT))
        self.frame += 1
        touched, ankle_ids = set(), [self.ids[i] for i in kin.ankle]
        for _ in range(n):
            q, qd = (self._np(x)[self.ids] for x in (self.robot.data.joint_pos, self.robot.data.joint_vel))
            com, ankle = self._com()
            if self.rl:  # 온보드 센서만 사용. com·ankle은 통계 전용
                target = self.rl.step_substep(SIM_DT, self._np(self.robot.data.root_ang_vel_b), self._np(self.robot.data.projected_gravity_b), self.bow_cmd, self.arm_cmd, q, qd)
            else:
                target = command.copy()
                target[kin.ankle] += V.BALANCE_GAIN * (com[0] - ankle[0]) / (com[2] - ankle[2])
            limit = kin.torque_limits(q)
            self.robot.write_joint_effort_limit_to_sim(self._tensor(limit[kin.ankle]), joint_ids=ankle_ids)
            demand = np.abs(kin.kp * (target - q) - kin.kd * qd)
            st["ankle_violation"] += int(np.sum(demand[kin.ankle] > limit[kin.ankle]))
            st["ankle_use"] = max(st["ankle_use"], float(np.max(demand[kin.ankle] / limit[kin.ankle])))
            st["limit_violation"] += int(np.sum(demand > kin.tmax) + np.sum(np.abs(qd) > kin.vmax))
            st["max_com_dev"] = max(st["max_com_dev"], float(abs(com[0] - ankle[0])))
            self.robot.set_joint_position_target(self._tensor(target), joint_ids=self.ids)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(SIM_DT)
            touched |= self._check_contacts()
        return touched

    def _check_contacts(self):
        """매 물리 스텝: 손-블록·로봇-블록 실제 접촉력([링크, 3] = 센서 물체가 링크에서 받은 힘)과 실패를 확인한다."""
        forces = {n: self._np(self.scene[n].data.force_matrix_w)[0] for n in ("red_touch", "blue_touch", "table_touch")}
        touched = set()
        for color in V.COLORS:
            norm = np.linalg.norm(forces[f"{color}_touch"], axis=1)
            if norm.any():
                self.robot_touched.add(color)
            if norm[:len(HANDS)].any():
                touched.add(color)
        self.reason = self.reason or self._failure(forces)
        return touched

    def _failure(self, forces):
        data = self.robot.data
        if not all(np.isfinite(self._np(x)).all() for x in (data.joint_pos, data.joint_vel, data.root_state_w)):
            return "NaN"
        if np.linalg.norm(forces["table_touch"], axis=1).any():
            return "탁자 충돌"
        # 링크가 받은 힘에서 블록·탁자 몫(작용·반작용)을 빼면 바닥·자기 접촉만 남는다
        net = self._np(self.scene["body_forces"].data.net_forces_w)[self.link_rows] + sum(forces.values())
        if any(np.linalg.norm(f) > SELF_CONTACT_N for name, f in zip(self.kin.collision_links, net) if name not in FEET):
            return "넘어짐·자기 충돌(비발 링크 접촉)"
        com, ankle = self._com()
        if not self.kin.sole_x[0] <= com[0] - ankle[0] <= self.kin.sole_x[1]:
            return "넘어짐(CoM 지지면 이탈)"
        _, x, y, _ = self._np(data.body_quat_w)[self.torso]
        if np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)) > V.TILT_FAILSAFE:
            return "넘어짐(기울기)"
        if any(self._np(self.scene[f"{c}_block"].data.root_pos_w)[2] - self.origin[2] < self.z_table for c in V.COLORS):
            return "블록 이탈"
        return None


def self_check():
    """CPU 순수 함수 점검. mujoco가 있으면(.venv) K1VLAEnv와 수치를 대조한다 (렌더러·GPU 미사용)."""
    fx, fy, cx, cy = intrinsics()
    assert fx == fy and abs(fx - 323.0) < 1 and (cx, cy) == (320, 180)
    print(f"[점검] 핀홀 fx=fy={fx:.2f} cx={cx:.0f} cy={cy:.0f}")
    kin = K1Kinematics()
    shuffled = list(np.random.default_rng(0).permutation(kin.names))
    assert [shuffled[i] for i in joint_map(kin.names, shuffled)] == kin.names
    q = np.zeros(len(kin.names))
    q[kin.ankle] = np.radians([kin.first_bin - 5, 0.0])
    limit = kin.torque_limits(q)[kin.ankle]
    assert limit[0] == min(kin.yield_nm[0], V.TORQUE_QC080) and len(kin.yield_nm) == 94
    print(f"[점검] 관절 {len(kin.names)}개 이름 매핑, 발목 항복표 94구간, 범위밖/0° 한계 {limit[0]:.1f}/{limit[1]:.1f} N·m")
    arms = kin.ready[kin.arm]
    for bow in np.radians([0, 25, 50]):
        assert abs(kin.target_pose(bow, arms)[0]) < 1e-6
    print(f"[점검] bow 0/25/50° 균형 자세 CoM_x=0 수렴, 질량 {kin.mass:.2f} kg")
    scene = {"red_block": types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=None))}  # in_goal 식 점검 (env 원점 1,1)
    for dx, dy, inside in ((V.BLOCK - 1e-9, -V.BLOCK + 1e-9, True), (0.0, V.BLOCK + 1e-6, False), (-V.BLOCK - 1e-6, 0.0, False)):
        fake = types.SimpleNamespace(origin=np.ones(3), scene=scene, _np=lambda _: np.array([V.GOAL_X + dx + 1, dy + 1, 1]))
        assert K1IsaacEnv.in_goal(fake, "red") is inside and V.in_goal_xy(V.GOAL_X + dx, dy) is inside
    depth = V.encode_depth(np.array([[0.0, -1.0, V.DEPTH_MAX_M, 3.0], [np.nan, np.inf, 0.75, 0.3]]))
    assert depth.dtype == np.uint8 and (depth == depth[..., :1]).all() and depth[..., 0].tolist() == [[0, 0, 0, 0], [0, 0, 128, 204]]
    dr = sample_dr(np.random.default_rng(1))
    assert np.isclose(np.linalg.norm(dr["sun_dir"]), 1) and np.isclose(dr["rgb"].max(), 1)
    if not hasattr(V.mujoco, "MjModel"):
        print("[점검] 통과 (mujoco 없음: MuJoCo 대조 생략)")
        return
    import mujoco
    mujoco.Renderer = lambda *a, **k: None  # EGL(GPU) 컨텍스트를 만들지 않는다
    env = V.K1VLAEnv()
    env._randomize(np.random.default_rng(1))
    assert np.allclose(env.m.light_dir[0], dr["sun_dir"], atol=1e-6)
    assert np.allclose(env.m.mat_rgba[env.m.material("table_mat").id][:3], dr["table_rgb"], atol=1e-6) and np.allclose(env.m.mat_rgba[env.m.material("groundplane").id][:3], dr["floor"], atol=1e-6) and np.allclose(env.m.mat_texrepeat[env.m.material("groundplane").id], [dr["grid"], dr["grid"]])
    assert np.allclose(env.vmax, kin.vmax) and np.allclose(env.tmax, kin.tmax)
    assert np.allclose(env.lo, kin.lo, atol=1e-4) and np.allclose(env.hi, kin.hi, atol=1e-4)
    rng, worst = np.random.default_rng(2), 0.0
    for _ in range(20):
        bow = rng.uniform(0, V.BOW_MAX)
        arms = rng.uniform(kin.lo[kin.arm], kin.hi[kin.arm])
        worst = max(worst, float(np.abs(env.command(bow, arms) - kin.command(bow, arms)).max()))
    sole = max(abs(a - b) for a, b in zip(env.sole_x, kin.sole_x))
    print(f"[점검] MuJoCo 대조: 목표각 최대 차 {np.degrees(worst):.4f}°, 질량 차 {env.mass - kin.mass:+.4f} kg, " f"발바닥 x 차 {sole * 1000:.2f} mm, DR·한계 일치")
    assert worst < np.radians(0.5) and sole < 1e-3
    print("[점검] 통과")


if __name__ == "__main__":
    self_check()
