"""K1 저수준 전신 자립 숙임 RL 제어기 (50 Hz). 시뮬 진실 CoM_x 없이 IMU·관절 엔코더와 명령 [bow, 팔 10]만 쓴다.
  CPU 점검: python src/bow_rl.py --self-check    |  학습: ~/isaac/env_isaaclab/bin/python src/bow_rl.py --train
  시험    : ~/isaac/env_isaaclab/bin/python src/bow_rl.py --play [--checkpoint .../model_800.pt]
런타임(BowRLController)은 numpy만 쓴다. torch·isaaclab·rsl_rl·onnx는 함수 안에서만 import한다.
"""
import argparse, copy, importlib.util, tempfile, time
from pathlib import Path
import numpy as np, yaml
import k1_isaac_env as K1  # mujoco·mink 대체 모듈을 먼저 등록하므로 k1_vla_env보다 앞에 둔다
import k1_vla_env as V
from k1_isaac_env import K1Kinematics, _rot
SIM_DT = K1.SIM_DT  # 0.005 s = 200 Hz (k1_isaac_env.py, k1_squat_cfg.py)
DECIMATION = 4  # 정책 주기 = 물리 4스텝 (04_bow_look.py)
STEP_DT = SIM_DT * DECIMATION  # 0.02 s = 50 Hz (공식 sim2real.yaml step_dt)
HISTORY_LEN = 5  # 공식 sim2real.yaml history_length, frame_major 과거→최신
LOWER_LEN = 13  # k1_config.yaml robot_joint_order 앞 13개: 다리 12 + waist_yaw
ACTION_SCALE, RAW_CLIP = 0.25, 5.0  # 공식 sim2real.yaml actions.joint_pos scale, raw_clip
ANG_VEL_SCALE, JOINT_VEL_SCALE = 0.2, 0.05  # 공식 sim2real.yaml base_ang_vel, joint_vel_rel scale
OBS_DIM = 3 + 3 + 2 + 10 + 23 + 23 + LOWER_LEN  # 77: 각속도·중력·bow·팔 명령·관절각·관절속도·직전 행동
POLICY_OBS_DIM = HISTORY_LEN * OBS_DIM  # 385
CRITIC_OBS_DIM = POLICY_OBS_DIM + OBS_DIM + 3 + 1 + 2 + 2 + 6  # 476: 무노이즈 관측·속도·높이·발 이탈·접지·손 외력
HIDDEN = [256, 128, 128]  # K1Rev1FlatPPORunnerCfg actor·critic 은닉층
WEIGHT_KEYS = tuple(f"{k}{i}" for i in (0, 2, 4, 6) for k in "wb")  # actor Sequential의 Linear 층 번호
EPISODE_S = 10.0  # k1_values.yaml TRY_TIME
BOW_DOWN_RATE, BOW_UP_RATE = 0.9, 0.5  # [rad/s] 04_bow_look.py DOWN, UP
SWITCH_S = 2.0  # [s] 명령·외력 평균 전환 시간 (04_bow_look.py HOLD)
MOVE_S = 1.0  # [s] 팔 구간 1개 시간 (gen_demos.py MOVE_S)
FOOT_FORCE_N, FALL_CONTACT_N = 5.0, 1.0  # [N] 접지 판정, 낙상 접촉 판정 (04_bow_look.py)
MIN_PELVIS_Z, MAX_FOOT_STRAY_M = 0.45, 0.12  # [m] 낙상 골반 높이, 발 이탈 한계 (04_bow_look.py)
HEIGHT_ERROR, YAW_ARM_M = 0.03, 0.4  # [m] k1_values.yaml HEIGHT_ERROR / 몸 회전각 환산 거리 (04_bow_look.py)
HAND_FORCE_MAX_N = 10.0  # [N] 손 외력 ±10 (k1_values.yaml 상자 0.1~2.0 kg, eval_mujoco 접촉력 1~9 N 포괄)
PUSH_VEL_MAX, PUSH_INTERVAL_S = 0.3, 10.0  # [m/s] 골반 섭동 (작업 지시 Stage 2-A), [s] 평균 간격 (velocity_env_cfg.py push_robot 하한)
MASS_RANGE, FRICTION_RANGE = (0.9, 1.1), (0.4, 1.2)  # 질량 배율, 발 마찰 (작업 지시 Stage 2-A)
FRICTION_BUCKETS = 64  # PhysX 재질 수 제한 (Isaac Lab randomize_rigid_body_material num_buckets 방식)
NOISE_ANG_VEL, NOISE_GRAV, NOISE_Q, NOISE_QD = 0.2, 0.05, 0.01, 0.5  # Actor 관측 ±균등 노이즈 (velocity_env_cfg.py)
ANKLE_SAFE_RATIO = 0.8  # k1_values.yaml 모터 안전율 80%
TRAIN_ENVS, PLAY_ENVS, MAX_ITERATIONS, STEPS_PER_ENV, SAVE_INTERVAL = 2048, 64, 800, 24, 100  # 작업 지시 Stage 2-A
LOG_ROOT = V.WS / "outputs/bow_rl"
PLAY_BOWS, PLAY_PUSH_PHASE = (0.0, 50.8, 58.0, 42.0, 0.0), 3  # [deg] 구간당 SWITCH_S (50.8 = push_v4 관측각), 42°에서 양팔 밀기·손 외력
# 양손 밀기 자세: gen_demos 밀기 경로를 손 y=±0.13 m(블록 배치 중앙)로 벌려 z=0.80, bow 42°에서 .venv IK 1회 계산 (자기 충돌 0)
PLAY_PUSH_ARMS = (-1.015, 0.0, -0.036, 0.026, -0.004, -1.015, 0.0, 0.036, 0.026, 0.004)
def build_frame(cat, ang_vel_b, proj_grav_b, bow_cmd, bow_meas, arm_cmd_rel, q_rel, qd, last_action):
    """단일 관측 77차원. 실기(np.concatenate)와 학습(torch.cat)이 같은 식을 쓴다. bow_*는 길이 1 축을 가진다."""
    return cat([ang_vel_b * ANG_VEL_SCALE, proj_grav_b, bow_cmd, bow_meas - bow_cmd, arm_cmd_rel, q_rel, qd * JOINT_VEL_SCALE, last_action], -1)
_bow_of = lambda grav, atan2: atan2(grav[..., 0], -grav[..., 2])  # 골반 좌표계 중력(..., 3) → 전방 숙임각 [rad]

def make_hip_hinge_torch(kin, device):
    """K1Kinematics.target_pose·command의 병렬판: f(bow (N,), arms (N,10)) -> (q_hinge, cmd_23). 입력은 온보드 명령과 URDF뿐이다."""
    import torch
    new = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
    joints = []
    for name, parent, child, xyz, rpy, axis in kin.joints:
        if axis is not None:
            x, y, z = axis
            axis = (new([[0, -z, y], [z, 0, -x], [-y, x, 0]]), new(axis), kin.names.index(name))
        joints.append((name, parent, child, new(xyz), new(rpy), axis))
    mass, com, ready, kp = {n: float(m) for n, m in kin.mass_of.items()}, {n: new(c) for n, c in kin.com_of.items()}, new(kin.ready), new(kin.kp)
    arm, eye, down, (left_foot, right_foot), root = kin.arm.tolist(), torch.eye(3, device=device), new([0.0, 0.0, -K1.G]), K1.FEET, kin.root_link
    def pose(bow, arms, ank):
        """발바닥이 평평한 자세의 순기구학 (K1Kinematics.pose). 첫 반환값은 CoM_x - 발목_x."""
        (q := ready.repeat(len(bow), 1))[:, arm] = arms
        q[:, kin.ankle] += ank[:, None]
        q[:, kin.hip] -= (bow + ank)[:, None]
        cos, sin, o, i = torch.cos(bow), torch.sin(bow), torch.zeros_like(bow), torch.ones_like(bow)
        rot, pos, axes = {root: torch.stack([cos, o, sin, o, i, o, -sin, o, cos], 1).view(-1, 3, 3)}, {root: q.new_zeros(len(bow), 3)}, {}
        for name, parent, child, xyz, rpy, axis in joints:
            r, p = rot[parent] @ rpy, pos[parent] + rot[parent] @ xyz
            if axis is not None:
                k, direction, j = axis
                axes[name], angle = (child, p, r @ direction), q[:, j, None, None]
                r = r @ (eye + torch.sin(angle) * k + (1 - torch.cos(angle)) * (k @ k))
            rot[child], pos[child] = r, p
        total = {k: [mass[k], mass[k] * (pos[k] + rot[k] @ com[k])] for k in rot}  # 링크별 (아래쪽 질량, 질량×CoM)
        for _, parent, child, *_ in reversed(joints):
            total[parent] = [total[parent][0] + total[child][0], total[parent][1] + total[child][1]]
        return total[root][1][:, 0] / total[root][0] - 0.5 * (pos[left_foot][:, 0] + pos[right_foot][:, 0]), q, pos, axes, total
    def solve(bow, arms):
        a0, a1 = torch.zeros_like(bow), torch.full_like(bow, 0.05)  # 할선법 초기값 (K1Kinematics.target_pose)
        f0, result = pose(bow, arms, a0)[0], pose(bow, arms, a1)
        for _ in range(6):  # 작업 명세 고정 6회. 수렴(1e-6, target_pose와 동일) 뒤에는 갱신하지 않는다
            go = (((f1 := result[0]) - f0).abs() > 1e-9) & (f1.abs() >= 1e-6)
            a0, a1, f0 = torch.where(go, a1, a0), torch.where(go, a1 - f1 * (a1 - a0) / (f1 - f0), a1), torch.where(go, f1, f0)
            result = pose(bow, arms, a1)
        _, q, pos, axes, total = result
        com_all, yl, yr = total[root][1] / total[root][0], pos[left_foot][:, 1], pos[right_foot][:, 1]
        left, tau = (com_all[:, 1] - yr) / (yl - yr), []  # 좌우 발 지면반력 정역학 분배 (K1Kinematics.command)
        for name in kin.names:
            child, anchor, axis = axes[name]
            torque = torch.linalg.cross(arm_vec := total[child][1] / total[child][0] - anchor, (total[child][0] * down).expand_as(arm_vec))
            if name in kin.legs:
                foot, share = (left_foot, left) if name.startswith("left") else (right_foot, 1 - left)
                grf = torch.stack([com_all[:, 0], pos[foot][:, 1], pos[foot][:, 2]], 1) - anchor
                torque += torch.linalg.cross(grf, -kin.mass * share[:, None] * down)
            tau.append(-(torque * axis).sum(1))
        return q, q + torch.stack(tau, 1) / kp
    return solve

class BowRLController:
    """순수 numpy 런타임. step_substep을 물리 서브스텝마다 부르면 50 Hz마다 추론하고 사이에는 목표각을 유지한다."""
    def __init__(self, npz_path, kin=None):
        self.kin = kin or K1Kinematics()
        assert list(self.kin.arm) == list(range(LOWER_LEN, len(self.kin.names))), "관절 순서가 다릅니다"
        sizes, self.layers = [POLICY_OBS_DIM, *HIDDEN, LOWER_LEN], []
        with np.load(npz_path) as data:
            for index, (n_in, n_out) in zip((0, 2, 4, 6), zip(sizes, sizes[1:])):
                w, b = data[f"w{index}"], data[f"b{index}"]
                if w.shape != (n_out, n_in) or b.shape != (n_out,) or not (np.isfinite(w).all() and np.isfinite(b).all()):
                    raise ValueError(f"가중치 형식 오류: {npz_path} w{index} {w.shape} b{index} {b.shape}")
                self.layers.append((w, b))
        meta, self.use_hinge = Path(npz_path).with_name("sim2real_bow.yaml"), True  # 기준점 판별: 파일이 없으면 v2 힙 힌지
        if meta.exists():
            base = str((yaml.safe_load(meta.read_text(encoding="utf-8")) or {}).get("action_base"))
            if "K1Kinematics" not in base and "hip_pitch -= bow_cmd" not in base:
                raise ValueError(f"알 수 없는 action_base: {base!r} ({meta})")
            self.use_hinge = "K1Kinematics" in base
        self.reset()
    def reset(self):
        self.history, self.target, self.since, self.last_action = None, None, STEP_DT, np.zeros(LOWER_LEN)  # 첫 서브스텝에서 바로 추론
    def mlp(self, x):
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:  # ELU
                x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
        return x
    def step_substep(self, dt, ang_vel_b, proj_grav_b, bow_cmd, arm_cmd, q_23, qd_23):
        """온보드 센서와 고수준 명령 → 23관절 위치 목표 (k1_config.yaml 순서, ff=0)."""
        if self.since >= STEP_DT - 1e-9:
            self.since -= STEP_DT
            self._infer(*(np.asarray(x, float) for x in (ang_vel_b, proj_grav_b, bow_cmd, arm_cmd, q_23, qd_23)))
        self.since += dt
        return self.target.copy()
    def _infer(self, ang_vel, grav, bow_cmd, arm_cmd, q, qd):
        kin, bow_meas = self.kin, _bow_of(grav, np.arctan2)
        frame = build_frame(np.concatenate, ang_vel, grav, bow_cmd[None], bow_meas[None], arm_cmd - kin.ready[kin.arm], q - kin.ready, qd, self.last_action)
        # 첫 프레임은 5회 복제 (공식 ObservationHistoryBuffer::append)
        self.history = np.tile(frame, (HISTORY_LEN, 1)) if self.history is None else np.vstack([self.history[1:], frame])
        self.last_action = np.clip(self.mlp(self.history.reshape(-1)), -RAW_CLIP, RAW_CLIP)
        arm_cmd = np.clip(arm_cmd, kin.lo[kin.arm], kin.hi[kin.arm])
        cmd = kin.command(float(bow_cmd), arm_cmd) if self.use_hinge else self._command_v1(bow_cmd, bow_meas, arm_cmd)
        lower = np.clip(cmd[:LOWER_LEN] + ACTION_SCALE * self.last_action, kin.lo[:LOWER_LEN], kin.hi[:LOWER_LEN])
        self.target = np.concatenate([lower, cmd[LOWER_LEN:]])
    def _command_v1(self, bow_cmd, bow_meas, arm_cmd):
        """v1 기준점: ready에서 hip_pitch -= bow_cmd, 팔은 측정 bow의 URDF 중력 토크 / kp만큼 보상."""
        kin, cmd = self.kin, self.kin.ready.copy()
        cmd[kin.arm] = arm_cmd
        frames, axes = kin.fk(cmd, _rot((0, 1, 0), bow_meas))
        sub, cmd[kin.hip] = kin.subtrees(frames), cmd[kin.hip] - bow_cmd
        for i in kin.arm:
            child, anchor, axis = axes[kin.names[i]]
            cmd[i] -= np.cross(sub[child][1] / sub[child][0] - anchor, [0, 0, -sub[child][0] * K1.G]) @ axis / kin.kp[i]
        return cmd

def export_policy(actor_module, out_dir):
    """actor(Sequential) → policy_weights.npz, policy.onnx(onnx가 있을 때), sim2real_bow.yaml. 저장 직후 대조한다."""
    import torch
    (out_dir := Path(out_dir)).mkdir(parents=True, exist_ok=True)
    actor = copy.deepcopy(actor_module).cpu().float().eval()
    np.savez(out_dir / "policy_weights.npz", **{k: actor.state_dict()[f"{k[1:]}.{'weight' if k[0] == 'w' else 'bias'}"].numpy() for k in WEIGHT_KEYS})
    if importlib.util.find_spec("onnx"):
        import onnx
        torch.onnx.export(actor, torch.zeros(1, POLICY_OBS_DIM), str(out_dir / "policy.onnx"), input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False)
        onnx.checker.check_model(onnx.load(str(out_dir / "policy.onnx")))
    else:
        print("[추출] onnx 모듈이 없어 policy.onnx를 건너뜁니다 (env_isaaclab에서 추출하세요)", flush=True)
    terms = [("base_ang_vel", 3, ANG_VEL_SCALE), ("projected_gravity", 3, 1.0), ("bow_obs", 2, 1.0), ("arm_cmd_rel", 10, 1.0),
             ("joint_pos_rel", 23, 1.0), ("joint_vel_rel", 23, JOINT_VEL_SCALE), ("last_action", LOWER_LEN, 1.0)]
    kin = K1Kinematics()
    meta = dict(joint_names=list(kin.names), action_joints=list(kin.names[:LOWER_LEN]), step_dt=STEP_DT, action_scale=ACTION_SCALE,
                raw_clip=RAW_CLIP, history_length=HISTORY_LEN, layout="frame_major", observations=[dict(name=n, dim=d, scale=s) for n, d, s in terms],
                default_position=kin.ready.tolist(), stiffness=kin.kp.tolist(), damping=kin.kd.tolist(),
                action_base="K1Kinematics.command(bow_cmd, clip(arm_cmd))[:13]", upper_body="K1Kinematics.command(bow_cmd, clip(arm_cmd))[13:]")
    (out_dir / "sim2real_bow.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    controller = BowRLController(out_dir / "policy_weights.npz", kin)  # yaml을 쓴 뒤에 읽어야 옛 action_base를 읽지 않는다
    with torch.no_grad():
        x = torch.randn(10, POLICY_OBS_DIM, generator=torch.Generator().manual_seed(0))
        assert np.allclose(actor(x).numpy(), controller.mlp(x.numpy()), rtol=0, atol=1e-5), "PyTorch↔NumPy 불일치"
    print(f"[추출] {out_dir} (PyTorch↔NumPy 10개 입력 일치)", flush=True)
def make_env(num_envs, device, play):
    """Isaac Lab DirectRLEnv를 만든다. AppLauncher 뒤에만 부른다."""
    import isaaclab.sim as sim_utils, torch
    from isaaclab.actuators import ImplicitActuatorCfg; from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg; from isaaclab.scene import InteractiveSceneCfg; from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, wrap_to_pi
    kin = K1Kinematics()
    by_name = lambda values: {n: float(v) for n, v in zip(kin.names, values)}
    scene = InteractiveSceneCfg(num_envs=num_envs, env_spacing=K1.ENV_SPACING)
    scene.ground = AssetBaseCfg(prim_path="/World/ground", collision_group=-1, spawn=sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="multiply")))  # 바닥 1.0 × 로봇 마찰 = 유효 마찰이 곧 무작위 발 마찰
    scene.dome = AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=K1.SKY_INTENSITY))
    scene.robot = ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(K1.USD), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_linear_velocity=K1.MAX_LIN_VEL, max_angular_velocity=K1.MAX_ANG_VEL, max_depenetration_velocity=K1.MAX_DEPEN_VEL),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,
                solver_position_iteration_count=K1.SOLVER_POS_ITERS, solver_velocity_iteration_count=K1.SOLVER_VEL_ITERS)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=by_name(kin.ready)), actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=[".*"], stiffness=by_name(kin.kp), damping=by_name(kin.kd),
            effort_limit_sim=by_name(kin.tmax), velocity_limit_sim=by_name(kin.vmax), armature=by_name(kin.armature))})
    scene.body_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*")
    cfg = DirectRLEnvCfg(seed=42, decimation=DECIMATION, episode_length_s=2 * EPISODE_S if play else EPISODE_S,  # 시험은 시나리오 중 시간 초과 방지
        action_space=LOWER_LEN, observation_space=POLICY_OBS_DIM, state_space=CRITIC_OBS_DIM, scene=scene, sim=sim_utils.SimulationCfg(dt=SIM_DT, render_interval=DECIMATION, device=device,
                                    physx=sim_utils.PhysxCfg(gpu_max_rigid_patch_count=K1.GPU_PATCHES)))
    class K1BowManipRLEnv(DirectRLEnv):
        def __init__(self, cfg):
            super().__init__(cfg)
            n, dev = self.num_envs, self.device
            new = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
            zeros = lambda *shape: torch.zeros(n, *shape, device=dev)
            self.kin, self.play, self.robot, sensor = kin, play, self.scene["robot"], self.scene["body_forces"]
            self.ids = K1.joint_map(kin.names, self.robot.joint_names).tolist()  # config 순서 → USD 번호
            self.hands, self.feet = ([self.robot.body_names.index(b) for b in names] for names in (K1.HANDS, K1.FEET))
            self.torso, self.sensor_feet = self.robot.body_names.index("torso_link"), [sensor.body_names.index(f) for f in K1.FEET]
            self.sensor_others = [i for i, b in enumerate(sensor.body_names) if b not in K1.FEET]
            self.q_reset, self.root_reset = (new(x) for x in kin.stand(kin.ready[kin.arm]))
            self.ready, self.lo, self.hi, self.tmax = (new(x) for x in (kin.ready, kin.lo, kin.hi, kin.tmax))
            self.arm, self.arm_vmax = kin.arm.tolist(), new(kin.vmax[kin.arm])
            self.arm_lo, self.arm_hi = self.lo[self.arm].clone(), self.hi[self.arm].clone()
            self.arm_lo[[3, 8]] = 0.0  # 팔꿈치 명령 범위 [0, ELBOW_MAX]
            self.side = [i for i, name in enumerate(kin.names[:LOWER_LEN]) if any(k in name for k in ("hip_roll", "hip_yaw", "ankle_roll", "waist"))]
            self.ankle_ids = [self.ids[i] for i in kin.ankle]
            self.yield_nm, self.hip_hinge = new(kin.yield_nm), make_hip_hinge_torch(kin, dev)
            self.bow_cmd, self.bow_goal, self.arm_time, self.active, self.force_w, self.applied_force = zeros(), zeros(), zeros(), zeros(2), zeros(2, 3), zeros(2, 3)
            self.arm_cmd, self.arm_start, self.arm_goal = (self.ready[self.arm].repeat(n, 1) for _ in range(3))
            self.last_act, self.raw_act, self.prev_raw = zeros(LOWER_LEN), zeros(LOWER_LEN), zeros(LOWER_LEN)
            self.q_hinge, self.target = self.ready.repeat(n, 1), self.ready.repeat(n, 1)
            self.history, self.fresh = zeros(HISTORY_LEN, OBS_DIM), torch.ones(n, dtype=torch.bool, device=dev)
            self.feet_home, self.home, self.need_home, self._cache = zeros(2, 2), zeros(3), torch.ones_like(self.fresh), (None, None)
            self.stray, self.shift, self.contact = zeros(2), zeros(3), zeros(2)
        _rand = lambda self, *shape, low=0.0, high=1.0: low + (high - low) * torch.rand(*shape, device=self.device)
        def set_command(self, bow_goal, arm_goal, force_w):
            """시험 시나리오용: 전 환경에 목표 숙임각 [rad], 팔 목표(10), 손 외력(월드, 2x3)을 준다."""
            self.bow_goal[:], self.arm_start[:], self.arm_time[:] = bow_goal, self.arm_cmd, 0.0
            self.arm_goal[:], self.force_w[:] = self.arm_cmd.new_tensor(arm_goal), self.arm_cmd.new_tensor(force_w)
        def _sample_commands(self):
            n, p = self.num_envs, STEP_DT / SWITCH_S
            flip = self._rand(n) < p  # 숙임: 절반은 직립 복귀, 절반은 [0, 60°] 새 목표
            goal = torch.where(self._rand(n) < 0.5, 0.0, self._rand(n, high=float(V.BOW_MAX)))
            self.bow_goal = torch.where(flip, goal, self.bow_goal)
            flip, mode = self._rand(n) < p, torch.randint(0, 4, (n,), device=self.device)  # 팔: 없음(ready 복귀)·왼팔·오른팔·양팔
            active = torch.stack([mode % 2, mode // 2], 1).float()
            sample = self.arm_lo + (self.arm_hi - self.arm_lo) * self._rand(n, 10)
            goal = torch.where(active.repeat_interleave(5, 1) > 0, sample, self.ready[self.arm])
            self.active = torch.where(flip[:, None], active, self.active)
            self.arm_start = torch.where(flip[:, None], self.arm_cmd, self.arm_start)
            self.arm_goal, self.arm_time = torch.where(flip[:, None], goal, self.arm_goal), torch.where(flip, 0.0, self.arm_time)
            flip = self._rand(n, 2) < p  # 손 외력: 절반은 끔
            force = self._rand(n, 2, 3, low=-HAND_FORCE_MAX_N, high=HAND_FORCE_MAX_N) * (self._rand(n, 2, 1) < 0.5)
            self.force_w = torch.where(flip[..., None], force, self.force_w)
            if len(ids := (self._rand(n) < STEP_DT / PUSH_INTERVAL_S).nonzero().squeeze(-1)):  # 골반 수평 속도 섭동
                velocity = self.robot.data.root_vel_w[ids].clone()
                velocity[:, :2] += self._rand(len(ids), 2, low=-PUSH_VEL_MAX, high=PUSH_VEL_MAX)
                self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)
        def _update_commands(self):
            if not self.play:
                self._sample_commands()
            self.bow_cmd += (self.bow_goal - self.bow_cmd).clamp(-BOW_UP_RATE * STEP_DT, BOW_DOWN_RATE * STEP_DT)
            self.arm_time += STEP_DT
            blend = 0.5 - 0.5 * torch.cos(torch.pi * (self.arm_time / MOVE_S).clamp(max=1.0))  # 코사인 보간 + 속도 제한
            desired, limit = self.arm_start + (self.arm_goal - self.arm_start) * blend[:, None], self.arm_vmax * STEP_DT
            self.arm_cmd += (desired - self.arm_cmd).clamp(-limit, limit)
        def _pre_physics_step(self, actions):
            self.prev_raw, self.raw_act = self.last_act, actions.clone()
            self.last_act = actions.clamp(-RAW_CLIP, RAW_CLIP)
            self.q_hinge, cmd = self.hip_hinge(self.bow_cmd, self.arm_cmd.clamp(self.lo[self.arm], self.hi[self.arm]))
            lower = (cmd[:, :LOWER_LEN] + ACTION_SCALE * self.last_act).clamp(self.lo[:LOWER_LEN], self.hi[:LOWER_LEN])
            self.target = torch.cat([lower, cmd[:, LOWER_LEN:]], 1)
            # 손 외력: 시험은 시나리오 값, 학습은 숙임·팔 이동 중인 활성 손에만
            moving = ((self.bow_cmd > 0) | (self.arm_time < MOVE_S))[:, None]
            self.applied_force = self.force_w if self.play else self.force_w * (self.active * moving)[..., None]
            local = quat_apply_inverse(self.robot.data.body_quat_w[:, self.hands], self.applied_force)  # 링크 좌표계 힘
            self.robot.permanent_wrench_composer.set_forces_and_torques(forces=local, torques=torch.zeros_like(local), body_ids=self.hands)
        def _apply_action(self):
            deg = torch.rad2deg(self.robot.data.joint_pos[:, self.ankle_ids])  # 발목 pitch 각도별 항복 토크 94구간
            bins = ((deg - kin.first_bin) / kin.bin_width).clamp(0, len(kin.yield_nm) - 1).long()
            self.robot.write_joint_effort_limit_to_sim(torch.minimum(self.yield_nm[bins], self.tmax[kin.ankle]), joint_ids=self.ankle_ids)
            self.robot.set_joint_position_target(self.target, joint_ids=self.ids)
        _bow_meas = lambda self: _bow_of(self.robot.data.projected_gravity_b, torch.atan2)
        def _get_dones(self):
            data = self.robot.data
            here = torch.cat([data.root_pos_w[:, :2], euler_xyz_from_quat(data.root_quat_w)[2][:, None]], 1)
            feet = data.body_pos_w[:, self.feet, :2]
            self.feet_home = torch.where(self.need_home[:, None, None], feet, self.feet_home)  # 리셋 후 첫 스텝의 자리
            self.home, self.need_home = torch.where(self.need_home[:, None], here, self.home), torch.zeros_like(self.need_home)
            self.shift = here - self.home
            self.shift[:, 2] = YAW_ARM_M * wrap_to_pi(self.shift[:, 2])
            self.stray = (feet - self.feet_home).norm(dim=-1)
            forces = self.scene["body_forces"].data.net_forces_w.norm(dim=-1)
            self.contact = (forces[:, self.sensor_feet] > FOOT_FORCE_N).float()
            quat = data.body_quat_w[:, self.torso]
            tilt = torch.acos((1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)).clamp(-1, 1))
            fallen = (forces[:, self.sensor_others] > FALL_CONTACT_N).any(1) | (data.root_pos_w[:, 2] < MIN_PELVIS_Z) | (tilt > V.TILT_FAILSAFE)
            if not self.play:
                fallen |= (self.stray > MAX_FOOT_STRAY_M).any(1)
            return fallen, self.episode_length_buf >= self.max_episode_length
        def _get_rewards(self):
            data, lower, ankles = self.robot.data, self.ids[:LOWER_LEN], self.ankle_ids
            error = (self._bow_meas() - self.bow_cmd).abs()
            off, height = (data.joint_pos[:, lower] - self.q_hinge[:, :LOWER_LEN]).abs(), (data.root_pos_w[:, 2] - self.root_reset[2]).abs()  # 힙 힌지 목표 대비
            reward = 4.0 * torch.exp(-error / 0.1) + 12.0 * (1.0 - error) + 2.0 * self.contact.all(1)  # 04_bow_look.py 보상식
            reward += 2.0 * torch.exp(-off.sum(1)) - 20.0 * self.shift[:, 1:].norm(dim=1)  # 전 구간: 하체 자세, 좌우·회전 이탈
            reward += torch.exp(-self.bow_cmd / 0.1) * (torch.exp(-height / HEIGHT_ERROR) - 20.0 * self.shift[:, 0].abs())  # 직립 복귀: 높이·전후
            reward -= 60.0 * self.stray.sum(1) + 3.0 * data.projected_gravity_b[:, 1].abs() + off[:, self.side].sum(1)
            reward -= 0.5 * (data.root_ang_vel_b ** 2).sum(1) * (error < 0.1)
            reward -= 0.02 * ((self.raw_act - self.prev_raw) ** 2).sum(1)
            reward -= 0.1 * ((ANKLE_SAFE_RATIO * data.applied_torque[:, lower] / data.joint_effort_limits[:, lower]) ** 2).sum(1)
            use = data.applied_torque[:, ankles].abs() / data.joint_effort_limits[:, ankles]
            reward -= 2.0 * (torch.relu(use - ANKLE_SAFE_RATIO) ** 2).sum(1)  # 발목 항복 여유
            self.extras["log"] = {"각도 오차 [도]": error.mean().rad2deg(), "발 이탈 [cm]": 100 * self.stray.mean(), "발목 항복 사용률": use.max(1).values.mean()}
            return reward * STEP_DT - 2.0 * self.reset_terminated
        def _frame(self, ang_vel, grav, q, qd):
            return build_frame(torch.cat, ang_vel, grav, self.bow_cmd[:, None], _bow_of(grav, torch.atan2)[:, None], self.arm_cmd - self.ready[self.arm], q - self.ready, qd, self.last_act)
        def _get_observations(self):
            # RSL-RL의 get_observations()가 다시 불러도 히스토리·명령이 두 번 진행되지 않게 스텝당 한 번만 계산
            if self._cache[0] == self.common_step_counter:
                return self._cache[1]
            self._update_commands()
            data, noise = self.robot.data, lambda x, a: x + self._rand(*x.shape, low=-a, high=a)
            q, qd = data.joint_pos[:, self.ids], data.joint_vel[:, self.ids]
            frame = self._frame(noise(data.root_ang_vel_b, NOISE_ANG_VEL), noise(data.projected_gravity_b, NOISE_GRAV), noise(q, NOISE_Q), noise(qd, NOISE_QD))
            self.history = torch.where(self.fresh[:, None, None], frame[:, None], torch.cat([self.history[:, 1:], frame[:, None]], 1))
            self.fresh = torch.zeros_like(self.fresh)
            policy = self.history.reshape(self.num_envs, -1).clone()  # PPO가 참조를 보관하므로 복사
            critic = torch.cat([policy, self._frame(data.root_ang_vel_b, data.projected_gravity_b, q, qd), data.root_lin_vel_b,
                                data.root_pos_w[:, 2:3], self.stray, self.contact, self.applied_force.flatten(1)], 1)
            self._cache = (self.common_step_counter, {"policy": policy, "critic": critic})
            return self._cache[1]
        def _randomize_physics(self, env_ids):
            """질량 배율과 마찰 (PhysX view는 CPU 텐서, Isaac Lab events.py 방식)."""
            view, data, ids = self.robot.root_physx_view, self.robot.data, env_ids.cpu()
            ratio = MASS_RANGE[0] + (MASS_RANGE[1] - MASS_RANGE[0]) * torch.rand(len(ids), self.robot.num_bodies)
            masses, inertias, materials = view.get_masses(), view.get_inertias(), view.get_material_properties()
            masses[ids] = data.default_mass[ids].cpu() * ratio
            inertias[ids] = data.default_inertia[ids].cpu() * ratio[..., None]
            bucket = torch.randint(0, FRICTION_BUCKETS, (len(ids), 1)) / (FRICTION_BUCKETS - 1)
            friction = FRICTION_RANGE[0] + (FRICTION_RANGE[1] - FRICTION_RANGE[0]) * bucket
            materials[ids, :, 0] = materials[ids, :, 1] = friction.expand(-1, materials.shape[1])  # 정지·운동 마찰
            view.set_masses(masses, ids), view.set_inertias(inertias, ids), view.set_material_properties(materials, ids)
        def _reset_idx(self, env_ids):
            super()._reset_idx(env_ids)
            self._randomize_physics(env_ids)
            pose, q = torch.zeros(len(env_ids), 7, device=self.device), torch.zeros(len(env_ids), len(self.ids), device=self.device)
            pose[:, :3], pose[:, 3] = self.root_reset + self.scene.env_origins[env_ids], 1.0
            self.robot.write_root_pose_to_sim(pose, env_ids=env_ids)
            self.robot.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)
            q[:, self.ids] = self.q_reset  # USD 관절 순서
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
            self.robot.set_joint_position_target(q, env_ids=env_ids)
            self.bow_cmd[env_ids] = self.bow_goal[env_ids] = self.arm_time[env_ids] = 0.0
            self.arm_cmd[env_ids] = self.arm_start[env_ids] = self.arm_goal[env_ids] = self.ready[self.arm]
            for value in (self.active, self.force_w, self.applied_force, self.last_act, self.raw_act, self.prev_raw):
                value[env_ids] = 0.0
            self.q_hinge[env_ids], self.fresh[env_ids], self.need_home[env_ids] = self.q_reset, True, True
            self.stray[env_ids], self.contact[env_ids], self._cache = 0.0, 1.0, (None, None)
    return K1BowManipRLEnv(cfg)

def runner_cfg(max_iterations, device):
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
    return RslRlOnPolicyRunnerCfg(seed=42, device=device, num_steps_per_env=STEPS_PER_ENV, max_iterations=max_iterations, save_interval=SAVE_INTERVAL,
        experiment_name="k1_bow_rl", obs_groups={"policy": ["policy"], "critic": ["critic"]},  # K1Rev1FlatPPORunnerCfg 기반, 값은 작업 지시 Stage 2-A
        policy=RslRlPpoActorCriticCfg(init_noise_std=0.20, activation="elu", actor_hidden_dims=HIDDEN, critic_hidden_dims=HIDDEN,
                                      actor_obs_normalization=False, critic_obs_normalization=False), algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.0,  # 04_bow_look.py 127행 entropy_coef=0.0 (std 발산 방지)
            num_learning_epochs=5, num_mini_batches=4, learning_rate=3.0e-4, schedule="adaptive",
            gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)).to_dict()

def play_scenario(wrapped, policy):
    """0° → 50.8° → 58° → 42°(양팔 밀기 + 손 10 N) → 0°. 생존율·각도 오차·발 밀림·발목 항복 사용률을 출력한다."""
    import torch
    sim = wrapped.unwrapped
    lost, (stray, use) = torch.zeros(sim.num_envs, dtype=torch.bool, device=sim.device), torch.zeros(2, sim.num_envs, device=sim.device)
    with torch.inference_mode():
        obs = wrapped.get_observations()
        for phase, bow in enumerate(PLAY_BOWS):
            push, errors = phase == PLAY_PUSH_PHASE, []
            force = [[-HAND_FORCE_MAX_N if push else 0.0, 0.0, 0.0]] * 2  # 밀기 반력: 몸 쪽(-x)
            sim.set_command(float(np.radians(bow)), PLAY_PUSH_ARMS if push else sim.kin.ready[sim.kin.arm], force)
            for _ in range(round(SWITCH_S / STEP_DT)):
                obs = wrapped.step(policy(obs))[0]
                lost |= sim.reset_terminated
                errors.append((sim._bow_meas() - sim.bow_cmd).abs())
                ratio = (sim.robot.data.computed_torque[:, sim.ankle_ids].abs() / sim.robot.data.joint_effort_limits[:, sim.ankle_ids]).max(1).values
                stray, use = torch.where(lost, stray, torch.maximum(stray, sim.stray.max(1).values)), torch.where(lost, use, torch.maximum(use, ratio))
            alive = ~lost
            error = torch.rad2deg(torch.stack(errors)[:, alive].mean()).item() if alive.any() else float("nan")
            print(f"[시험] 구간 {phase + 1} bow {bow:4.1f}°{' + 양팔 밀기·10 N' if push else ''}: " f"생존 {int(alive.sum())}/{sim.num_envs}, 평균 각도 오차 {error:.2f}°", flush=True)
    print(f"[시험] 생존율 {100 * alive.float().mean().item():.1f}% ({int(alive.sum())}/{sim.num_envs})", flush=True)
    if alive.any():
        print(f"[시험] 생존 로봇 발 밀림 최대 {100 * stray[alive].max().item():.1f} cm (중앙값 {100 * stray[alive].median().item():.1f} cm), "
              f"발목 항복 사용률 최대 {100 * use[alive].max().item():.0f}%", flush=True)

def run_isaac(args):
    from isaaclab.app import AppLauncher
    args.headless, ok = getattr(args, "headless", False) or args.train, False
    app = AppLauncher(args).app
    try:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        checkpoint = args.checkpoint or max(LOG_ROOT.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime, default=None)
        if args.play and checkpoint is None:
            raise FileNotFoundError(f"체크포인트가 없습니다: {LOG_ROOT} (먼저 --train)")
        env = make_env(args.num_envs or (PLAY_ENVS if args.play else TRAIN_ENVS), args.device, args.play)
        wrapped = RslRlVecEnvWrapper(env)
        log_dir = None if args.play else LOG_ROOT / time.strftime("%Y-%m-%d_%H-%M-%S")
        runner = OnPolicyRunner(wrapped, runner_cfg(args.max_iterations, args.device), log_dir=log_dir and str(log_dir), device=args.device)
        if args.play:
            runner.load(str(checkpoint), map_location=args.device)
            print(f"[시험] 체크포인트 {checkpoint}", flush=True)
            play_scenario(wrapped, runner.get_inference_policy(device=args.device))
            export_policy(runner.alg.policy.actor, Path(checkpoint).parent)
        else:
            runner.learn(args.max_iterations, init_at_random_ep_len=True)
            export_policy(runner.alg.policy.actor, log_dir)
        env.close()
        ok = True
    except Exception:
        __import__("traceback").print_exc()  # app.close()가 프로세스를 끝내기 전에 원인을 남긴다
        raise
    finally:
        if not ok:
            print("Isaac 실행이 실패로 끝났습니다. 위 출력의 원인을 확인하세요.", flush=True)
        app.close()

def self_check():
    """CPU 점검 (Isaac Sim 미기동): 병렬 힙 힌지, v1/v2 기준점, 50 Hz 데시메이션, 추출 일치, MuJoCo 2계층 스텝."""
    import torch
    torch.manual_seed(0)
    has_onnx, kin, rng = bool(importlib.util.find_spec("onnx")), K1Kinematics(), np.random.default_rng(0)
    bows = np.r_[np.radians([0, 15, 30, 50.8, 60]), rng.uniform(0, V.BOW_MAX, 15)]
    arms = rng.uniform(kin.lo[kin.arm], kin.hi[kin.arm], (len(bows), 10))
    hinge, cmd = (x.numpy() for x in make_hip_hinge_torch(kin, "cpu")(*(torch.tensor(x, dtype=torch.float32) for x in (bows, arms))))
    worst = max(max(np.abs(h - kin.target_pose(b, a)[1]).max(), np.abs(c - kin.command(b, a)).max()) for b, a, h, c in zip(bows, arms, hinge, cmd))
    assert worst < 1e-4, worst
    print(f"[점검] 병렬 힙 힌지 vs K1Kinematics.target_pose·command 23관절 최대 차 {worst:.2e} rad, {len(bows)}자세")
    if importlib.util.find_spec("rsl_rl"):
        from rsl_rl.modules import ActorCritic
        from tensordict import TensorDict
        obs = TensorDict({"policy": torch.zeros(1, POLICY_OBS_DIM), "critic": torch.zeros(1, CRITIC_OBS_DIM)}, batch_size=[1])
        actor = ActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, LOWER_LEN, actor_hidden_dims=HIDDEN, critic_hidden_dims=HIDDEN, activation="elu").actor
    else:  # rsl_rl이 없는 .venv: 같은 구조의 Sequential
        layers = [m for n_in, n_out in zip([POLICY_OBS_DIM, *HIDDEN], [*HIDDEN, LOWER_LEN]) for m in (torch.nn.Linear(n_in, n_out), torch.nn.ELU())]
        actor = torch.nn.Sequential(*layers[:-1])
    with tempfile.TemporaryDirectory() as name:
        export_policy(actor, tmp := Path(name))
        assert (tmp / "sim2real_bow.yaml").is_file() and (tmp / "policy.onnx").is_file() == has_onnx
        print(f"[점검] 추출 통과 (ONNX {'검증 완료' if has_onnx else '생략: 모듈 없음'})")
        fine, coarse = (BowRLController(tmp / "policy_weights.npz", kin) for _ in range(2))
        for _ in range(12):  # 50 Hz 구간마다 다른 센서값
            grav = np.array([np.sin(0.3), 0.0, -np.cos(0.3)]) + rng.normal(0, 0.02, 3)
            sensors = (rng.normal(0, 0.1, 3), grav, 0.3, kin.ready[kin.arm] + rng.normal(0, 0.1, 10), kin.ready + rng.normal(0, 0.05, 23), rng.normal(0, 0.1, 23))
            a, b = [fine.step_substep(0.002, *sensors) for _ in range(10)], [coarse.step_substep(SIM_DT, *sensors) for _ in range(DECIMATION)]
            assert all(np.array_equal(x, a[0]) for x in a + b) and np.array_equal(fine.history, coarse.history)
        assert not np.array_equal(fine.history[0], fine.history[-1])
        print("[점검] 50 Hz 데시메이션: 0.002 s×10 == 0.005 s×4, 히스토리·출력 일치")
        if not hasattr(V.mujoco, "MjModel"):
            return print("[점검] 통과 (mujoco 없음: MuJoCo 2계층 스텝 생략)")
        np.savez(tmp / "zero.npz", **{k: np.zeros_like(w) for k, w in np.load(tmp / "policy_weights.npz").items()})
        V.mujoco.Renderer = lambda *a, **k: None  # EGL(GPU) 컨텍스트를 만들지 않는다
        (env := V.K1VLAEnv("push", low_level=tmp / "zero.npz")).reset(V.TABLE_Z[0], True, np.random.default_rng(0))
        env.command, V.BALANCE_GAIN = None, float("nan")  # 정적 명령을 부르면 TypeError, 게인을 쓰면 NaN
        for frame in range(60):  # bow 50.8° 숙임: 영 가중치이므로 목표각은 기준점 그대로여야 한다
            env.step(np.r_[np.radians(50.8), env.ready[env.arm]])
            assert np.isfinite(env.d.ctrl).all() and np.isfinite(env.d.qpos).all()
            want = kin.command(env.bow_cmd, np.clip(env.arm_cmd, kin.lo[kin.arm], kin.hi[kin.arm]))
            assert np.allclose(env.rl.target, np.r_[np.clip(want[:LOWER_LEN], kin.lo[:LOWER_LEN], kin.hi[:LOWER_LEN]), want[LOWER_LEN:]], rtol=0, atol=1e-5)
        assert env.rl.use_hinge and abs(env.bow_cmd - np.radians(50.8)) < 1e-6
        print(f"[점검] v2 영 가중치 60프레임: 23관절 목표 == K1Kinematics.command, BALANCE_GAIN 미사용 (판정: {env.reason or '정상'})")
        (tmp / "sim2real_bow.yaml").write_text("action_base: unknown")
        try:
            raise AssertionError(f"알 수 없는 action_base가 통과했습니다: {BowRLController(tmp / 'zero.npz', kin)}")
        except ValueError: pass
    if (last := LOG_ROOT / "last/policy_weights.npz").exists():  # 실제 v1 정책: 0° → 50.8° → 0° 폐루프
        (env := V.K1VLAEnv("push", low_level=last)).reset(V.TABLE_Z[0], True, np.random.default_rng(0))
        assert env.rl.use_hinge is False, "last가 v1 정책이 아닙니다"
        bow, errors = 0.0, []
        for goal in np.radians([50.8] * 60 + [0.0] * 60):
            bow += np.clip(goal - bow, -BOW_UP_RATE / V.FPS, BOW_DOWN_RATE / V.FPS)
            env.step(np.r_[bow, env.ready[env.arm]])
            assert env.reason is None, env.reason
            errors.append(np.degrees(env.state()[0] - goal))
        assert abs(errors[59]) < 3.0, errors[59]
        print(f"[점검] v1 {last.parent.resolve().name}: 0°→50.8°→0° 낙상 0, 50.8° 오차 {errors[59]:+.2f}°, 복귀 오차 {errors[-1]:+.2f}°")
    print("[점검] 통과")

def main():
    parser = argparse.ArgumentParser(description="K1 저수준 전신 자립 숙임 RL")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-check", action="store_true", help="CPU 점검 (Isaac Sim 미기동)")
    mode.add_argument("--train", action="store_true", help="Isaac Lab 병렬 GPU 학습 후 자동 추출")
    mode.add_argument("--play", action="store_true", help="시나리오 시험과 추출")
    parser.add_argument("--checkpoint", type=Path, help="--play용 model_*.pt (기본: 최신)")
    parser.add_argument("--num-envs", type=int, help=f"기본: 학습 {TRAIN_ENVS}, 시험 {PLAY_ENVS}")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS, help="학습 반복 횟수")
    if not parser.parse_known_args()[0].self_check:
        from isaaclab.app import AppLauncher  # 이 import만으로는 Isaac이 기동되지 않는다
        AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    self_check() if args.self_check else run_isaac(args)

if __name__ == "__main__":
    main()
