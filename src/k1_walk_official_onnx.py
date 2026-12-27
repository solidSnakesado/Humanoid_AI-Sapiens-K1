"""공식 배포 K1 사전학습 보행 정책(ONNX)을 직접 학습 정책과 같은 조건으로 비교 평가하기 위한 로더와 환경.

공식 참조 출처: https://github.com/ROBOTIS-GIT/ai_sapiens (커밋 5e3857c)의 ai_sapiens_sim2real
- 관측: observation_manager.cpp, observation_term_cfg.hpp, observations.cpp
- 액션·실행 순서: action_pipeline.cpp, policy_runtime.cpp, gait_clock.cpp

AppLauncher 실행 전에도 import할 수 있도록 isaaclab 관련 모듈은 build_official_onnx_env 안에서만 불러온다.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path
import onnx
import torch
import yaml
from onnx import numpy_helper
import k1_squat_cfg as S
import k1_walk_cfg as W
from k1_walk_gait import encode_gait_phase, make_gait_state, reset_gait_state, update_gait_clock

OFFICIAL_POLICIES: tuple[str, ...] = ("walk_default", "walk_natural")
POLICY_ROOT = S.AI_SAPIENS_DIR / "ai_sapiens_sim2real/assets/k1/locomotion/velocity"  # 공식 보행 정책 폴더
CMD_KEYS = ("lin_vel_x", "lin_vel_y", "ang_vel_z")  # 속도 명령 축 순서 (policy_runtime.cpp)
OBS_CONFIG_KEYS = ("scale_first", "use_gym_history")  # 관측 항이 아닌 설정 키 (observation_manager.cpp is_reserved_config_key)
INERTIA_TUNED_ROOT_Z = 0.764  # 초기 골반 높이 [m] (ROBOTIS-GIT/cyclo_lab K1_rev1.py K1_REV1_INERTIA_TUNED_CFG)
# 모터 등급별 최대 토크 [N·m] (cyclo_lab K1_rev1.py, 공식 k1.xml motor forcerange와 같은 값)
MOTOR_MAX_TORQUE = {"QC080-240-R020-RE": W.MAX_TORQUE_QC080, "QC060-200-R020-RE": W.MAX_TORQUE_QC060}


def _mjcf_root_z() -> float:
    """공식 k1.xml 루트 바디의 초기 높이 [m]를 읽는다."""
    body = next(b for b in ET.parse(S.K1_MJCF_PATH).getroot().iter("body") if b.get("name") == S.ROOT_BODY)
    return float(body.get("pos").split()[S.Z_AXIS])


def _clip_pairs(node: list | None) -> list[tuple[float, float]] | None:
    """관절별 [최소, 최대] 목록을 읽는다. 값이 없는 관절은 제한하지 않는다 (sim2real_config.cpp read_action_clip)."""
    if node is None:
        return None
    return [(-math.inf, math.inf) if c is None else (float(c[0]), float(c[1])) for c in node]


def load_official_sim2real(policy_name: str) -> dict:
    """공식 정책 폴더의 sim2real.yaml과 policy.onnx에서 관절·액션·명령·관측 규격을 읽는다."""
    if policy_name not in OFFICIAL_POLICIES:
        raise ValueError(f"지원하지 않는 공식 정책입니다: {policy_name} (가능: {', '.join(OFFICIAL_POLICIES)})")
    onnx_path = POLICY_ROOT / policy_name / "exported/policy.onnx"
    raw = yaml.safe_load((POLICY_ROOT / policy_name / "params/sim2real.yaml").read_text(encoding="utf-8"))
    joints, props, act, obs = raw["policy_joints"], raw["joint_properties"], raw["actions"]["joint_pos"], raw["observations"]
    if set(joints) != set(S.ROBOT_JOINT_ORDER):
        raise ValueError(f"{policy_name}의 policy_joints가 K1 관절 구성과 다릅니다.")
    terms = [{
        "name": name, "params": c.get("params") or {}, "scale": [float(v) for v in c["scale"]], "clip": c.get("clip"),
        "history_length": int(c["history_length"]), "scale_first": bool(c.get("scale_first", obs.get("scale_first"))),
    } for name, c in obs.items() if name not in OBS_CONFIG_KEYS]
    obs_dim = sum(len(t["scale"]) * t["history_length"] for t in terms)
    onnx_dim = onnx.load(str(onnx_path)).graph.input[0].type.tensor_type.shape.dim[-1].dim_value
    if onnx_dim != obs_dim:
        raise ValueError(f"{policy_name} ONNX 입력 {onnx_dim}차원과 sim2real.yaml 관측 {obs_dim}차원이 다릅니다.")
    return {
        "policy_joints": list(joints), "step_dt": float(raw["step_dt"]), "decimation": round(float(raw["step_dt"]) / S.SIM_DT),
        "init_root_z": INERTIA_TUNED_ROOT_Z if "gait_phase" in obs else _mjcf_root_z(),
        "default_pos": {j: float(props[j]["default_position"]) for j in joints},
        "stiffness": {j: float(props[j]["stiffness"]) for j in joints},
        "damping": {j: float(props[j]["damping"]) for j in joints},
        "action_scale": {j: float(v) for j, v in zip(joints, act["scale"], strict=True)},
        "action_offset": {j: float(v) for j, v in zip(joints, act["offset"], strict=True)},
        "action_raw_clip": _clip_pairs(act.get("raw_clip")), "action_clip": _clip_pairs(act.get("clip")),
        "cmd_ranges": {k: tuple(float(v) for v in raw["commands"]["base_velocity"]["ranges"][k]) for k in CMD_KEYS},
        "use_gym_history": bool(obs.get("use_gym_history")), "obs_terms": terms, "obs_dim": obs_dim, "onnx_path": onnx_path,
    }


class OnnxMlpPolicy(torch.nn.Module):
    """공식 ONNX 그래프(선택적 히스토리 재배열 + Gemm/Elu 층)를 onnxruntime 없이 그대로 옮긴 정책."""

    def __init__(self, layers: list[torch.nn.Module], repack: dict | None):
        super().__init__()
        self.net, self.repack = torch.nn.Sequential(*layers), repack

    @classmethod
    def from_onnx(cls, onnx_path: Path, dev: torch.device | str = "cpu") -> "OnnxMlpPolicy":
        """그래프 노드를 순서대로 읽어 가중치와 재배열 형상을 복사한다. 모르는 연산이나 연결이면 멈춘다."""
        graph = onnx.load(str(onnx_path)).graph
        const = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
        layers, repack, parts, cur = [], {}, [], graph.input[0].name
        for node in graph.node:
            at = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            src, out, op = list(node.input), list(node.output), node.op_type
            if op == "Constant":
                const[out[0]] = numpy_helper.to_array(at["value"])
                continue
            if op == "Reshape" and src[0] in parts:  # Split 조각별 (배치, 히스토리 길이, 항 차원) 형상
                i = parts.index(src[0])
                parts[i], repack["shapes"][i] = out[0], const[src[1]].tolist()
                continue
            if op == "Concat" and src == parts:
                repack["cat_dim"] = at["axis"]
            elif src[0] != cur:
                raise ValueError(f"ONNX 노드 연결을 해석할 수 없습니다: {op} {node.name}")
            elif op == "Split":
                parts = out
                repack.update(sizes=const[src[1]].tolist(), split_dim=at["axis"], shapes=[None] * len(out))
                continue
            elif op == "Gemm" and at.get("transB") == 1 and at.get("alpha", 1.0) == at.get("beta", 1.0) == 1.0:
                weight, bias = (torch.tensor(const[k]) for k in src[1:])
                layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
                layer.load_state_dict({"weight": weight, "bias": bias})
                layers.append(layer)
            elif op == "Elu":
                layers.append(torch.nn.ELU(at.get("alpha", 1.0)))
            elif op != "Flatten" or at.get("axis", 1) != 1:  # 배치 축을 남기는 Flatten은 forward에서 처리
                raise ValueError(f"지원하지 않는 ONNX 연산입니다: {op} {at}")
            cur = out[0]
        if cur != graph.output[0].name:
            raise ValueError(f"ONNX 그래프가 출력까지 이어지지 않습니다: {onnx_path}")
        return cls(layers, repack or None).to(dev).eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.repack:
            r = self.repack
            chunks = torch.split(obs, r["sizes"], dim=r["split_dim"])
            obs = torch.cat([c.reshape(s) for c, s in zip(chunks, r["shapes"], strict=True)], dim=r["cat_dim"]).flatten(1)
        return self.net(obs)


def build_official_onnx_env(policy_name: str, num_envs: int, episode_length_s: float):
    """AppLauncher 실행 뒤 호출한다. 직접 학습 모델의 평가 환경에 공식 정책의 관절·액션·관측 규격만 바꿔 끼운다."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from k1_walk_env import K1WalkEnv, _push_hist
    from k1_walk_scene import make_walk_env_cfg

    p = load_official_sim2real(policy_name)
    if p["decimation"] != W.WALK_DECIMATION:
        raise ValueError(f"{policy_name}의 제어 주기 {p['step_dt']}초가 평가 주기 {W.WALK_STEP_DT}초와 다릅니다.")
    cfg = make_walk_env_cfg(num_envs, episode_length_s, eval_mode=True)  # 바닥 마찰·자기접촉 센서·리셋 노이즈는 eval_walk.py와 동일
    cfg.observation_space, cfg.state_space = p["obs_dim"], 0
    robot = cfg.scene.robot
    robot.init_state.pos, robot.init_state.joint_pos = (0.0, 0.0, p["init_root_z"]), p["default_pos"]
    robot.actuators = {"all": ImplicitActuatorCfg(
        joint_names_expr=list(p["policy_joints"]), stiffness=p["stiffness"], damping=p["damping"],  # 공식 sim2real.yaml PD 게인
        effort_limit_sim={j: MOTOR_MAX_TORQUE[m] for j, m in S.JOINT_MOTORS.items()},
        velocity_limit_sim=S.JOINT_VEL_LIMIT_SIM, armature=S.JOINT_ARMATURE_SIM)}  # 속도: K1_rev1.py, 관성: k1.xml

    class OfficialOnnxWalkEnv(K1WalkEnv):
        """종료·리셋·step_metrics는 K1WalkEnv 그대로 쓰고, 액션과 관측만 공식 C++ 순서로 처리한다."""

        def __init__(self):
            super().__init__(cfg)
            dev, n, names = self.device, self.num_envs, list(self.robot.joint_names)
            tensor = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
            self.p2s = torch.tensor([names.index(j) for j in p["policy_joints"]], device=dev)  # 정책 순서로 읽을 시뮬레이션 번호
            self.s2p = torch.tensor([p["policy_joints"].index(j) for j in names], device=dev)  # 시뮬레이션 순서로 읽을 정책 번호
            self.act_scale, self.act_offset = (tensor(list(p[k].values())) for k in ("action_scale", "action_offset"))
            self.raw_clip, self.act_clip = (
                None if p[k] is None else tensor(p[k]).unbind(-1) for k in ("action_raw_clip", "action_clip"))
            self.obs_scale = {t["name"]: tensor(t["scale"]) for t in p["obs_terms"]}
            self.obs_hist = {t["name"]: torch.zeros(n, t["history_length"], len(t["scale"]), device=dev) for t in p["obs_terms"]}
            self.gait_cfg = next((t["params"] for t in p["obs_terms"] if t["name"] == "gait_phase"), None)
            self.gait = make_gait_state(self.gait_cfg, n, dev) if self.gait_cfg else None

        def set_velocity_command(self, vx: float, vy: float, wz: float) -> None:
            """평가 명령을 정책의 공식 명령 범위로 제한해 다음 스텝 명령으로 둔다."""
            for i, (k, v) in enumerate(zip(CMD_KEYS, (vx, vy, wz))):
                lo, hi = p["cmd_ranges"][k]
                self.pending_cmd[:, i] = max(lo, min(hi, float(v)))

        def _pre_physics_step(self, actions: torch.Tensor) -> None:
            super()._pre_physics_step(actions)  # self.actions에는 자르기 전 출력을 남긴다 (policy_runtime.cpp commit_action)
            # raw_clip은 sim2real.yaml에만 있고 공식 C++는 읽지 않는다. 목표 각도 계산에만 적용한다.
            target = (actions.clamp(*self.raw_clip) if self.raw_clip else actions) * self.act_scale + self.act_offset
            self.target_sim = (target.clamp(*self.act_clip) if self.act_clip else target)[:, self.s2p]

        def _get_observations(self) -> dict[str, torch.Tensor]:
            if not self._obs_dirty and self._last_obs is not None:
                return self._last_obs
            self.cmd.copy_(self.pending_cmd)
            d, rst = self.robot.data, self.need_hist_reset
            q_rel, qd = (d.joint_pos - self.default_pos_sim)[:, self.p2s], d.joint_vel[:, self.p2s]
            raw = {  # observations.cpp: joint_pos와 joint_pos_rel은 같은 함수이며 둘 다 기본 자세와의 차이다
                "base_ang_vel": d.root_ang_vel_b, "projected_gravity": d.projected_gravity_b, "velocity_commands": self.cmd,
                "joint_pos": q_rel, "joint_pos_rel": q_rel, "joint_vel": qd, "joint_vel_rel": qd,
                "actions": self.actions, "last_action": self.actions}
            if self.gait:  # 리셋 직후 첫 관측에서는 클럭을 진행하지 않는다 (gait_clock.cpp first_step)
                reset_gait_state(self.gait_cfg, self.gait, rst)
                update_gait_clock(self.gait_cfg, self.gait, self.cmd, ~rst, self.step_dt)
                raw["gait_phase"] = encode_gait_phase(self.gait_cfg, self.gait, self.cmd)
            for t in p["obs_terms"]:  # 기본은 클립 후 스케일, scale_first면 반대 (observation_term_cfg.hpp add)
                scale, first = self.obs_scale[t["name"]], t["scale_first"]
                x = raw[t["name"]] * scale if first else raw[t["name"]]
                x = x.clamp(*t["clip"]) if t["clip"] else x
                _push_hist(self.obs_hist[t["name"]], x if first else x * scale, rst)  # 오래된 것부터, 리셋 시 현재 값으로 채움
            self.need_hist_reset.zero_()
            hist = list(self.obs_hist.values())  # 항별로 묶거나(기본) 프레임별로 묶는다 (observation_manager.cpp assemble_observation)
            obs = torch.cat(hist, dim=-1).flatten(1) if p["use_gym_history"] else torch.cat([h.flatten(1) for h in hist], dim=-1)
            self._obs_dirty, self._last_obs = False, {"policy": obs}
            return self._last_obs

    return OfficialOnnxWalkEnv()
