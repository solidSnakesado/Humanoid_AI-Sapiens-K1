"""K1 상체만 숙여 보기(k1_bow) 상수와 참조 궤적: 무릎은 기립 각도에 고정하고 고관절·발목 피치만으로 상체를 40도 숙였다 일어난다.

공식 참조: K1 공식 Rev.3 URDF(질량·무게중심·관절 축), 공식 보행 기립 자세(W.WALK_DEFAULT_JOINT_POS), D435i 화각 (순수 PyTorch·NumPy·SciPy, isaaclab 비의존)."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import newton
from scipy.spatial.transform import Rotation
import k1_cam_cfg as K
import k1_nav_cfg as N
import k1_squat_cfg as S
import k1_walk_cfg as W

BOW_PITCH_DEG = 40.0  # 최저점 상체 숙임각 [deg]: 0.20 m 상자의 최소 가시 거리가 최소 출발 거리 0.75 m보다 짧아지는 각도 (URDF·D435i 광학 산출, 소유자 승인 e210)
BOW_DURATION_S = 2.0  # 숙임 → 확인 → 기립 1사이클 [s] = 50Hz 100스텝 (소유자 승인 e210)
BOW_EPISODE_LENGTH_S = 5 * BOW_DURATION_S  # 학습 에피소드 길이 10초 = 숙임 5사이클 (소유자 승인 e210)
BOW_MAX_ITERATIONS = 1500  # PPO 기본 반복 횟수 (소유자 승인 e210)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")  # 바닥에 평평하게 고정되는 양발 링크 (K1 공식 URDF)


def _parse_link_masses() -> list[tuple[str, float, np.ndarray]]:
    """K1 공식 URDF에서 링크별 (이름, 질량 [kg], 링크 좌표 무게중심 [m])을 읽는다."""
    links = [(link.get("name"), link.find("inertial")) for link in ET.parse(S.K1_URDF_PATH).getroot().findall("link")]
    return [(name, float(node.find("mass").get("value")), K._vec3(node.find("origin").get("xyz"))) for name, node in links if node is not None]


LINK_MASSES = _parse_link_masses()


def bow_joint_pos(bow: np.ndarray, ank: np.ndarray) -> dict[str, np.ndarray | float]:
    """상체 숙임각 [T]와 다리 후방 기울기 [T] [rad]의 관절각. 무릎·팔·허리는 공식 기립 각도 그대로다.

    발이 평평하면 고관절 + 무릎 + 발목 = -숙임각이어야 한다. K1 발목 피치 축은 +Y이므로 다리를 뒤로 기울이면 발목 각도는 커진다.
    """
    pose = dict(W.WALK_DEFAULT_JOINT_POS)
    for side in ("left", "right"):
        pose[f"{side}_ankle_pitch_joint"] = pose[f"{side}_ankle_pitch_joint"] + ank[:, None]
        pose[f"{side}_hip_pitch_joint"] = pose[f"{side}_hip_pitch_joint"] - (bow + ank)[:, None]
    return pose


def bow_link_frames(bow: np.ndarray, ank: np.ndarray) -> dict[str, tuple[Rotation, np.ndarray]]:
    """양발을 바닥에 평평하게 고정했을 때 링크별 월드 (회전, 위치 [T, 3])를 구한다. 원점은 양 발목 중점 아래 발바닥 바닥면이다."""
    frames = N.urdf_link_frames(bow_joint_pos(bow, ank))
    root, middle = frames[FEET[0]][0].inv(), sum(frames[foot][1] for foot in FEET) / len(FEET)
    sole = np.array([0.0, 0.0, K.load_robot_collision_aabbs()[FEET[0]][0][S.Z_AXIS]])  # 발 링크 좌표의 발바닥 높이
    return {name: (root * rot, root.apply(pos - middle) - sole) for name, (rot, pos) in frames.items()}


def bow_com(bow: np.ndarray, ank: np.ndarray) -> np.ndarray:
    """전체 무게중심의 월드 위치 [T, 3] [m]."""
    frames = bow_link_frames(bow, ank)
    return sum(mass * (frames[name][1] + frames[name][0].apply(com)) for name, mass, com in LINK_MASSES) / sum(mass for _, mass, _ in LINK_MASSES)


def solve_balanced_bow_ankle(bow: np.ndarray) -> np.ndarray:
    """숙임각 [T]마다 무게중심이 발목 바로 위(x = 0)에 오는 다리 후방 기울기 [T] [rad]를 할선법으로 푼다."""
    return newton(lambda ank: bow_com(bow, ank)[:, 0], np.zeros_like(bow))


class BowMotionLibrary:
    """상체 숙여 보기 1사이클 참조. SquatMotionLibrary와 같은 속성과 sample()을 제공한다."""

    def __init__(self, joint_names: list[str], step_dt: float, device: str | torch.device):
        self.dt, self.num_frames = float(step_dt), round(BOW_DURATION_S / step_dt) + 1
        self.duration = (self.num_frames - 1) * self.dt
        time_s = np.arange(self.num_frames) * self.dt
        bow = math.radians(BOW_PITCH_DEG) * (0.5 - 0.5 * np.cos(2.0 * math.pi * time_s / self.duration))  # 시작·끝 속도가 0인 코사인 왕복
        ank = solve_balanced_bow_ankle(bow)
        pose, frames = bow_joint_pos(bow, ank), bow_link_frames(bow, ank)
        joints = np.stack([np.broadcast_to(np.ravel(pose.get(name, 0.0)), self.num_frames) for name in joint_names], 1)
        rots = [frames[name][0] for name in S.TRACKED_BODY_NAMES]
        pos = np.stack([frames[name][1] for name in S.TRACKED_BODY_NAMES], 1)
        # 처음과 끝 자세가 같은 왕복 곡선이므로 양 끝도 이웃 프레임을 이어서 중앙 차분한다
        prev, nxt = np.arange(self.num_frames) - 1, np.arange(self.num_frames) + 1
        prev[0], nxt[-1] = self.num_frames - 2, 1
        diff = lambda x: (x[nxt] - x[prev]) / (2.0 * self.dt)
        tensor = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.joint_pos, self.joint_vel = tensor(joints), tensor(diff(joints))
        self.body_pos_w, self.body_lin_vel_w = tensor(pos), tensor(diff(pos))
        quat = np.stack([rot.as_quat()[:, [3, 0, 1, 2]] for rot in rots], 1)  # SciPy의 xyzw 순서를 wxyz로 바꾼다
        self.body_quat_w = tensor(np.where(quat[..., :1] < 0.0, -quat, quat))
        self.body_ang_vel_w = tensor(np.stack([(rot[nxt] * rot[prev].inv()).as_rotvec() / (2.0 * self.dt) for rot in rots], 1))
        self.lowest_frame = int(np.argmax(bow))  # 가장 깊이 숙인 프레임 번호

    def sample(self, times_s: torch.Tensor) -> dict[str, torch.Tensor]:
        """임의 시각 [N]을 사이클 길이로 되감아 선형 보간(쿼터니언은 정규화 선형 보간)한 참조 상태를 반환한다."""
        cursor = torch.remainder(times_s, self.duration) / self.dt
        idx0 = torch.floor(cursor).long().clamp(0, self.num_frames - 1)
        idx1, w = (idx0 + 1).clamp(max=self.num_frames - 1), cursor - idx0
        out = {}
        for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            table = getattr(self, key)
            out[key] = torch.lerp(table[idx0], table[idx1], w.view(-1, *[1] * (table.dim() - 1)))
        out["body_quat_w"] = out["body_quat_w"] / out["body_quat_w"].norm(dim=-1, keepdim=True).clamp_min(S.NORM_EPS)
        return out


def find_bow_checkpoint(bow: str | None, squat: str | None, log_root: Path) -> str | None:
    """숙여 보기 정책 파일을 고른다: 지정한 숙임 정책 → 지정한 스쿼트 정책(하위 호환) → log_root의 최신 숙임 정책 → 없으면 None."""
    latest = max(log_root.glob("*/model_*.pt"), key=lambda path: path.stat().st_mtime, default=None)
    return bow or squat or (str(latest) if latest else None)


def build_bow_ppo_runner_dict(max_iterations: int = BOW_MAX_ITERATIONS) -> dict:
    """공식 BeyondMimic PPO 설정에 저장 간격과 실험 이름만 바꾼 상체 숙임 학습 설정을 반환한다 (소유자 승인 e210)."""
    return S.build_ppo_runner_dict(max_iterations) | {"save_interval": 100, "experiment_name": "k1_rev3_bow"}
