"""AI Sapiens K1 공식 squat.csv 로더, URDF 순기구학, 50Hz 연속 루프 보간."""

import math
import xml.etree.ElementTree as ET
import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

from k1_squat_cfg import (
    CSV_POS_SLICE, CSV_QUAT_WXYZ_COLS, CSV_ROOT_COLS, K1_URDF_PATH, NORM_EPS,
    ROBOT_JOINT_ORDER, ROOT_BODY, SQUAT_CSV, TRACKED_BODY_NAMES, Z_AXIS,
)


def _rpy_quat(rpy_text: str) -> tuple[float, float, float, float]:
    """URDF origin의 RPY 오일러 각을 wxyz 쿼터니언으로 변환한다 (cyclo_lab k1_kinematics.py)."""
    r, p, y = [float(v) / 2.0 for v in rpy_text.split()]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _central_diff(x: torch.Tensor, dt: float) -> torch.Tensor:
    """양 끝단은 단측 차분, 내부는 중앙 차분으로 미분한다 (ai_sapiens motion_reference.cpp)."""
    dx = torch.empty_like(x)
    dx[0] = (x[1] - x[0]) / dt
    dx[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    dx[-1] = (x[-1] - x[-2]) / dt
    return dx


def _quat_ang_vel(q: torch.Tensor, dt: float) -> torch.Tensor:
    """연속 쿼터니언(wxyz) 시퀀스에서 월드 각속도 벡터를 계산한다."""
    q_prev = torch.cat([q[:1], q[:-2], q[-2:-1]], dim=0)
    q_next = torch.cat([q[1:2], q[2:], q[-1:]], dim=0)
    span = torch.full((q.shape[0], 1), 2.0 * dt, device=q.device, dtype=q.dtype)
    span[0] = dt
    span[-1] = dt
    dq = quat_mul(q_next, quat_conjugate(q_prev))
    dq = torch.where(dq[:, :1] < 0.0, -dq, dq)  # 최단 회전 경로 정렬
    sin_half = dq[:, 1:].norm(dim=-1, keepdim=True).clamp_min(NORM_EPS)  # 0 나눗셈 방지 하한
    angle = 2.0 * torch.atan2(sin_half, dq[:, :1].clamp(-1.0, 1.0))
    return (dq[:, 1:] / sin_half) * (angle / span)


def _compute_urdf_fk(
    urdf_path,
    root_body: str,
    joint_names: list[str],
    body_names: tuple[str, ...],
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    joint_pos: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_vel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K1 공식 URDF로 추적 링크들의 월드 위치·자세·선속도·각속도를 계산한다 (cyclo_lab k1_kinematics.py)."""
    nodes = list(ET.parse(urdf_path).getroot().findall("joint"))
    device = root_pos.device
    state = {root_body: (root_pos, root_quat, root_lin_vel, root_ang_vel)}
    while nodes:
        ready = [n for n in nodes if n.find("parent").get("link") in state]
        if not ready:
            raise ValueError(f"URDF 관절 트리가 루트 링크({root_body})에서 끊어져 있습니다.")
        for n in ready:
            parent, child, kind = n.find("parent").get("link"), n.find("child").get("link"), n.get("type")
            origin = n.find("origin")
            xyz = torch.tensor(
                [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            q_off = torch.tensor(
                _rpy_quat(origin.get("rpy", "0 0 0")) if origin is not None else (1.0, 0.0, 0.0, 0.0),
                dtype=torch.float32, device=device,
            )
            p, q, v, w = state[parent]
            offset = quat_apply(q, xyz.expand_as(p))
            p2, q2 = p + offset, quat_mul(q, q_off.expand_as(q))
            v2 = v + torch.linalg.cross(w, offset, dim=-1)
            if kind != "fixed":
                idx = joint_names.index(n.get("name"))
                axis = torch.tensor([float(v) for v in n.find("axis").get("xyz").split()], dtype=torch.float32, device=device)
                half = 0.5 * joint_pos[:, idx : idx + 1]
                q2 = quat_mul(q2, torch.cat([half.cos(), half.sin() * axis], dim=-1))
                q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(NORM_EPS)  # 단위 쿼터니언 유지
                w2 = w + quat_apply(q2, axis.expand_as(p)) * joint_vel[:, idx : idx + 1]
            else:
                w2 = w
            state[child] = (p2, q2, v2, w2)
            nodes.remove(n)
    return tuple(torch.stack([state[name][i] for name in body_names], dim=1) for i in range(len( state[root_body] )))


class SquatMotionLibrary:
    """K1 공식 squat.csv를 로드해 50Hz 연속 루프 보간으로 참조 상태를 제공한다."""

    def __init__(self, joint_names: list[str], step_dt: float, device: str | torch.device):
        data = np.loadtxt(SQUAT_CSV, delimiter=",", dtype=np.float32)  # K1 공식 squat.csv 로드
        expected_cols = CSV_ROOT_COLS + len(ROBOT_JOINT_ORDER)
        if data.ndim != 2 or data.shape[1] != expected_cols:
            raise ValueError(f"squat.csv 열 수 불일치: 기대 {expected_cols}, 실제 {data.shape}")
        self.dt = float(step_dt)  # K1 공식 sim2real.yaml step_dt (0.02s, 50Hz)
        self.num_frames = int(data.shape[0])
        self.duration = (self.num_frames - 1) * self.dt  # 총 모션 주기 (motion_reference.cpp duration_)

        # squat.csv 열 파싱: 루트 위치, 루트 쿼터니언(xyzw->wxyz), k1_config.yaml 관절 순서 (motion_reference.cpp)
        root_pos = torch.tensor(data[:, CSV_POS_SLICE], dtype=torch.float32, device=device)
        root_quat = torch.tensor(data[:, list(CSV_QUAT_WXYZ_COLS)], dtype=torch.float32, device=device)
        root_quat = root_quat / root_quat.norm(dim=-1, keepdim=True).clamp_min(NORM_EPS)

        reorder = [ROBOT_JOINT_ORDER.index(name) for name in joint_names]
        self.joint_pos = torch.tensor(data[:, CSV_ROOT_COLS:][:, reorder], dtype=torch.float32, device=device)
        self.joint_vel = _central_diff(self.joint_pos, self.dt)
        root_lin_vel = _central_diff(root_pos, self.dt)
        root_ang_vel = _quat_ang_vel(root_quat, self.dt)

        self.body_pos_w, self.body_quat_w, self.body_lin_vel_w, self.body_ang_vel_w = _compute_urdf_fk(
            K1_URDF_PATH, ROOT_BODY, joint_names, TRACKED_BODY_NAMES,
            root_pos, root_quat, self.joint_pos, root_lin_vel, root_ang_vel, self.joint_vel,
        )
        self.lowest_frame = int(torch.argmin(root_pos[:, Z_AXIS]).item())  # 스쿼트 최저점 프레임 인덱스

    def sample(self, times_s: torch.Tensor) -> dict[str, torch.Tensor]:
        """임의 시각 텐서를 모션 주기로 래핑해 50Hz 선형·NLERP 보간 결과를 반환한다."""
        phase = torch.remainder(times_s, self.duration)
        cursor = phase / self.dt
        idx0 = torch.floor(cursor).long().clamp(0, self.num_frames - 1)
        idx1 = (idx0 + 1).clamp(max=self.num_frames - 1)
        w1 = (cursor - idx0.float()).unsqueeze(-1)
        w0 = 1.0 - w1

        # 쿼터니언 최단 경로 정규화 선형 보간(NLERP)
        q0, q1 = self.body_quat_w[idx0], self.body_quat_w[idx1]
        q1 = torch.where((q0 * q1).sum(dim=-1, keepdim=True) < 0.0, -q1, q1)
        q = w0.unsqueeze(-1) * q0 + w1.unsqueeze(-1) * q1
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(NORM_EPS)

        w0_b, w1_b = w0.unsqueeze(-1), w1.unsqueeze(-1)
        return {
            "joint_pos": w0 * self.joint_pos[idx0] + w1 * self.joint_pos[idx1],
            "joint_vel": w0 * self.joint_vel[idx0] + w1 * self.joint_vel[idx1],
            "body_pos_w": w0_b * self.body_pos_w[idx0] + w1_b * self.body_pos_w[idx1],
            "body_quat_w": q,
            "body_lin_vel_w": w0_b * self.body_lin_vel_w[idx0] + w1_b * self.body_lin_vel_w[idx1],
            "body_ang_vel_w": w0_b * self.body_ang_vel_w[idx0] + w1_b * self.body_ang_vel_w[idx1],
        }
