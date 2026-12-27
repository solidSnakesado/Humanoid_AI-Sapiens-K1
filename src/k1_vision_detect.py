"""깊이 이미지 → 로봇 지면 정렬 3D 점군 → 상자·전방 장애물 추정 (순수 PyTorch, CPU/GPU 공용).

isaaclab.utils는 import 시 Omniverse(pxr)를 요구하므로 쿼터니언(wxyz) 수식을 직접 쓴다.
"""

import torch

from k1_cam_cfg import D435I_DEPTH_RANGE_M, VISOR_OFFSET_POS, compute_pinhole_intrinsics


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """단위 쿼터니언(wxyz) [..., 4]를 회전행렬 [..., 3, 3]으로 바꾼다."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def yaw_quat(q: torch.Tensor) -> torch.Tensor:
    """쿼터니언(wxyz) [N, 4]에서 수직축(yaw) 회전만 남긴다."""
    w, x, y, z = q.unbind(-1)
    half = 0.5 * torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = torch.zeros_like(half)
    return torch.stack([half.cos(), zero, zero, half.sin()], -1)


def camera_pos_w(head_pos_w: torch.Tensor, head_quat_w: torch.Tensor) -> torch.Tensor:
    """머리 링크 자세에서 바이저 카메라의 월드 위치 [N, 3]을 구한다."""
    return head_pos_w + quat_to_mat(head_quat_w) @ head_pos_w.new_tensor(VISOR_OFFSET_POS)


def world_to_yaw_ground(
    pts_w: torch.Tensor, root_pos_w: torch.Tensor, root_quat_w: torch.Tensor, env_origins: torch.Tensor
) -> torch.Tensor:
    """월드 점 [N, P, 3]을 로봇 발밑 지면 원점·yaw 정렬 좌표로 바꾼다."""
    origin = torch.cat([root_pos_w[:, :2], env_origins[:, 2:3]], -1)
    return (pts_w - origin[:, None]) @ quat_to_mat(yaw_quat(root_quat_w))  # 행벡터 x R = R^T 적용


def depth_to_yaw_ground_points(
    depth: torch.Tensor, head_pos_w: torch.Tensor, head_quat_w: torch.Tensor, root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor, env_origins: torch.Tensor, intr: tuple[float, float, float, float],
    depth_range: tuple[float, float] = D435I_DEPTH_RANGE_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """깊이 [N, H, W(, 1)]를 (지면 정렬 점군, 월드 점군, 유효 마스크)로 역투영한다."""
    if depth.dim() == 4:
        depth = depth.squeeze(-1)
    n, h, w = depth.shape
    fx, fy, cx, cy = intr
    valid = torch.isfinite(depth) & (depth >= depth_range[0]) & (depth <= depth_range[1])
    d = torch.where(valid, depth, 0.0)  # 무한대·결측 깊이가 좌표 계산을 오염시키지 않도록 제거
    u = torch.arange(w, device=d.device, dtype=d.dtype) + 0.5  # 픽셀 중심 좌표
    v = torch.arange(h, device=d.device, dtype=d.dtype)[:, None] + 0.5
    # "world" 카메라 축: +X 정면, +Y 좌측, +Z 상단 (장착 회전은 단위 회전이라 머리 자세와 같다)
    pts_c = torch.stack([d, -(u - cx) / fx * d, -(v - cy) / fy * d], -1).reshape(n, h * w, 3)
    pts_w = camera_pos_w(head_pos_w, head_quat_w)[:, None] + pts_c @ quat_to_mat(head_quat_w).transpose(-1, -2)
    return world_to_yaw_ground(pts_w, root_pos_w, root_quat_w, env_origins), pts_w, valid.reshape(n, h * w)


def filter_self_and_ground(
    pts_g: torch.Tensor, pts_w: torch.Tensor, valid: torch.Tensor, intr: tuple[float, float, float, float],
    depth_flat: torch.Tensor, body_pos_w: torch.Tensor | None = None, body_quat_w: torch.Tensor | None = None,
    body_aabbs: tuple[torch.Tensor, torch.Tensor] | None = None, floor_z_m: float | None = None,
) -> torch.Tensor:
    """바닥과 로봇 자기 신체를 제거한 전방 점 마스크 [N, H*W]를 반환한다."""
    # 바닥 허용치: 미지정 시 해당 깊이에서 광학 반픽셀(0.5 px)이 차지하는 수직 두께 [m]
    floor = 0.5 * depth_flat / intr[1] if floor_z_m is None else floor_z_m
    mask = valid & (pts_g[..., 2] > floor) & (pts_g[..., 0] > 0)
    if body_pos_w is not None and body_quat_w is not None and body_aabbs is not None:
        rot, (lo, hi) = quat_to_mat(body_quat_w), body_aabbs
        for b in range(lo.shape[0]):  # 링크별 순차 처리로 GPU 메모리 사용량 억제
            local = (pts_w - body_pos_w[:, b, None]) @ rot[:, b]  # 링크 로컬 좌표 (R^T 적용)
            mask = mask & ~((local >= lo[b]) & (local <= hi[b])).all(-1)
    return mask


def _masked_min(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """마스크된 점의 최솟값 [N] (점이 없으면 inf)."""
    return torch.where(mask, x, torch.inf).amin(-1)


def estimate_box_3d(
    pts_g: torch.Tensor, fg_mask: torch.Tensor, roi_y_m: float | None = None
) -> dict[str, torch.Tensor]:
    """전방 비지면 점군의 3D 경계상자로 상자 중심·크기 [m]를 추정한다 (미인식 환경은 NaN).

    ULTRA(arXiv:2603.03279) 구조 참조, K1에서 미검증(실측 검증 대상).
    """
    x, y, z = pts_g.unbind(-1)
    mask = fg_mask if roi_y_m is None else fg_mask & (y.abs() <= roi_y_m)
    count = mask.sum(-1)
    detected = count > 0
    x_min, x_max = _masked_min(x, mask), -_masked_min(-x, mask)
    y_min, y_max = _masked_min(y, mask), -_masked_min(-y, mask)
    z_max = -_masked_min(-z, mask)  # 상자는 바닥(z=0)에 놓여 있다고 본다
    center = torch.stack([(x_min + x_max) * 0.5, (y_min + y_max) * 0.5, z_max * 0.5], -1)
    size = torch.stack([x_max - x_min, y_max - y_min, z_max], -1)
    return {
        "detected": detected,
        "center": torch.where(detected[:, None], center, torch.nan),
        "size": torch.where(detected[:, None], size, torch.nan),
        "point_count": count,
    }


def detect_front_obstacle(
    pts_g: torch.Tensor, fg_mask: torch.Tensor, corridor_half_y_m: float | None = None, fx: float | None = None
) -> dict[str, torch.Tensor]:
    """전방 장애물의 감지 여부·최소 전방 거리 [m]·방향(좌 +1, 중앙 0, 우 -1)을 구한다.

    fx 미지정 시 기본 해상도의 D435i 초점거리 [px]를 쓴다. 미감지 환경은 거리 inf, 방향 0이다.
    """
    fx = compute_pinhole_intrinsics()[0] if fx is None else fx
    y = pts_g[..., 1]
    mask = fg_mask if corridor_half_y_m is None else fg_mask & (y.abs() <= corridor_half_y_m)
    count = mask.sum(-1)
    min_dist = _masked_min(pts_g[..., 0], mask)
    mean_y = torch.where(mask, y, 0.0).sum(-1) / count  # 미감지 시 0/0 = NaN
    half_px_y = 0.5 * min_dist / fx  # 최소 거리에서 광학 반픽셀 폭 [m]
    return {
        "detected": count > 0,
        "min_dist_m": min_dist,
        "mean_y_m": mean_y,
        "dir_code": (mean_y > half_px_y).long() - (mean_y < -half_px_y).long(),
    }
