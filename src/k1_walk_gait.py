"""ai_sapiens_sim2real 공식 보행 클럭(gait_clock.cpp / observations.cpp)의 GPU 구현."""

import math
import torch
import k1_squat_cfg as S


def make_gait_state(gp: dict, num_envs: int, dev: torch.device) -> dict[str, torch.Tensor]:
    """보행 클럭 상태 텐서를 만든다. 실제 초기값은 reset_gait_state가 채운다."""
    state = {k: torch.zeros(num_envs, device=dev) for k in ("phase", "period", "swing", "act")}
    state["periods"] = torch.tensor(gp["periods"], dtype=torch.float32, device=dev)
    state["swings"] = torch.tensor(gp["swing_ratios"], dtype=torch.float32, device=dev)
    return state


def reset_gait_state(gp: dict, state: dict[str, torch.Tensor], env_ids: torch.Tensor) -> None:
    """리셋 환경의 클럭을 공식 초기값(gait_clock.cpp make_adaptive_phase_clock)으로 되돌린다."""
    state["phase"][env_ids] = float(gp["reset_phase"])
    state["period"][env_ids], state["swing"][env_ids] = state["periods"][0], state["swings"][0]
    state["act"][env_ids] = 0.0 if gp.get("activation_region") is not None else 1.0


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    """ai_sapiens_sim2real gait_clock.cpp 공식 3차 스무스스텝 함수."""
    c = x.clamp(0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def update_gait_clock(gp: dict, state: dict[str, torch.Tensor], cmd: torch.Tensor, mask: torch.Tensor, dt: float) -> None:
    """ai_sapiens_sim2real gait_clock.cpp의 속도 구간별 보행 주기 테이블과 스무스스텝 활성화를 GPU로 갱신한다."""
    if not mask.any():
        return
    c, ar = cmd[mask], gp.get("activation_region")
    planar, yaw = torch.hypot(c[:, 0], c[:, 1]), c[:, S.Z_AXIS].abs()
    if ar is not None:
        tgt = (_smoothstep((planar + yaw - float(gp["stand_command_norm_plus_yaw_threshold"])) / float(ar["moving_fade_width"]))
               * _smoothstep((float(ar["planar_max"]) - planar) / float(ar["planar_fade_width"]))
               * _smoothstep((float(ar["yaw_max"]) - yaw) / float(ar["yaw_fade_width"]))
               * _smoothstep((float(ar["lateral_max"]) - c[:, 1].abs()) / float(ar["lateral_fade_width"])))
        rise = 1.0 - math.exp(-dt / float(ar["activation_rise_tau"]))
        state["act"][mask] = torch.minimum(state["act"][mask] + rise * (tgt - state["act"][mask]), tgt)
    low_pri = bool(gp.get("low_speed_priority"))
    cat = torch.full((c.shape[0],), int(low_pri), dtype=torch.long, device=c.device)
    bounds = gp.get("forward_thresholds") or []
    for spd, inc in zip(bounds, gp.get("forward_threshold_inclusive") or [True] * len(bounds)):
        cat += (c[:, 0] >= float(spd)) if inc else (c[:, 0] > float(spd))
    if low_pri:
        cat = torch.where((planar <= float(gp["low_planar_max_inclusive"])) & (yaw <= float(gp["low_yaw_max_inclusive"])) & (c[:, 1].abs() < float(gp["low_lateral_max_exclusive"])), 0, cat)
    alpha = 1.0 - math.exp(-dt / float(gp["transition_tau"]))
    state["period"][mask] += alpha * (state["periods"][cat] - state["period"][mask])
    state["swing"][mask] += alpha * (state["swings"][cat] - state["swing"][mask])
    state["phase"][mask] = torch.remainder(state["phase"][mask] + dt / state["period"][mask], 1.0)


def encode_gait_phase(gp: dict, state: dict[str, torch.Tensor], cmd: torch.Tensor) -> torch.Tensor:
    """ai_sapiens_sim2real observations.cpp obs_bilateral_phase_with_swing 공식을 GPU로 인코딩한다."""
    moving = (torch.hypot(cmd[:, 0], cmd[:, 1]) + cmd[:, S.Z_AXIS].abs()) > float(gp["stand_command_norm_plus_yaw_threshold"])
    left, right = (torch.remainder(state["phase"] + float(gp["offsets"][k]), 1.0) * (2.0 * math.pi) for k in (0, 1))
    w, s = state["act"], state["swing"]
    enc = torch.stack([w * torch.sin(left), w * torch.cos(left), w * torch.sin(right), w * torch.cos(right), w * s, w * s], dim=-1)
    return torch.where(moving.unsqueeze(-1), enc, torch.zeros_like(enc))
