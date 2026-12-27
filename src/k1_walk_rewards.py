"""AI Sapiens K1 Rev.3 공식 cyclo_lab·cyclo_mjlab 평지 보행 보상 상수 및 GPU 보상 계산 모듈."""

import torch
from isaaclab.utils.math import quat_apply_inverse
import k1_squat_cfg as S
import k1_walk_cfg as W

# K1 공식 평지 보행 보상 가중치·파라미터 (별도 표기 외 ROBOTIS-GIT/cyclo_lab k1_rev1/flat_env_cfg.py 및 mdp/rewards.py 원문 그대로)
REW_TERMINATION = -200.0  # 비정상 종료 벌점 (ROBOTIS-GIT/cyclo_lab flat_env_cfg.py termination_penalty)
# 요 좌표 선속도 추종 지수 보상 가중치 1.2·표준편차 sqrt(0.25)=0.5
# (ROBOTIS-GIT/cyclo_mjlab source/tasks/velocity/velocity_env_cfg.py track_linear_velocity)
REW_TRACK_LIN_VEL, REW_TRACK_LIN_STD = 1.2, 0.5
REW_TRACK_ANG_VEL, REW_TRACK_ANG_STD = 1.0, 0.5  # 월드 z 각속도 추종 지수 보상·표준편차 (ROBOTIS-GIT/cyclo_lab flat_env_cfg.py)
REW_ALIVE = 0.15  # 생존 보상 (flat_env_cfg.py alive)
REW_BASE_HEIGHT, REW_BASE_HEIGHT_TARGET = -10.0, 0.80  # 목표 골반 높이 0.80m L2 벌점 (flat_env_cfg.py)
REW_LIN_VEL_Z = -2.0  # 수직 선속도 L2 벌점 (flat_env_cfg.py lin_vel_z_l2)
REW_ANG_VEL_XY = -0.1  # 롤·피치 각속도 L2 벌점 (flat_env_cfg.py ang_vel_xy_l2)
REW_UNDESIRED_CONTACT = -1.0  # 발목 외 링크 비허용 접촉 벌점 (flat_env_cfg.py undesired_contacts)
REW_FLAT_ORI = -5.0  # 수평 자세 유지 L2 벌점 (flat_env_cfg.py flat_orientation_l2)
REW_ACTION_RATE = -0.10  # 액션 변화율 L2 벌점 (flat_env_cfg.py action_rate_l2)
REW_DOF_ACC = -5.0e-7  # 다리 관절 가속도 L2 벌점 (flat_env_cfg.py dof_acc_l2)
REW_DOF_TORQUE = -3.0e-6  # 다리 관절 토크 L2 벌점 (flat_env_cfg.py dof_torques_l2)
REW_FEET_AIR_TIME, REW_TARGET_AIR_TIME = 1.0, 0.4  # 착지 체공시간 보상·목표 0.4s (flat_env_cfg.py)
REW_FEET_SINGLE_CONTACT, REW_SINGLE_WINDOW_S = 0.1, 0.2  # 단발 지지 보상·전이 창 0.2s (flat_env_cfg.py)
REW_FEET_SLIDE = -0.2  # 지지발 지면 미끄러짐 벌점 (flat_env_cfg.py feet_slide)
REW_FEET_TD_ACC, REW_FEET_TD_ACC_THRESH = -0.002, 50.0  # 착지 충격 가속도 벌점·임계 50.0 m/s^2 (ROBOTIS-GIT/cyclo_lab flat_env_cfg.py)
REW_FEET_CLEARANCE, REW_FEET_CLEAR_STD = 0.3, 0.05  # 유각발 높이 추종 보상·표준편차 0.05 (ROBOTIS-GIT/cyclo_lab flat_env_cfg.py)
REW_FEET_CLEAR_TANH, REW_FEET_CLEAR_Z = 2.0, 0.1  # 유각발 속도 tanh 계수 2.0·목표 높이 0.1m (ROBOTIS-GIT/cyclo_lab flat_env_cfg.py)
REW_FEET_ORI = -0.2  # 발바닥 수평 정렬 L2 벌점 (flat_env_cfg.py feet_orientation_l2)
REW_FEET_TD_XY_VEL = -0.05  # 착지 순간 수평 속도 L2 벌점 (flat_env_cfg.py feet_touchdown_xy_vel_l2)
REW_DOF_POS_LIMITS = -5.0  # 소프트 관절 각도 한계 초과 벌점 (flat_env_cfg.py dof_pos_limits)
REW_DEV_HIP = -0.5  # 골반 요·롤 편차 L1 벌점 (flat_env_cfg.py joint_deviation_hip)
REW_DEV_ARMS = -0.1  # 팔 측면 편차 기본 L1 벌점 (flat_env_cfg.py joint_deviation_arms)
REW_DEV_ARM_LAT = -0.5  # 팔 측면 편차 추가 L1 벌점 (flat_env_cfg.py joint_deviation_arm_lateral)
REW_DEV_SH_PITCH = -0.1  # 어깨 피치 편차 L1 벌점 (flat_env_cfg.py joint_deviation_shoulder_pitch)
REW_DEV_ELBOW = -0.1  # 팔꿈치 편차 L1 벌점 (flat_env_cfg.py joint_deviation_elbow)
REW_DEV_TORSO = -1.0  # 허리 요 편차 L1 벌점 (flat_env_cfg.py joint_deviation_torso)

# 양발 교대 접지·유각 주기 추종 보상 gait_contact_swing_tracking (ROBOTIS-GIT/cyclo_mjlab
# source/tasks/velocity/config/k1_rev1/env_cfgs.py L115-126 및 source/tasks/velocity/mdp/rewards.py L111-148)
REW_GAIT_TRACKING = 0.5  # 주기 추종 보상 가중치 (env_cfgs.py gait_contact_swing_tracking)
REW_GAIT_CYCLE_S = 0.6  # 보행 한 주기 시간 [s] (env_cfgs.py gait_contact_swing_tracking)
REW_GAIT_OFFSETS = (0.0, 0.5)  # 왼발·오른발 위상차 [주기 비율] (env_cfgs.py gait_contact_swing_tracking)
REW_GAIT_STANCE_FRAC = 0.55  # 한 주기 중 접지 비율 (env_cfgs.py gait_contact_swing_tracking)
REW_GAIT_MOTION_THRESH = 0.1  # 이동 명령 판정 임계값 (env_cfgs.py gait_contact_swing_tracking)
# 양발 좌우 최소 간격 벌점 feet_lateral_separation_l2 (ROBOTIS-GIT/cyclo_mjlab
# source/tasks/velocity/velocity_env_cfg.py L224-233 및 source/tasks/velocity/mdp/rewards.py L78-108)
REW_FEET_LAT_SEP = -1.0  # 좌우 간격 부족 벌점 가중치 (velocity_env_cfg.py feet_lateral_separation_l2)
REW_FEET_MIN_WIDTH = 0.13  # 양발 좌우 최소 간격 [m] (velocity_env_cfg.py feet_lateral_separation_l2)
REW_FEET_SEP_CMD_THRESH = 0.1  # 이동 명령 판정 임계값 (velocity_env_cfg.py feet_lateral_separation_l2)


def init_reward_indices(env) -> dict[str, torch.Tensor]:
    """보행 보상 계산에 필요한 시뮬레이션 링크·관절 인덱스를 동적 탐색해 반환한다."""
    dev, jn = env.device, list(env.robot.joint_names)
    idx_j = lambda pred: torch.tensor([i for i, n in enumerate(jn) if pred(n)], dtype=torch.long, device=dev)
    foot_c = torch.tensor(env.contact.find_bodies(list(W.FOOT_BODIES), preserve_order=True)[0], dtype=torch.long, device=dev)
    foot_b = torch.tensor(env.robot.find_bodies(list(W.FOOT_BODIES), preserve_order=True)[0], dtype=torch.long, device=dev)
    bad_c = torch.tensor([i for i, n in enumerate(env.contact.body_names) if "ankle" not in n], dtype=torch.long, device=dev)
    return {
        "foot_c": foot_c, "foot_b": foot_b, "bad_c": bad_c,
        "leg": idx_j(lambda n: any(k in n for k in ("hip", "knee", "ankle"))),
        "hip_dev": idx_j(lambda n: "hip_yaw" in n or "hip_roll" in n),
        "arm_lat": idx_j(lambda n: any(k in n for k in ("shoulder_roll", "shoulder_yaw", "wrist_roll"))),
        "sh_pitch": idx_j(lambda n: "shoulder_pitch" in n),
        "elbow": idx_j(lambda n: "elbow" in n),
        "torso": idx_j(lambda n: n == "waist_yaw_joint"),
        "gait_off": torch.tensor(REW_GAIT_OFFSETS, dtype=torch.float32, device=dev).unsqueeze(0),
    }


def compute_walk_rewards(env, vel_yaw: torch.Tensor) -> torch.Tensor:
    """K1 공식 cyclo_lab·cyclo_mjlab 평지 보행 총 보상(dt 곱 포함)을 계산한다 (flat_env_cfg.py / mdp/rewards.py)."""
    d, c, ri, cmd, z = env.robot.data, env.contact, env.rew_idx, env.cmd, S.Z_AXIS
    fc, fb = ri["foot_c"], ri["foot_b"]

    # 속도 추종·생존·종료·자세·에너지 보상 (flat_env_cfg.py)
    lin_err_sq = ((cmd[:, :z] - vel_yaw[:, :z]) ** 2).sum(-1)
    ang_err_sq = (cmd[:, z] - d.root_ang_vel_w[:, z]) ** 2
    bad_cf = c.data.net_forces_w_history[:, :, ri["bad_c"]].norm(dim=-1).max(dim=1).values
    low, high = d.soft_joint_pos_limits.unbind(dim=-1)
    out_lim = (-(d.joint_pos - low)).clamp(min=0.0) + (d.joint_pos - high).clamp(min=0.0)

    # 공식 feet_airtime_touchdown / feet_single_contact (mdp/rewards.py L36-83)
    cmd_norm, yaw_norm = cmd[:, :z].norm(dim=-1), cmd[:, z].abs()
    first_c = c.compute_first_contact(env.step_dt)[:, fc].float()
    c_time, a_time = c.data.current_contact_time[:, fc], c.data.current_air_time[:, fc]
    air_walk = ((c.data.last_air_time[:, fc] - REW_TARGET_AIR_TIME) * first_c).sum(-1)
    air_rew = torch.where(cmd_norm < W.STAND_THRESHOLD, torch.ones_like(air_walk), air_walk)

    num_c = (c_time > 0.0).sum(-1)
    single_walk = ((num_c == 1) | ((num_c == 2) & (c_time.min(-1).values < REW_SINGLE_WINDOW_S))
                   | ((num_c == 0) & (a_time.min(-1).values < REW_SINGLE_WINDOW_S))).float()
    is_stand_single = (cmd_norm < W.STAND_THRESHOLD) & (yaw_norm < W.STAND_THRESHOLD)
    single_rew = torch.where(is_stand_single, torch.ones_like(single_walk), single_walk)

    # 공식 gait_contact_swing_tracking (ROBOTIS-GIT/cyclo_mjlab source/tasks/velocity/mdp/rewards.py L134-147)
    motion_lvl = cmd_norm + yaw_norm
    base_cycle = (env.episode_length_buf.float() * env.step_dt / REW_GAIT_CYCLE_S).unsqueeze(-1)
    sched_c = torch.remainder(base_cycle + ri["gait_off"], 1.0) < REW_GAIT_STANCE_FRAC
    gait_rew = (sched_c == (c_time > 0.0)).float().mean(-1) * (motion_lvl > REW_GAIT_MOTION_THRESH).float()

    # 공식 feet_lateral_separation_l2 (ROBOTIS-GIT/cyclo_mjlab source/tasks/velocity/mdp/rewards.py L92-108)
    feet_pos_w = d.body_pos_w[:, fb, :]  # 왼발, 오른발 순서
    sep_b = quat_apply_inverse(d.root_quat_w, feet_pos_w[:, 0, :] - feet_pos_w[:, 1, :])
    width_deficit = (REW_FEET_MIN_WIDTH - sep_b[:, 1]).clamp(min=0.0)
    lat_sep_pen = ((width_deficit / REW_FEET_MIN_WIDTH) ** 2) * (motion_lvl > REW_FEET_SEP_CMD_THRESH).float()

    # 발 미끄러짐·착지 충격·유각발 높이·발바닥 수평·착지 수평속도 (mdp/rewards.py)
    foot_in_c = (c.data.net_forces_w_history[:, :, fc].norm(dim=-1).max(dim=1).values > S.UNDESIRED_CONTACT_THRESH).float()
    foot_vel_xy = d.body_lin_vel_w[:, fb, :z]
    foot_vel_norm = foot_vel_xy.norm(dim=-1)
    foot_acc_norm = d.body_lin_acc_w[:, fb, :].norm(dim=-1)
    foot_z = d.body_pos_w[:, fb, z] - env.scene.env_origins[:, z : z + 1]
    clear_rew = torch.exp(-(((foot_z - REW_FEET_CLEAR_Z) ** 2) * torch.tanh(REW_FEET_CLEAR_TANH * foot_vel_norm)).sum(-1) / REW_FEET_CLEAR_STD)
    grav_f = d.GRAVITY_VEC_W.unsqueeze(1).expand(-1, len(W.FOOT_BODIES), -1)
    foot_ori_pen = (quat_apply_inverse(d.body_quat_w[:, fb], grav_f)[:, :, :z] ** 2).sum(-1).sum(-1)

    q_dev = (d.joint_pos - env.default_pos_sim).abs()
    rew = (REW_TERMINATION * env.reset_terminated.float()
           + REW_TRACK_LIN_VEL * torch.exp(-lin_err_sq / (REW_TRACK_LIN_STD ** 2))
           + REW_TRACK_ANG_VEL * torch.exp(-ang_err_sq / (REW_TRACK_ANG_STD ** 2))
           + REW_ALIVE * (~env.reset_terminated).float()
           + REW_BASE_HEIGHT * ((d.root_pos_w[:, z] - env.scene.env_origins[:, z]) - REW_BASE_HEIGHT_TARGET) ** 2
           + REW_LIN_VEL_Z * (d.root_lin_vel_b[:, z] ** 2)
           + REW_ANG_VEL_XY * (d.root_ang_vel_b[:, :z] ** 2).sum(-1)
           + REW_UNDESIRED_CONTACT * (bad_cf > S.UNDESIRED_CONTACT_THRESH).float().sum(-1)
           + REW_FLAT_ORI * (d.projected_gravity_b[:, :z] ** 2).sum(-1)
           + REW_ACTION_RATE * ((env.actions - env.last_actions) ** 2).sum(-1)
           + REW_DOF_ACC * (d.joint_acc[:, ri["leg"]] ** 2).sum(-1)
           + REW_DOF_TORQUE * (d.applied_torque[:, ri["leg"]] ** 2).sum(-1)
           + REW_FEET_AIR_TIME * air_rew + REW_FEET_SINGLE_CONTACT * single_rew
           + REW_GAIT_TRACKING * gait_rew + REW_FEET_LAT_SEP * lat_sep_pen
           + REW_FEET_SLIDE * (foot_vel_norm * foot_in_c).sum(-1)
           + REW_FEET_TD_ACC * (first_c * (foot_acc_norm - REW_FEET_TD_ACC_THRESH).clamp(min=0.0)).sum(-1)
           + REW_FEET_CLEARANCE * clear_rew + REW_FEET_ORI * foot_ori_pen
           + REW_FEET_TD_XY_VEL * (first_c * (foot_vel_xy ** 2).sum(-1)).sum(-1)
           + REW_DOF_POS_LIMITS * out_lim.sum(-1)
           + REW_DEV_HIP * q_dev[:, ri["hip_dev"]].sum(-1)
           + (REW_DEV_ARMS + REW_DEV_ARM_LAT) * q_dev[:, ri["arm_lat"]].sum(-1)
           + REW_DEV_SH_PITCH * q_dev[:, ri["sh_pitch"]].sum(-1)
           + REW_DEV_ELBOW * q_dev[:, ri["elbow"]].sum(-1)
           + REW_DEV_TORSO * q_dev[:, ri["torso"]].sum(-1))
    return rew * env.step_dt
