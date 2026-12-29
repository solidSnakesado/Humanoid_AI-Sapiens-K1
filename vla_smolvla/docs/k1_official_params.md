# K1 공식 수치 추출 (k1_rev3)

- 소스: `/home/snake/k1_teleop_ws/ai_sapiens` (읽기 전용), 커밋 `5e3857c14edf3efe6c06df5d7f8b816d3e45c7fb`. 아래 경로는 이 폴더 기준.
- 실측: MuJoCo 4.2.0, `ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml`에 `ai_sapiens_sim2real/config/k1_config.yaml`의 `ready_pose`를 넣고 `mj_forward` (운동학 값, 동역학 처짐 미반영).
- 좌표계: 월드, m. +X 전방, +Y 로봇 왼쪽, +Z 위, 바닥 z=0.
- 값은 모두 위 파일에서 코드로 읽거나 계산했고 일부는 소수 4자리로 반올림했다. 예외: `0.1525 m` 손 site는 공식 값이 아니다(3.3 참조).

## 1. 제어 설정

| 항목 | 값 | 단위 | 출처 파일 / 키 |
|---|---|---|---|
| `k1_config.yaml`의 `dt`/제어 주기 | **정의 없음** | - | `ai_sapiens_sim2real/config/k1_config.yaml` |
| 명령 루프 주파수 기본값 | 1000 | Hz | `ai_sapiens_sim2real/src/sim2real_node.cpp` / `control_rate` (`ai_sapiens_sim2real/README.md` 표와 일치) |
| ros2_control 업데이트 주기 | 1000 | Hz | `ai_sapiens_bringup/config/k1_rev1/k1_rev1_controllers.yaml` / `update_rate` (`ai_sapiens_bringup/launch/k1.launch.py`가 rev3에도 이 파일 사용) |
| 정책 스텝 (전 정책 공통) | 0.02 (=50 Hz) | s | `ai_sapiens_sim2real/assets/k1/**/params/sim2real.yaml` / `step_dt` |
| MuJoCo 시뮬 timestep | 0.002 | s | `ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml` 컴파일 결과 `opt.timestep` (XML 미지정, MuJoCo 기본값) |
| ready_pose 전환 시간 | 3.0 | s | `ai_sapiens_sim2real/config/k1_config.yaml` / `state_behaviors.ready_pose.duration` |
| `/cmd_vel` 타임아웃 | 0.2 | s | `ai_sapiens_sim2real/config/k1_config.yaml` / `teleop_input.vel_command_timeout` |
| 관절 위치 제한 강제 기본값 | false (꺼짐) | - | `ai_sapiens_sim2real/src/sim2real_node.cpp` / `enforce_position_limits` |

`ai_sapiens_sim2real/config/k1_config.yaml`에는 토크·속도·위치 **제한 항목이 없다**. 제한값은 2.2(MJCF)와 2.3(URDF·안전 컨트롤러·ros2_control)에 있다.

## 2. 관절

### 2.1 ready_pose와 PD 게인 (전 23관절)

출처 `ai_sapiens_sim2real/config/k1_config.yaml`: 순서 `robot_joint_order`, q `state_behaviors.ready_pose.target_position`, kp `.stiffness`, kd `.damping`, 감쇠모드 kd `state_behaviors.damping.damping`. 게인 단위는 파일에 표기가 없으며 SI(N·m/rad, N·m·s/rad)로 해석했다.

| # | 관절 | q [rad] | kp [N·m/rad] | kd [N·m·s/rad] | 감쇠모드 kd [N·m·s/rad] |
|---|---|---|---|---|---|
| 0 | left_hip_pitch_joint | -0.18 | 100.0 | 2.0 | 3.0 |
| 1 | left_hip_roll_joint | 0.0 | 100.0 | 2.0 | 3.0 |
| 2 | left_hip_yaw_joint | 0.0 | 100.0 | 2.0 | 3.0 |
| 3 | left_knee_joint | 0.36 | 150.0 | 4.0 | 3.0 |
| 4 | left_ankle_pitch_joint | -0.18 | 40.0 | 2.0 | 3.0 |
| 5 | left_ankle_roll_joint | 0.0 | 40.0 | 2.0 | 3.0 |
| 6 | right_hip_pitch_joint | -0.18 | 100.0 | 2.0 | 3.0 |
| 7 | right_hip_roll_joint | 0.0 | 100.0 | 2.0 | 3.0 |
| 8 | right_hip_yaw_joint | 0.0 | 100.0 | 2.0 | 3.0 |
| 9 | right_knee_joint | 0.36 | 150.0 | 4.0 | 3.0 |
| 10 | right_ankle_pitch_joint | -0.18 | 40.0 | 2.0 | 3.0 |
| 11 | right_ankle_roll_joint | 0.0 | 40.0 | 2.0 | 3.0 |
| 12 | waist_yaw_joint | 0.0 | 200.0 | 5.0 | 3.0 |
| 13 | left_shoulder_pitch_joint | 0.2 | 40.0 | 10.0 | 3.0 |
| 14 | left_shoulder_roll_joint | 0.25 | 40.0 | 10.0 | 3.0 |
| 15 | left_shoulder_yaw_joint | 0.0 | 40.0 | 10.0 | 3.0 |
| 16 | left_elbow_joint | 0.95 | 40.0 | 10.0 | 3.0 |
| 17 | left_wrist_roll_joint | 0.15 | 40.0 | 10.0 | 3.0 |
| 18 | right_shoulder_pitch_joint | 0.2 | 40.0 | 10.0 | 3.0 |
| 19 | right_shoulder_roll_joint | -0.25 | 40.0 | 10.0 | 3.0 |
| 20 | right_shoulder_yaw_joint | 0.0 | 40.0 | 10.0 | 3.0 |
| 21 | right_elbow_joint | 0.95 | 40.0 | 10.0 | 3.0 |
| 22 | right_wrist_roll_joint | -0.15 | 40.0 | 10.0 | 3.0 |

**팔 10관절 이름·순서** (`robot_joint_order` #13–17 왼팔, #18–22 오른팔, 값 단위 rad)

| 팔 | shoulder_pitch | shoulder_roll | shoulder_yaw | elbow | wrist_roll |
|---|---|---|---|---|---|
| left | 0.2 | 0.25 | 0.0 | 0.95 | 0.15 |
| right | 0.2 | -0.25 | 0.0 | 0.95 | -0.15 |

`posture_zero_pose`는 목표 0, kp/kd는 ready_pose와 동일(`ai_sapiens_sim2real/config/k1_config.yaml`). 보행·mimic 정책은 별도 게인(`ai_sapiens_sim2real/assets/k1/**/params/sim2real.yaml` / `joint_properties`)을 쓴다.

### 2.2 관절 범위·액추에이터 (MJCF)

출처 `ai_sapiens_description/mujoco/k1_rev3/k1.xml`: `joint range`, `default class`의 `motor ctrlrange/forcerange`, `joint armature`. qpos 0–6은 `floating_base_joint`.

| qpos | 관절 | range [rad] | ctrlrange [N·m] | forcerange [N·m] | armature [kg·m²] |
|---|---|---|---|---|---|
| 7 | left_hip_pitch_joint | (-2.4435, 2.4435) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 8 | left_hip_roll_joint | (-0.6109, 2.5307) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 9 | left_hip_yaw_joint | (-3.1416, 3.1416) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 10 | left_knee_joint | (0.0000, 2.3562) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 11 | left_ankle_pitch_joint | (-0.7854, 0.7854) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 12 | left_ankle_roll_joint | (-0.5236, 0.5236) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 13 | right_hip_pitch_joint | (-2.4435, 2.4435) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 14 | right_hip_roll_joint | (-2.5307, 0.6109) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 15 | right_hip_yaw_joint | (-3.1416, 3.1416) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 16 | right_knee_joint | (0.0000, 2.3562) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 17 | right_ankle_pitch_joint | (-0.7854, 0.7854) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 18 | right_ankle_roll_joint | (-0.5236, 0.5236) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 19 | waist_yaw_joint | (-6.2832, 6.2832) | (-96.8640, 96.8640) | (-96.8640, 96.8640) | 0.01936542 |
| 20 | left_shoulder_pitch_joint | (-3.1416, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 21 | left_shoulder_roll_joint | (0.0000, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 22 | left_shoulder_yaw_joint | (-3.1416, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 23 | left_elbow_joint | (-0.7854, 2.1817) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 24 | left_wrist_roll_joint | (-3.1416, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 25 | right_shoulder_pitch_joint | (-3.1416, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 26 | right_shoulder_roll_joint | (-3.1416, 0.0000) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 27 | right_shoulder_yaw_joint | (-3.1416, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 28 | right_elbow_joint | (-0.7854, 2.1817) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |
| 29 | right_wrist_roll_joint | (-3.1416, 3.1416) | (-47.2770, 47.2770) | (-47.2770, 47.2770) | 0.00564892 |

### 2.3 속도·토크 제한 (MJCF 외)

- velocity/effort: `ai_sapiens_description/urdf/k1_rev3/k1.urdf` / `joint limit` (lower/upper는 MJCF range와 일치 확인).
- 안전 컨트롤러: `ai_sapiens_controllers/ai_sapiens_safety_controller/config/k1_rev3.yaml` / `fixed_limits_nm`, `yield_limits_nm`.
- 레지스터 값: `ai_sapiens_description/ros2_control/k1_rev3/k1_*_{arm,leg}.ros2_control.xacro` / gpio `param` (DYNAMIXEL 원시값, 단위 환산 안 함). 관절↔dxl ID는 xacro의 관절·ID 순서 기준.

| 관절 | velocity [rad/s] | effort [N·m] | 안전 컨트롤러 [N·m] | dxl ID | Current Limit [raw] | FW Current Limit [raw] | Torque Constant [raw] |
|---|---|---|---|---|---|---|---|
| left_hip_pitch_joint | 11.5 | 96.9 | 96.33 | 21 | 9633 | 800 | 3211 |
| left_hip_roll_joint | 11.5 | 96.9 | 96.33 | 22 | 9633 | 800 | 3211 |
| left_hip_yaw_joint | 11.5 | 96.9 | 96.33 | 23 | 9633 | 800 | 3211 |
| left_knee_joint | 11.5 | 96.9 | 96.33 | 24 | 9633 | 800 | 3211 |
| left_ankle_pitch_joint | 11.5 | 96.9 | 각도별(아래) | 25 | 9633 | 800 | 3211 |
| left_ankle_roll_joint | 20.9 | 47.3 | 44.27 | 26 | 4427 | 800 | 1653 |
| right_hip_pitch_joint | 11.5 | 96.9 | 96.33 | 31 | 9633 | 800 | 3211 |
| right_hip_roll_joint | 11.5 | 96.9 | 96.33 | 32 | 9633 | 800 | 3211 |
| right_hip_yaw_joint | 11.5 | 96.9 | 96.33 | 33 | 9633 | 800 | 3211 |
| right_knee_joint | 11.5 | 96.9 | 96.33 | 34 | 9633 | 800 | 3211 |
| right_ankle_pitch_joint | 11.5 | 96.9 | 각도별(아래) | 35 | 9633 | 800 | 3211 |
| right_ankle_roll_joint | 20.9 | 47.3 | 44.27 | 36 | 4427 | 800 | 1653 |
| waist_yaw_joint | 11.5 | 96.9 | 96.33 | 41 | 9633 | 800 | 3211 |
| left_shoulder_pitch_joint | 20.9 | 47.3 | 대상 아님 | 11 | 4427 | 800 | 1653 |
| left_shoulder_roll_joint | 20.9 | 47.3 | 대상 아님 | 12 | 4427 | 800 | 1653 |
| left_shoulder_yaw_joint | 20.9 | 47.3 | 대상 아님 | 13 | 4427 | 800 | 1653 |
| left_elbow_joint | 20.9 | 47.3 | 대상 아님 | 14 | 4427 | 800 | 1653 |
| left_wrist_roll_joint | 20.9 | 47.3 | 대상 아님 | 15 | 4427 | 800 | 1653 |
| right_shoulder_pitch_joint | 20.9 | 47.3 | 대상 아님 | 1 | 4427 | 800 | 1653 |
| right_shoulder_roll_joint | 20.9 | 47.3 | 대상 아님 | 2 | 4427 | 800 | 1653 |
| right_shoulder_yaw_joint | 20.9 | 47.3 | 대상 아님 | 3 | 4427 | 800 | 1653 |
| right_elbow_joint | 20.9 | 47.3 | 대상 아님 | 4 | 4427 | 800 | 1653 |
| right_wrist_roll_joint | 20.9 | 47.3 | 대상 아님 | 5 | 4427 | 800 | 1653 |

발목 pitch 각도별 제한(`ai_sapiens_controllers/ai_sapiens_safety_controller/config/k1_rev3.yaml`): `first_bin_deg`=-47.0 °, `bin_width_deg`=1.0 °, `max_torque_nm`=96.33 N·m, `safety_factor`=1.0, `yield_limits_nm` 94개(최소 13.3, 최대 85.0 N·m). **팔 관절은 안전 컨트롤러 대상이 아니다.**

토크 상한이 소스마다 다르다(MJCF 96.864/47.277, URDF 96.9/47.3, 안전 컨트롤러 96.33/44.27 N·m). 실물에 가까운 제한을 둘 때는 해당 관절의 가장 낮은 값을 기준으로 할 것.

## 3. 갠트리 고정 + ready_pose 실측

출처: `ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml` (`gantry` mocap z=1.6 m, `gantry_weld` = gantry↔torso_link), 자세 `ai_sapiens_sim2real/config/k1_config.yaml` / `ready_pose`, 골반 초기 z는 `ai_sapiens_description/mujoco/k1_rev3/k1.xml` / `body pelvis pos`. 높이·좌표 단위는 모두 m.
- 발(`*_ankle_roll_link`) 지옴 최저점 z=0.0104 m (양수=바닥에서 뜸, 음수=바닥 관통). 아래 높이는 **갠트리 모델의 높이**이며 실물 갠트리는 높이를 조절할 수 있으므로 실물 높이로 간주하지 말 것.
- ready_pose의 MuJoCo 접촉 수: 0

### 3.1 골반·몸통·머리

| 바디/지옴 | 위치(바디=원점, 지옴=AABB 중심) | z 최저 | z 최고 | x·y 범위 |
|---|---|---|---|---|
| pelvis (바디 원점) | (0.0000, 0.0000, 0.7955) | 0.6684 | 0.8260 | x[-0.0500, 0.0460] y[-0.0705, 0.0705] |
| └ pelvis_collision_0 | (-0.0020, 0.0000, 0.7473) | 0.6685 | 0.8260 | x[-0.0500, 0.0460] y[-0.0705, 0.0705] |
| └ pelvis_mat_01 | (-0.0020, -0.0001, 0.7291) | 0.6685 | 0.7898 | x[-0.0500, 0.0460] y[-0.0669, 0.0666] |
| └ pelvis_mat_06 | (0.0000, -0.0000, 0.7507) | 0.6755 | 0.8260 | x[-0.0390, 0.0390] y[-0.0705, 0.0705] |
| └ pelvis_mat_07 | (0.0000, 0.0000, 0.7472) | 0.6684 | 0.8260 | x[-0.0460, 0.0460] y[-0.0705, 0.0705] |
| torso_link (바디 원점) | (0.0000, 0.0000, 0.7955) | 0.8240 | 1.2645 | x[-0.1255, 0.0843] y[-0.1015, 0.1015] |
| └ torso_link_collision_0 | (-0.0206, 0.0000, 0.9903) | 0.8240 | 1.1565 | x[-0.1255, 0.0843] y[-0.1015, 0.1015] |
| └ torso_neck_collision | (-0.0310, 0.0000, 1.2105) | 1.1565 | 1.2645 | x[-0.0622, 0.0003] y[-0.0500, 0.0500] |
| └ torso_link_mat_00 | (0.0776, 0.0000, 0.9430) | 0.9335 | 0.9525 | x[0.0756, 0.0797] y[-0.0530, 0.0530] |
| └ torso_link_mat_01 | (-0.0206, 0.0000, 1.0560) | 0.8475 | 1.2645 | x[-0.1255, 0.0843] y[-0.0970, 0.0970] |
| └ torso_link_mat_02 | (-0.0120, -0.0000, 0.9965) | 0.8365 | 1.1565 | x[-0.0890, 0.0650] y[-0.0970, 0.0970] |
| └ torso_link_mat_06 | (-0.0271, 0.0000, 0.9837) | 0.8240 | 1.1435 | x[-0.0847, 0.0305] y[-0.1015, 0.1015] |
| └ torso_link_mat_07 | (-0.0000, 0.0000, 0.9882) | 0.8270 | 1.1495 | x[-0.0390, 0.0390] y[-0.0890, 0.0890] |
| └ torso_link_mat_16 | (-0.0885, 0.0660, 0.9565) | 0.9414 | 0.9716 | x[-0.1095, -0.0674] y[0.0510, 0.0811] |
| └ torso_link_mat_17 | (0.0445, 0.0000, 1.1210) | 1.1070 | 1.1350 | x[0.0390, 0.0500] y[-0.0330, 0.0330] |
| └ torso_link_mat_18 | (-0.0789, 0.0015, 1.0619) | 0.9993 | 1.1245 | x[-0.1028, -0.0551] y[-0.0521, 0.0550] |
| └ torso_link_mat_19 | (-0.0813, -0.0000, 1.0603) | 0.9995 | 1.1211 | x[-0.0937, -0.0690] y[-0.0600, 0.0600] |
| └ torso_link_mat_20 | (-0.0728, 0.0033, 1.0873) | 1.0525 | 1.1221 | x[-0.0789, -0.0668] y[-0.0485, 0.0552] |
| └ torso_link_mat_21 | (-0.0737, -0.0245, 1.0625) | 0.9994 | 1.1255 | x[-0.0790, -0.0684] y[-0.0437, -0.0053] |
| └ torso_link_mat_22 | (-0.0737, -0.0000, 1.0571) | 1.0009 | 1.1133 | x[-0.0790, -0.0684] y[-0.0536, 0.0536] |
| └ torso_link_mat_23 | (-0.1051, -0.0020, 1.0660) | 1.0410 | 1.0910 | x[-0.1154, -0.0949] y[-0.0385, 0.0345] |
| └ torso_link_mat_24 | (-0.0966, -0.0108, 1.1158) | 1.1108 | 1.1209 | x[-0.1021, -0.0911] y[-0.0246, 0.0031] |
| └ torso_link_mat_25 | (-0.0864, -0.0030, 1.0727) | 1.0207 | 1.1247 | x[-0.1054, -0.0673] y[-0.0485, 0.0425] |
| head_link (바디 원점) | (-0.0272, 0.0000, 1.1565) | 1.1665 | 1.3600 | x[-0.0973, 0.0564] y[-0.0589, 0.0589] |
| └ head_link_collision_0 | (-0.0204, 0.0000, 1.2633) | 1.1665 | 1.3600 | x[-0.0972, 0.0564] y[-0.0589, 0.0589] |
| └ head_link_mat_01 | (-0.0204, 0.0000, 1.2633) | 1.1665 | 1.3600 | x[-0.0973, 0.0564] y[-0.0589, 0.0589] |
| └ head_link_mat_04 | (0.0217, 0.0000, 1.2913) | 1.2789 | 1.3036 | x[0.0092, 0.0343] y[-0.0454, 0.0454] |
| └ head_link_mat_18 | (0.0348, 0.0002, 1.2880) | 1.2733 | 1.3027 | x[0.0138, 0.0559] y[-0.0510, 0.0513] |

얼굴/바이저라는 이름의 바디·지옴은 없고 머리는 `head_link`(충돌 메시 1 + 재질별 시각 메시 3)뿐이다. **"가슴"도 모델에 정의가 없다**: `torso_link` z 범위와 아래 어깨 z를 직접 참조할 것.

### 3.2 무릎·어깨·팔 좌표 (탁자 높이 배치 기준)

| 기준점 | left (x, y, z) | right (x, y, z) |
|---|---|---|
| 무릎 `*_knee_joint` 앵커 (=`*_knee_link` 원점) | (0.0639, 0.1250, 0.3633) | (0.0639, -0.1250, 0.3633) |
| 고관절 `*_hip_pitch_joint` | (0.0000, 0.0400, 0.7145) | (0.0000, -0.0400, 0.7145) |
| 어깨 `*_shoulder_pitch_joint` | (0.0015, 0.0680, 1.1145) | (0.0015, -0.0680, 1.1145) |
| 어깨 `*_shoulder_roll_joint` | (-0.0044, 0.1470, 1.1157) | (-0.0044, -0.1470, 1.1157) |
| 팔꿈치 `*_elbow_link` | (-0.0241, 0.1855, 0.9328) | (-0.0241, -0.1855, 0.9328) |
| 손목 `*_wrist_roll_rubber_hand` 원점 | (0.0048, 0.2005, 0.8712) | (0.0048, -0.2005, 0.8712) |
| 손바닥 hand site (+0.1525 m) | (0.0678, 0.2312, 0.7357) | (0.0678, -0.2312, 0.7357) |

손+전완 지옴(`*_wrist_roll_rubber_hand`)의 월드 AABB [m]:

| 팔 | 최소 (x, y, z) | 최대 (x, y, z) |
|---|---|---|
| left | (-0.0078, 0.1769, 0.6043) | (0.1634, 0.2684, 0.8579) |
| right | (-0.0096, -0.2690, 0.6035) | (0.1612, -0.1774, 0.8571) |

### 3.3 팔 길이

| 구간 (직선거리, m) | left | right |
|---|---|---|
| 상완: shoulder_roll 앵커 → elbow_link 원점 | 0.1879 | 0.1879 |
| 전완: elbow_link 원점 → 손목 원점 | 0.0697 | 0.0697 |
| 전완+손: elbow_link 원점 → hand site | 0.2222 | 0.2222 |

`0.1525 m` hand site는 **공식 `ai_sapiens` 모델에 없다**. 작업 지시 값이며 `/home/snake/k1_teleop_ws/src/k1_ik.py`가 `*_wrist_roll_rubber_hand` 로컬 [0.1525, 0, 0] m에 추가해 쓴다. 참고: 공식 `ai_sapiens_description/mujoco/k1_rev3/k1.xml`의 손 바디 `inertial pos` x는 left 0.15247036 / right 0.1524833 m. 상완 직선거리는 shoulder_yaw에 따라 약간 변한다(위 값은 yaw=0).

### 3.4 최대 도달 범위 (hand site)

`ai_sapiens_description/mujoco/k1_rev3/k1.xml` 관절 range 안에서 shoulder_pitch/roll/yaw·elbow를 21⁴ 격자 + 국소 탐색, 허리 0. 거리는 ready_pose의 `shoulder_roll` 앵커 기준. "충돌 없음"은 해당 팔에 MuJoCo 접촉(메시 볼록껍질 근사, 부모-자식 쌍 제외)이 없는 자세. 수치 탐색 결과라 참 최댓값보다 작을 수 있고, 끝 자세만 검사(이동 경로 미검사). **하드웨어 허용 동작 범위가 아니다.**

| 팔 | 방향 | 조건 | 거리 [m] | hand site 월드 [m] | q(pitch, roll, yaw, elbow) [rad] |
|---|---|---|---|---|---|
| left | 전방(+X) | 관절 범위만 | 0.4163 | (0.4119, 0.1470, 1.1147) | (1.6812, 3.1244, 3.1416, 1.4608) |
| left | 전방(+X) | 충돌 없음 | 0.4163 | (0.4119, 0.1470, 1.1147) | (1.6812, 3.1244, 3.1416, 1.4608) |
| left | 측방(바깥) | 관절 범위만 | 0.4099 | (0.0033, 0.5569, 1.1191) | (1.8850, 1.4849, 1.7671, 1.4863) |
| left | 측방(바깥) | 충돌 없음 | 0.4099 | (0.0033, 0.5569, 1.1191) | (1.8850, 1.4849, 1.7671, 1.4863) |
| left | 하방(-Z) | 관절 범위만 | 0.4116 | (0.0017, 0.1470, 0.7041) | (-3.0312, 3.1244, 3.1416, 1.4608) |
| left | 하방(-Z) | 충돌 없음 | 0.4075 | (-0.0182, 0.1951, 0.7082) | (-3.1416, 2.9845, 0.8161, 1.5141) |
| left | 어깨→손 직선거리 | 관절 범위만 | 0.4164 | (0.4036, 0.1480, 1.0321) | (1.8850, 3.1220, 3.1416, 1.4585) |
| left | 어깨→손 직선거리 | 충돌 없음 | 0.4164 | (0.4036, 0.1480, 1.0321) | (1.8850, 3.1220, 3.1416, 1.4585) |
| right | 전방(+X) | 관절 범위만 | 0.4163 | (0.4119, -0.1470, 1.1147) | (1.6812, -3.1244, -3.1416, 1.4608) |
| right | 전방(+X) | 충돌 없음 | 0.4163 | (0.4119, -0.1470, 1.1147) | (1.6812, -3.1244, -3.1416, 1.4608) |
| right | 측방(바깥) | 관절 범위만 | 0.4099 | (-0.0031, -0.5569, 1.1163) | (0.3142, -1.4849, -1.7671, 1.4863) |
| right | 측방(바깥) | 충돌 없음 | 0.4099 | (-0.0031, -0.5569, 1.1163) | (0.3142, -1.4849, -1.7671, 1.4863) |
| right | 하방(-Z) | 관절 범위만 | 0.4116 | (0.0017, -0.1470, 0.7041) | (-3.0312, -3.1244, -3.1416, 1.4608) |
| right | 하방(-Z) | 충돌 없음 | 0.4076 | (-0.0179, -0.1947, 0.7081) | (-3.1416, -2.9845, -0.8320, 1.5141) |
| right | 어깨→손 직선거리 | 관절 범위만 | 0.4164 | (0.4036, -0.1480, 1.0321) | (1.8850, -3.1220, -3.1416, 1.4585) |
| right | 어깨→손 직선거리 | 충돌 없음 | 0.4164 | (0.4036, -0.1480, 1.0321) | (1.8850, -3.1220, -3.1416, 1.4585) |

## 4. 카메라 관련 정의 검색

저장소 전체(메시·CSV 제외)에서 `camera|realsense|d435|d421|head|visor`를 대소문자 무시로 검색한 결과:

| 대상 | 결과 |
|---|---|
| URDF / MJCF의 카메라 센서·링크·`<camera>` 요소 | **없음** (`ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml` 컴파일 `ncam`=0) |
| RealSense / D435 / D421 드라이버·설정·launch | **없음**. `docker/Dockerfile`의 `--skip-keys="librealsense2"` 한 줄만 존재 |
| visor | **없음** |
| head | `ai_sapiens_description/urdf/k1_rev3/k1.urdf`의 `head_link` + `head_joint`(fixed), `ai_sapiens_description/mujoco/k1_rev3/k1.xml`의 `head_link`, `ai_sapiens_description/meshes/*/**/head_link*`. 카메라 정의 아님 |
| camera (기타) | `ai_sapiens_mujoco`의 뷰어 시점 코드·README·CHANGELOG, `ai_sapiens_description/rviz/k1.rviz`의 `MoveCamera`, `ai_sapiens_description/urdf/k1_rev2/README.md`의 "camera-based training" 문구 |

→ 카메라 장착 위치·내부 파라미터는 공식 저장소에서 얻을 수 없다(**미확인**).

## 5. SmolVLAConfig 기본값 (lerobot 0.4.4)

출처: `/home/snake/k1_vla_ws/.venv/lib/python3.11/site-packages/lerobot/policies/smolvla/configuration_smolvla.py` / `SmolVLAConfig` 필드 기본값. 클래스 기본값이며 사전학습 체크포인트(`lerobot/smolvla_base`)의 `config.json`은 다를 수 있다(미확인).

| 키 | 기본값 | 단위 |
|---|---|---|
| `n_obs_steps` | 1 | 프레임 |
| `chunk_size` | 50 | 스텝 |
| `n_action_steps` | 50 | 스텝 |
| `max_state_dim` | 32 | 차원 |
| `max_action_dim` | 32 | 차원 |
| `resize_imgs_with_padding` | (512, 512) | px (H, W) |
| `vlm_model_name` | HuggingFaceTB/SmolVLM2-500M-Video-Instruct | - |
| `load_vlm_weights` | False | - |
| `freeze_vision_encoder` | True | - |
| `train_expert_only` | True | - |
| `train_state_proj` | True | - |
| `tokenizer_max_length` | 48 | 토큰 |
| `num_steps` | 10 | 디노이징 스텝 |
| `optimizer_lr` | 0.0001 | - |
| `optimizer_betas` | (0.9, 0.95) | - |
| `optimizer_eps` | 1e-08 | - |
| `optimizer_weight_decay` | 1e-10 | - |
| `optimizer_grad_clip_norm` | 10 | - |
| `scheduler_warmup_steps` | 1000 | 학습 스텝 |
| `scheduler_decay_steps` | 30000 | 학습 스텝 |
| `scheduler_decay_lr` | 2.5e-06 | - |
| `push_to_hub` | True | - |
| `normalization_mapping` | VISUAL=IDENTITY, STATE=MEAN_STD, ACTION=MEAN_STD | - |

`batch_size`는 `SmolVLAConfig`에 없다. `lerobot/configs/train.py` / `TrainPipelineConfig`: `batch_size`=8, `steps`=100000, `num_workers`=4, `seed`=1000, `save_freq`=20000.

주의: `push_to_hub` 기본값이 True다. 업로드를 원하지 않으면 학습 시 `--policy.push_to_hub=false`를 줄 것.
