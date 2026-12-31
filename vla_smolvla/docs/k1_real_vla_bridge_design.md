# 실물 K1 SmolVLA 안전 브리지 사전 분석 및 설계안

> 작성일: 2026-12-30 | 분석 대상(읽기 전용): `~/k1_real_ws/src/k1_teleop_real`, `~/Downloads/k1_intel_realsense_d436.md`, `~/k1_vla_ws/src/`
> 목적: 5080 학습 대기 중 실물 K1 연동 시 충돌·안전 위험·인터페이스 불일치를 사전에 식별하고, **기존 `k1_teleop_real` 안전 계층을 1줄도 훼손하지 않는 최소 연동 구조**를 확정한다.

---

## 1. 기존 실물 안전 스택(`k1_teleop_real`) 핵심 현황

`~/k1_real_ws/src/k1_teleop_real`은 이미 **Jetson 분리 구조(100 Hz 로컬 실행기 + PC 게이트)** 와 **L1/L2 양팔 안전 계층**(pytest 282 passed)이 구축되어 있다.

| 계층 | 위치 / 파일 | 핵심 역할 및 확인된 수치 |
|---|---|---|
| **Jetson 실행기** | `scripts/08_k1_jetson_bridge.py`<br>(K1 컨테이너 `/tmp/k1_exec`, 무설치) | • `/joint_states`(1000 Hz), `/ai_sapiens_rc/status`, `/ai_sapiens/mode_status` 로컬 구독<br>• 100 Hz 루프에서 가동범위·속도·가속·오차 캡·RC/E-Stop·6중 인터락 수행<br>• `/joint_group_impedance_controller/commands` (`JointImpedanceCommand`, 23관절, **`ff == 0.0` 강제**) 발행<br>• Wi-Fi 단절 시 `0.15 s` 동결 → `0.5 s` `HOLD_LATCH` (단절만으로 DAMP 안 함)<br>• E-Stop / CH7(`1000±50`) 시 **8~12 ms** 내 `DAMP_LATCH` (`kp=0, kd=3, ff=0`, 10회 + 10 Hz 재발행) |
| **PC ↔ Jetson UDP** | `k1_teleop_real/udp_auth.py`<br>(포트 `17011`→Jetson, `17012`→PC) | • 허용 IP + HMAC-SHA256 + 단조 `seq` + 세션 `sid` + `0.5 s` 초과 패킷 폐기<br>• PC→Jetson `target`(50 Hz): `{joints(10관절 이름 dict), grip{left,right}, epoch, sid, echo_t, seq}`<br>• Jetson→PC `state`(25 Hz): `{meas_q(23관절), cmd_q, env, state, level, arm, cfg, epoch, active_arms, rc_ok}` |
| **PC 충돌·상자 게이트** | `scripts/09_k1_pc_teleop.py` (`PcLink`) | • MuJoCo 136쌍 충돌 검사 + 작업상자(`sim_workspace_world`) 통과한 목표만 Jetson으로 전송<br>• `approved_safety_levels.sha256` 해시 일치 검증 (불일치 시 목표 미전송) |
| **안전 레벨** | `config/safety_levels.yaml` | • **L1**: 한 팔, `v_max=0.3 rad/s`, `a_max=1.2 rad/s²`, 시작각 `±0.30 rad`, 상자 `±10 cm`, 충돌 `20 mm` 차단<br>• **L2**: 한 팔·양팔, `v_max=0.5 rad/s`, `a_max=2.0 rad/s²`, 공식 soft ∩ 시뮬 전체(손목 `±1.57`), 실제 겹침(`0 mm`) 차단<br>• **L3/L4**: 인터락이 거부 |
| **D436 카메라** | K1 Docker `k1-realsense-d436:jazzy` | • Zenoh client(`tcp/192.168.10.80:7447`, `RMW_IMPLEMENTATION=rmw_zenoh_cpp`)<br>• **권장 토픽**: `/camera/camera/color/image_raw/compressed` (`1280×720 @ 30 fps`, JPEG, 실측 화각 `89.4°×58.3°`)<br>• 비압축 원본(`660 Mbps`)은 Wi-Fi 포화로 PC 수신 금지 |

---

## 2. 시뮬 VLA ↔ 실물 K1 간 핵심 불일치 5가지 (사전 해결 필수)

### ① 하체 `bow_rad` 제어 불가 (`k1_teleop_real` 구조적 제약)
- `k1_teleop_real`은 **상체 10관절만 제어**하고 하체 12관절 + 허리 1관절은 시작각 고정(`LowerBodyHold`, `ff == 0.0`)이며, 실기 실행 시 `ai_sapiens_sim2real`(온보드 균형)을 중지하고 **갠트리 체결(`--confirm-gantry`)** 이 필수다.
- 따라서 **1단계 실물 연동에서는 `bow_rad`를 로봇 하체에 보낼 수 없으며**, 상체 10-DOF만 연동한다.
- 직립 자립 + `bow_rad` 전신 숙임은 2단계에서 ROBOTIS 온보드 균형 제어기(`ai_sapiens_sim2real`)와 공존하는 전신 API 또는 검증된 온보드 밸런스 정책이 확보된 뒤에 분리 진행한다.

### ② 관절 이름 100% 일치 (인덱스 슬라이스 금지)
- `k1_vla_ws` `STATE_NAMES[1:]` 10개와 `k1_teleop_real/config/upper_body_joints.yaml`의 `left`/`right` 10개 관절 이름이 **문자 단위로 완전 일치**한다.
- 실물 연동 시 반드시 이름 기반 dict 매핑(`JointState.name` / `meas_q[name]`)만 사용한다.

### ③ L2 작업상자(`sim_workspace_world`) vs 현재 시뮬 `push` 배치 충돌
- `safety_levels.yaml`의 L2 손 상자(골반 기준, `sim_pelvis_z0=0.7955 m`):
  - `x ∈ [0.10, 0.42] m`, `|y| ∈ [0.08, 0.55] m`, `z_world ∈ [0.70, 1.50] m`
- 현재 시뮬 `push` 배치:
  - 블록 `x ∈ [0.40, 0.48] m` → **`x > 0.42 m` 구간은 L2 상자에서 차단됨**
  - 중앙 녹색 구역 `y ∈ [-0.06, +0.06] m` → **`|y| < 0.08 m` 구간은 양손 충돌 방지용 L2 상자에서 차단됨**
- **해결**: 1단계 실물(L2 갠트리) 과제는 **`safety_levels.yaml`을 절대 수정하지 않고**, 실물 테이블·블록·목표 구역을 L2 상자 안쪽(`x ≤ 0.38 m`, `|y| ≥ 0.10 m`)에 배치하거나, 이미 검증된 **Quest 3 L2 실물 텔레옵으로 실물 시연 30~50개를 수집**해 파인튜닝한다.

### ④ 속도 한계 차이 (`L2 0.5 rad/s` vs 시뮬 `1.0~1.5 rad/s`)
- `L1`은 `0.3 rad/s`, `L2`는 `0.5 rad/s`, `delta_cmd=0.30 rad`, `delta_fault=0.40 rad`.
- 시뮬 전용 고속 궤적 모델을 그대로 연결하면 정책이 앞서 나가 추종 오차가 벌어질 수 있으므로, 실물에서는:
  1. 짧은 재관측(`--action-steps 10~15`) + 비동기 추론 스레드 사용 (추론 `30~50 ms` 동안에도 50 Hz 송신 루프가 멈추지 않아 Jetson `UDP_FREEZE_S=0.15 s` 위반 방지),
  2. 실물 텔레옵 수집 시 L2 속도(`≤0.5 rad/s`)로 수집해 정책 출력 속도 자체를 실물 안전 한계와 일치시킨다.

### ⑤ Python 버전 분리 (`3.11` SmolVLA vs `3.12` ROS 2 Jazzy)
- `k1_vla_ws/.venv`는 **Python 3.11** (`torch 2.10+cu128`, `lerobot 0.4.4`, `mujoco 4.2.0`), Ubuntu 24.04 ROS 2 Jazzy `rclpy`는 **Python 3.12**다.
- 이미 검증된 `eval_mujoco.py --serve` (`http://127.0.0.1:8765`, 로컬 왕복 중앙값 **4.7 ms**)를 그대로 재사용하면 두 Python 환경을 억지로 합치지 않고 0% 충돌로 분리 연결할 수 있다.

---

## 3. 단계별 최소 실물 연동 아키텍처 (Ponytail 최소 구조)

### Stage 1A — 읽기 전용 드라이런 (모터 명령 0, `sim2real` 그대로 유지, 즉시 안전 검증 가능)
```
[K1 Jetson]
  D436 Docker (/camera/camera/color/image_raw/compressed, 1280x720@30fps)
  ai_sapiens  (/joint_states, 23관절)
      │  Zenoh client (tcp/192.168.10.80:7447)
      ▼
[PC — Process 1: Python 3.12 + ROS 2 Jazzy (구독 전용, 발행자 생성 금지)]
  1) JPEG 디코딩 → 640x360 RGB (1/2 다운샘플, 16:9 비율 유지)
  2) /joint_states 10관절 이름 매핑 → state=[bow=0.0, L_arm(5), R_arm(5)]
  3) HTTP POST 127.0.0.1:8765/act (기존 eval_mujoco.py --serve, Python 3.11 GPU)
  4) 예측 행동·지연(ms)·드롭률·D436 실물 스냅샷 저장 (모터 명령 발행 경로 없음)
```
- **Stage 1A 검증 통과 기준**:
  1. D436 `/compressed` 수신율 ≥ `25 Hz` (목표 `30 Hz`), JPEG 디코딩+추론 합계 `< 100 ms`
  2. 실물 D436 스냅샷을 시뮬 `preview_start.png`와 대조해 **실제 카메라 장착 틸트 각도·화각·색감 차이** 확정
  3. 10관절 이름 매핑 100% 일치 및 예측 행동 유한성·URDF 한계 내 확인

### Stage 1B — 갠트리 상체 폐루프 (`10-DOF`, `k1_teleop_real` 수정 0줄)
```
[PC — 추론 서버 (py3.11)]         [PC — 카메라 탭 (py3.12)]
 eval_mujoco.py --serve            D436 /compressed → 로컬 127.0.0.1 전달
          ▲                                     │
          └──────────┐              ┌───────────┘
                     ▼              ▼
[PC — VLA 프런트엔드 (py3.11, 09_k1_pc_teleop.py의 PcLink 그대로 재사용)]
  • Quest 3 입력 자리만 VLA 10-DOF 출력으로 교체 (50 Hz 송신, 30 Hz 비동기 추론)
  • 기존 PcLink(MuJoCo 136쌍 충돌 + L1/L2 상자 게이트 + HMAC UDP) 100% 통과
                     │  HMAC UDP 50 Hz (17011/17012)
                     ▼
[K1 Jetson — 기존 08_k1_jetson_bridge.py 그대로 (/tmp/k1_exec, L1 → L2)]
  • 6중 인터락 + 100 Hz 속도/가속/오차 캡 + E-Stop/CH7 8~12 ms Damping
  • 갠트리 체결 + E-Stop 담당자 필수
```
- **실행 순서**:
  1. 기존 `09_k1_pc_teleop.py` (Quest 3, L2) + D436 `/compressed`로 **실물 환경 시연 30~50에피소드 수집** (갠트리, L2 상자 내부 작업)
  2. 시뮬 데이터 + 실물 30~50에피소드로 SmolVLA 파인튜닝
  3. Jetson `run_jetson_dryrun.sh`로 UDP/게이트 통과 확인 → `L1` 한 팔(`0.3 rad/s`) → `L2` 한 팔(`0.5 rad/s`) → `L2` 양팔 순서로 단계 승격

### Stage 2 — 직립 자립 + `bow_rad` 전신 연동 (후속, 별도 승인 필요)
- 선행 조건: ROBOTIS `ai_sapiens_sim2real`의 공식 상체+숙임 병행 제어 인터페이스 또는 온보드 검증된 전신 균형 제어기 확보 (`k1_vla_env.py`의 `BALANCE_GAIN=10.0`·정적 중력 보상은 시뮬 전용이며 실기 직접 투입 불가).

---

## 4. 미확인 사항 (Stage 1A 드라이런 시 실측 필요)
1. **D436 물리 장착 각도·오프셋**: `k1_intel_realsense_d436.md`에 미기재. 실기 스냅샷으로 수평(`0°`) 여부와 시야 사각지대를 확인해야 함.
2. **동시 통신 부하**: D436 `/compressed`(Zenoh TCP `7447`)와 Jetson 안전 브리지(HMAC UDP `17011/17012`)를 동일 Wi-Fi에서 동시 운용할 때의 지연·지터는 실기 dry-run에서 실측 필요.
3. **실물 갠트리 테이블 높이**: 갠트리 높이(`SetGantryHeight`)와 실물 테이블 높이에 따라 L2 상자(`z_world ∈ [0.70, 1.50] m`, `x ≤ 0.42 m`) 안으로 작업 물체가 들어오는지 실측 필요.
