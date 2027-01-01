# Stage 2 설계서: 실물 K1 완전 자립 숙임 (`11-DOF`) + `0°` 수평 D436 `RGB + Depth` 2계층 아키텍처

> 작성일: 2026-12-30 | 작성: 오케스트레이터 (사용자 방향 확정 반영)
> 확정 전제:
> 1. 실물 D436 카메라는 **수평(`0°`) 고정** 운용 (수동 각도 조절 사용 안 함).
> 2. 갠트리 상체 전용(`bow=0°`, 가슴 높이 선반) 대신, **완전 자립 상태에서 고관절·하체 관절을 접어 `0.65~0.80 m` 테이블을 보고 조작**하는 전신 제어로 진행한다.

---

## 1. 왜 2계층(고수준 VLA + 저수준 자립 RL) 구조가 필수인가

| 구성요소 | 현재 상태 | 실물 완전 자립 적용 가능성 |
|---|---|---|
| **고수준 VLA (`smolvla_k1_push_v4`, 확정)** | `0°` 수평 D436 **RGB 1카메라** + 한글 명령 → **`11-DOF` (`[bow_rad, L_arm(5), R_arm(5)]`)** 30 Hz | Stage 1 실물 드라이런 통과 (`21.4 Hz`, 추론 중앙값 `15.0 ms`) |
| **시뮬 저수준 균형 (`k1_vla_env.py`)** | `CoM_x=0` 정적 자세 + 정적 중력 보상(`tau/kp`) + 발목 피드백 `BALANCE_GAIN=10.0` (시뮬 진실 `CoM_x` 사용) | **실물 직접 투입 불가** (`CoM_x` 진실값 없음, 외란·마찰·지연에 넘어짐) |
| **기존 텔레옵 브리지 (`k1_teleop_real`)** | 갠트리 체결 필수 + 하체 고정(`ff=0`) + 상체 10-DOF 전용 | **완전 자립 숙임에 사용 불가** |
| **공식 온보드 런타임 (`ai_sapiens_sim2real`)** | Jetson Orin NX 1000 Hz RT 루프, IMU + `/joint_states` + `policy.onnx` (TensorRT FP32) 실행, `bad_orientation` / `action-limit` / CH7 Damping 안전 내장 | **저수준 자립 숙임 RL 정책(`policy.onnx`)의 공식 실행 플랫폼** |

→ 따라서 Unitree G1 표준 전신 조작 논문(`HOMIE` `arXiv:2502.13013`, `LEGS` `arXiv:2606.01458`, `GR00T N1` `arXiv:2503.14734`)과 동일하게 **고수준 SmolVLA(`RGB`, 30 Hz) + 저수준 전신 자립 숙임 RL(`policy.onnx`, 50 Hz / 1000 Hz RT)** 의 2계층 구조로 실물 K1에 투입한다.

---

## 2. 실물 K1 완전 자립 2계층 아키텍처

```text
[실물 K1 — D436 Docker (수평 0° 고정)]
  /camera/camera/color/image_raw/compressed          (1280×720 JPEG → 640×360 RGB)
          │  ROS 2 Jazzy (rmw_zenoh_cpp client, tcp/192.168.10.80:7447)
          ▼
[개발 PC — 고수준 VLA smolvla_k1_push_v4 (30 Hz)]
  • 관측: RGB(camera1) + state 11-DOF (IMU bow + /joint_states 팔 10관절) + 한글 명령
  • 출력: 11-DOF 목표 명령 [bow_rad ∈ [0, 60°], L_arm(5), R_arm(5)]
          │  고수준 명령 11차원
          ▼
[저수준 전신 자립 숙임 RL — src/bow_rl.py (50 Hz)]
  • 입력: IMU 각속도·중력벡터 + 23관절 각도·속도 + [bow_cmd, arm_cmd(10)] (시뮬 진실값 미사용)
  • 관측 385 = 5프레임(frame_major, 과거→최신) × 77
    [ang_vel×0.2(3), 중력(3), bow_cmd·(bow_meas-bow_cmd)(2), arm_cmd-ready(10), q-ready(23), qd×0.05(23), 직전 행동(13)]
  • 기준점(v2) cmd_23 = K1Kinematics.command(bow_cmd, clip(arm_cmd)): URDF 힙 힌지(CoM_x=발목_x) + 정적 중력 보상 τ/kp
  • 하체+허리 13관절: cmd_23[:13] + 0.25 × clip(MLP 출력, ±5)  (MLP 385→256→128→128→13, ELU)
  • 팔 10관절: cmd_23[13:] (RL 아님, PD)
  • v1 정책은 기준점이 다르다: ready[:13]에서 hip_pitch -= bow_cmd + 팔 중력 보상. 가중치 옆 sim2real_bow.yaml의 action_base로 자동 판별
  • 산출: policy_weights.npz(numpy 추론) + policy.onnx + sim2real_bow.yaml
```

실물에서 `policy.onnx`를 `ai_sapiens_sim2real`로 돌리려면 4장 2번의 명령 인터페이스가 먼저 필요하다. 지금 구현·점검된 것은 시뮬 경로(`--low-level`)까지다.

### 2.1 학습·추출·결합 평가 명령

```bash
# CPU 점검 (두 venv)
CUDA_VISIBLE_DEVICES="" .venv/bin/python src/bow_rl.py --self-check
CUDA_VISIBLE_DEVICES="" ~/isaac/env_isaaclab/bin/python src/bow_rl.py --self-check
# 학습 (GPU, 기본 2048환경 800회) → outputs/bow_rl/<시각>/ 에 model_*.pt, policy_weights.npz, policy.onnx 저장
~/isaac/env_isaaclab/bin/python src/bow_rl.py --train --headless
# 시험 (64대, 0°→50.8°→58°→42° 양팔 밀기·10 N→0°)
~/isaac/env_isaaclab/bin/python src/bow_rl.py --play
# 고수준 + 저수준 결합 평가 (<W> = outputs/bow_rl/<시각>/policy_weights.npz)
.venv/bin/python src/eval_mujoco.py --checkpoint <pretrained_model> --task push --low-level <W> --out outputs/eval_mujoco_push_rl
~/isaac/env_isaaclab/bin/python src/eval_isaac.py --task push --low-level <W> --out outputs/eval_isaac_push_rl
#   (Isaac 평가는 별도 터미널에서 eval_mujoco.py --serve 추론 서버가 필요하다)
```

---

## 3. 단계별 실행 로드맵

| 단계 | 작업 | 산출물 / 통과 기준 | 상태 |
|---|---|---|---|
| 1 | 고수준 `smolvla_k1_push_v4` 학습·평가 | `vla_param_basis.md` 5.6 | 완료 |
| 2 | 실물 D436 읽기 전용 드라이런 (모터 명령 0) | `21.4 Hz`, 중앙값 `15.0 ms` | 통과 |
| 3 | 저수준 `bow_rl.py` 학습 (v2: 힙 힌지 기준점) | `--play` 생존율·각도 오차·발 밀림·발목 사용률 확인, `policy.onnx` 추출 | v1(800회): 생존 `90.6%`, `push_v4` 결합 `4/20`. v2: CPU 점검 완료, **GPU 재학습 전** |
| 4 | 시뮬 2계층 결합 (`--low-level`) | `BALANCE_GAIN` 없이 MuJoCo·Isaac 20회 평가 | 연동 완료, 평가 전 |
| 5 (Stage 3-A) | 실물 상체 단독 숙임 `src/real_k1_bow.py` (5장, v1 정책) | 드라이런 → 15° → 25° → 35° → 50.8° 낙상 0 | **실물 K1 통과 (2026-12-31)** |
| 6 (Stage 3-B) | 실물 D436 자율 테이블 인식 및 시야 유지 `src/desk_gaze.py` (6장) | `0.710 m` 상판 자동 인식, `52.9°` 숙임 `144.6 s` 자립 유지 | **실물 K1 통과 (2026-12-31)** |
| 7 (Stage 3-C) | 실물 D436 3D(`RGB+Depth`) 큐브·초록구역 인식 및 실시간 `SE(3)` IK 자립 밀기 `src/desk_push.py` (7장) | `17.6분` 연속 자립, 12회 스캔, 양팔 교차 밀기 `7회(왼 4·오른 3)` 완주·낙상 0 | **실물 K1 통과 (2026-12-31)** |

---

## 4. 미확인 사항
1. **저수준 RL v2 실제 성능**: 재학습 전이라 생존율·결합 성공률을 모른다. v1·v2는 기준점이 다르므로 `sim2real_bow.yaml`을 가중치와 항상 같은 폴더에 둔다 (`bow_rl.py`는 파일이 없으면 v2로 보고, `real_k1_bow.py`는 거부한다). 발목 피드백 없이는 기준 자세만으로 1~2초 안에 넘어진다(기존 정적 제어기도 동일).
2. **`ai_sapiens_sim2real` 외부 `11-DOF` 명령 인터페이스**: 기본 런타임은 `/cmd_vel`(속도 3축)만 받는다. 명령 구독을 최소 추가할지 별도 저수준 노드를 만들지 결정 필요. 23관절 기준점(`K1Kinematics.command`, URDF 순기구학)은 ONNX 밖 계산이므로 실기 쪽에도 구현해야 한다 (개발 PC numpy 1회 약 `1.4 ms`).
3. **팔 명령 무작위화의 자기 충돌**: 작업 범위에서 무작위 팔 목표를 뽑으면 약 `6%`(MuJoCo 1000표본)가 자기 충돌이다. 정책이 못 막는 종료가 학습에 섞인다.

---

## 5. Stage 3-A: 실물 상체 단독 자립 숙임 (`src/real_k1_bow.py`)

Jetson `ai_sapiens` 컨테이너 안에서 100 Hz 안전 루프와 50 Hz RL을 함께 돌린다. PC·Wi-Fi는 제어 루프에 들어가지 않는다. 기본값은 명령을 발행하지 않는 드라이런이다.

> **시작과 종료 때는 반드시 슬링/손으로 지지한다.** 정지 `ReadyPose`만으로는 자립하지 못한다. 발목 강성 `2 × 40 = 80 N·m/rad`가 넘어지려는 중력(`mgh`, 약 `200 N·m/rad`)보다 작고, MuJoCo에서도 `0.9 s`에 넘어졌다. `sim2real`을 멈춘 뒤 `HANDOVER`가 끝날 때까지, 그리고 종료(Damping) 또는 `sim2real` 재기동 전부터 지지해야 한다.

### 5.1 순서

```bash
# 1) PC: 번들 생성 (이미 만들어 둔 파일: outputs/real_k1_bow_exec.tar.gz)
.venv/bin/python src/real_k1_bow.py --pack outputs/real_k1_bow_exec.tar.gz
# 2) Jetson 호스트로 복사한 뒤 컨테이너에 풀기 → /tmp/k1_bow_exec
docker cp /tmp/k1_bow_exec.tar.gz ai_sapiens:/tmp/ && docker exec ai_sapiens tar -xzf /tmp/k1_bow_exec.tar.gz -C /tmp
# 3) 컨테이너 안: 드라이런 (sim2real이 켜져 있어도 된다)
cd /tmp/k1_bow_exec && python3 real_k1_bow.py
# 4) 로봇을 지지한 상태에서 SC(CH7)=1500, sim2real 중지 (Jetson 호스트)
docker exec ai_sapiens /command/s6-svc -d /run/service/ai_sapiens_sim2real
# 5) 컨테이너 안: 실기 (무장은 10분, 1회용. 거부돼도 다시 무장해야 한다)
python3 real_k1_bow.py --arm-interlock
K1_BOW_REAL_ARM=I_CONFIRM_SLING_AND_ESTOP_READY python3 real_k1_bow.py --mode real --confirm-sling-estop --bow-deg 20
```

첫 실행은 기본 `20°`로 하고, 통과하면 `--bow-deg 50.8`(push_v4 관측각)로 올린다. SSH가 끊기면 터미널 종료 신호로 Damping될 수 있으므로 Jetson 호스트의 `tmux` 안에서 실행한다.

### 5.2 동작 단계

| 단계 | 내용 |
|---|---|
| `HANDOVER` | 측정각에서 `0.2 s` 만에 RL 목표로 넘기고 `2.0 s`까지 직립 안정화. `2.0 s` 정적 보간은 낙상 위험이 있어 쓰지 않는다 |
| `BOW_DOWN` → `HOLD_BOW` → `BOW_UP` | `0.25 rad/s`로 숙임, `3 s` 유지, `0.20 rad/s`로 복귀 후 `1.0 s` 안정화 |
| `HOLD_STAND` | `bow_cmd=0`으로 **RL 균형을 종료 때까지 계속 유지** (정지 `ReadyPose`로 바꾸지 않는다) |

`HOLD_STAND`에서 `sim2real`이 다시 켜지면 발행을 멈추고 끝낸다. `sim2real`은 Damping에서 시작하므로 슬링 지지 또는 Velocity 모드 전환이 필요하다. Ctrl+C 등 다른 종료는 모두 Damping 10회로 끝난다.

### 5.3 안전 인터락

- **발행자 생성 전**: 확인 플래그·환경변수·무장 파일, 명령 발행자 `0`(3회), 관절 이름 4자 일치, 센서 `0.1 s` 이내, RC 정상 + CH7=`1500±50`, 직립 자세(bow `15°`, 측면 `0.20`, 관절차 `0.35 rad` 이내).
- **매 틱 출력**: 소프트 한계 `0.9`, URDF 속도 한계, 발목 pitch 예상 토크 ≤ 항복의 `80%`, `ff=0`·게인 고정.
- **즉시 Damping**: E-Stop·CH7=`1000±50`·RC 무효, RC 두절 `0.3 s`, RC 링크 불량 `0.5 s`, 관절·IMU 두절 `0.2 s`, 루프 정지 `200 ms`(`30 ms` 초과는 비차단 경고, 공식 `control_loop.cpp` 방식), 전체 기울기 `max(명령+20°, 25°)`(최대 `72°`), 측면 `18°`, 이중 발행자.

### 5.4 점검 결과와 남은 확인

- MuJoCo 전 주기 + 균형 유지 `10 s`: `35°`와 `50.8°` 모두 낙상 0, 유지 구간 최대 오차 `1.44°` / `1.88°`.
- 실물 미확인: Jetson에서의 루프 지연, IMU 토픽 수신과 축 방향, 실물 발목·바닥 마찰에서의 자립. 드라이런에서 로봇을 앞으로 기울여 `bow실측`이 양수로 커지는지 먼저 확인한다.

---

## 6. Stage 3-B: 온보드 D436 자율 테이블 인식 및 상판 시야 유지 숙임 (`src/desk_gaze.py`, `--auto-desk`)

각도를 입력하지 않아도 `0°` 수평 D436 **깊이**로 전방 테이블을 찾아 상판이 보이는 숙임각을 정하고, **숙인 채 RL 균형을 유지**한다. `--auto-desk`를 주지 않으면 5장의 수동 숙임과 같다(수동 각도 상한은 `52°` → `58°`).

```bash
python3 real_k1_bow.py --auto-desk                       # 드라이런 (명령 발행 0)
python3 real_k1_bow.py --arm-interlock && K1_BOW_REAL_ARM=I_CONFIRM_SLING_AND_ESTOP_READY \
  python3 real_k1_bow.py --mode real --confirm-sling-estop --auto-desk   # --max-bow-deg 0~58 (기본 58)
```

### 6.1 구성: 제어 프로세스와 카메라 프로세스 분리

```text
real_k1_bow.py  (100 Hz 제어, 50 Hz RL)            desk_gaze.py --ros-worker  (별도 OS 프로세스)
  구독: joint_states, IMU, RC (3개만)                  구독: depth, depth/camera_info, color/compressed
  DeskTracker: 상태·목표각, desk_state.json            DeskEyes: 해석·검출, PNG·JPEG 저장
      │── stdin  {q, grav, x_edge, epoch, save}  (≤20 Hz) ──▶│
      │◀─ stdout {seq, epoch, intr, det, saved}  (≈10 Hz) ───│
          줄 단위 JSON(<400 바이트 < PIPE_BUF), 양방향 비차단. 차면 버리고 다음 틱에 다시 보낸다
```

**분리한 이유(실물 Jetson 8 s 읽기 전용 드라이런, 2026-12-31)**: 같은 프로세스에서 30 Hz `Image`(814 KB) + `CompressedImage`를 구독하면 역직렬화가 GIL을 잡아 `255틱(31.9 Hz), 루프최대 167.1 ms`였다. 카메라를 구독하지 않으면 `727틱(~91 Hz), 루프최대 41.6 ms`다. 깊이 수신 자체는 `247회(30.9 Hz)`로 정상이었다. **분리 뒤의 Jetson 수치는 아직 재지 않았다.**

- 카메라 프로세스는 `--auto-desk`일 때만 띄운다. 발행자 생성을 차단한 읽기 전용 노드 `k1_desk_gaze`, BEST_EFFORT depth 1. 프레임은 모두 세고 검출은 `0.08 s`마다 한다(저장 요청 대기 중이면 즉시).
- 인터락 `[7]`: 새 `seq`를 받은 제어 프로세스 시각이 `0.5 s` 이내여야 한다. 카메라 프로세스가 죽으면 깊이 두절과 같이 목표를 동결한다.
- `epoch`: `auto` 재탐색 때 올린다. 이전 `x_edge`로 검출한 늦은 회신이 앞끝 래치를 되살리지 않게 버린다.
- 종료: stdin 닫기 → SIGTERM → `1.5 s` → SIGKILL. 부모가 강제 종료돼도 stdin EOF로 끝난다. 별도 세션이라 터미널 신호는 제어 프로세스만 받는다.
- `--mock-worker`: ROS 없이 합성 깊이를 같은 프로토콜로 처리한다(`desk_gaze.py --self-check`가 띄운다).
- `desk_gaze.py`의 top-level import는 표준 라이브러리 + NumPy뿐이다(`rclpy`, `Kin`은 워커 함수 안에서 import).
- 번들: `real_k1_bow.py`, `desk_gaze.py`, `desk_push.py`, `k1_bow_supervisor.py`(9장), `policy_weights.npz`, `sim2real_bow.yaml`. 스캔 요청·회신은 7.1.

### 6.2 검출과 조준

1. `848×480`을 8화소 간격 격자로 읽어 `0.20~1.50 m` 점을 바닥 좌표계(원점 = 양발 발목 중앙 접지면, +x = 양발 전방. 7.3)로 옮긴다. 자기 팔·손 6점 반경 `0.16 m`는 뺀다.
2. 법선 z ≥ `0.90`, x `0.25~1.15`, |y| ≤ `0.40`, z `0.45~1.05 m`인 점의 최빈 높이를 상판으로 본다(인라이어 30점, 전후 5 cm·좌우 10 cm 이상).
3. 앞끝: 인라이어가 격자 하단 2행에 닿으면(잘림) 마지막으로 확인한 앞끝 `x_edge`(처음 `0.36 m`)를 유지하고, `x_edge - 0.03 m`보다 가깝게 보일 때만 `min(x_near, 0.36)`으로 당긴다. 잘리지 않으면 `x_near`를 쓴다.
4. 조준점 = 앞끝 + `0.12 m`(상판 중간을 넘지 않고 최소 `0.48 m`). 조준점이 광축 아래 `18°`에 오는 숙임각(`0~58°`)이 목표다.
5. 목표 갱신: |검출 목표 − 현재 목표| > `0.8°`일 때만 `0.8×현재 + 0.2×검출`.

3·5번은 2026-12-31 조정자 확정 변경이다. 처음 식(`x_near - 0.06`, 평활 후보에 불감대 적용)은 목표가 약 20° 모자란 채 멈춰 상판이 화면 밖(108~118%)이었다.

### 6.3 상태

| 상태 | 동작 |
|---|---|
| `HANDOVER` | 5장과 같음 (2 s 직립) |
| `DESK_SEARCH` | `0.25 rad/s`로 최대각까지 숙이며 탐색. 연속 3프레임(높이 차 5 cm 이내)이면 `HOLD_DESK`. 최대각에서 `1.5 s` 미감지면 `BOW_UP` |
| `HOLD_DESK` | 숙인 채 유지·추종. 깊이는 오는데 `2.0 s` 동안 상판이 없으면 `BOW_UP`. **깊이 자체가 끊기면 마지막 목표를 동결**하고 경고 |
| `BOW_UP` → `HOLD_STAND` | `0.20 rad/s` 직립 복귀 후 RL 균형 유지 |

`HOLD_STAND`·`HOLD_DESK` 입력(실기, tty): `0`/`stand` 직립, `auto` 재탐색, `0~58` 해당 각도로 수동 숙임(3 s 뒤 직립).

`--log-dir`(기본 `/tmp/k1_bow_exec/logs`): 첫 수렴 때 `desk_locked_<시각>.png`(초록 = 상판)와 `.jpg`, `HOLD_DESK` 동안 2 s마다 `desk_state.json`(`phase, z_desk_m, x_near_m, x_aim_m, bow_cmd_deg, bow_meas_deg, intr_source`). 드라이런은 `desk_dryrun_depth.png`·`desk_dryrun_rgb.jpg`를 남긴다. 드라이런은 로봇이 움직이지 않으므로 직립에서 안 보이는 책상(예: 앞끝 0.36 m, 높이 0.73 m)은 "미감지"가 정상이다. 손으로 지지해 기울여 확인한다.

### 6.4 점검 결과 (CPU, MuJoCo + v1 RL + 합성 깊이)

`python3 src/desk_gaze.py --self-check`(검출 + 실제 자식 프로세스 파이프), `.venv/bin/python src/real_k1_bow.py --self-check`(9항목). 화면 위치는 앞끝 + 12 cm 작업점의 세로 비율(0% 위, 100% 아래).

| 책상 (앞끝~뒤끝, 높이) | 숙임 | 상판 / 물체(+10 cm) |
|---|---|---|
| 0.36~0.96 m, 0.65 m | 53.2° | 82% / 72% |
| 0.36~0.96 m, 0.73 m | 48.5° | 82% / 67% |
| 0.36~0.96 m, 0.85 m | 37.9° | 81% / 60% |
| 0.58~1.10 m, 0.73 m | 25.7° | 82% / 70% |

낙상 0, 책상 제거 `2.1 s` 뒤 직립 복귀, 책상 없음 `58°` 탐색 후 복귀. 깊이에 ±5 mm 잡음을 넣어도 위 4장면의 목표각 떨림은 `0.000°`. 합격 기준의 높이별 숙임각 차이는 `4.5°` 이상(0.65↔0.73 m의 기하 차이가 약 4.7°).

### 6.5 알려진 한계

- **앞끝 래치의 경로 의존**: 숙인 뒤 앞끝이 화면 아래로 사라지면 더 가까워진 것을 알 수 없다. 0.73 m 책상이 `0.58 → 0.36 m`로 다가오면 `25.6°`에 남아 새 앞끝 작업점이 화면 밖(117%)이고, `0.65 → 0.85 m`로 높아지면 `28.5°`(정지 `38.0°`), 96%가 된다. `auto` 입력(래치 초기화)으로 다시 잡는다. 반대 방향(낮아짐·멀어짐)은 화면 안이었다.
- **파이프 점검**: 첫 `seq`, `HOLD_DESK` 수렴과 `desk_locked_*` 저장, `dryrun` 저장, 자식을 멈춰 파이프를 채워도 부모가 막히지 않음, 멈춘 자식도 `close()`로 종료. 부모 틱당 파이프 처리는 99백분위 `< 0.5 ms`로 판정한다(개발 PC 약 `0.1 ms`; 드물게 OS 선점으로 최대 `2~3 ms`).
- **장애물 회피 없음**: 책상과의 충돌을 검사하지 않는다. 합성 책상은 센서에만 있다. 자세 기하로 잰 상판-로봇 최소 간격은 앞끝 `0.36 m`, 높이 `0.85 m` 이하에서 `58°` 탐색 중에도 `8 cm` 이상이었다. 더 높거나 가까운 물체는 확인하지 않았다.
- **실물 미확인**: 실제 D436 깊이 품질(무늬 없는·반사 상판), 프로세스 분리 뒤 Jetson의 루프 지연과 CPU 점유, 카메라 프로세스 기동 시간(드라이런은 2 s만 더 기다린다). 먼저 `--auto-desk` 드라이런의 틱 수(8 s에 약 700 이상), `루프최대`, 저장 영상을 확인한다.

## 7. Stage 3-C: 온보드 D436 3D 큐브·초록구역 인식 및 실시간 IK 자립 밀기 (`src/desk_push.py`)

`HOLD_DESK`에서 `RGB + Depth`로 빨강·파랑 큐브와 중앙 초록 구역의 3D 좌표를 얻고, 50 Hz 균형 RL을 유지한 채 지정한 색 큐브를 초록 구역으로 민 뒤 팔을 `ready`로 되돌린다.

```bash
python3 real_k1_bow.py --auto-desk --scan-desk           # 드라이런: 끝날 때 3D 좌표·사거리 판정 출력 (명령 발행 0)
python3 real_k1_bow.py --arm-interlock && K1_BOW_REAL_ARM=I_CONFIRM_SLING_AND_ESTOP_READY \
  python3 real_k1_bow.py --mode real --confirm-sling-estop --auto-desk --push red
```

`--push`·`--scan-desk`는 `--auto-desk`와 함께만 쓴다. 실기에서는 `|bow − bow_cmd| ≤ 2°`로 수렴한 지 `1.0 s` 뒤 1회 실행한다. `HOLD_DESK` 터미널 입력: `scan`, `push red|blue`(또는 `red`·`blue`), `0`/`stand`, `auto`. 밀기 중에는 `0`/`stand`만 받고, 위로 든 뒤 `lift5 → ready`(들기 중이면 왔던 경로로 `ready`)를 거쳐 직립한다.

### 7.1 스캔 (카메라 프로세스)

- 비압축 컬러 `/camera/camera/color/image_raw`(2.76 MB, 30 Hz)는 상시 구독하지 않는다. 부모가 `"scan"`을 보낼 때만 구독하고 1프레임을 받으면 바로 해제한다. `3 s` 안에 오지 않으면 사유를 회신한다.
- 상판 높이는 6장의 `detect_desk`, 색 분할은 `320×180` HSV. 초록은 광선-상판 평면 교차의 중앙값, 큐브는 상판 위 `1.5~14 cm` 돌출 깊이점(8점 이상, 전면 보정 `+1.2 cm`), 부족하면 큐브 반높이 평면 교차.
- 거부: 상판·큐브·초록 미검출, `x ∉ [0.33, 0.57] m` 또는 `|y| > 0.28 m`, 경로 `5.5 cm` 안의 다른 색 큐브. 이미 구역 안(`5 cm`)이면 "완료". 거부하면 팔을 움직이지 않는다.
- `--log-dir/push_scan_<시각>.png`: `320×180` 영상에 검출 중심 십자선.

### 7.2 밀기 동작

`PUSH_LIFT`(관절 보간) → `PUSH_MOVE`(6개 직교 웨이포인트, 매 50 Hz 스텝에 실측 `q`·IMU 위에서 5관절 감쇠 최소제곱 5회) → `PUSH_RETURN`. 밀기 중에는 숙임 목표를 잠근다. 고무손 최하단이 상판 `+1.2 cm` 아래면 목표 z를 올려 다시 푼다.

작업 지시의 처음 값에서 바꾼 것(2026-12-31 조정자 승인)과 이유:

| 항목 | 값 | 이유 |
|---|---|---|
| `Z_PUSH_ABOVE` | `0.042 → 0.025 m` | 5자유도 팔은 손목 pitch가 없어 "손 수평 4° 상향 + 접촉점 +4.2 cm"를 동시에 만족하지 못한다. 접촉점이 2.9 cm 떠서 6 cm 큐브 윗면을 스쳤다 |
| `W_ROT` pitch | `0.35 → 0.15` | 위와 같음 (roll 0.35, yaw 0.03 유지) |
| 속도 상한 `0.45 rad/s` (아래 L3 고속화로 대체) | 걸리면 관절 방향을 지키고 경로 시계를 늦춤 | 관절별로 자르면 손 경로가 틀어져 탁자 옆 모서리를 쳤다. 웨이포인트 시간 합 `6.3 s`는 실제 약 `15.5 s`가 되고, 밀기 전체는 `23~25 s` |

작업 지시에 없어 구현에서 정한 것: 감쇠 `λ = 0.3`(`0.1` 이하는 해가 튀어 탁자 충돌), 자세 항 목표 `lift5`, 웨이포인트 선형 보간.

#### L3 표준 고속화와 Jetson 경량화 (2026-12-31, 사용자 승인)

실물 1회 밀기가 `51.2 s`였다(`PUSH_MOVE` 중 Jetson IK 지연 `+24 ms`, 전 구간 `0.45 rad/s`).

| 구간 | 속도 상한 | 시간 [s] |
|---|---|---|
| `PUSH_LIFT` | `ARM_RATE_AIR = 1.50 rad/s` (`safety_levels.yaml` L3) | 관절 이동량 / 상한 |
| `WP0` hover, `WP1` 접근 상공 | `1.50` | `0.46`, `0.34` |
| `WP2` 하강, `WP3` 수평 밀기 | `ARM_RATE_PUSH = 0.65 rad/s` | `0.64`, `1.30` |
| `WP4` 상승, `WP5` hover | `1.50` | `0.34`, `0.38` |
| `PUSH_RETURN` `lift5`, `ready` | `1.50` | `0.53`, `1.05` |

- 탁자 근접 구간을 `0.65`로 묶은 이유: 팔 PD 시정수 `kd/kp = 0.25 s`의 추종 지연 때문에 `0.85` 이상에서 탁자를 스쳤다(조정자 검증).
- 중단 회수 경로(위로 `0.34 s` → `lift5` `0.53 s` → `ready` `1.05 s`)도 `1.50`.
- IK 반복 `8 → 5`(직전 해에서 이어 풀기). FK는 양발 발목·어깨 부모의 조상 관절만 계산(전체 링크·CoM 합 생략), 회전은 3×3 원소식, 최소제곱은 정규방정식을 직접 구성. `ik_step_5dof` 시그니처는 그대로다.
- RL↔IK 틱 교차: `PushSession.tick`은 `machine.ctrl.since < 0.02 s`인 틱(직후 `machine.step()`이 RL 추론을 하지 않는 틱)에만 IK를 부른다. 둘 다 50 Hz이며 같은 10 ms 틱에 겹치지 않는다.

### 7.3 바닥 좌표계 방위

`+x`를 골반 yaw 0이 아니라 **양발 전방**으로 정한다(`desk_gaze.ground_frames`, 6장 검출에도 적용). IMU 중력만으로 만든 `Rx(roll)·Ry(pitch)`는 숙인 채 roll이 변하면 좌표계가 약 `roll·tan(bow)` 돌아, 스캔 뒤 몸이 기울면 목표점이 따라 움직였다(MuJoCo에서 좌우 오차 `1.5~2 cm` → 수정 뒤 `1 cm` 이내).

### 7.4 점검 결과 (CPU, MuJoCo + v1 RL + 합성 RGB·깊이)

- `desk_push.py --self-check`: 3D 복원 오차 `1.1 cm`(`rgb8`, 패딩 있는 `bgr8`, 깊이 구멍), 거부·완료 사유, 경량 FK와 전체 FK 일치(`1e-12`), IK 5회 해와 전체 FK 8회 해의 차 `0.0052 rad`, IK 1스텝 `< 1.0 ms`.
- `real_k1_bow.py --self-check` 점검 9: `0.66·0.71·0.78 m` × 빨강·파랑 × 왼팔·오른팔 `6/6`(낙상·탁자 충돌·자기 충돌·타색 접촉 0, 팔 `ready` 복귀), 들기 중·수평 밀기 중 `stand` 중단 2건.
- (고속화 전 값) 점검 밖 48배치(6조합 × 8시드): `47/48`. 값을 고를 때 쓴 시드 `24/24`, 쓰지 않은 시드 `23/24`(x `0.40 m` 큐브 미도달 1건). 탁자 충돌·낙상 0. 처음 값으로는 `24`배치 중 `15`.
- L3 고속화 뒤 24배치(6조합 × 4시드, 2026-12-31): `24/24`, 낙상·탁자 충돌·타색 접촉 0, 밀기 소요 평균 `8.41 s`(`7.94~8.94 s`). RL 추론과 IK가 같은 틱에 든 경우 0(1회 밀기 확인).
- IK 계산(개발 PC, 같은 입력 1스텝 중앙값): 고속화 전 `0.86 ms` → `0.34 ms`. Jetson 지연은 아직 재지 않았다.

### 7.5 알려진 한계

- **화면 하단 잘림**: 숙임 `53°` 부근에서는 `x < 0.41 m`가 화면 아래로 잘린다. 보이는 쪽만의 중앙값이라 초록 중심이 `+2.5 cm`, 가까운 큐브가 최대 `+3.7 cm` 뒤로 인식된다. 사거리 하한 `0.33 m` 근처 큐브는 검출되거나 밀린다고 기대하지 않는다.
- **색 조건**: 점검 영상은 단색 합성이다. 실물 세팅 사진에서 초록 시트지 `H 97° S 0.57 V 0.73`, 파란 큐브 `H 214° S 0.98 V 0.78`, 빨간 큐브 `H 352° S 0.76 V 0.84`가 대역 안임은 조정자가 확인했다. 조명 변화·반사는 실기에서 `scan`으로 확인한다.
- **컬러-깊이 시차**: 깊이를 컬러에 정렬(`align_depth`)하지 않고 화소 비율로 대응시킨다. 두 센서의 위치 차이(`extrinsics/depth_to_color`)는 보정하지 않았다. 첫 실물 `scan`에서 자로 잰 좌표와 비교해야 한다.
- **장애물 검사 범위**: 손 최저점과 상판 높이만 본다. 탁자 옆 모서리, 팔뚝, 큐브 외 물체는 검사하지 않는다.
- **실물 미확인 → 실물 검증 완료 (7.6 참조)**: 아래 7.6절에서 Jetson 실기 루프 지연(`최대 88.3 ms`), 비압축 컬러 1프레임 스캔(12회), 양팔 자립 밀기 7회 완주를 확인했다.

### 7.6 실물 K1 온보드 검증 결과 (2026-12-31, `outputs/real_desk_push`)

아래는 L3 고속화 **전**(`0.45 rad/s`, IK 8회) 결과다. 고속화 값은 실물에서 아직 확인하지 않았다.

- **실기 로그**: `bow_real_20261231_085434_7b71.jsonl` (`35,002`행 50 Hz 기록 / 100 Hz 제어 약 `70,000`틱, 연속 운용 `1,053.3 s = 17.6분`).
- **자율 테이블 인식 및 숙임 유지**: 온보드 `0°` 수평 D436 깊이로 흰색 책상 상판 `z_desk = 0.7103 m` 자동 검출 → `49.3°~50.7°` 자립 숙임 약 `16.8분` 연속 유지 후 `0` 명령으로 `0.26°` 직립 복귀(`HOLD_STAND`), 조종기 `SC(CH7)=1000` 정상 Damping 종료 (낙상·비상 정지 `0`건).
- **온보드 3D(`RGB+Depth`) 스캔 (12회)**: 빨간/파란 큐브 좌·우 교차 배치 12회 스캔 모두 중앙 초록 목표 구역(`green`), 빨간 큐브(`red`), 파란 큐브(`blue`) 중심 십자선 정확히 검출 (`push_scan_20261231_085552.png` ~ `090828.png`, 배경 오검출 `0`건).
- **실시간 `SE(3)` IK 양팔 자립 밀기 (7회 완주)**: 왼팔 `4`회 + 오른팔 `3`회 = 총 `7`회 `PUSH_LIFT → PUSH_MOVE → PUSH_RETURN → HOLD_DESK` 전 주기 완주. 한 팔 밀기 중 최대 측면 기울기 `|side| = 0.0543` (`3.1°`, 한계 `18°`), Jetson 100 Hz 제어 루프 최대 간격 `88.34 ms` (`< 200 ms`).

## 8. Stage 3-D: 제어 PC 100% 오프라인 한국어 음성 명령 (`k1_voice_cmd.py`)

제어 PC 마이크의 한국어 명령을 로컬 캐시의 `openai/whisper-small`(CPU, API 키·인터넷 불필요)로 받아써 `/k1_bow/voice_cmd`(`std_msgs/String`, RELIABLE, depth 10)로 발행한다. K1의 `real_k1_bow.py`가 구독해 터미널 입력과 **같은 함수**(`apply_input`)로 실행한다. 추가 설치 패키지는 없다.

### 8.1 실행

```bash
.venv/bin/python src/k1_voice_cmd.py --dry-run                    # 마이크·인식·파싱만
.venv/bin/python src/k1_voice_cmd.py --robot-ip 192.168.10.80     # 실물 K1 (Zenoh 라우터 7447)
.venv/bin/python src/k1_voice_cmd.py --local-ros                  # 이 PC의 ROS 2 도메인
.venv/bin/python src/k1_voice_cmd.py --wav 명령.wav               # 16 kHz PCM WAV 1회 (발행하려면 --local-ros/--robot-ip 추가)
CUDA_VISIBLE_DEVICES="" .venv/bin/python src/k1_voice_cmd.py --self-check
```

PC 마이크가 음소거면 시작 때 경고가 나온다: `wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0`. Jetson 쪽은 새 번들(`outputs/real_k1_bow_exec.tar.gz`, 6파일)을 다시 풀어야 음성을 구독한다.

흐름: `pw-record`(없으면 `arecord`) → 에너지 VAD(소음 0.6 s 측정, 임계 `max(중앙값×2.8, 0.015)`, 0.45 s 무음이면 끝, 0.25~3.2 s) → Whisper → 키워드 파서 → 쿨다운 → 자식 프로세스(`/usr/bin/python3` + ROS 2 Jazzy, stdin 한 줄 = 메시지 1개).

### 8.2 명령어와 안전 규칙

| 발화에 포함된 말 (위에서부터 우선) | 명령 |
|---|---|
| 일어나·이러나·직립·그만·멈춰·스톱·중지·정지 | `stand` (색이 같이 있어도) |
| 파랑 계열과 빨강 계열이 함께 | 무시 (모호함) |
| 파란·파랑·블루·퍼런 | `push blue` |
| 빨간·빨강·레드·붉은 | `push red` |
| 스캔·확인·검색·봐봐 | `scan` |

- 같은 `push`·`scan`은 `3 s` 안에 다시 보내지 않는다. `stand`는 항상 보낸다.
- 로봇은 수신 `1.5 s`가 지난 명령을 버리고, `HOLD_STAND`·`HOLD_DESK`에서만 실행한다. **`HANDOVER`·`DESK_SEARCH`·`BOW_DOWN`·`BOW_UP`(과 `HOLD_BOW`) 중에는 `stand`를 포함해 모두 버린다.** 말로는 이동 중 정지가 안 되므로 비상 정지는 조종기 `SC(CH7)=1000`·E-Stop이다.
- 드라이런은 `[드라이런][음성 수신]` 로그만 남기고 명령을 발행하지 않는다.
- 밀기 중에는 `stand`(`0`)만 받아 팔을 회수한 뒤 직립한다.

`이러나`는 실음성 시험에서 `일어나`가 그렇게 받아쓰인 사례를 반영해 추가했다(파서 점검 20건).

**자동 3D 스캔(9장과 함께 반영)**: 실기 `--auto-desk`는 `HOLD_DESK`에 수렴한 지 `1.0 s` 뒤 `scan` 입력 없이 팔을 움직이지 않는 3D 스캔을 1회 실행하고 `push_scan_*.png`를 저장한다. `auto`(재탐색) 뒤에도 다시 1회 실행한다. `--push red|blue`를 주면 지금처럼 바로 그 색을 민다. 스캔 중에 온 `push` 음성은 `이미 스캔·밀기 중`으로 거부되므로 스캔 출력을 본 뒤 말한다.

### 8.3 점검 결과 (2027-01-01, CPU, 실물 접속 없음)

- `k1_voice_cmd.py --self-check`: 파서 19건, 합성 VAD·쿨다운, Whisper 오프라인 로드·CPU 추론 `430~521 ms`, 격리 ROS 2(도메인 77) 4건 송수신, MuJoCo + v1 RL 음성 폐루프(HANDOVER 중 무시, `push blue` → 파란 큐브 초록 구역 안착, 밀기 중 `stand` → 팔 회수 후 직립, 드라이런 발행 0).
- `real_k1_bow.py --self-check`: `.venv` 점검 1~9 통과, Isaac venv 통과(5·7·9 생략).

### 8.4 알려진 한계

- **실제 음성 인식률 미확인**: 개발 PC 마이크가 음소거 상태였고 한국어 음성 파일·TTS가 없어, 사람 목소리로는 한 번도 시험하지 않았다. 실기 전에 `--dry-run`으로 네 단어를 반복해 확인한다.
- **비음성 소음 환각 보완 완료**: 초기 `prompt_ids` 적용 시 박수·충격음·신호음에서 `스캔`·`일어나` 되풀이 환각이 발생했으나, 디코더 `prompt_ids`를 제거하고 `temperature=0.0, no_speech_threshold=0.6, logprob_threshold=-1.0`을 적용해 비음성 8종(백색잡음·정현파·60Hz 험·박수·노크·처프) 오인식을 **`3/8 → 0/8`** 로 차단했다. 소음이 큰 환경에서는 필요 시 `--threshold`를 올린다.
- **부정문·일상 대화 구분 없음**: 키워드 포함만 본다. "파란색 밀지 마"는 `push blue`다. 멈추려면 "멈춰"·"정지"를 말한다. 주변 대화에 색 이름이 나와도 명령이 된다.
- **실물 미확인**: PC → K1 Zenoh 발행과 Jetson 컨테이너의 `std_msgs` 구독은 실물에서 확인하지 않았다.

## 9. Stage 3-E: 조종기 트리거 온보드 감독 모듈 (`k1_bow_supervisor.py`)

제어 PC 터미널 없이 조종기(RadioMaster Pocket)만으로 `sim2real` ↔ `real_k1_bow`를 주고받는다. Jetson `ai_sapiens` 컨테이너에서 상시 실행하며, `STANDBY`에서는 명령 발행자가 `0`이고 `Kin`·`Controller`·`RosIO`(+`/ai_sapiens/mode_status`)·카메라 프로세스를 예열해 둔다.

### 9.1 실행 (컨테이너 안, `/tmp/k1_bow_exec`, ROS 환경 source 뒤)

```bash
python3 k1_bow_supervisor.py     # 드라이런(기본): s6-svc 호출 0, 명령 발행 0. 스위치·진입 조건만 확인
K1_BOW_REAL_ARM=I_CONFIRM_SLING_AND_ESTOP_READY python3 k1_bow_supervisor.py --mode real --confirm-sling-estop
```

선택: `--trigger-ch 6 --trigger-us 1500 --trigger-tol 50`(예: `--trigger-ch 8 --trigger-us 2000`), `--allow-ready`, `--max-bow-deg`, `--weights`, `--log-dir`. `--trigger-ch`에 CH1·3·4·7은 거부한다. `radiomaster_pocket.yaml`에서 `CH8=2000`은 `sim2real`의 API 모드 조건이기도 하므로, CH8을 트리거로 쓰면 중지 전의 `sim2real`도 API 모드로 바뀐다.

`--mode real`은 `sim2real`을 컨테이너 안에서 `s6-svc`로 직접 멈추므로 5.1의 수동 `s6-svc -d`와 `--arm-interlock`이 필요 없다(감독 모듈이 인계마다 무장한다).

### 9.2 조작 순서

| 조작 (CH7 = SC) | 동작 |
|---|---|
| `CH7=2000` Velocity 직립, 트리거 OFF → ON | 진입 검사 → `sim2real` 중지 → 인계 → 테이블 탐색·숙임 → 자동 3D 스캔 |
| 음성 `파란색`·`빨간색` (8장) | `HOLD_DESK`에서 밀기 |
| 트리거 ON → OFF, 또는 음성 `일어나` | 팔 회수 후 `0° HOLD_STAND` (RL 균형 유지) |
| `HOLD_STAND`에서 트리거 OFF → ON | 테이블 재탐색 + 자동 3D 스캔 |
| `CH7=1000` (Damping) | Damping 발행 → 발행자 해제 → `sim2real` 재기동(Damping에서 시작) → `STANDBY` |

- 트리거는 `0.2 s` 디바운스. 시작할 때 이미 ON이면 한 번 OFF로 내려야 하고, 거부·종료 뒤에도 OFF → ON을 다시 해야 한다.
- `HANDOVER` 첫 `0.2 s` 블렌드 중의 OFF는 블렌드가 끝난 뒤 처리한다. `HOLD_STAND`가 아닌 단계에서 다시 ON 한 것은 무시한다.

### 9.3 진입 조건 (`s6-svc -d` 전에 모두 통과)

`mode_status`가 `0.5 s` 이내이고 `active_mode=Velocity`(`--allow-ready`면 `ReadyPose`도) / `joint_states`·IMU·RC `0.1 s`, D436 깊이 `0.5 s` 이내 / RC 정상, `CH7=2000±50`(`--allow-ready`면 `1500±50`도, `1000`은 거부) / 스틱 `CH1·3·4 = 1500±80` / `|bow| ≤ 15°`, 측면 `≤ 0.20`, `|qd| ≤ 1.5 rad/s`, `|q − ready| ≤ 0.55 rad`.

중지한 뒤에 실패하면 로봇에 제어기가 없으므로, 작업 지시에 더해 컨트롤러 `joints` 파라미터 조회 성공과 명령 발행자 `≤ 1`(sim2real뿐)도 미리 본다.

`real_k1_bow.py --from-velocity`: 명령 발행자 0을 `10 ms` 간격 3회(`30 ms`, 최대 `0.5 s`)만 확인하고 관절 허용을 `0.55 rad`로 넓힌다. 플래그가 없으면 5장의 인터락과 같다.

### 9.4 종료와 복구

- `sim2real`은 **`CH7=1000`을 확인했을 때만** 자동으로 다시 켠다. 기울기·센서 두절 등 다른 이유로 래치되면 Damping을 계속 내보내다가 `CH7=1000`이 되면 복구한다.
- 인계 거부(예: 발행자가 남음)면 `sim2real`은 중지된 채다. 로봇을 지지하고 `CH7=1000`으로 내린다.
- 감독 모듈을 `sim2real` 중지 상태에서 끝내면(Ctrl+C, SSH 끊김) 복구 명령을 출력한다: `/command/s6-svc -u /run/service/ai_sapiens_sim2real`. 프로세스가 강제 종료(`SIGKILL`)되면 자동 복구도 Damping도 없다.

### 9.5 실물 전 반드시 확인: 인계 공백

`< 60 ms`는 **감독 모듈 쪽 시간**(발행자 확인 `30 ms` + 첫 발행)이다. 실제 공백은 `sim2real`이 마지막 명령을 낸 때부터이고, `s6-svc -wD`는 `ros2 launch` 종료와 `finish` 스크립트(`ros2_service_finish.sh`: 프로세스 그룹이 남아 있으면 `1 s` 간격으로 최대 `5 s` 대기)까지 끝나야 돌아온다.

- MuJoCo(보행 자세에서 마지막 명령 유지): 공백 `330 ms`까지 낙상 0, `430 ms`부터 낙상.
- 실물의 `s6-svc` 소요 시간은 재지 않았다. **첫 실기 인계는 슬링이 하중을 받을 수 있게 건 상태**에서 하고, 로그 `[감독] sim2real 중지 완료 (N ms)`를 확인한다. `N`이 `300 ms` 근처이거나 넘으면 슬링 없이 쓰지 말고 중지 방식(대기하지 않는 `s6-svc -d` + 발행자 0 확인)을 바꿔야 한다.

### 9.6 점검 결과 (CPU, 실물 접속 없음)

- `k1_bow_supervisor.py --self-check`: 진입 거부 8종, 드라이런(s6 0·발행 0), MuJoCo + v1 RL 전 주기(보행 직립 `|q − ready| 0.37 rad` → 인계 `30 ms` → 자동 스캔 → `push blue` 안착 → OFF 직립 → 재ON → `CH7=1000` 복구, 낙상 0), `CH8=2000` 대체 스위치로 2회 연속 인계.
- 격리 ROS 2(도메인 77, localhost) 모의 노드 + 가짜 `s6-svc`로 실제 `main()`·`RosIO`·카메라 프로세스: 드라이런, 실기 2회 인계(발행자 제거 → 첫 명령 수신 `44`·`34 ms`), 발행자 `0` 해제와 재생성. 실제 `s6-svc`·Zenoh·Jetson·실물 K1은 확인하지 않았다.
