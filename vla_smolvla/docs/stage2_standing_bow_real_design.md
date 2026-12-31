# Stage 2 설계서: 실물 K1 완전 자립 숙임 (`11-DOF`) + `0°` 수평 D436 `RGB + Depth` 2계층 아키텍처

> 작성일: 2026-12-30 | 작성: 오케스트레이터 (사용자 방향 확정 반영)
> 확정 전제:
> 1. 실물 D436 카메라는 **수평(`0°`) 고정** 운용 (수동 각도 조절 사용 안 함).
> 2. 갠트리 상체 전용(`bow=0°`, 가슴 높이 선반) 대신, **완전 자립 상태에서 고관절·하체 관절을 접어 `0.65~0.80 m` 테이블을 보고 조작**하는 전신 제어로 진행한다.

---

## 1. 왜 2계층(고수준 VLA + 저수준 자립 RL) 구조가 필수인가

| 구성요소 | 현재 상태 | 실물 완전 자립 적용 가능성 |
|---|---|---|
| **고수준 VLA (`smolvla_k1_push_rgbd`)** | `0°` 수평 D436 `RGB + Depth (DEPTH_MAX_M=1.5 m)` + 한글 명령 → **`11-DOF` (`[bow_rad, L_arm(5), R_arm(5)]`)** 30 Hz 출력 (50K 학습 진행 중) | **그대로 사용 가능** (실물 D436 `aligned_depth_to_color` + 배경 DR 보정만 추가) |
| **시뮬 저수준 균형 (`k1_vla_env.py`)** | `CoM_x=0` 정적 자세 + 정적 중력 보상(`tau/kp`) + 발목 피드백 `BALANCE_GAIN=10.0` (시뮬 진실 `CoM_x` 사용) | **실물 직접 투입 불가** (`CoM_x` 진실값 없음, 외란·마찰·지연에 넘어짐) |
| **기존 텔레옵 브리지 (`k1_teleop_real`)** | 갠트리 체결 필수 + 하체 고정(`ff=0`) + 상체 10-DOF 전용 | **완전 자립 숙임에 사용 불가** |
| **공식 온보드 런타임 (`ai_sapiens_sim2real`)** | Jetson Orin NX 1000 Hz RT 루프, IMU + `/joint_states` + `policy.onnx` (TensorRT FP32) 실행, `bad_orientation` / `action-limit` / CH7 Damping 안전 내장 | **저수준 자립 숙임 RL 정책(`policy.onnx`)의 공식 실행 플랫폼** |

→ 따라서 Unitree G1 표준 전신 조작 논문(`HOMIE` `arXiv:2502.13013`, `LEGS` `arXiv:2606.01458`, `GR00T N1` `arXiv:2503.14734`)과 동일하게 **고수준 SmolVLA(`RGB+Depth`, 30 Hz) + 저수준 전신 자립 숙임 RL(`policy.onnx`, 50 Hz / 1000 Hz RT)** 의 2계층 구조로 실물 K1에 투입한다.

---

## 2. 실물 K1 완전 자립 2계층 아키텍처

```text
[실물 K1 — D436 Docker (수평 0° 고정)]
  /camera/camera/color/image_raw/compressed          (1280×720 JPEG → 640×360 RGB)
  /camera/camera/aligned_depth_to_color/image_raw    (Z16 mm → DEPTH_MAX_M=1.5 m 그레이스케일)
          │  ROS 2 Jazzy (rmw_zenoh_cpp client, tcp/192.168.10.80:7447)
          ▼
[개발 PC — 고수준 VLA (30 Hz, --action-steps 15)]
  • 관측: RGB(camera1) + Depth(camera2) + state 11-DOF (IMU bow + /joint_states 팔 10관절) + 한글 명령
  • 모델: smolvla_k1_push_rgbd (및 실물 배경 DR·캘리브레이션 파인튜닝본)
  • 출력: 11-DOF 목표 명령 [bow_rad ∈ [0, 60°], L_arm(5), R_arm(5)]
          │  명령 전달 (50 Hz 보간 + 속도·범위 안전 클램프)
          ▼
[실물 K1 Jetson — 저수준 전신 자립 숙임 RL (ai_sapiens_sim2real, 50 Hz 정책 / 1000 Hz RT)]
  • 입력: 온보드 IMU(각속도·중력벡터) + 23관절 /joint_states + 고수준 명령 [bow_rad, arm_10dof]
  • 학습: ROBOTIS-GIT/cyclo_mjlab (MuJoCo) + Isaac Sim 5.1 검증 → policy.onnx + sim2real.yaml
  • 출력: 23관절 목표각 (발목·무릎·고관절 동적 균형 + 팔 10관절 추종)
  • 안전: ai_sapiens_sim2real 내장 bad_orientation·action-limit·조종기 CH7(SC=1000) Damping + 물리 E-Stop
```

---

## 3. 단계별 실행 로드맵 (현재 기준)

| 단계 | 작업 | 산출물 / 통과 기준 | 비고 |
|---|---|---|---|
| **1단계 (진행 중)** | **`smolvla_k1_push_rgbd` 50K 학습 완료 (`02:15경`) + MuJoCo·Isaac Sim 20회 평가** | `0.65~0.80 m` 전 높이에서 `bow` 자동 적응 및 높은 성공률 검증 (`RGB-only` 55%/20% 대비 개선 확인) | 5070 Ti GPU |
| **2단계 (실물 무구동)** | **Stage 1 실물 D436 읽기 전용 드라이런** (`real_k1_dryrun.py` + `--depth` 확장) | `0°` 수평 실물 D436 RGB+Depth 스냅샷, Wi-Fi 수신 Hz, 실물 카메라 오프셋·노이즈 확인 (모터 명령 0) | 실물 K1 전원 ON |
| **3단계 (저수준 자립 RL)** | **`cyclo_mjlab` 기반 K1 전신 자립 숙임·팔 추종 RL 정책 학습** (`bow ∈ [0, 60°]` + 팔 10관절 명령 추종 + 외란/질량/마찰 DR) | ① MuJoCo & Isaac Sim에서 `bow 0~60°` + 팔 전 범위 자립 유지(넘어짐 0, 발목 항복 위반 0)<br>② `policy.onnx` + `sim2real.yaml` 추출 → `ai_sapiens_sim2real` 프리플라이트 통과 | Docker 이미 설치 완료 (`K1_공식_모방학습_가이드.md` 환경 공유) |
| **4단계 (시뮬 2계층 결합)** | **시뮬 내 고수준 `smolvla_k1_push_rgbd` + 저수준 RL `policy.onnx` 폐루프 결합 검증** | 시뮬 전용 `BALANCE_GAIN=10` 완전 제거, 저수준 RL만으로 MuJoCo·Isaac Sim 20회 통과 | Sim-to-Sim 검증 |
| **5단계 (실물 완전 자립)** | **실물 K1 2계층 단계 투입**: ① 저수준 RL 단독 제자리 숙임 시험(초기 느슨한 낙상 방지 슬링 + E-Stop) → ② 완전 자립 숙임 확인 → ③ 고수준 SmolVLA(`RGB+Depth`) 연결 | 실물 K1이 완전 자립 상태에서 스스로 숙여 테이블 위 블록을 보고 밀기 수행 | 필요 시 실물 D436 배경 DR·소량 파인튜닝 |

---

## 4. 미확인 사항 (후속 단계에서 실측·확정)
1. **고수준 `RGB+Depth` 모델의 실제 높이 적응력**: `02:15경` 50K 학습 완료 후 MuJoCo·Isaac Sim 20회 평가에서 `z=0.65~0.80 m` `bow` 분리가 실제로 살아나는지 확인 필요.
2. **`ai_sapiens_sim2real` 외부 `11-DOF` 명령 인터페이스**: 기본 `ai_sapiens_sim2real`은 `/cmd_vel`(속도 3축)만 외부 API로 받으므로, `[bow_rad, arm_10dof]` 11차원을 저수준 ONNX 관측 벡터에 넣으려면 `ai_sapiens_sim2real`에 읽기 전용 명령 토픽 구독을 최소 추가하거나 별도 저수준 노드로 구성할지 결정 필요.
3. **실물 D436 최소 거리(Min-Z `0.20 m`)**: `z=0.80 m` 탁자에서 `bow=42~50°` 숙일 때 카메라→탁자 거리가 `0.23~0.30 m`로 Min-Z에 근접하므로, Stage 1 실물 스냅샷에서 `0.25 m` 부근 Depth 결측률을 반드시 실측해야 함.
