# k1_teleop_real — 안전 계층 + 이름 기반 브리지 (2단계 드라이런 / 3단계 실기)

**기본(`--mode dry-run`)은 모터 명령을 보내지 않는다.** 명령 발행 코드(`ros_command_publisher.py`)는 6중 인터락을 통과한 `--mode real` 에서만 import 된다.
허용되는 ROS 접근: `/joint_states`·`/ai_sapiens_rc/status`·`/ai_sapiens/mode_status` 구독, 컨트롤러 `joints` 읽기 전용 파라미터 조회, 명령 토픽 발행자 수 감시.
(선택 기능) `/k1_teleop/` 접두사 토픽 발행 — 코드가 다른 이름은 예외로 거부.

```
Quest3 ─ 05_k1_frontend.py (py3.11, 03/k1_ik import, 수정 없음) ──UDP(이름 기반)──► 06_k1_safety_bridge.py (py3.12+rclpy+mujoco)
                                                                                      │  구독 전용: /joint_states, RC, mode_status
                                                                                      └► JSONL 로그 (+선택 /k1_teleop/dry_run_command)
```

## 구성
| 파일 | 역할 |
|---|---|
| `joint_registry.py` | 4자 이름 일치 검증(컨트롤러·joint_states·k1_config·MJCF), 23배열 빌더, 순서 무관 매핑 |
| `limits.py` | 공식 MJCF → soft(0.9) ∩ 시뮬 오버라이드 → 레벨 가동범위 |
| `collision_guard.py` | `mj_geomDistance` 136쌍 모니터, 스윕 검사, 진실값(`mj_collision`) |
| `lower_body.py` | 하체·허리: 시작각 캡처 + 공식 ReadyPose 게인 홀드(3 s kp 램프) |
| `rc_status.py` | E-Stop/CH7 Damping 스위치/링크/신선도 판정 |
| `arm_filter.py`, `safety_core.py`, `state_machine.py` | 속도·가속·범위·오차 캡 → 충돌/작업공간 게이트 → 최종 프레임 안전 검증, DAMP 래치 |
| `ipc.py` | 프런트엔드↔브리지 로컬 UDP(검증) |
| `dryrun_sink.py` | JSONL 로그, `/k1_teleop/` 토픽 가드 |
| `ros_state_tap.py` | 구독 전용 rclpy 어댑터(발행자 생성은 가드됨) |
| `bridge_app.py` | 100 Hz 루프, `--sim-plant`(가상 로봇) 지원 |

## 실행 (모두 읽기 전용 / 드라이런)
```bash
# T3 관측(30초)
~/k1_real_ws/src/k1_teleop_real/scripts/run_observe.sh --duration 30
# 안전 브리지(실 K1 구독) — 터미널 1
~/k1_real_ws/src/k1_teleop_real/scripts/run_bridge.sh --level L1 --arm left
# Quest 프런트엔드 — 터미널 2 (https://<PC_IP>:8012)
~/k1_real_ws/src/k1_teleop_real/scripts/run_frontend.sh
# 오프라인(가상 로봇)
~/k1_real_ws/src/k1_teleop_real/scripts/run_bridge.sh --sim-plant --duration 20
~/k1_real_ws/src/k1_teleop_real/scripts/run_frontend.sh --selftest 14
```

## 3단계 실기 (L1, 한 팔) — 로봇이 실제로 움직인다
전제: 갠트리 체결, E-Stop 담당자 1명. `ai_sapiens_sim2real` 을 중지하면 **SC(CH7)=Damping 은 이 브리지를 통해서만 동작**한다. 브리지가 강제 종료(SIGKILL)되거나 PC/Wi-Fi 가 끊기면 컨트롤러는 마지막 명령을 계속 적용하므로 물리 E-Stop 만 남는다.
게인 램프(3 s) 동안 **양쪽 어깨 roll이 ±0.25 rad까지 바깥으로 자동으로 벌어진다**(`safety_levels.yaml` 의 `rest_escape`). 한 팔 시험에서도 양팔이 움직인다.
```bash
# K1: SC=1000(Damping) 확인 후
docker exec ai_sapiens /command/s6-svc -wD -T 20000 -d /run/service/ai_sapiens_sim2real
docker exec ai_sapiens /command/s6-svstat /run/service/ai_sapiens_sim2real        # down
# 조종기 SC=가운데(1500), PC:
~/k1_real_ws/src/k1_teleop_real/scripts/arm_real_interlock.sh
export K1_REAL_ARM=I_CONFIRM_GANTRY_AND_ESTOP_READY
~/k1_real_ws/src/k1_teleop_real/scripts/run_real_bridge.sh
# 종료: Ctrl+C (Damping 10회 발행). 이후 SC=1000 으로 되돌리고 K1:
docker exec ai_sapiens /command/s6-svc -u /run/service/ai_sapiens_sim2real-log    # 로거를 먼저
docker exec ai_sapiens /command/s6-svc -u /run/service/ai_sapiens_sim2real
```

## 시험
```bash
cd ~/k1_real_ws/src/k1_teleop_real && ~/k1_real_ws/.venv312/bin/python -B -m pytest -q -p no:cacheprovider tests
~/k1_real_ws/.venv312/bin/python -B tests/t2_replay.py ; ~/k1_real_ws/.venv312/bin/python -B tests/t6_collision_accuracy.py ; ~/k1_real_ws/.venv312/bin/python -B tests/t8_timing.py
```
결과 JSON: `~/k1_real_ws/logs/verification/`, T3: `~/k1_real_ws/logs/t3_observe_30s.json`.
