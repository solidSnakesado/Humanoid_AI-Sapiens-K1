# Humanoid AI Sapiens K1 — Isaac Sim 23 DOF 앉았다 일어서기

NVIDIA Isaac Sim 5.1 / Isaac Lab 2.3.2 환경에서 **ROBOTIS AI Sapiens K1 (`k1_rev3`, 23 DOF)** 휴머노이드가 임의 수치 0개, 100% K1 공식 표준 수치 및 하드웨어 보호 안전 가드 하에 안정적으로 앉았다 일어서기(Squat & Stand Up)를 수행하도록 구현·검증한 저장소입니다.

## 1. 구현 방식 및 공식 출처
- **방식**: ROBOTIS 공식 `mimic/squat/params/squat.csv` (299프레임 @ 50Hz, `5.96초` 주기, 골반 `0.7781 → 0.3024 → 0.7789 m`, 23 DOF) 기반 BeyondMimic 강화학습 (`rsl_rl` PPO).
- **공식 자산 (SHA-256 원본 100% 일치 확인)**:
  - `assets/k1/mimic/squat/params/squat.csv` (`ROBOTIS-GIT/ai_sapiens` `jazzy`)
  - `assets/k1/mimic/squat/params/sim2real.yaml` (`ROBOTIS-GIT/ai_sapiens` `jazzy`, 관성 튜닝 PD 게인·액션 스케일·관측 규격)
- **하드웨어 보호 안전 가드**:
  - 공식 하드웨어 문서 최대 토크 **QC080 `72.6 N·m` / QC060 `30.0 N·m`**, 최대 속도 **`110 rpm` / `200 rpm`**
  - `k1_rev3.yaml` 공식 **발목 피치 각도별 항복 토크 94구간(`-47°~+46°`)** 200Hz 실시간 클램핑 및 위반 감시
  - `K1_rev3.py` 공식 `soft_joint_pos_limit_factor = 0.9`, `cyclo_lab` BeyondMimic 이탈·전도·속도 폭주·NaN 즉시 종료

## 2. 디렉터리 및 파일 구조 (전 스크립트 200줄 이하 · 100% 한글 주석)
| 경로 | 줄 수 | 역할 |
|---|---:|---|
| `AGENTS.md` | — | 후속 봇·에이전트용 작업 규칙 (수치 근거, 안전 가드, 코드·Git 원칙) |
| `assets/k1/mimic/squat/params/squat.csv` | — | ROBOTIS 공식 K1 스쿼트 참조 궤적 (50Hz) |
| `assets/k1/mimic/squat/params/sim2real.yaml` | — | ROBOTIS 공식 K1 스쿼트 PD 게인·액션 스케일·관측 규격 |
| `src/k1_squat_cfg.py` | 190 | K1 공식 상수·동적 파서(`sim2real.yaml`/`k1.urdf`/`k1.xml`)·안전 한계·PPO 설정 |
| `src/k1_squat_motion.py` | 151 | `squat.csv` 로더, URDF 14개 링크 순기구학, 50Hz 연속 루프 선형·NLERP 보간 |
| `src/k1_squat_env.py` | 200 | 23 DOF BeyondMimic `DirectRLEnv`, 200Hz 발목 항복 토크 클램핑, DR·보상·종료 |
| `scripts/train_squat.py` | 60 | PPO 학습 CLI (`--headless`, `--num_envs`, `--max_iterations`, `--checkpoint`), `lr` 동기화 |
| `scripts/eval_squat.py` | 154 | 정량 평가(`--cycles` 연속 내구 검증, 한글 진행 로그) 및 GUI `--play` 시각화 CLI |

## 3. 검증 결과 (`RTX 5070 Ti Laptop 12GB`, Isaac Sim 5.1 / Isaac Lab 2.3.2)
- **본 학습 (`--headless --num_envs 2048 --max_iterations 1500`)**: 소요 **18분 32초** (`66,758 steps/s`), 최종 `Mean reward = +104.16`, `Mean episode length = 1,380.1 / 1,500` (외란 푸시·DR 포함).
- **1,000대 × 100회 연속 스쿼트 헤드리스 내구 검증 (총 100,000회, 596초 시뮬레이션)**:

| 지표 | 5회 (30초) | **100회 연속 (596초)** |
|---|---:|---:|
| **무이탈 완료율** | `100.00%` (1000/1000) | **`100.00%` (1000/1000)** |
| **평균 골반 높이 오차** | `2.00 cm` | **`2.01 cm`** |
| **평균 자세 오차 (앵커)** | `1.55°` | **`1.59°`** |
| **최저점 무릎 굽힘 각도** | `118.57°` | **`118.53°`** (최대 `118.86°`) |
| **발목 피치 최대 각도** | `35.74°` | **`35.74°`** (한계 `45°` 내) |
| **발목 항복 토크 사용률 (평균/최대)** | `11.0% / 34.4%` (위반 0회) | **`10.98% / 34.39%` (위반 0회)** |
| **전체 모터 최대 토크 사용률** | `54.2%` | **`54.21%`** (`72.6/30.0 N·m` 대비) |
| **총 소요 시간** | — | **`7.25분` (`434.88초`)** |

- **GUI `--play` 육안 검증**: 6회 연속 왕복 동안 무릎 깊은 굽힘, 팔 카운터밸런스, 완전 기립 복귀, 양발 위치 고정 확인 완료.

## 4. 실행 명령어

```bash
cd ~/Humanoid_AI-Sapiens-K1

# 1) 헤드리스 본 학습 (2048 envs × 1500 iters, 약 18~20분)
/home/snake/isaac/env_isaaclab/bin/python scripts/train_squat.py --headless --num_envs 2048 --max_iterations 1500

# 2) 1,000대 × 100회 연속 헤드리스 내구 검증 (약 7.3분)
/home/snake/isaac/env_isaaclab/bin/python scripts/eval_squat.py \
  --headless --num_envs 1000 --cycles 100 \
  --checkpoint logs/k1_squat/<실행폴더>/model_1499.pt

# 3) GUI 시각화 확인 (1대)
/home/snake/isaac/env_isaaclab/bin/python scripts/eval_squat.py \
  --play --num_envs 1 \
  --checkpoint logs/k1_squat/<실행폴더>/model_1499.pt
```
