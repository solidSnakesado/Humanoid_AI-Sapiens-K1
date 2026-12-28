# Quest 3 → K1 MuJoCo 원격조종 시뮬레이션 (`teleop_quest3`)

Meta Quest 3 컨트롤러(WebXR / Vuer)로 ROBOTIS AI Sapiens K1 (`k1_rev3`) 양팔을 로컬 MuJoCo 키네마틱 뷰어에서 원격조종하는 스크립트 모음입니다.

> **주의 (필독)**
> - **로컬 MuJoCo 시뮬레이션 전용**입니다. 실물 K1 로봇 제어(ROS 2 토픽/액션 등)는 포함되어 있지 않습니다.
> - **충돌 방지(자기 충돌·장애물 충돌 회피)가 구현되어 있지 않습니다.** 작업 공간 클램핑(몸 중앙 `±0.08 m` 포함), 관절 제한, EMA 필터, 속도 제한(`0.06 rad/step`), 데드맨 스위치(Grip)만 적용되어 있습니다.

## 구성 파일
- `src/01_test_vuer_quest3.py`: Vuer HTTPS 서버 및 Quest 3 컨트롤러 수신 단독 점검
- `src/02_test_mujoco_k1.py`: MuJoCo K1 모델 로드 및 관절·액추에이터 확인
- `src/k1_ik.py`: 양팔 IK (`mink` + `daqp`), 팔꿈치 위치 힌트, 분리된 `wrist_roll`, 관절·속도·작업 공간 제한
- `src/03_quest3_k1_sim.py`: Quest 3 → K1 MuJoCo 실시간 연동 (T자 6DoF 보정 + 데드맨 Grip)
- `requirements.txt`: 테스트된 Python 3.11 가상환경 패키지 버전 목록

## 1. 설치 (Python 3.11 권장)
```bash
python3.11 -m venv ~/k1_teleop_ws/.venv
~/k1_teleop_ws/.venv/bin/pip install -r teleop_quest3/requirements.txt
```

## 2. `ai_sapiens` 모델 저장소 클론 위치
`k1_ik.py`와 `02_test_mujoco_k1.py`는 공식 K1 MuJoCo 모델과 설정 파일을 `~/k1_teleop_ws/ai_sapiens`에서 읽습니다.
```bash
mkdir -p ~/k1_teleop_ws
git clone https://github.com/ROBOTIS-GIT/ai_sapiens.git ~/k1_teleop_ws/ai_sapiens
```

## 3. HTTPS 자체 서명 인증서 생성 (WebXR 필수)
`01_test_vuer_quest3.py`와 `03_quest3_k1_sim.py`는 `~/k1_teleop_ws/certs/{cert.pem,key.pem}`를 사용합니다. 인증서와 개인키는 절대 Git에 커밋하지 마세요.
```bash
mkdir -p ~/k1_teleop_ws/certs
openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout ~/k1_teleop_ws/certs/key.pem \
  -out ~/k1_teleop_ws/certs/cert.pem \
  -days 365 -subj "/CN=k1-teleop"
chmod 600 ~/k1_teleop_ws/certs/key.pem
```

## 4. 실행 방법

### 오프라인 자체 점검 (Quest 3 없이 실행)
```bash
cd teleop_quest3/src
~/k1_teleop_ws/.venv/bin/python k1_ik.py --test
~/k1_teleop_ws/.venv/bin/python 03_quest3_k1_sim.py --test
```

### Quest 3 실시간 시뮬레이션 실행
```bash
cd teleop_quest3/src
~/k1_teleop_ws/.venv/bin/python 03_quest3_k1_sim.py
```
1. Quest 3 브라우저에서 `https://<PC_IP>:8012` 접속 후 VR 세션 진입 (`Quest 3 연결됨` 확인).
2. **Grip을 뗀 상태**에서 양팔을 좌우로 편 T자 자세를 취하고 양손 **검지 트리거**를 함께 당겨 보정 (`보정 완료` 확인).
3. 옆면 **Grip 버튼**을 누르고 있는 동안에만 해당 팔이 움직이며, 놓거나 데이터 수신이 끊기면(`0.2 s`) 즉시 정지합니다.
