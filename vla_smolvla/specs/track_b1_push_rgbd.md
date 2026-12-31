Track B-1 Push RGB+Depth 2입력 통합 구현 (MuJoCo + Isaac Sim 5.1) 및 수치 근거표 최신화

## 배경 및 사용자 승인 사항 (2026-12-30)
- RGB 단독 `push_v3` 평가 결과: 한글 색상·좌우 분기 20/20(100%), 앞 모서리 전완 충돌 0건 달성했으나, 단안 RGB만으로 가변 테이블 높이(`0.65~0.80 m`)를 추정하느라 MuJoCo 8건 손끝 스침(`1.0~3.5 N`), Isaac Sim 전 높이 `bow≈53°` 고정(`4/20 = 20%`, 높은 탁자 0/7) 발생.
- 사용자 승인(2026-12-30):
  1. 현재 `push` 과제에 **`camera2` Depth 입력**을 추가해 MuJoCo·Isaac Sim 양쪽에서 RGB+Depth 검증.
  2. Depth 정규화 기준: **`DEPTH_MAX_M = 1.5` [m]** (실물 D436 고신뢰 구간 `0.20~1.50 m`, K1 조작 거리 `0.30~1.15 m`, 8비트 해상도 `0.59 cm/단계`), **가까울수록 밝게** `round(clip((DEPTH_MAX_M - d) / DEPTH_MAX_M, 0, 1) * 255)`, **`d <= 0` 또는 `d >= DEPTH_MAX_M` 또는 비유한(`NaN/Inf`) → `0`(검정)**, 3채널 그레이스케일 `(360, 640, 3) uint8` (`yuv420p` 색 번짐 방지).

## 편집 대상 (5070 Ti `/home/snake/k1_vla_ws/`, 모든 `src/*.py` 500줄 이하 엄수!)

### 1. `src/k1_vla_env.py` (500줄 이하)
- 상수·공용 함수 추가:
  - `DEPTH_MAX_M = 1.5` (사용자 승인 2026-12-30, 실물 D436 고신뢰·K1 조작 거리 기준)
  - `encode_depth(depth_m)`: 2D float 배열(m) → 유효 마스크 `np.isfinite(d) & (d > 0) & (d < DEPTH_MAX_M)`, 유효 픽셀은 `np.rint(((DEPTH_MAX_M - d) / DEPTH_MAX_M) * 255).astype(np.uint8)`(무효·배경은 `0`), 3채널 `np.repeat(v[..., None], 3, axis=2)` `(H, W, 3) uint8` 반환.
- `K1VLAEnv.render_depth(self)`:
  - `self.renderer.enable_depth_rendering()` → `self.render()` → `self.renderer.disable_depth_rendering()` (`try/finally`로 반드시 원복) → `encode_depth(depth)` 반환.
  - 기존 `render()`·물리·`bow_target`·`failure()` 동작 100% 불변.

### 2. `src/gen_demos.py` (500줄 이하)
- CLI 옵션 `--depth` (`action="store_true"`, 기본 `False`) 추가.
- `--depth`가 켜졌을 때만:
  - `LeRobotDataset.create` features에 `"observation.images.depth": {"dtype": "video", "shape": (CAM_H, CAM_W, 3), "names": ["height", "width", "channels"]}` 추가.
  - `episode()` 각 프레임의 `obs`에 `"observation.images.depth": env.render_depth()` 추가 (`--depth` 미지정 시 키 미추가, 기존 RGB-only 데이터셋·프리뷰 100% 불변).
  - 프리뷰 저장 시 `preview_push_depth.png` (숙임 완료 시점의 깊이 영상) 추가 저장 (`touch`면 `preview_depth.png`).
  - `verify()`에서 `--depth`일 때 `observation.images.depth`도 재로딩해 shape `(3, 360, 640)` 및 유효 화소(0 초과 화소 존재) 검증.

### 3. `src/eval_mujoco.py` (500줄 이하)
- `DEPTH_KEY = "observation.images.depth"` 추가, `MAX_BODY = 4 * CAM_H * CAM_W * 3` (RGB+Depth base64 2장 수용).
- `LeRobotPolicy.__init__`:
  - 기존 `rename = ...`에서 `self.use_depth = rename.get(DEPTH_KEY, DEPTH_KEY) in config.image_features`로 체크포인트가 Depth를 요구하는지 자동 판별 (기존 `push_v3`·`touch` RGB-only 체크포인트에서 `self.use_depth == False` 확인 필수!).
- `LeRobotPolicy.act(self, image, state, task, depth=None)`:
  - `self.use_depth`이면 `depth is None`일 때 `ValueError`, 아니면 `obs` dict에 `DEPTH_KEY: np.array(depth)` 추가.
- `parse_act(data)`:
  - 선택 필드 `depth_b64`가 있으면 `shape`·바이트 길이 검증 후 `(CAM_H, CAM_W, 3) uint8`로 디코딩, 없으면 `None`. `(image, state, task, depth)` 4튜플 반환.
- `make_server`:
  - `GET /health` 응답에 `"use_depth": bool(getattr(policy, "use_depth", False))` 포함.
  - `POST /act`: `getattr(policy, "use_depth", False)`인데 `depth is None`이면 400 응답; 있으면 `policy.act(image, state, task, depth)` 호출(기존 3인자 모의 정책도 호환되게 `depth is None`이면 3인자 또는 4인자 안전 호출).
- `run_episode`:
  - `use_depth = bool(getattr(policy, "use_depth", False))`이면 매 스텝 `depth = env.render_depth()`를 추출해 `policy.act(image, state, task, depth)` 전달 (RGB-only면 `render_depth()` 미호출!).
- `out_dir` / CLI: 기존 `--task`, `--action-steps`, `--serve` 100% 하위 호환.

### 4. `src/k1_isaac_env.py` (500줄 이하 엄수!) & `src/eval_isaac.py` (500줄 이하)
- `k1_isaac_env.py`:
  - `K1IsaacEnv(device="cuda:0", task_mode="touch", use_depth=False)`:
    - `use_depth=True`일 때 `TiledCameraCfg`의 `data_types=["rgb", "distance_to_image_plane"]`로 설정 (기본 `["rgb"]`).
    - `render_depth(self)`: `self.camera.data.output["distance_to_image_plane"][0, ..., 0]` (2D 또는 `(H,W,1)` 대응 `squeeze(-1)`)을 CPU numpy로 읽어 `V.encode_depth(...)` 반환 (`render()` 직후 호출 시 중복 렌더 최소화하되, 단독 호출 시에도 안전하게 최신 깊이 반환).
  - **반드시 `wc -l src/k1_isaac_env.py <= 500` 엄수!** (현재 500줄이므로 불필요한 공백·중복 표현을 간결하게 정리해 500줄 이하 유지)
- `eval_isaac.py`:
  - `--depth` 플래그 추가 (`--gate --depth`로 Isaac Depth 프리뷰 `gate_z0.65_bow50_depth.png`, `gate_z0.80_bow50_depth.png` 저장 확인 가능).
  - `RemotePolicy`: `health()`에서 `self.use_depth = bool(info.get("use_depth", False))` 읽어 저장하고, `act(image, state, task, depth=None)`에서 `depth is not None`이면 `depth_b64` 함께 전송.
  - `main()`: `use_depth = args.depth or bool(policy and policy.use_depth)`로 `K1IsaacEnv(args.device, task_mode=args.task, use_depth=use_depth)` 생성.

### 5. `docs/vla_param_basis.md` 최신화 (2단계 문서 반영)
- 기존 1~4장 유지하고, 5장(Track B-1 `push` 및 `RGB + Depth` 확정 수치 근거)을 간결하게 추가:
  - `bow_target` 선형 보간 (`0.65 m → 16.1°`, `0.80 m → 20.0°`), 전완 여유 `0.74 → 1.35 cm` (600/600 통과)
  - SmolVLM2 한글 vs 영어 분별력 실측 요약, `push_v3` 50K 평가 요약 (MuJoCo `11/20` 색상 20/20·비손 0, Isaac `4/20` 단안 높이 한계)
  - Isaac `green_zone` USD `xformOp:translate` 수정 (`z=0.65`: 9,550화소 / `z=0.80`: 28,294화소)
  - `DEPTH_MAX_M = 1.5 m` (사용자 승인 2026-12-30, 실물 D436 `0.20~1.50 m` 고신뢰·`0.59 cm/단계`·가까울수록 밝게·결측 `0`)

## 필수 제약
1. 한글 전용 (주석, 로그, 문서, 완료 보고 모두 한글).
2. Ponytail (`full`) 원칙: 최소 diff, 5개 `src/*.py` 모두 **500줄 이하** 엄수 (`src/real_k1_dryrun.py` 불변).
3. 임의 숫자 금지 (`DEPTH_MAX_M = 1.5`에 사용자 승인 2026-12-30 및 D436 고신뢰 구간 근거 주석 필수).
4. Git 쓰기 금지.
5. GPU 본 학습·400에피소드 본 생성·Isaac Sim 실기동 금지 (`CUDA_VISIBLE_DEVICES=""` CPU 검증 + 짧은 EGL 스모크만 허용).

## 필수 검증
1. `wc -l src/*.py` → 모든 파일 500줄 이하 (`k1_isaac_env.py <= 500` 확인!), `real_k1_dryrun.py` sha256 불변.
2. 두 venv(`.venv`, `/home/snake/isaac/env_isaaclab/bin/python`) `py_compile` 전체 통과.
3. `encode_depth()` 단위 assert: `d=0.0`, `-1.0`, `1.5`, `3.0`, `np.nan`, `np.inf` → 모두 `0`; `d=0.75` → `128`; `d=0.3` → `204`; 3채널 동일 `uint8` 확인.
4. `touch` 게이트 4/4, `push` 게이트 4/4 통과 (기존 RGB-only 하위 호환 확인).
5. `push --depth` 4에피소드 스모크(`.venv/bin/python src/gen_demos.py --task push --depth --episodes 4 --out /home/snake/k1_vla_ws/data/_smoke_push_rgbd`):
   - `observation.images.head` + `observation.images.depth` 동시 저장·재로딩·한글 `task` 복원 통과, `preview_push_depth.png` 저장 및 유효 화소(0 초과) 확인, 검증 후 임시 `_smoke_push_rgbd` 삭제.
6. `eval_mujoco.py` 체크포인트 호환 검증 (CPU):
   - 기존 RGB-only `outputs/smolvla_k1_push_v3/checkpoints/050000/pretrained_model` 로드 시 `policy.use_depth == False` 확인.
   - `make_server` + `RemotePolicy` 모의 왕복: RGB-only(depth 없음)와 RGB+Depth(`use_depth=True`, `depth_b64` 포함 및 누락 시 400 거부) 모두 통과.
7. `k1_isaac_env.py` CPU 자가 점검 (두 venv 모두) 통과 + `lerobot-train` 2카메라 `--rename_map` 옵션 파싱 확인(학습 미실행).

## 완료 보고 형식 (한글)
- 수정 파일별 최종 줄 수 및 핵심 변경 요약
- 검증 결과 요약 (7개 항목 + `preview_push_depth.png` 깊이 분포 수치)
- 사용자가 5070 Ti PC에서 순서대로 실행할 명령어 + 예상 소요 시간:
  1) Isaac Sim `push --gate --depth` (30초, `distance_to_image_plane` 첫 실기동 검증)
  2) 400에피소드 `RGB+Depth` 본 생성 (`--task push --depth --episodes 400 --out /home/snake/k1_vla_ws/data/k1_push_rgbd`)
  3) `RGB+Depth` 50K 본 학습 (`--rename_map='{"observation.images.head": "observation.images.camera1", "observation.images.depth": "observation.images.camera2"}'`, `output_dir=/home/snake/k1_vla_ws/outputs/smolvla_k1_push_rgbd`)
- 미확인 사항 1~2줄

Placement: this machine (local), the user named it.
