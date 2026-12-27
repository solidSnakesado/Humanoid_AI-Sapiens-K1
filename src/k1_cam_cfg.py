"""AI Sapiens K1 Rev.3 머리 바이저 D435i 깊이 카메라 상수·내부 파라미터·URDF 충돌 경계상자 파서."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import k1_squat_cfg as S

# Intel RealSense D435i 공식 데이터시트 깊이 화각·권장 거리
# (Unitree G1 공식 기본 카메라 및 G1 비전 논문 11편 사용, K1에서 미검증(실측 검증 대상))
D435I_HFOV_DEG = 87.0  # 깊이 수평 화각 [deg] (D435i 공식 데이터시트)
D435I_VFOV_DEG = 58.0  # 깊이 수직 화각 [deg] (D435i 공식 데이터시트)
D435I_DEPTH_RANGE_M = (0.30, 3.00)  # 깊이 권장 사용 거리 [m] (D435i 공식 데이터시트)

VISOR_PARENT_BODY = "head_link"  # 카메라 부모 링크 (K1 공식 Rev.3 URDF 머리 링크)
# K1 공식 Rev.3 CAD head_link_mat_18.obj 외부 검은 바이저 전면 중심 실측 [m]
# (안쪽 x=0.0615에 두면 바이저 테두리가 화각을 39.73도로 가리므로 외부 표면에 장착)
VISOR_OFFSET_POS = (0.08316, 0.0, 0.13150)
VISOR_OFFSET_QUAT = (1.0, 0.0, 0.0, 0.0)  # K1 CAD 법선 (+1,0,0) 수평 0도 정면, wxyz (소유자 확정, 2026-12-26)

# 소유자 확정 기본 깊이 해상도 (2026-12-26; ROBOTIS feature-camera-terrain 및 ViLoMan/ReGATE 논문 일치,
# 논문 구조는 K1에서 미검증(실측 검증 대상))
DEFAULT_CAM_WIDTH = 64  # 깊이 이미지 가로 [px]
DEFAULT_CAM_HEIGHT = 36  # 깊이 이미지 세로 [px]
DEFAULT_BOX_SIZES_M = (0.20, 0.30, 0.40)  # 1차 스윕 정육면체 한 변 길이 [m] (소유자 확정, 2026-12-26)
DEFAULT_BOX_DISTS_M = (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0)  # 1차 스윕 전방 거리 [m] (소유자 확정, 2026-12-26)
# Isaac Lab PinholeCameraCfg 공식 기본 근·원평면 [m] (sensors_cfg.py L40)
# 근평면을 키우면 카메라가 전방으로 밀려 깊이 오차가 생기므로 0.01을 유지한다.
USD_CLIP_RANGE_M = (0.01, 1e6)

# 바이너리 STL 공개 규격: 머리말 80바이트 + 삼각형 수 4바이트, 삼각형당 50바이트(법선 3 + 꼭짓점 9 float32 + 속성 2바이트)
STL_HEADER_BYTES = 80
STL_TRIANGLE = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def compute_pinhole_intrinsics(
    width: int = DEFAULT_CAM_WIDTH, height: int = DEFAULT_CAM_HEIGHT
) -> tuple[float, float, float, float]:
    """D435i 공식 화각에서 핀홀 내부 파라미터 (fx, fy, cx, cy) [px]를 계산한다."""
    if width <= 0 or height <= 0:
        raise ValueError(f"카메라 해상도는 양수여야 합니다: {width}x{height}")
    fx = width / (2 * math.tan(math.radians(D435I_HFOV_DEG) / 2))
    fy = height / (2 * math.tan(math.radians(D435I_VFOV_DEG) / 2))
    return fx, fy, width / 2.0, height / 2.0


def _load_stl_vertices(path: Path) -> np.ndarray:
    """바이너리 또는 ASCII STL의 모든 꼭짓점 [V, 3]을 읽는다."""
    raw = path.read_bytes()
    body = STL_HEADER_BYTES + 4  # 삼각형 수(uint32, 4바이트) 다음부터 삼각형 데이터 시작
    count = int.from_bytes(raw[STL_HEADER_BYTES:body], "little")
    if len(raw) == body + count * STL_TRIANGLE.itemsize:  # 머리말이 "solid"인 바이너리도 있어 크기로 판별
        verts = np.frombuffer(raw, STL_TRIANGLE, count, body)["vertices"].reshape(-1, 3)
    else:
        lines = (ln.split() for ln in raw.decode("ascii", errors="ignore").splitlines())
        verts = np.array([p[1:4] for p in lines if p and p[0] == "vertex"], dtype=float).reshape(-1, 3)
    if len(verts) == 0:
        raise ValueError(f"STL 꼭짓점을 읽을 수 없습니다: {path}")
    return verts.astype(float)


def _vec3(text: str) -> np.ndarray:
    """URDF의 공백 구분 3성분 문자열을 벡터로 바꾼다."""
    return np.array([float(v) for v in text.split()])


def load_robot_collision_aabbs() -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """K1 공식 URDF 충돌 형상에서 링크 로컬 경계상자 (min_xyz, max_xyz) [m]를 여유값 없이 구한다."""
    aabbs = {}
    for link in ET.parse(S.K1_URDF_PATH).getroot().findall("link"):
        points = []
        for col in link.findall("collision"):
            mesh, box, origin = col.find("geometry/mesh"), col.find("geometry/box"), col.find("origin")
            if mesh is not None:
                path = (S.K1_URDF_PATH.parent / mesh.get("filename")).resolve()
                verts = _load_stl_vertices(path) * _vec3(mesh.get("scale", "1 1 1"))
            elif box is not None:
                signs = np.array(np.meshgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5])).reshape(3, -1).T
                verts = signs * _vec3(box.get("size"))  # 직육면체 꼭짓점 8개
            else:
                raise ValueError(f"지원하지 않는 충돌 형상입니다: {link.get('name')}")
            if origin is not None:  # URDF rpy = 고정축 x-y-z 순 회전
                rot = Rotation.from_euler("xyz", _vec3(origin.get("rpy", "0 0 0")))
                verts = rot.apply(verts) + _vec3(origin.get("xyz", "0 0 0"))
            points.append(verts)
        if points:
            verts = np.concatenate(points)
            aabbs[link.get("name")] = (tuple(verts.min(0).tolist()), tuple(verts.max(0).tolist()))
    return aabbs


def make_visor_camera_cfg(width: int = DEFAULT_CAM_WIDTH, height: int = DEFAULT_CAM_HEIGHT):
    """K1 바이저 전면 D435i 깊이 카메라 TiledCameraCfg를 만든다 (AppLauncher 실행 후에만 호출)."""
    from isaaclab.sensors import TiledCameraCfg  # CPU 단독 import를 위해 지연 로드
    from isaaclab.sim import PinholeCameraCfg

    # 주의: Omniverse는 정사각 픽셀만 지원해 fx, fy의 평균 초점거리로 렌더링한다 (Isaac Lab utils/sensors.py).
    # 따라서 역투영에는 이 값이 아니라 센서의 data.intrinsic_matrices(실제 렌더 값)를 써야 한다.
    fx, fy, cx, cy = compute_pinhole_intrinsics(width, height)
    return TiledCameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{VISOR_PARENT_BODY}/VisorCamera",
        data_types=["distance_to_image_plane"],
        width=width,
        height=height,
        update_latest_camera_pose=False,
        spawn=PinholeCameraCfg.from_intrinsic_matrix(
            [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0], width=width, height=height, clipping_range=USD_CLIP_RANGE_M
        ),
        # "world" 축: +X 정면, +Y 좌측, +Z 상단
        offset=TiledCameraCfg.OffsetCfg(pos=VISOR_OFFSET_POS, rot=VISOR_OFFSET_QUAT, convention="world"),
    )
