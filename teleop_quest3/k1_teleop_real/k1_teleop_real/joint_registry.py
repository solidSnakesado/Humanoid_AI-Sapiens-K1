"""관절 "이름" 레지스트리. 번호/슬라이스 하드코딩 없이 모든 접근을 이름으로만 한다.

4자 일치 검증: 컨트롤러 joints 파라미터 = /joint_states.name = k1_config.yaml robot_joint_order = MJCF 관절명.
하나라도 다르면 시작을 거부한다 (fail-closed).
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml


class JointMismatch(Exception):
    """관절 이름 집합/중복/누락 불일치."""


def load_upper_body(path):
    """상체 관절 이름 설정 로드 -> {'left': [...], 'right': [...]}"""
    cfg = yaml.safe_load(Path(path).read_text())
    return {side: list(cfg[side]) for side in ("left", "right")}


def load_robot_joint_order(k1_config_path):
    """k1_config.yaml 의 robot_joint_order (이름 목록)"""
    return list(yaml.safe_load(Path(k1_config_path).read_text())["robot_joint_order"])


def load_controller_joints_yaml(path):
    """컨트롤러 설정 YAML의 joints (런타임 파라미터 조회 실패 시의 '참고용' 대체 경로)"""
    cfg = yaml.safe_load(Path(path).read_text())
    for top in cfg.values():   # 최상위 키는 '/**' (이름 와일드카드)
        if isinstance(top, dict) and "joint_group_impedance_controller" in top:
            return list(top["joint_group_impedance_controller"]["ros__parameters"]["joints"])
    raise KeyError("joint_group_impedance_controller.joints 없음")


def load_mjcf_joint_names(xml_path):
    """MJCF에서 hinge 관절 이름만 문서 순서대로 추출 (floating_base 등 free 관절 제외)."""
    root = ET.parse(str(xml_path)).getroot()
    return [j.get("name") for j in root.iter("joint") if j.get("type") == "hinge" and j.get("name")]


def _dups(names):
    seen, dups = set(), set()
    for n in names:
        (dups if n in seen else seen).add(n)
    return sorted(dups)


def four_way_check(controller, joint_states, k1_config, mjcf):
    """4개 이름 목록의 집합 동일성·중복 검사. 불일치 시 JointMismatch, 일치 시 리포트 반환."""
    sources = {"controller": list(controller), "joint_states": list(joint_states),
               "k1_config": list(k1_config), "mjcf": list(mjcf)}
    problems = []
    for key, names in sources.items():
        if _dups(names):
            problems.append(f"{key}: 중복 이름 {_dups(names)}")
    ref = set(sources["controller"])
    for key, names in sources.items():
        if key == "controller":
            continue
        miss, extra = sorted(ref - set(names)), sorted(set(names) - ref)
        if miss or extra:
            problems.append(f"{key}: 누락 {miss} / 추가 {extra}")
    if problems:
        raise JointMismatch("; ".join(problems))
    return {"count": len(ref), "order_equal": {k: v == sources["controller"] for k, v in sources.items()}}


class JointRegistry:
    """컨트롤러 joints 순서 기준 이름 레지스트리 (23배열 생성은 반드시 이 클래스로)."""

    def __init__(self, controller_joints, upper_body):
        self.controller_joints = list(controller_joints)
        if _dups(self.controller_joints):
            raise JointMismatch(f"컨트롤러 joints 중복: {_dups(self.controller_joints)}")
        self.index = {n: i for i, n in enumerate(self.controller_joints)}
        self.upper = {s: list(v) for s, v in upper_body.items()}
        self.upper_all = [n for s in ("left", "right") for n in self.upper[s]]
        unknown = [n for n in self.upper_all if n not in self.index]
        if unknown:
            raise JointMismatch(f"상체 설정 관절이 컨트롤러에 없음: {unknown}")
        self.lower = [n for n in self.controller_joints if n not in set(self.upper_all)]
        self.side_of = {n: s for s in ("left", "right") for n in self.upper[s]}

    def build_arrays(self, positions, feedforward, kp, kd):
        """이름->값 dict 4개를 컨트롤러 순서 배열 4개로. 이름 집합이 정확히 같아야 한다."""
        out = []
        for label, d in (("positions", positions), ("feedforward", feedforward), ("kp", kp), ("kd", kd)):
            keys = set(d)
            miss = [n for n in self.controller_joints if n not in keys]
            extra = sorted(keys - set(self.index))
            if miss or extra:
                raise JointMismatch(f"{label}: 누락 {miss} / 추가 {extra}")
            out.append([float(d[n]) for n in self.controller_joints])
        return tuple(out)


class JointStateMapper:
    """/joint_states 의 name 순서가 바뀌어도 이름으로 재매핑 (sim2real joint_states_sensor_handle 과 동일 방식)."""

    def __init__(self, expected_names):
        self.expected = set(expected_names)
        self._cache_key = None
        self._cache = None

    def mapping(self, names):
        key = tuple(names)
        if key != self._cache_key:
            if _dups(names):
                raise JointMismatch(f"joint_states 중복 이름: {_dups(names)}")
            got = set(names)
            if got != self.expected:
                raise JointMismatch(f"joint_states 이름 불일치: 누락 {sorted(self.expected - got)} / 추가 {sorted(got - self.expected)}")
            self._cache_key, self._cache = key, {n: i for i, n in enumerate(names)}
        return self._cache

    def extract(self, names, *arrays):
        """각 배열을 이름->값 dict 로 변환. 길이가 이름 수와 다르면 불일치."""
        mp = self.mapping(names)
        out = []
        for arr in arrays:
            if len(arr) != len(names):
                raise JointMismatch(f"배열 길이 {len(arr)} != 이름 수 {len(names)}")
            out.append({n: float(arr[i]) for n, i in mp.items()})
        return out
