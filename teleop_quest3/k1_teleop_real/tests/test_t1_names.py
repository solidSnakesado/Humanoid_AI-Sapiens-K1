"""T1: 이름 매핑 순열/누락/중복/추가 + 하드코딩 정적 검사"""
import random
import re
from pathlib import Path

import pytest
from k1_teleop_real import paths
from k1_teleop_real.joint_registry import (JointMismatch, JointRegistry, JointStateMapper, four_way_check,
                                           load_controller_joints_yaml, load_mjcf_joint_names, load_robot_joint_order,
                                           load_upper_body)

CJ = load_controller_joints_yaml(paths.CONTROLLERS_YAML)
UP = load_upper_body(paths.CONFIG_DIR / "upper_body_joints.yaml")
KC, MJ = load_robot_joint_order(paths.K1_CONFIG), load_mjcf_joint_names(paths.MJCF_K1)


def test_four_way_ok():
    rep = four_way_check(CJ, list(reversed(CJ)), KC, MJ)
    assert rep["count"] == 23 and rep["order_equal"]["controller"]


@pytest.mark.parametrize("mut", ["missing", "extra", "dup", "case"])
def test_four_way_rejects(mut):
    js = list(CJ)
    if mut == "missing":
        js.pop()
    elif mut == "extra":
        js.append("head_joint")
    elif mut == "dup":
        js[-1] = js[0]
    else:
        js[0] = js[0].upper()
    with pytest.raises(JointMismatch):
        four_way_check(CJ, js, KC, MJ)


def test_permutation_invariance():
    """컨트롤러 순서·/joint_states 순서를 섞어도 이름별 결과가 동일해야 한다."""
    rng = random.Random(1)
    vals = {n: i * 0.01 for i, n in enumerate(CJ)}
    for _ in range(50):
        ctrl, js = CJ[:], CJ[:]
        rng.shuffle(ctrl), rng.shuffle(js)
        reg = JointRegistry(ctrl, UP)
        pos, kp = {n: vals[n] for n in ctrl}, {n: 40.0 for n in ctrl}
        zeros = {n: 0.0 for n in ctrl}
        arrs = reg.build_arrays(pos, zeros, kp, kp)
        assert all(arrs[0][reg.index[n]] == vals[n] for n in CJ)
        mp = JointStateMapper(CJ)
        (q,) = mp.extract(js, [vals[n] for n in js])
        assert q == vals


def test_registry_rejects_bad_sets():
    reg = JointRegistry(CJ, UP)
    full = {n: 0.0 for n in CJ}
    for bad in ({k: v for k, v in list(full.items())[1:]}, {**full, "head_joint": 0.0}):
        with pytest.raises(JointMismatch):
            reg.build_arrays(bad, full, full, full)
    with pytest.raises(JointMismatch):
        JointRegistry(CJ + [CJ[0]], UP)
    with pytest.raises(JointMismatch):
        JointRegistry(CJ[:-1], UP)   # 상체 이름이 컨트롤러에 없음
    assert len(reg.upper_all) == 10 and len(reg.lower) == 13 and set(reg.lower).isdisjoint(reg.upper_all)


def test_joint_state_mapper_rejects():
    mp = JointStateMapper(CJ)
    with pytest.raises(JointMismatch):
        mp.extract(CJ[:-1], [0.0] * 22)
    with pytest.raises(JointMismatch):
        mp.extract(CJ + ["x"], [0.0] * 24)
    with pytest.raises(JointMismatch):
        mp.extract(CJ, [0.0] * 22)


SRC = Path(__file__).resolve().parent.parent
FILES = sorted((SRC / "k1_teleop_real").glob("*.py")) + sorted((SRC / "scripts").glob("*.py"))
PATTERNS = [(r"\[\s*\d+\s*:\s*\d+\s*\]", "정수 슬라이스"), (r"slice\(\s*\d", "slice(정수)"),
            (r"range\(\s*(19|23|13|10)\s*\)", "관절 수 하드코딩 range"), (r"\bq\[\s*7\s*:", "q[7:]"),
            (r"\b(qpos|q|q_cmd|positions|kp|kd)\s*\[\s*\d+\s*\]", "상수 인덱스 접근"), (r"ARM\s*\[", "시뮬 ARM 슬라이스 사용")]


def test_no_index_hardcoding_static():
    """신규 코드에 관절 번호/슬라이스 하드코딩이 없는지 정적 검사 (주석 제외)"""
    hits = []
    for f in FILES:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = line.split("#")[0]
            for pat, why in PATTERNS:
                if re.search(pat, code):
                    hits.append(f"{f.name}:{i}: {why}: {line.strip()}")
    assert not hits, "\n".join(hits)
