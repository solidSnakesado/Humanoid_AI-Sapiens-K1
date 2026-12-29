"""관절 한계 테이블: 공식(MJCF) → soft(0.9) → 시뮬 오버라이드 교집합 → 레벨별 가동범위(시작각 기준)."""
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import yaml


def parse_mjcf_limits(xml_path):
    """MJCF hinge 관절의 공식 range -> {이름: (lo, hi)}"""
    root = ET.parse(str(xml_path)).getroot()
    out = {}
    for j in root.iter("joint"):
        if j.get("type") == "hinge" and j.get("range"):
            lo, hi = (float(x) for x in j.get("range").split())
            out[j.get("name")] = (lo, hi)
    return out


def soft_range(lo, hi, factor):
    """중점 기준으로 범위를 factor 배 축소 (IsaacLab soft_joint_pos_limit_factor 방식)."""
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * factor
    return mid - half, mid + half


@dataclass
class Level:
    name: str
    max_active_arms: int
    v_max: float
    a_max: float
    range_from_start: float
    wrist_abs_limit: float
    delta_cmd: float
    delta_fault: float
    workspace_box: dict


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def get_level(cfg, name):
    d = cfg["levels"][name]
    return Level(name=name, **d)


class LimitTable:
    """공식·soft·시뮬 한계와 레벨 가동범위(envelope)를 이름으로 제공."""

    def __init__(self, mjcf_limits, common):
        self.official = dict(mjcf_limits)
        self.factor = float(common["soft_limit_factor"])
        self.soft = {n: soft_range(lo, hi, self.factor) for n, (lo, hi) in self.official.items()}
        self.sim = {n: tuple(v) for n, v in common.get("sim_override", {}).items()}
        rest = common.get("rest_escape", {})
        self.rest = dict(rest.get("target", {}))            # {이름: 바깥 목표각}
        self.rest_tol = float(rest.get("hard_tolerance", 0.0))

    def base_range(self, name):
        """soft(0.9) ∩ 시뮬 오버라이드 (오버라이드 없는 관절은 soft)"""
        lo, hi = self.soft[name]
        if name in self.sim:
            lo, hi = max(lo, self.sim[name][0]), min(hi, self.sim[name][1])
        return lo, hi

    def in_soft(self, name, q, margin=0.0):
        """캡처·트립 판정 전용. rest_escape 관절은 몸 쪽만 하드 한계까지 (가동범위 base_range 에는 영향 없음)."""
        lo, hi = self.soft[name]
        if name in self.rest:
            if self.rest[name] > 0.0:
                lo = self.official[name][0] - self.rest_tol
            else:
                hi = self.official[name][1] + self.rest_tol
        return lo - margin <= q <= hi + margin

    def envelope(self, name, q0, level, is_wrist):
        """레벨 가동범위: base ∩ (q0 ± range_from_start) ∩ (손목 절대 한계). q0 가 범위 밖이면 q0 를 포함하도록 확장."""
        lo, hi = self.base_range(name)
        if level.range_from_start is not None:
            lo, hi = max(lo, q0 - level.range_from_start), min(hi, q0 + level.range_from_start)
        if is_wrist and level.wrist_abs_limit is not None:
            lo, hi = max(lo, -level.wrist_abs_limit), min(hi, level.wrist_abs_limit)
        return min(lo, q0), max(hi, q0)  # 시작각은 항상 허용 (스냅 방지)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)
