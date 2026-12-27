"""평가용 자기접촉 측정: 로봇 링크 쌍별 접촉력을 200Hz로 읽어 부위 쌍별 비율과 최대 힘으로 묶는다."""

import xml.etree.ElementTree as ET
from datetime import datetime
import torch
from isaaclab.sensors import ContactSensorCfg
import k1_squat_cfg as S

SENSOR_PREFIX = "self_contact_"
# URDF 링크 이름의 단어 -> 부위 이름 (앞에서부터 먼저 맞는 것 사용)
PART_KEYWORDS = (("hip", "허벅지"), ("knee", "정강이"), ("ankle", "발"), ("shoulder", "팔·손"), ("elbow", "팔·손"),
                 ("wrist", "팔·손"), ("pelvis", "골반"), ("torso", "몸통"), ("head", "몸통"))


def _parse_links() -> tuple[list[str], list[str], set[frozenset]]:
    """URDF에서 충돌 형상이 있는 링크, 없는 링크, 관절로 바로 이어진 링크 쌍을 읽는다."""
    root = ET.parse(S.K1_URDF_PATH).getroot()
    solid = [link.get("name") for link in root.findall("link") if link.find("collision") is not None]
    hollow = [link.get("name") for link in root.findall("link") if link.find("collision") is None]
    joined = {frozenset((j.find("parent").get("link"), j.find("child").get("link"))) for j in root.findall("joint")}
    return solid, hollow, joined


COLLISION_LINKS, NO_COLLISION_LINKS, JOINED_PAIRS = _parse_links()


def _part(link: str) -> tuple[str, str]:
    """링크 이름을 (부위, 좌우)로 분류한다."""
    side = link.split("_")[0] if link.startswith(("left_", "right_")) else ""
    return next(part for word, part in PART_KEYWORDS if word in link), side


def pair_label(a: str, b: str) -> str:
    """링크 쌍을 부위 쌍 이름으로 바꾼다. 좌우가 있는 부위끼리는 반대쪽/같은쪽을 구분한다."""
    (part_a, side_a), (part_b, side_b) = _part(a), _part(b)
    first, second = sorted((part_a, part_b))
    if not (side_a and side_b):
        return f"{first}-{second}"
    return f"{first}-{second}({'같은쪽' if side_a == side_b else '반대쪽'})"


def link_pairs() -> dict[str, list[str]]:
    """자기충돌이 계산되는 링크 쌍. 관절로 바로 이어진 쌍은 PhysX가 제외하므로 뺀다."""
    out = {}
    for i, a in enumerate(COLLISION_LINKS):
        others = [b for b in COLLISION_LINKS[i + 1:] if frozenset((a, b)) not in JOINED_PAIRS]
        if others:
            out[a] = others
    return out


def add_self_contact_sensors(scene_cfg, history_length: int) -> None:
    """링크마다 상대 링크를 지정한 접촉 센서를 씬에 추가한다(필터는 센서 링크 하나당 여러 상대만 지원)."""
    for link, others in link_pairs().items():
        setattr(scene_cfg, SENSOR_PREFIX + link, ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + link, history_length=history_length,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/" + b for b in others]))


class SelfContactStats:
    """부위 쌍별 자기접촉 비율(제어 스텝 기준)과 최대 접촉력을 누적한다."""

    def __init__(self, scene, dev: torch.device):
        self.sensors, labels = [], []
        for link, others in link_pairs().items():
            self.sensors.append(scene[SENSOR_PREFIX + link])
            labels += [pair_label(link, b) for b in others]
        self.names = sorted(set(labels))
        self.group = torch.tensor([self.names.index(x) for x in labels], device=dev)
        self.hits = torch.zeros(len(self.names), dtype=torch.int64, device=dev)
        self.peak = torch.zeros(len(self.names), device=dev)
        self.any_hits, self.total = torch.zeros((), dtype=torch.int64, device=dev), 0

    def pair_forces(self) -> torch.Tensor:
        """최근 제어 스텝(200Hz 이력) 동안의 링크 쌍별 최대 접촉력 [N]. 모양은 (환경 수, 링크 쌍 수)."""
        return torch.cat([s.data.force_matrix_w_history.norm(dim=-1).amax(dim=1).flatten(1) for s in self.sensors], dim=1)

    def by_part(self, forces: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """링크 쌍 힘을 부위 쌍별 최대 힘 [N]으로 묶는다. active가 아닌 환경은 0이다."""
        out = torch.zeros(forces.shape[0], len(self.names), device=forces.device)
        return out.scatter_reduce_(1, self.group.expand_as(forces), torch.where(active.unsqueeze(-1), forces, 0.0), "amax")

    def add(self, forces: torch.Tensor, active: torch.Tensor) -> None:
        """부위 쌍마다 가장 큰 힘이 공식 접촉 임계값 1.0 N(k1_physics.py force_threshold)을 넘었는지 센다."""
        by_part = self.by_part(forces, active)
        hit = by_part > S.UNDESIRED_CONTACT_THRESH
        self.hits += hit.sum(0)
        self.any_hits += hit.any(-1).sum()
        self.peak = torch.maximum(self.peak, by_part.amax(0))
        self.total += int(active.sum())

    def lines(self) -> list[str]:
        """평가 보고용 문장 목록을 만든다."""
        total = max(self.total, 1)
        out = [f"자기접촉(힘 > {S.UNDESIRED_CONTACT_THRESH:.1f} N인 제어 스텝 비율): 전체 {int(self.any_hits) / total * 100.0:.2f}%"]
        touched = [i for i in self.hits.argsort(descending=True).tolist() if self.hits[i] > 0]
        out += [f"  {self.names[i]}: {int(self.hits[i]) / total * 100.0:.2f}% | 최대 {self.peak[i].item():.1f} N" for i in touched]
        out.append("  접촉 없음: " + ", ".join(n for i, n in enumerate(self.names) if i not in touched))
        out.append("  충돌 형상이 없어 측정·차단되지 않는 링크: " + ", ".join(NO_COLLISION_LINKS))
        return out


class SelfContactNotice:
    """재생용 알림: 자기접촉이 시작될 때만 한 줄로 알리고, 구간이 끝나면 그 구간만의 집계를 출력한다."""

    def __init__(self, scene, n_env: int, dt: float, dev: torch.device):
        self.scene, self.n_env, self.dt, self.dev = scene, n_env, dt, dev
        self.reset()

    def reset(self) -> None:
        """로봇을 리셋하면 이전 접촉 기록을 버린다."""
        self.stats, self.fell = SelfContactStats(self.scene, self.dev), 0
        self.start = torch.zeros(self.n_env, len(self.stats.names), dtype=torch.int64, device=self.dev)  # 마지막 접촉 시작 스텝(0 = 없음)
        self.prev = self.start.bool()

    def step(self, spec, done: int, forces: torch.Tensor, active: torch.Tensor, terminated: torch.Tensor) -> None:
        """한 제어 스텝을 처리한다. done은 리셋 뒤 끝난 스텝 수, terminated는 이 스텝에 넘어져 종료됐는지이다."""
        by_part, names = self.stats.by_part(forces, active), self.stats.names
        hit, fallen = by_part > S.UNDESIRED_CONTACT_THRESH, terminated & active
        self.stats.add(forces, active)
        head = (f"{datetime.now():%H:%M:%S} | 리셋 후 {done * self.dt:.2f}초 | "
                f"{spec.label} 명령({spec.cmd[0]:+.2f}, {spec.cmd[1]:+.2f}, {spec.cmd[2]:+.2f})")
        for e, p in (hit & ~self.prev).nonzero().tolist():
            self.start[e, p] = done
            state = "이 스텝에 넘어짐 종료" if fallen[e] else "종료 아님"
            print(f"[자기접촉 시작] {head} | 로봇 {e} | {names[p]} | {by_part[e, p].item():.1f} N | {state}", flush=True)
        self.prev = hit
        for e in fallen.nonzero().flatten().tolist():
            self.fell += 1
            print(f"[넘어짐 종료] {head} | 로봇 {e} | 리셋 뒤 부위 쌍별 마지막 접촉:", flush=True)
            for p in self.start[e].nonzero().flatten().tolist():
                t = int(self.start[e, p])
                print(f"  {names[p]}: {t * self.dt:.2f}초에 시작(종료 {(done - t) * self.dt:.2f}초 전) | "
                      f"{'종료 순간에도 접촉' if hit[e, p] else '종료 전에 떨어짐'}", flush=True)
            if not self.start[e].any():
                print("  없음", flush=True)
            elif ((self.start[e] > 0) & (self.start[e] <= spec.start)).any():
                print("  * 이전 구간에 시작한 접촉이 있다. 넘어지는 중이었다면 이전 구간 집계에도 섞여 있다.", flush=True)

    def end_segment(self, spec, done: int) -> None:
        """구간 집계를 출력하고 비운다. 리셋 직후·넘어짐이 든 구간은 보행만 있는 구간과 구분해 적는다."""
        kinds = ["리셋 직후 포함"] * (spec.start == 0) + [f"넘어짐 {self.fell}대 포함"] * (self.fell > 0)
        print(f"[구간 집계] {spec.label} | 리셋 후 {spec.start * self.dt:.2f}~{done * self.dt:.2f}초 | "
              f"{', '.join(kinds) or '이 구간 안에 리셋·넘어짐 없음'}")
        print("\n".join(self.stats.lines()), flush=True)
        self.stats, self.fell = SelfContactStats(self.scene, self.dev), 0
