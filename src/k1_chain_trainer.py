"""K1 연속 환경의 탐색 정책(20→4)과 들기 정책(115→23)을 공식 rsl_rl PPO 두 개로 함께 학습시키는 수집기·체크포인트·한글 진행 출력."""

import contextlib
import io
import math
import time
import unicodedata
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter
import k1_lift_cfg as L
import k1_nav_cfg as N
import k1_squat_cfg as S

NAV_CFG, LIFT_CFG = N.build_nav_ppo_runner_dict(), L.build_lift_ppo_runner_dict()
NAV_LOG_STD_MAX = math.log(N.NAV_INIT_NOISE_STD)  # 탐색 행동 노이즈 상한 (업데이트·불러오기 직후 적용)
PCT_OR_CM = 100.0  # 표준 단위 환산 (비율 -> %, m -> cm)


def build_algs(device: torch.device | str) -> tuple[PPO, PPO]:
    """기존 두 학습 설정 그대로 (탐색 PPO, 들기 PPO)를 만든다."""
    algs = []
    for cfg, *dims, num_actions in ((NAV_CFG, N.NAV_OBS_DIM, N.NAV_CRITIC_DIM, N.NAV_ACTION_DIM), (LIFT_CFG, L.POLICY_OBS_DIM, L.CRITIC_OBS_DIM, S.N_DOF)):
        net, alg = ({k: v for k, v in cfg[part].items() if k != "class_name"} for part in ("policy", "algorithm"))
        with contextlib.redirect_stdout(io.StringIO()):  # rsl_rl의 영어 신경망 구조 출력을 숨긴다
            policy = ActorCritic(_obs(*(torch.zeros(1, d) for d in dims)), cfg["obs_groups"], num_actions, **net).to(device)
        algs.append(PPO(policy, device=device, **alg))
    return tuple(algs)


def load_weights(algs: tuple[PPO, PPO], chain: str | None = None, nav: str | None = None, lift: str | None = None) -> list[int]:
    """구간별 체크포인트(단독 rsl_rl 형식 또는 통합 형식)를 통합 체크포인트보다 우선해 불러오고 [탐색, 들기] 누적 업데이트 수를 반환한다."""
    updates, device = [0, 0], algs[0].device
    read = lambda path: torch.load(path, map_location=device, weights_only=False)
    merged = read(chain) if chain else None
    for i, (alg, key, single) in enumerate(zip(algs, ("nav", "lift"), (nav, lift))):
        if not (src := read(single) if single else merged):
            continue
        if f"{key}_policy" in src:  # 통합 형식 (구간별 인자로 받은 파일도 해당 구간만 꺼내 쓴다)
            policy, opt, updates[i] = (src[f"{key}_{part}"] for part in ("policy", "opt", "updates"))
        else:
            policy, opt = (src[part] for part in ("model_state_dict", "optimizer_state_dict"))
        alg.policy.load_state_dict(policy)
        alg.optimizer.load_state_dict(opt)
        alg.learning_rate = alg.optimizer.param_groups[0]["lr"]  # 옵티마이저 학습률과 PPO 내부 학습률 동기화
    algs[0].policy.log_std.data.clamp_(max=NAV_LOG_STD_MAX)
    return updates


def _obs(policy: torch.Tensor, critic: torch.Tensor) -> TensorDict:
    """rsl_rl이 받는 관측 묶음."""
    return TensorDict({"policy": policy, "critic": critic}, batch_size=[len(policy)])


def segment_gae(reward: torch.Tensor, value: torch.Tensor, length: torch.Tensor, last_value: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """길이가 서로 다른 조각들 [T, M]의 GAE. last_value [M]는 조각 끝의 부트스트랩 값(실패·완료 종료면 0)이고, 조각 밖은 0이다."""
    adv, run = torch.zeros_like(reward), torch.zeros_like(last_value)
    for t in reversed(range(len(reward))):
        after = torch.where(t == length - 1, last_value, value[min(t + 1, len(value) - 1)])
        run = torch.where(t < length, reward[t] + gamma * after - value[t] + gamma * lam * run, 0.0)
        adv[t] = run
    return adv


class AsyncPhaseBuffer:
    """환경마다 한 구간의 연속 전이만 따로 쌓고, 끝난 조각을 모아 공식 PPO 저장소 크기만큼 차면 업데이트하는 버퍼."""

    def __init__(self, alg: PPO, num_envs: int, num_steps: int, dims: tuple[int, int, int], updates: int = 0):
        self.alg, self.shape, self.updates, dev = alg, (num_steps, num_envs), updates, alg.device
        obs, critic, act = dims
        sizes = {"policy": obs, "critic": critic, "actions": act, "mu": act, "sigma": act, "values": 1, "actions_log_prob": 1, "rewards": 1, "dones": 1}
        self.seg = {k: torch.zeros(num_steps, num_envs, dim, device=dev) for k, dim in sizes.items()}
        self.count, self.pool, self.pooled = torch.zeros(num_envs, dtype=torch.long, device=dev), [], 0
        alg.init_storage("rl", num_envs, num_steps, _obs(torch.zeros(num_envs, obs), torch.zeros(num_envs, critic)), [act])

    def act(self, mask: torch.Tensor, obs: torch.Tensor, critic: torch.Tensor) -> torch.Tensor:
        """mask 환경의 행동을 뽑아 조각의 다음 칸에 관측과 함께 적는다. 나머지 환경의 행동은 0이다."""
        ids, p, out = mask.nonzero().flatten(), self.alg.policy, torch.zeros_like(self.seg["actions"][0])
        if len(ids):
            td = _obs(obs[ids], critic[ids])
            out[ids] = a = p.act(td)
            new = {"policy": obs[ids], "critic": critic[ids], "actions": a, "mu": p.action_mean, "sigma": p.action_std,
                   "values": p.evaluate(td), "actions_log_prob": p.get_actions_log_prob(a)[:, None]}
            for k, v in new.items():
                self.seg[k][self.count[ids], ids] = v
        return out

    def add(self, mask: torch.Tensor, reward: torch.Tensor, done: torch.Tensor, timeout: torch.Tensor, next_obs: torch.Tensor, next_critic: torch.Tensor) -> None:
        """mask 환경의 직전 행동 결과를 적고, 끝났거나 가득 찬 조각의 이점·반환값을 구해 완료 풀로 옮긴다."""
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        self.alg.policy.update_normalization(_obs(next_obs[ids], next_critic[ids]))
        for k, v in (("rewards", reward), ("dones", done)):
            self.seg[k][self.count[ids], ids, 0] = v[ids].float()
        self.count[ids] += 1
        end = ids[done[ids] | (self.count[ids] == self.shape[0])]
        if not len(end):
            return
        last = self.alg.policy.evaluate(_obs(next_obs[end], next_critic[end]))[:, 0] * ~(done & ~timeout)[end]  # 실패·완료 종료는 0
        part, length = {k: v[:, end] for k, v in self.seg.items()}, self.count[end]
        part["advantages"] = segment_gae(part["rewards"][..., 0], part["values"][..., 0], length, last, self.alg.gamma, self.alg.lam)[..., None]
        part["returns"] = part["advantages"] + part["values"]
        inside = torch.arange(self.shape[0], device=length.device)[:, None] < length
        self.pool.append({k: v[inside] for k, v in part.items()})
        self.pooled += len(self.pool[-1]["rewards"])
        self.count[end] = 0

    def full(self) -> bool:
        return self.pooled >= math.prod(self.shape)

    def update(self) -> dict[str, float]:
        """풀 앞쪽 전이로 공식 저장소를 채워 PPO를 한 번 업데이트하고, 남은 전이는 다음 업데이트에 쓴다."""
        size, st, eps = math.prod(self.shape), self.alg.storage, 1e-8  # rsl_rl rollout_storage.py 이점 정규화 하한
        merged = {k: torch.cat([c[k] for c in self.pool]) for k in self.pool[0]}
        self.pool, self.pooled = [{k: v[size:] for k, v in merged.items()}], self.pooled - size
        for k, v in merged.items():
            (st.observations[k] if k in ("policy", "critic") else getattr(st, k)).copy_(v[:size].view(*self.shape, -1))
        st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + eps)
        st.step, self.updates = self.shape[0], self.updates + 1
        return self.alg.update()


class ChainTrainer:
    """두 버퍼를 채우며 연속 환경을 돌리고, 저장·텐서보드·한글 진행 출력을 맡는다."""

    def __init__(self, env, log_dir: Path, lift_updates: int, **checkpoints: str | None):
        self.env, self.log_dir, self.goal, self.steps = env, log_dir, lift_updates, 0
        self.algs = build_algs(env.device)
        self.nav, self.lift = (AsyncPhaseBuffer(alg, env.num_envs, cfg["num_steps_per_env"], dims, k) for alg, cfg, dims, k in zip(
            self.algs, (NAV_CFG, LIFT_CFG), ((N.NAV_OBS_DIM, N.NAV_CRITIC_DIM, N.NAV_ACTION_DIM), (L.POLICY_OBS_DIM, L.CRITIC_OBS_DIM, S.N_DOF)), load_weights(self.algs, **checkpoints)))
        self.first, self.writer, self.start_time = self.lift.updates, SummaryWriter(str(log_dir)), time.time()
        self.nav_sum, self.lift_sum, self.viol = (torch.zeros(k, device=env.device) for k in (5, 2, 1))  # 직전 출력 이후 끝난 구간 집계
        self.rates, self.mark = {}, (self.start_time, 0)

    def save(self, name: str) -> Path:
        """두 정책·옵티마이저·누적 업데이트 수를 한 파일에 저장한다."""
        torch.save({f"{key}_{part}": val for key, buf in (("nav", self.nav), ("lift", self.lift)) for part, val in (
            ("policy", buf.alg.policy.state_dict()), ("opt", buf.alg.optimizer.state_dict()), ("updates", buf.updates))}, self.log_dir / name)
        return self.log_dir / name

    def run(self) -> Path:
        """들기 정책을 목표 횟수만큼 업데이트할 때까지 학습하고 최종 체크포인트 경로를 반환한다."""
        env = self.env
        with torch.inference_mode():
            obs = env.reset()[0]
        while self.lift.updates - self.first < self.goal:
            with torch.inference_mode():
                nav_step, lift_step = env.step_chain(self.nav.act(env.nav_tick, obs["nav_policy"], obs["nav_critic"]),
                                                     self.lift.act(env.lifting, obs["policy"], obs["critic"]))
                self.nav.add(**nav_step)
                self.lift.add(**lift_step)
                self._collect(nav_step["mask"] & nav_step["done"], lift_step["mask"] & lift_step["done"])
                obs, self.steps, losses = env.obs_buf, self.steps + 1, {}
            for buf, name, file in ((self.nav, "탐색", f"model_chain_{self.steps}.pt"), (self.lift, "들기", None)):
                while buf.full():
                    losses |= {f"{name}/{k}": v for k, v in buf.update().items()}
                    self.nav.alg.policy.log_std.data.clamp_(max=NAV_LOG_STD_MAX)
                    if buf.updates % LIFT_CFG["save_interval"] == 0:
                        self.save(file or f"model_lift_{buf.updates}.pt")
            if losses:
                self._log(losses)
        return self.save(f"model_chain_{self.steps}.pt")

    def _collect(self, nav_end: torch.Tensor, lift_end: torch.Tensor) -> None:
        """이번 스텝에 끝난 탐색·들기 구간의 결과와 발목 위반 수를 더한다."""
        info = self.env.info
        self.nav_sum += torch.stack([nav_end * v for v in (nav_end, info["found"], info["rechecked"], info["handover"], info["pos_err"])]).float().sum(-1)
        self.lift_sum += torch.stack([lift_end, lift_end & info["held"]]).float().sum(-1)
        self.viol += self.env.step_metrics["ankle_viol"].sum()

    def _log(self, losses: dict[str, float]) -> None:
        """진행 상황을 콜론 위치를 맞춘 한글 표로 출력하고 텐서보드에 기록한다."""
        now, (n, *nav), (m, held), ko = time.time(), self.nav_sum.tolist(), self.lift_sum.tolist(), self.env.extras["log"]
        keys = ("발견율(%)", "재확인율(%)", "전환율(%)", "평균 오차(cm)")
        self.rates |= {k: v / n * PCT_OR_CM for k, v in zip(keys, nav)} if n else {}  # 끝난 구간이 없으면 직전 값을 유지한다
        self.rates |= {"유지율(%)": held / m * PCT_OR_CM} if m else {}
        std = [alg.policy.log_std.exp().mean().item() for alg in self.algs]
        shown = lambda k: f"{k} {self.rates[k]:.1f}" if k in self.rates else f"{k} 집계 전"
        done, spent = (self.lift.updates - self.first) / self.goal, now - self.start_time
        speed, left = (self.steps - self.mark[1]) * self.env.num_envs / max(now - self.mark[0], S.NORM_EPS), spent * (1.0 / done - 1.0) if done else None
        clock = lambda s: f"{int(s) // 3600:02d}:{int(s) // 60 % 60:02d}:{int(s) % 60:02d}"
        rows = (("탐색 업데이트 / 들기 업데이트", f"{self.nav.updates:,} / {self.lift.updates:,}"), ("연산 속도(스텝/초)", f"{speed:,.0f}"),
                ("탐색", " · ".join([*map(shown, keys), f"표준편차 {std[0]:.3f}"])),
                ("들기", f"압착력(N) {float(ko['press_n']):.1f} · 높이(m) {float(ko['rise_m']):.3f} · 기울기(도) {float(ko['tilt_deg']):.1f} · {shown('유지율(%)')} · 표준편차 {std[1]:.3f}"),
                ("발목 위반 수", f"{int(self.viol):,}"), ("진행률(%)", f"{done * PCT_OR_CM:.1f}"), ("경과 시간", clock(spent)),
                ("예상 남은 시간", clock(left) if done else "첫 들기 업데이트 뒤 계산"),
                ("예상 종료 시각", time.strftime("%m-%d %H:%M:%S", time.localtime(now + left)) if done else "첫 들기 업데이트 뒤 계산"))
        width = lambda text: sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
        pad = max(width(k) for k, _ in rows)
        print("\n".join(["─" * 80, *(f"{' ' * (pad - width(k))}{k}: {v}" for k, v in rows)]), flush=True)
        for k, v in {**losses, **self.rates, **{f"들기/{k}": v for k, v in ko.items()}, "탐색/표준편차": std[0], "들기/표준편차": std[1], "연산 속도": speed}.items():
            self.writer.add_scalar(k, v, self.steps)
        self.mark = (now, self.steps)
        for buf in (self.nav_sum, self.lift_sum, self.viol):
            buf.zero_()
