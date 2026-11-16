"""ALNS (적응형 대규모 이웃 탐색). 단계 3.

가능해만 유지한다. 한 반복은 destroy(일부 제거) -> repair(다시 채움) -> 국소 탐색(교환) -> 담금질 수락.
연산자는 성과에 따라 가중치가 바뀐다. adaptive=False이고 연산자를 하나씩만 주면 단순 담금질(SA)이 된다.

속도를 위해 repair는 destroy가 건드린 궤도에 시간창이 있는 요청만 다시 넣어 본다.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .evaluate import Evaluation, evaluate
from .greedy import greedy_schedule
from .instance import Instance, Solution, Task, Window
from .schedule import Schedule

DESTROY = ("random", "worst", "orbit", "related")
REPAIR = ("greedy", "regret", "slack")


@dataclass
class AlnsConfig:
    time_limit: float = 60.0
    max_iters: int | None = None
    q: float = 0.2  # 한 번에 제거하는 비율의 상한
    accept_worse: float = 0.05  # 이만큼 나쁜 해를 처음에 50% 확률로 수락
    t_end_ratio: float = 1e-3  # 마지막 온도 / 시작 온도
    scores: tuple[float, float, float] = (33.0, 9.0, 13.0)  # 최고해 갱신, 개선, 수락
    rho: float = 0.1  # 가중치 반응 속도
    segment: int = 100  # 가중치 갱신 주기
    destroy: tuple[str, ...] = DESTROY
    repair: tuple[str, ...] = REPAIR
    adaptive: bool = True
    local_search: bool = True
    swap_tries: int = 20
    init_key: str = "ratio"
    seed: int = 0


SA_CONFIG = dict(destroy=("random",), repair=("greedy",), adaptive=False, local_search=False)


@dataclass
class AlnsResult:
    solution: Solution
    evaluation: Evaluation
    best_profit: float
    initial_profit: float
    iterations: int
    runtime: float
    history: dict = field(repr=False, default_factory=dict)  # 반복별 기록
    weights: dict = field(repr=False, default_factory=dict)  # 세그먼트별 연산자 가중치


class _Index:
    """궤도별 (요청, 시간창) 목록."""

    def __init__(self, instance: Instance):
        self.by_orbit: dict[int, list[tuple[Task, Window]]] = defaultdict(list)
        for t in instance.tasks:
            for w in t.windows:
                self.by_orbit[w.orbit].append((t, w))

    def candidates(self, schedule: Schedule, orbits: set[int]) -> dict:
        """건드린 궤도에 시간창이 있는, 아직 안 넣은 요청 -> 그 궤도들의 시간창 목록."""
        out: dict = {}
        for k in orbits:
            for t, w in self.by_orbit.get(k, ()):
                if t.id not in schedule.by_task:
                    out.setdefault(t.id, (t, []))[1].append(w)
        return out


# ---------- destroy: 일정에서 k개를 빼고, 건드린 궤도를 돌려준다 ----------

def _remove(schedule: Schedule, positions) -> set[int]:
    ids = [schedule.obs[i].task_id for i in positions]
    orbits = {schedule._orbits[i] for i in positions}
    for task_id in ids:
        schedule.remove(task_id)
    return orbits


def _destroy_random(schedule, k, rng, index):
    return _remove(schedule, rng.choice(len(schedule), size=k, replace=False))


def _destroy_worst(schedule, k, rng, index):
    """이익이 낮은 촬영을 주로 뺀다 (무작위성을 섞는다)."""
    prio = np.array([schedule.instance.task(o.task_id).priority for o in schedule.obs])
    order = np.argsort(prio + rng.uniform(0, 3, size=len(prio)), kind="stable")
    return _remove(schedule, order[:k])


def _destroy_orbit(schedule, k, rng, index):
    """못 넣은 요청의 이익이 많이 몰린 궤도를 통째로 비운다."""
    demand: dict[int, float] = defaultdict(float)
    for orbit, pairs in index.by_orbit.items():
        demand[orbit] = sum(t.priority for t, _ in pairs if t.id not in schedule.by_task)
    used = sorted(set(schedule._orbits))
    w = np.array([demand[o] + 1.0 for o in used])
    picked: list[int] = []
    for orbit in rng.choice(used, size=len(used), replace=False, p=w / w.sum()):
        picked.extend(i for i, o in enumerate(schedule._orbits) if o == orbit)
        if len(picked) >= k:
            break
    return _remove(schedule, picked)


def _destroy_related(schedule, k, rng, index):
    """무작위로 고른 촬영과 시간이 가까운 촬영들을 함께 뺀다."""
    starts = np.array(schedule._starts)
    seed = starts[rng.integers(len(starts))]
    return _remove(schedule, np.argsort(np.abs(starts - seed), kind="stable")[:k])


_DESTROY = {"random": _destroy_random, "worst": _destroy_worst, "orbit": _destroy_orbit, "related": _destroy_related}


# ---------- repair: 건드린 궤도에서 넣을 수 있는 요청을 다시 넣는다 ----------

def _insert_first(schedule: Schedule, task: Task, windows) -> bool:
    for w in windows:
        t = schedule.earliest_start(task, w)
        if t is not None:
            schedule.insert(task, w, t)
            return True
    return False


def _repair_greedy(schedule, cands, rng):
    for task, windows in sorted(cands.values(), key=lambda c: (-c[0].priority, c[0].duration)):
        _insert_first(schedule, task, windows)


def _repair_regret(schedule, cands, rng):
    """넣을 수 있는 자리가 적은 요청부터 넣는다. 자리가 같으면 이익이 큰 것부터."""
    scored = []
    for task, windows in cands.values():
        options = sum(schedule.feasible_starts(task, w).size > 0 for w in windows)
        if options:
            scored.append((options, -task.priority, str(task.id), task, windows))
    for _, _, _, task, windows in sorted(scored, key=lambda x: x[:3]):
        _insert_first(schedule, task, windows)


def _repair_slack(schedule, cands, rng):
    """이익이 큰 요청부터, 전력 여유가 가장 많은 궤도의 시간창에 넣는다."""
    for task, windows in sorted(cands.values(), key=lambda c: (-c[0].priority, c[0].duration)):
        _insert_first(schedule, task, sorted(windows, key=lambda w: (schedule.power[w.orbit], w.start)))


_REPAIR = {"greedy": _repair_greedy, "regret": _repair_regret, "slack": _repair_slack}


def _swap_search(schedule: Schedule, cands, tries: int) -> None:
    """못 넣은 요청을, 같은 궤도의 이익이 더 낮은 촬영 하나와 바꿔 본다."""
    inst = schedule.instance
    left = [c for c in cands.values() if c[0].id not in schedule.by_task]
    for task, windows in sorted(left, key=lambda c: -c[0].priority)[:tries]:
        done = False
        for w in windows:
            victims = [
                (inst.task(o.task_id).priority, i)
                for i, (o, orbit) in enumerate(zip(schedule.obs, schedule._orbits))
                if orbit == w.orbit and inst.task(o.task_id).priority < task.priority
            ]
            for _, i in sorted(victims)[:3]:
                old = schedule.obs[i]
                old_task = inst.task(old.task_id)
                old_window = old_task.windows[old.window]
                schedule.remove(old.task_id)
                t = schedule.earliest_start(task, w)
                if t is not None:
                    schedule.insert(task, w, t)
                    schedule.try_insert(old_task)  # 뺀 요청은 다른 자리가 있으면 다시 넣는다
                    done = True
                    break
                schedule.insert(old_task, old_window, old.start)
            if done:
                break


def _pick(rng, names, weights):
    w = np.array([weights[n] for n in names])
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def solve(instance: Instance, config: AlnsConfig | None = None, **overrides) -> AlnsResult:
    cfg = config or AlnsConfig(**overrides)
    rng = np.random.default_rng(cfg.seed)
    index = _Index(instance)
    t0 = time.time()

    cur = greedy_schedule(instance, cfg.init_key)
    best = cur.copy()
    initial = cur.profit
    temp0 = max(cfg.accept_worse * max(cur.profit, 1.0) / math.log(2.0), 1e-9)

    w_d = {n: 1.0 for n in cfg.destroy}
    w_r = {n: 1.0 for n in cfg.repair}
    s_d: dict[str, float] = defaultdict(float)
    s_r: dict[str, float] = defaultdict(float)
    n_d: dict[str, int] = defaultdict(int)
    n_r: dict[str, int] = defaultdict(int)
    hist = {k: [] for k in ("time", "current", "best", "candidate", "destroy", "repair", "accepted")}
    weights = {"iteration": [], "destroy": [], "repair": []}

    it = 0
    while True:
        elapsed = time.time() - t0
        if elapsed >= cfg.time_limit or (cfg.max_iters is not None and it >= cfg.max_iters):
            break
        if len(cur) == 0:
            break
        frac = it / cfg.max_iters if cfg.max_iters is not None else elapsed / cfg.time_limit
        temp = temp0 * cfg.t_end_ratio ** min(frac, 1.0)

        d = _pick(rng, cfg.destroy, w_d)
        r = _pick(rng, cfg.repair, w_r)
        cand = cur.copy()
        k = int(rng.integers(1, max(2, int(cfg.q * len(cand)) + 1)))
        orbits = _DESTROY[d](cand, min(k, len(cand)), rng, index)
        cands = index.candidates(cand, orbits)
        _REPAIR[r](cand, cands, rng)
        if cfg.local_search:
            _swap_search(cand, cands, cfg.swap_tries)

        delta = cand.profit - cur.profit
        accepted = delta >= 0 or rng.random() < math.exp(delta / temp)
        score = 0.0
        if cand.profit > best.profit + 1e-9:
            score = cfg.scores[0]
            best = cand.copy()
        elif delta > 1e-9:
            score = cfg.scores[1]
        elif accepted:
            score = cfg.scores[2]
        if accepted:
            cur = cand

        s_d[d] += score
        s_r[r] += score
        n_d[d] += 1
        n_r[r] += 1
        it += 1
        hist["time"].append(time.time() - t0)
        hist["current"].append(cur.profit)
        hist["best"].append(best.profit)
        hist["candidate"].append(cand.profit)
        hist["destroy"].append(d)
        hist["repair"].append(r)
        hist["accepted"].append(bool(accepted))

        if it % cfg.segment == 0:
            if cfg.adaptive:
                for w, s, n in ((w_d, s_d, n_d), (w_r, s_r, n_r)):
                    for name in w:
                        if n[name]:
                            w[name] = max(0.05, (1 - cfg.rho) * w[name] + cfg.rho * s[name] / n[name])
            weights["iteration"].append(it)
            weights["destroy"].append(dict(w_d))
            weights["repair"].append(dict(w_r))
            s_d.clear(); s_r.clear(); n_d.clear(); n_r.clear()

    solution = best.solution()
    return AlnsResult(
        solution=solution,
        evaluation=evaluate(instance, solution),
        best_profit=best.profit,
        initial_profit=initial,
        iterations=it,
        runtime=time.time() - t0,
        history=hist,
        weights=weights,
    )
