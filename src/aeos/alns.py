"""ALNS (적응형 대규모 이웃 탐색). 단계 3.

가능해만 유지한다. 한 반복은 destroy(일부 제거) -> repair(다시 채움) -> 국소 탐색(교환) -> 담금질 수락.
연산자는 성과에 따라 가중치가 바뀐다. adaptive=False이고 연산자를 하나씩만 주면 단순 담금질(SA)이 된다.

속도를 위해 repair는 destroy가 건드린 궤도에 시간창이 있는 요청만 다시 넣어 본다.
"""
from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .evaluate import Evaluation, evaluate
from .greedy import greedy_schedule
from .instance import Instance, Solution, Task, Window
from .schedule import EPS, Schedule, from_solution
from .transition import transition_time_array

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
    initial: Solution | None = None  # 주면 탐욕 대신 이 해에서 시작한다 (예: 라그랑주 휴리스틱의 해)
    seed: int = 0
    # 정체 때 궤도 훑기: 최고해가 이만큼 반복 동안 안 바뀌면 지금 해의 궤도를 sweep_orbits개 정확히 다시 푼다.
    # None이면 쓰지 않는다. 궤도 MIP는 Gurobi가 있을 때 Δt=orbit_dt초 격자로 푼다 (없으면 라벨 DP)
    orbit_sweep_after: int | None = 100
    sweep_orbits: int = 10
    orbit_dt: float = 5.0


SA_CONFIG = dict(destroy=("random",), repair=("greedy",), adaptive=False, local_search=False, orbit_sweep_after=None)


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


def _repair_greedy(schedule, cands, rng, index=None):
    for task, windows in sorted(cands.values(), key=lambda c: (-c[0].priority, c[0].duration)):
        _insert_first(schedule, task, windows)


def _repair_regret(schedule, cands, rng, index=None):
    """넣을 수 있는 자리가 적은 요청부터 넣는다. 자리가 같으면 이익이 큰 것부터."""
    scored = []
    for task, windows in cands.values():
        options = sum(schedule.feasible_starts(task, w).size > 0 for w in windows)
        if options:
            scored.append((options, -task.priority, str(task.id), task, windows))
    for _, _, _, task, windows in sorted(scored, key=lambda x: x[:3]):
        _insert_first(schedule, task, windows)


def _repair_slack(schedule, cands, rng, index=None):
    """이익이 큰 요청부터, 전력 여유가 가장 많은 궤도의 시간창에 넣는다."""
    for task, windows in sorted(cands.values(), key=lambda c: (-c[0].priority, c[0].duration)):
        _insert_first(schedule, task, sorted(windows, key=lambda w: (schedule.power[w.orbit], w.start)))


def _orbit_best(schedule: Schedule, pairs, max_labels: int):
    """궤도 하나의 촬영 조합을 라벨 DP로 고른다. schedule에는 이 궤도의 촬영이 없어야 한다.

    pairs: 이 궤도의 (요청, 시간창) 후보. 각 후보는 앞 촬영이 끝난 뒤 가장 이른 가능 시각에 놓는다.
    전력·데이터 한도와 앞뒤 궤도의 고정 촬영과의 전환 시간을 지킨다.
    반환: (이익, [(요청, 시간창, 시작 시각), ...]) 또는 None (가능한 조합이 없을 때).
    """
    inst = schedule.instance
    ag = inst.agility
    lo = min(w.start for _, w in pairs)
    hi = max(w.end for _, w in pairs)
    k = bisect_left(schedule._starts, lo)
    if k > 0:
        end0, att0 = schedule._ends[k - 1], schedule._att_end[k - 1]
    elif inst.initial_attitude is not None:
        end0, att0 = 0.0, np.asarray(inst.initial_attitude)
    else:
        end0, att0 = -math.inf, None
    # 고정 촬영: 이 궤도 시간 안에 있는 다른 궤도의 촬영들과, 그 뒤 첫 촬영. 순서대로 모두 지나가야 한다
    j = k
    while j < len(schedule.obs) and schedule._starts[j] < hi:
        j += 1
    j = min(j + 1, len(schedule.obs))
    fixed = [(schedule._starts[i], schedule._ends[i], schedule._att_start[i], schedule._att_end[i]) for i in range(k, j)]

    cands = []
    for task, w in pairs:
        last = w.end - task.duration
        if last < w.start - EPS:
            continue
        ts = np.unique(np.concatenate(([w.start], np.arange(math.ceil(w.start), math.floor(last + EPS) + 1.0))))
        ts = ts[ts <= last + EPS]
        a0 = np.column_stack([np.interp(ts, w.times, a) for a in (w.roll, w.pitch, w.yaw)])
        a1 = np.column_stack([np.interp(ts + task.duration, w.times, a) for a in (w.roll, w.pitch, w.yaw)])
        cands.append((task, w, ts, a0, a1))

    def reach(end, att, t, att_t):
        """끝 시각 end, 자세 att에서 시각 t, 자세 att_t의 촬영을 시작할 수 있나."""
        if att is None:
            return end <= t + EPS
        return end + float(transition_time_array(np.abs(att_t - att).sum(), ag)) <= t + EPS

    def earliest(c, end, att):
        task, w, ts, a0, a1 = c
        m = ts >= end - EPS if att is None else (
            end + transition_time_array(np.abs(a0 - att).sum(axis=1), ag) <= ts + EPS)
        i = int(np.argmax(m))
        return i if m[i] else None

    # 라벨: (이익, 끝 시각, 끝 자세, 전력, 데이터, 고른 요청 id들, 고른 것들, 다음 고정 촬영 번호, 마지막 표지)
    frontier = [(0.0, end0, att0, 0.0, 0.0, frozenset(), (), 0, None)]
    finished = []
    while frontier:
        new = []
        for lab in frontier:
            profit, end, att, pw, dt, ids, chosen, fi, _ = lab
            if fi == len(fixed):
                finished.append(lab)
            else:  # 다음 고정 촬영으로 넘어간다
                fs, fe, fa0, fa1 = fixed[fi]
                if reach(end, att, fs, fa0):
                    new.append((profit, fe, fa1, pw, dt, ids, chosen, fi + 1, ("fixed", fi)))
            for c in cands:
                task, w, ts, a0, a1 = c
                if task.id in ids or ts[-1] < end - EPS:
                    continue
                if pw + task.power > inst.power_per_orbit + EPS or dt + task.data > inst.storage_per_orbit + EPS:
                    continue
                i = earliest(c, end, att)
                if i is None:
                    continue
                t = float(ts[i])
                if fi < len(fixed) and not reach(t + task.duration, a1[i], fixed[fi][0], fixed[fi][2]):
                    continue  # 다음 고정 촬영 전에 끝나고 돌아갈 수 있어야 한다
                new.append((profit + task.priority, t + task.duration, a1[i], pw + task.power, dt + task.data,
                            ids | {task.id}, chosen + ((task, w, t),), fi, task.id))
        # 지배 제거: 같은 (다음 고정 촬영, 마지막 표지)끼리, 이익이 크거나 같고 끝이 이르거나 같고 자원을 덜 쓰면 남긴다.
        # 무리마다 max_labels개까지만 남긴다 (무리 전체를 한 줄로 자르면 이익이 0인 '고정 촬영 지나가기' 라벨이 잘린다)
        new.sort(key=lambda l: (-l[0], l[1]))
        kept, groups = [], defaultdict(list)
        for lab in new:
            g = groups[(lab[7], lab[8])]
            if len(g) >= max_labels or any(
                    o[0] >= lab[0] - EPS and o[1] <= lab[1] + EPS and o[3] <= lab[3] + EPS and o[4] <= lab[4] + EPS
                    for o in g):
                continue
            g.append(lab)
            kept.append(lab)
        frontier = kept

    if not finished:
        return None
    best = max(finished, key=lambda l: l[0])
    return best[0], list(best[6])


_GRB = {}  # 프로세스마다 Gurobi 환경 하나 (만들 때 라이선스 확인이 느리다)


def _orbit_best_mip(schedule: Schedule, pairs, dt: float, time_limit: float = 5.0):
    """궤도 하나를 충돌 쌍 MIP(Δt 격자)로 정확히 푼다. Gurobi가 없으면 None.

    time_limit초 안에 못 풀면 그때까지의 최선해를 돌려준다 (궤도에 촬영이 수십 장이면 오래 걸린다, E10).

    다른 궤도의 고정 촬영은 모형에 넣지 않는다. 대신 _repair_orbit이 넣을 때 하나씩 검사한다.
    """
    try:
        import gurobipy as gp
    except ImportError:
        return None
    from dataclasses import replace

    from .mip import solve as mip_solve

    if "env" not in _GRB:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        _GRB["env"] = env
    by_id: dict = {}
    for task, w in pairs:
        by_id.setdefault(task.id, (task, []))[1].append(w)
    sub = replace(schedule.instance, tasks=tuple(replace(t, windows=tuple(ws)) for t, ws in by_id.values()),
                  name="orbit")
    r = mip_solve(sub, "conflict", dt=dt, threads=1, env=_GRB["env"], time_limit=max(time_limit, 0.01))
    chosen = []
    for o in r.solution.observations:
        task, ws = by_id[o.task_id]
        w = next(w for w in ws if w.index == o.window)  # Observation.window는 원래 요청 안의 시간창 번호다
        chosen.append((task, w, o.start))
    return sum(t.priority for t, _, _ in chosen), sorted(chosen, key=lambda c: c[2])


def _reopt_orbit(schedule: Schedule, index: "_Index", k: int, dt: float = 5.0, max_labels: int = 4,
                 time_limit: float = 5.0) -> float:
    """궤도 k의 촬영을 모두 빼고 최선의 조합으로 다시 채운다. 늘어난 이익을 돌려준다 (못 고치면 0).

    Gurobi가 있으면 궤도 MIP(Δt=dt초)로, 없으면 라벨 DP로 푼다.
    새 조합은 지금 일정에 하나씩 넣으며 검사하고, 못 넣거나 이익이 줄면 원래대로 되돌린다.
    """
    old = [(o, schedule.instance.task(o.task_id)) for o, ob in zip(schedule.obs, schedule._orbits) if ob == k]
    old_profit = sum(t.priority for _, t in old)
    for o, _ in old:
        schedule.remove(o.task_id)
    pairs = [(t, w) for t, w in index.by_orbit.get(k, ()) if t.id not in schedule.by_task]
    res = None
    if pairs:
        res = _orbit_best_mip(schedule, pairs, dt, time_limit)
        if res is None:
            res = _orbit_best(schedule, pairs, max_labels)
    ok = res is not None and res[0] >= old_profit - EPS
    done = []
    if ok:
        for task, w, t in res[1]:
            ts = schedule.feasible_starts(task, w)
            if not np.any(np.abs(ts - t) <= EPS):
                ok = False
                break
            schedule.insert(task, w, t)
            done.append(task.id)
    if not ok:  # 되돌린다
        for task_id in done:
            schedule.remove(task_id)
        for o, t in old:
            schedule.insert(t, t.windows[o.window], o.start)
        return 0.0
    return res[0] - old_profit


def _repair_orbit(schedule, cands, rng, index, max_orbits: int = 1):
    """건드린 궤도 중 몇 개를 골라 _reopt_orbit으로 다시 채운다. 남은 후보는 탐욕으로 채운다.

    우선순위 순 탐욕 수리는 같은 조합을 다시 만들어 고원에 갇힌다 (experiment.md, 2026-11-17).
    한 번에 약 1초가 들어 기본 수리 목록에는 넣지 않는다. 기본은 정체 때의 궤도 훑기(solve의 orbit_sweep_after)다.
    """
    orbits = sorted({w.orbit for _, ws in cands.values() for w in ws})
    if orbits:
        for k in sorted(int(x) for x in rng.choice(orbits, size=min(max_orbits, len(orbits)), replace=False)):
            _reopt_orbit(schedule, index, k)
    _repair_greedy(schedule, cands, rng, index)


def _orbit_sweep(schedule: Schedule, index: "_Index", n_orbits: int, deadline: float, dt: float) -> list[int]:
    """못 넣은 요청의 이익이 많이 남은 궤도부터 n_orbits개를 차례로 다시 푼다. 고친 궤도 목록을 돌려준다."""
    demand: dict[int, float] = defaultdict(float)
    for orbit, pairs in index.by_orbit.items():
        demand[orbit] = sum(t.priority for t, _ in pairs if t.id not in schedule.by_task)
    changed = []
    for k in sorted(demand, key=lambda o: -demand[o])[:n_orbits]:
        if time.time() >= deadline:
            break
        if _reopt_orbit(schedule, index, k, dt, time_limit=min(5.0, deadline - time.time())) > EPS:
            changed.append(k)
    return changed


_REPAIR = {"greedy": _repair_greedy, "regret": _repair_regret, "slack": _repair_slack, "orbit": _repair_orbit}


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

    cur = greedy_schedule(instance, cfg.init_key) if cfg.initial is None else from_solution(instance, cfg.initial)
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
    sweeps = {"iteration": [], "time": [], "before": [], "after": [], "orbits": []}

    it = 0
    last_best_it = 0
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
        _REPAIR[r](cand, cands, rng, index)
        if cfg.local_search:
            _swap_search(cand, cands, cfg.swap_tries)

        delta = cand.profit - cur.profit
        accepted = delta >= 0 or rng.random() < math.exp(delta / temp)
        score = 0.0
        if cand.profit > best.profit + 1e-9:
            score = cfg.scores[0]
            best = cand.copy()
            last_best_it = it + 1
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

        if cfg.orbit_sweep_after is not None and it - last_best_it >= cfg.orbit_sweep_after:
            # 정체: 지금 해의 궤도 조합을 정확히 다시 고른다. 나빠지지 않으므로 그대로 받아들인다
            before = cur.profit
            changed = _orbit_sweep(cur, index, cfg.sweep_orbits, t0 + cfg.time_limit, cfg.orbit_dt)
            if changed:
                _repair_greedy(cur, index.candidates(cur, set(changed)), rng, index)
            if cur.profit > best.profit + 1e-9:
                best = cur.copy()
            sweeps["iteration"].append(it)
            sweeps["time"].append(time.time() - t0)
            sweeps["before"].append(before)
            sweeps["after"].append(cur.profit)
            sweeps["orbits"].append(changed)
            last_best_it = it

    solution = best.solution()
    return AlnsResult(
        solution=solution,
        evaluation=evaluate(instance, solution),
        best_profit=best.profit,
        initial_profit=initial,
        iterations=it,
        runtime=time.time() - t0,
        history={**hist, "sweeps": sweeps},
        weights=weights,
    )
