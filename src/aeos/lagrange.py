"""라그랑주 분해 휴리스틱. 상한(증명된 갭)과 가능해를 함께 낸다.

궤도와 궤도를 잇는 제약은 "요청은 많아야 한 번" 하나뿐이다 (궤도별 자원 한도는 궤도 안의 제약이다).
이 제약에 승수 λ_i ≥ 0을 붙여 목적함수로 옮기고, 궤도 경계의 전환 시간 제약도 버리면 문제가 궤도별로 쪼개진다.

    L(λ) = Σ_k max_{y ∈ 궤도 k의 가능해} Σ_v (p_i(v) - λ_i(v)) y_v  +  Σ_i λ_i

어떤 λ ≥ 0이든 L(λ)는 원래 문제(같은 Δt 격자)의 상한이다. 궤도 부분문제는 충돌 쌍 MIP로 푼다.
모형은 궤도마다 한 번만 만들고, 반복마다 목적계수만 바꿔 다시 푼다. 부분문제를 시간 안에 못 풀면
그 MIP의 상한(ObjBound)을 대신 더하므로 L(λ)는 여전히 상한이다.

λ는 부분 경사(subgradient)로 갱신한다: g_i = (요청 i를 고른 궤도 수) - 1, 보폭은 Polyak 식
θ (L - LB) / ||g||². 상한이 patience번 연속 안 나아지면 θ를 반으로 줄인다.

가능해: 매 반복 궤도별 해를 합친다. 중요도가 큰 촬영부터 실제 일정에 넣어 보고 (중복 요청, 궤도 경계의
전환 시간 위반은 건너뛴다) 남은 요청은 탐욕으로 채운다. 끝에 남은 시간은 최선 가능해에서 시작한 ALNS에 준다.

주의: 상한은 Δt 격자 모형의 상한이다. 1초 격자의 진짜 최적해는 이보다 조금 클 수 있다 (E9에서 1점 이내).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from .evaluate import Evaluation, evaluate
from .greedy import greedy_schedule
from .instance import Instance, Solution
from .network import build_network
from .schedule import EPS, Schedule


@dataclass
class LagrangeResult:
    solution: Solution
    evaluation: Evaluation
    best_profit: float  # 최선 가능해의 이익 (ALNS 다듬기 포함)
    lagrange_profit: float  # 다듬기 전, 라그랑주 단계에서 찾은 최선 가능해의 이익
    upper_bound: float  # 가장 낮은 L(λ)
    gap: float  # (상한 - 최선) / 상한
    iterations: int
    runtime: float
    n_orbits: int
    history: dict = field(repr=False, default_factory=dict)


class _Orbit:
    """궤도 하나의 충돌 쌍 MIP. 목적계수만 바꿔 가며 다시 푼다."""

    def __init__(self, instance: Instance, pairs, dt: float, env, gp, threads: int):
        from .mip import _build_conflict

        by_id: dict = {}
        for task, w in pairs:
            by_id.setdefault(task.id, (task, []))[1].append(w)
        self.tasks = [t for t, _ in by_id.values()]
        self.windows = {t.id: ws for t, ws in by_id.values()}
        sub = replace(instance, tasks=tuple(replace(t, windows=tuple(ws)) for t, ws in by_id.values()), name="orbit")
        self.net = build_network(sub, dt)
        self.m = gp.Model("orbit", env=env)
        self.y = _build_conflict(self.m, gp, self.net)
        self.m.Params.Threads = threads
        self.m.Params.MIPGap = 1e-6
        self.m.update()
        self.task_ids = [self.tasks[int(i)].id for i in self.net.task]  # 노드별 요청 id
        self.gp = gp

    def solve(self, lam: dict, time_limit: float):
        """반환: (상한 기여, 고른 (요청 id, 시간창, 시작 시각) 목록, 가중 이익)."""
        if self.net.n_nodes == 0:
            return 0.0, [], 0.0
        obj = self.net.profit - np.array([lam.get(t, 0.0) for t in self.task_ids])
        self.y.Obj = obj
        self.m.Params.TimeLimit = max(time_limit, 0.01)
        self.m.optimize()
        if self.m.SolCount == 0:
            return max(0.0, float(self.m.ObjBound)), [], 0.0
        x = self.y.X
        chosen = []
        for v in np.flatnonzero(x > 0.5):
            o = self.net.observation(int(v))
            w = next(w for w in self.windows[o.task_id] if w.index == o.window)
            chosen.append((o.task_id, w, o.start))
        bound = float(self.m.ObjBound) if self.m.Status != self.gp.GRB.OPTIMAL else float(self.m.ObjVal)
        return max(0.0, bound), chosen, float(self.m.ObjVal)


def _primal(instance: Instance, picks, index) -> Schedule:
    """궤도별 해를 합쳐 가능해를 만든다. picks: [(요청 id, 시간창, 시작 시각), ...]."""
    from .alns import _repair_greedy

    sched = Schedule(instance)
    for task_id, w, t in sorted(picks, key=lambda c: (-instance.task(c[0]).priority, c[2])):
        task = instance.task(task_id)
        if task_id in sched.by_task:
            continue
        ts = sched.feasible_starts(task, w)
        if ts.size == 0:
            continue
        sched.insert(task, w, float(ts[np.argmin(np.abs(ts - t))]))  # 같은 시각이 안 되면 가장 가까운 시각
    _repair_greedy(sched, index.candidates(sched, set(index.by_orbit)), None, index)
    return sched


def solve(
    instance: Instance,
    *,
    time_limit: float = 60.0,
    dt: float = 10.0,
    polish_share: float = 0.3,
    theta0: float = 2.0,
    patience: int = 3,
    sub_time_limit: float = 5.0,
    threads: int = 1,
    seed: int = 0,
) -> LagrangeResult:
    """time_limit 중 (1 - polish_share)는 라그랑주 반복, 나머지는 최선 가능해에서 시작한 ALNS 다듬기에 쓴다."""
    import gurobipy as gp

    from .alns import _Index, solve as alns_solve

    t0 = time.time()
    lag_end = t0 + (1.0 - polish_share) * time_limit
    index = _Index(instance)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    try:
        orbits = [_Orbit(instance, pairs, dt, env, gp, threads) for _, pairs in sorted(index.by_orbit.items())]
        build_s = time.time() - t0

        best = greedy_schedule(instance, "ratio")  # 하한의 출발점
        lam: dict = {}
        ub = float("inf")
        theta, stall = theta0, 0
        hist = {k: [] for k in ("time", "L", "upper", "lower", "theta", "violated")}
        it = 0
        while time.time() < lag_end:
            L = sum(lam.values())
            picks, count = [], {}
            for orb in orbits:
                left = lag_end - time.time()
                if left <= 0:
                    break
                b, chosen, _ = orb.solve(lam, min(sub_time_limit, left))
                L += b
                picks += chosen
                for task_id, _, _ in chosen:
                    count[task_id] = count.get(task_id, 0) + 1
            else:  # 모든 궤도를 풀었을 때만 L은 상한이다
                it += 1
                if L < ub - EPS:
                    ub, stall = L, 0
                else:
                    stall += 1
                    if stall >= patience:
                        theta, stall = theta / 2.0, 0
                cand = _primal(instance, picks, index)
                if cand.profit > best.profit + EPS:
                    best = cand
                # 부분 경사: 고른 궤도 수 - 1. λ > 0인데 아무도 안 고른 요청은 -1로 λ를 줄인다
                g = {i: c - 1.0 for i, c in count.items()}
                for i in lam:
                    g.setdefault(i, -1.0)
                norm = sum(v * v for v in g.values())
                hist["time"].append(time.time() - t0)
                hist["L"].append(L)
                hist["upper"].append(ub)
                hist["lower"].append(best.profit)
                hist["theta"].append(theta)
                hist["violated"].append(sum(1 for v in g.values() if v > 0))
                if norm == 0 or ub - best.profit <= EPS:
                    break  # 겹치는 요청이 없거나 이미 최적이다
                step = theta * (L - best.profit) / norm
                lam = {i: v for i in g if (v := max(0.0, lam.get(i, 0.0) + step * g[i])) > 0}
                continue
            break  # 시간이 다 되어 궤도를 다 못 풀었다
    finally:
        env.dispose()

    lag_profit = best.profit
    final = best
    left = time_limit - (time.time() - t0)
    if polish_share > 0 and left > 1.0:
        r = alns_solve(instance, time_limit=left, seed=seed, initial=best.solution())
        if r.best_profit > best.profit + EPS:
            sol, profit = r.solution, r.best_profit
        else:
            sol, profit = best.solution(), best.profit
    else:
        sol, profit = final.solution(), final.profit
    return LagrangeResult(
        solution=sol,
        evaluation=evaluate(instance, sol),
        best_profit=profit,
        lagrange_profit=lag_profit,
        upper_bound=ub,
        gap=(ub - profit) / ub if ub not in (0.0, float("inf")) else float("nan"),
        iterations=it,
        runtime=time.time() - t0,
        n_orbits=len(orbits),
        history={**hist, "build_s": build_s},
    )
