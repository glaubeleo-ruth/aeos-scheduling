"""LR-DP: 라그랑주 가격 + 위성별 경로 DP. 상한과 가능해를 함께 낸다.

두 제약에 가격을 붙여 목적함수로 옮긴다.
- 요청은 한 번만: 요청 i의 가격 λ_i ≥ 0
- 궤도당 촬영 한도 K: 궤도 o의 가격 μ_o ≥ 0. 경로 DP는 궤도 개수를 세지만 겹치는 궤도 사이를 오가면 다시 세므로
  (path_dp.py), 실제 한도 위반은 이 가격이 막는다

    L(λ, μ) = Σ_i λ_i + K Σ_o μ_o + DP(w),   w_v = p_v - λ_{i(v)} - μ_{o(v)}

어떤 λ, μ ≥ 0이든 L은 원래 문제 (같은 Δt 격자)의 상한이다. DP는 위성마다 시간축 하나에서 정확히 푼다.

가격은 투영 부분 경사로 갱신한다. 부분 경사 g_i = 1 - (요청 i를 고른 횟수), g_o = K - (궤도 o의 촬영 수).
보폭은 Polyak 식 θ (L - LB) / ||g||²이고, 가격이 0이라 더 내려갈 수 없는 성분은 노름에서 뺀다.
상한이 patience번 연속 안 나아지면 θ를 반으로 줄인다.

가능해: 반복마다 나온 DP 해 (노드 0/1 벡터)의 지수 평균 x̄ = (1 - α) x̄ + α x를 들고 있다가, x̄가 큰 노드부터
실제 일정에 넣는다 (중복 요청, 한도 초과, 전환 위반은 건너뛰거나 같은 시간창의 가장 가까운 시각으로 옮긴다). 남은 요청은
탐욕으로 채운다. 부분 경사법의 DP 해 하나는 가격이 흔들리는 대로 크게 바뀌지만, 평균은 LP 완화의 원시해 쪽으로 모인다
(ergodic averaging, Volume 알고리즘의 원시 복원). 이 문제는 LP 완화가 거의 정수라서 평균을 반올림하면 최적에 가깝다.
평균이 쌓이기 전 (처음 몇 번)과 average=0일 때는 마지막 DP 해를 이익 순으로 넣는다. 끝에 남은 시간은 ALNS에 줄 수 있다.

E11의 라그랑주 방법은 궤도 부분 문제를 Gurobi로 풀어 60초에 1~2번밖에 못 돌았다. 여기서는 DP 한 번이 0.1~0.3초다.
주의: 상한은 Δt 격자 모형의 상한이다. 1초 격자의 진짜 최적해는 이보다 조금 클 수 있다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .evaluate import Evaluation, evaluate
from .greedy import greedy_schedule
from .instance import Instance, Solution
from .network import build_network
from .path_dp import PathDP
from .schedule import EPS, Schedule


@dataclass
class LRDPResult:
    solution: Solution
    evaluation: Evaluation
    best_profit: float  # 최선 가능해 (다듬기 포함)
    lagrange_profit: float  # 다듬기 전 최선 가능해
    upper_bound: float  # 가장 낮은 L
    gap: float  # (상한 - 최선) / 상한
    iterations: int
    runtime: float
    history: dict = field(repr=False, default_factory=dict)


def primal(instance: Instance, net, nodes: np.ndarray, index) -> Schedule:
    """DP가 고른 노드에서 가능해를 만든다. 이익이 큰 촬영부터 넣고, 못 넣으면 같은 시간창의 가장 가까운 시각을 쓴다."""
    from .alns import _repair_greedy

    sched = Schedule(instance)
    tasks = instance.tasks
    order = sorted(nodes.tolist(), key=lambda v: (-net.profit[v], net.start[v]))
    for v in order:
        task = tasks[int(net.task[v])]
        if task.id in sched.by_task:
            continue
        w = task.windows[int(net.window[v])]
        ts = sched.feasible_starts(task, w)
        if ts.size:
            sched.insert(task, w, float(ts[np.argmin(np.abs(ts - net.start[v]))]))
    _repair_greedy(sched, index.candidates(sched, set(index.by_orbit)), None, index)
    return sched


def round_average(instance: Instance, net, xbar: np.ndarray, index, by_profit: bool = False) -> Schedule:
    """평균 x̄가 큰 노드부터 (by_profit이면 x̄ × 이익이 큰 노드부터, 같으면 이익 큰 것) 넣고 탐욕으로 채운다."""
    from .alns import _repair_greedy

    sched = Schedule(instance)
    tasks = instance.tasks
    cand = np.flatnonzero(xbar > 1e-3)
    key = xbar[cand] * net.profit[cand] if by_profit else xbar[cand]
    for v in cand[np.lexsort((-net.profit[cand], -key))]:
        task = tasks[int(net.task[v])]
        if task.id in sched.by_task:
            continue
        w = task.windows[int(net.window[v])]
        ts = sched.feasible_starts(task, w)
        if ts.size:
            sched.insert(task, w, float(ts[np.argmin(np.abs(ts - net.start[v]))]))
    _repair_greedy(sched, index.candidates(sched, set(index.by_orbit)), None, index)
    return sched


def solve(
    instance: Instance,
    *,
    time_limit: float = 60.0,
    dt: float = 10.0,
    polish_share: float = 0.0,
    theta0: float = 1.0,
    patience: int = 5,
    primal_every: int = 3,
    deflect: float = 0.5,
    average: float = 0.1,
    warmup: int = 6,
    threads: int | None = None,
    seed: int = 0,
    network=None,
    callback=None,
) -> LRDPResult:
    """time_limit 중 (1 - polish_share)는 가격 반복, 나머지는 최선 가능해에서 시작한 ALNS. threads: numba 스레드 수.

    deflect: 0보다 크면 방향 d = g + deflect * d_이전 (지그재그를 줄이는 굴절 부분 경사).
    average: DP 해 평균의 가중치 α (0이면 평균을 쓰지 않는다). warmup번째 반복부터 가능해를 평균에서 만든다
    (x̄ 순서와 x̄ × 이익 순서를 번갈아).
    callback: 반복마다 callback(it, nodes, xbar, best, L, ub)를 부른다 (탐색 과정 그림용). 기본은 부르지 않는다.
    기본값 (다듬기 없음, 가능해는 3번에 한 번, deflect 0.5)은 24h S16 60초에서 잠정으로 고른 것이다. 굴절 없이는 상한이
    최적값보다 2% 위에서 멈추고, 0.5로 0.13%까지 내려온다. ALNS 다듬기는 이 칸에서 해를 개선하지 못했다.
    평균 반올림 (average 0.1)은 24h S16 0시·24시 시작에서 60초 해를 0.6~0.9%p 올렸다 (E16). 0.1과 반복 번호 가중 평균은 비슷했다.
    """
    import numba

    from .alns import _Index, solve as alns_solve

    t0 = time.time()
    old_threads = numba.get_num_threads()
    if threads is not None:
        numba.set_num_threads(threads)
    try:
        net = network if network is not None else build_network(instance, dt)
        dp = PathDP(net)
        index = _Index(instance)
        build_s = time.time() - t0
        lag_end = t0 + (1.0 - polish_share) * time_limit

        best = greedy_schedule(instance, "ratio")
        n_tasks, n_orb, K = instance.n_tasks, dp.orbit_ids.size, dp.K
        lam = np.zeros(n_tasks)
        mu = np.zeros(n_orb)
        profit = net.profit.astype(float)
        ub, theta, stall, it = float("inf"), theta0, 0, 0
        d_t, d_o = np.zeros(n_tasks), np.zeros(n_orb)
        xbar = np.zeros(net.n_nodes)
        n_round = 0
        dp_s = primal_s = 0.0
        hist = {k: [] for k in ("time", "L", "upper", "lower", "theta", "dup_tasks", "over_orbits")}
        hist["time"].append(time.time() - t0)
        hist["L"].append(None)
        hist["upper"].append(None)
        hist["lower"].append(best.profit)
        hist["theta"].append(theta)
        hist["dup_tasks"].append(None)
        hist["over_orbits"].append(None)
        while time.time() < lag_end:
            ta = time.time()
            r = dp.solve(profit - lam[net.task] - mu[dp.orb])
            dp_s += time.time() - ta
            L = lam.sum() + K * mu.sum() + r.total
            it += 1
            if L < ub - EPS:
                ub, stall = L, 0
            else:
                stall += 1
                if stall >= patience:
                    theta, stall = theta / 2.0, 0
            c_task = np.bincount(net.task[r.nodes], minlength=n_tasks)
            c_orb = np.bincount(dp.orb[r.nodes], minlength=n_orb)
            if average > 0:
                xbar *= 1.0 - average
                xbar[r.nodes] += average
            if it % primal_every == 0 or it == 1:
                ta = time.time()
                if average > 0 and it >= warmup:
                    cand = round_average(instance, net, xbar, index, by_profit=bool(n_round % 2))
                    n_round += 1
                else:
                    cand = primal(instance, net, r.nodes, index)
                primal_s += time.time() - ta
                if cand.profit > best.profit + EPS:
                    best = cand
            hist["time"].append(time.time() - t0)
            hist["L"].append(L)
            hist["upper"].append(ub)
            hist["lower"].append(best.profit)
            hist["theta"].append(theta)
            hist["dup_tasks"].append(int((c_task > 1).sum()))
            hist["over_orbits"].append(int((c_orb > K).sum()))
            if callback is not None:
                callback(it, r.nodes, xbar, best, L, ub)
            g_t = 1.0 - c_task
            g_o = K - c_orb.astype(float)
            g_t[(lam <= 0) & (g_t > 0)] = 0.0  # 가격이 0이고 더 내릴 쪽이면 움직이지 않는다
            g_o[(mu <= 0) & (g_o > 0)] = 0.0
            if not (g_t.any() or g_o.any()) or ub - best.profit <= EPS:
                break  # 완화 해가 가능하거나 이미 최적
            d_t, d_o = g_t + deflect * d_t, g_o + deflect * d_o
            norm = float(d_t @ d_t + d_o @ d_o)
            step = theta * (L - best.profit) / norm
            lam = np.maximum(0.0, lam - step * d_t)
            mu = np.maximum(0.0, mu - step * d_o)
    finally:
        numba.set_num_threads(old_threads)

    lag_profit = best.profit
    sol, prof = best.solution(), best.profit
    left = time_limit - (time.time() - t0)
    if polish_share > 0 and left > 1.0:
        a = alns_solve(instance, time_limit=left, seed=seed, initial=sol)
        if a.best_profit > prof + EPS:
            sol, prof = a.solution, a.best_profit
        off = time.time() - t0 - a.runtime  # ALNS 기록의 시각을 LR-DP 시작부터로 바꾼다
        for t, b in zip(a.history.get("time", []), a.history.get("best", [])):
            hist["time"].append(off + t)
            hist["lower"].append(max(b, lag_profit))
            for k in ("L", "upper", "theta", "dup_tasks", "over_orbits"):
                hist[k].append(hist[k][-1])
    return LRDPResult(
        solution=sol,
        evaluation=evaluate(instance, sol),
        best_profit=prof,
        lagrange_profit=lag_profit,
        upper_bound=ub,
        gap=(ub - prof) / ub if ub not in (0.0, float("inf")) else float("nan"),
        iterations=it,
        runtime=time.time() - t0,
        history={**hist, "build_s": build_s, "dp_s": dp_s, "primal_s": primal_s, "lam": lam, "mu": mu},
    )
