"""MIP를 품은 휴리스틱 (fix-and-optimize): 지금 해에서 한 시간 구간만 풀어 주고 나머지는 고정한 작은 MIP를 Gurobi로 푼다.

한 번의 이동:
1. 계획 기간의 [a, a + W) 구간 (위성 16대 모두의 현지 시각)에 시작하는 촬영을 "자유"로, 나머지를 "고정"으로 둔다
2. 후보 = 그 구간의 Δt 격자 노드 + 지금 해의 자유 촬영 (1초 시각 그대로). 고정 촬영이 이미 찍은 요청의 후보는 뺀다.
   앞뒤 고정 촬영과 자세 전환이 맞지 않는 후보도 뺀다
3. MIP: 최대화 Σ 우선순위 x
          요청마다 Σ x ≤ 1, 궤도마다 Σ 전력 x ≤ 한도 - 고정 촬영의 전력,
          같은 위성에서 함께 찍을 수 없는 후보 쌍마다 x_u + x_v ≤ 1 (앞 촬영 끝 + 전환 시간 > 뒤 촬영 시작)
   지금 해의 자유 촬영을 MIP start로 준다. 그래서 결과는 지금 해보다 나빠지지 않는다
4. 더 좋으면 자유 촬영을 MIP 해로 바꾼다. 일정표 (Schedule)가 넣을 때 모든 제약을 다시 확인한다

구간을 계획 기간 위로 밀어 가며 시간 한도까지 되풀이한다. 쌍마다 확인하는 충돌 모형은 경로 모형과 같은 해를 낸다 (E2에서 확인).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .evaluate import Evaluation, evaluate
from .instance import ORBIT_OFFSET, SATELLITE_OFFSET, Instance, Solution
from .schedule import EPS, Schedule, from_solution
from .transition import transition_time_array


@dataclass
class FixOptResult:
    solution: Solution
    evaluation: Evaluation
    best_profit: float
    initial_profit: float
    moves: int
    improved_moves: int
    runtime: float
    history: dict = field(default_factory=dict, repr=False)


def _candidates(inst: Instance, net, sched: Schedule, a: float, b: float):
    """구간 [a, b) (현지 시각)의 후보 노드와 고정 촬영. 후보는 배열의 dict, 자유 촬영은 task id 목록."""
    sat_of_node = net.orbit // ORBIT_OFFSET
    local = net.start - sat_of_node * SATELLITE_OFFSET
    free_ids, fixed_idx = [], []
    for k, o in enumerate(sched.obs):
        s = sched._orbits[k] // ORBIT_OFFSET
        t = o.start - s * SATELLITE_OFFSET
        (free_ids if a <= t < b else fixed_idx).append(o.task_id if a <= t < b else k)
    fixed_tasks = {sched.obs[k].task_id for k in fixed_idx}
    tid = {t.id: i for i, t in enumerate(inst.tasks)}
    fixed_ti = np.array([tid[x] for x in fixed_tasks], dtype=int)

    m = (local >= a) & (local < b)
    if fixed_ti.size:
        m &= ~np.isin(net.task, fixed_ti)
    nodes = np.flatnonzero(m)
    cand = dict(
        task=net.task[nodes].astype(int), window=net.window[nodes].astype(int), start=net.start[nodes].astype(float),
        end=net.end[nodes].astype(float), a0=net.att_start[nodes], a1=net.att_end[nodes], orbit=net.orbit[nodes].astype(int),
        profit=net.profit[nodes].astype(float), is_cur=np.zeros(nodes.size, bool))
    # 지금 해의 자유 촬영을 정확한 시각 그대로 후보에 더한다
    extra = []
    for x in free_ids:
        o = sched.by_task[x]
        t = inst.task(x)
        w = t.windows[o.window]
        extra.append((tid[x], o.window, o.start, o.start + t.duration, w.attitude(o.start), w.attitude(o.start + t.duration),
                      w.orbit, t.priority))
    if extra:
        cand["task"] = np.r_[cand["task"], [e[0] for e in extra]]
        cand["window"] = np.r_[cand["window"], [e[1] for e in extra]]
        cand["start"] = np.r_[cand["start"], [e[2] for e in extra]]
        cand["end"] = np.r_[cand["end"], [e[3] for e in extra]]
        cand["a0"] = np.vstack([cand["a0"], np.array([e[4] for e in extra])])
        cand["a1"] = np.vstack([cand["a1"], np.array([e[5] for e in extra])])
        cand["orbit"] = np.r_[cand["orbit"], [e[6] for e in extra]]
        cand["profit"] = np.r_[cand["profit"], [e[7] for e in extra]]
        cand["is_cur"] = np.r_[cand["is_cur"], np.ones(len(extra), bool)]
    return cand, free_ids, fixed_idx


def _filter_fixed(inst, sched: Schedule, cand, fixed_idx):
    """앞뒤 고정 촬영과 자세 전환이 맞지 않는 후보를 뺀다."""
    ag = inst.agility
    fs = np.array([sched._starts[k] for k in fixed_idx])
    fe = np.array([sched._ends[k] for k in fixed_idx])
    f0 = np.array([sched._att_start[k] for k in fixed_idx]).reshape(-1, 3)
    f1 = np.array([sched._att_end[k] for k in fixed_idx]).reshape(-1, 3)
    ok = np.ones(cand["start"].size, bool)
    if fs.size == 0:
        return ok
    j = np.searchsorted(fs, cand["start"], side="right")  # 앞 고정 촬영 = j-1, 뒤 = j (전역 시간축이라 위성이 다르면 멀다)
    has_prev = j > 0
    p = np.clip(j - 1, 0, fs.size - 1)
    need = transition_time_array(np.abs(cand["a0"] - f1[p]).sum(1), ag)
    ok &= ~has_prev | (fe[p] + need <= cand["start"] + EPS)
    has_next = j < fs.size
    n = np.clip(j, 0, fs.size - 1)
    need = transition_time_array(np.abs(f0[n] - cand["a1"]).sum(1), ag)
    ok &= ~has_next | (cand["end"] + need <= fs[n] + EPS)
    return ok


def _conflicts(inst, cand, tau_max: float):
    """같은 위성에서 함께 찍을 수 없는 후보 쌍 (i, j)."""
    order = np.argsort(cand["start"], kind="stable")
    st, en = cand["start"][order], cand["end"][order]
    a0, a1, tk = cand["a0"][order], cand["a1"][order], cand["task"][order]
    I, J = [], []
    n = st.size
    for i in range(n):
        hi = np.searchsorted(st, en[i] + tau_max + EPS, side="right")
        if hi <= i + 1:
            continue
        js = np.arange(i + 1, hi)
        js = js[tk[js] != tk[i]]  # 같은 요청은 요청 제약이 막는다
        if js.size == 0:
            continue
        need = transition_time_array(np.abs(a0[js] - a1[i]).sum(1), inst.agility)
        bad = en[i] + need > st[js] + EPS
        I.append(np.full(int(bad.sum()), order[i]))
        J.append(order[js[bad]])
    if not I:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(I), np.concatenate(J)


def _solve_sub(inst, sched, cand, fixed_idx, time_limit, env, tau_max):
    import gurobipy as gp
    import scipy.sparse as sp
    n = cand["start"].size
    if n == 0:
        return None
    m = gp.Model(env=env)
    m.Params.TimeLimit = time_limit
    x = m.addMVar(n, vtype=gp.GRB.BINARY)
    m.setObjective(cand["profit"] @ x, gp.GRB.MAXIMIZE)
    # 요청마다 한 번
    ut, inv = np.unique(cand["task"], return_inverse=True)
    A = sp.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(ut.size, n))
    m.addConstr(A @ x <= 1)
    # 궤도마다 전력 한도 - 고정 촬영의 전력
    power = np.array([inst.tasks[t].power for t in cand["task"]])
    uo, oinv = np.unique(cand["orbit"], return_inverse=True)
    left = np.array([inst.power_per_orbit - sched.power[int(o)] + sum(
        inst.tasks[cand["task"][k]].power for k in np.flatnonzero(cand["is_cur"] & (cand["orbit"] == o))) for o in uo])
    B = sp.csr_matrix((power, (oinv, np.arange(n))), shape=(uo.size, n))
    m.addConstr(B @ x <= left + EPS)
    # 충돌 쌍
    I, J = _conflicts(inst, cand, tau_max)
    if I.size:
        C = sp.csr_matrix((np.ones(2 * I.size), (np.r_[np.arange(I.size), np.arange(I.size)], np.r_[I, J])),
                          shape=(I.size, n))
        m.addConstr(C @ x <= 1)
    x.Start = cand["is_cur"].astype(float)
    m.optimize()
    if m.SolCount == 0:
        return None
    return np.flatnonzero(x.X > 0.5), m.ObjVal, dict(n=n, pairs=int(I.size), status=int(m.Status))


def improve(instance: Instance, solution: Solution, *, time_limit: float = 240.0, window_min: float = 20.0,
            step_min: float | None = None, sub_time: float = 10.0, threads: int = 1, network=None, dt: float = 10.0,
            seed: int = 0) -> FixOptResult:
    """solution에서 시작해 구간을 밀어 가며 작은 MIP로 고친다. 결과는 solution보다 나빠지지 않는다."""
    import gurobipy as gp
    from .network import build_network
    t0 = time.time()
    net = network if network is not None else build_network(instance, dt)
    sched = from_solution(instance, solution)
    init = sched.profit
    tau_max = float(net.tau_max)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("Threads", threads)
    env.start()
    W = window_min * 60.0
    step = (step_min or window_min / 2) * 60.0
    horizon = instance.horizon
    t0_local = float(instance.meta.get("start_s", 0.0))  # 현지 시각은 데이터 시작부터 잰다 (24시 시작이면 86,400부터)
    starts = t0_local + np.arange(0.0, max(horizon - W, 0.0) + step, step)
    rng = np.random.default_rng(seed)
    hist = dict(time=[0.0], best=[init], window=[None])
    moves = improved = empty = 0
    k = 0
    order = list(starts)
    while time.time() - t0 < time_limit:
        if k == len(order):  # 한 바퀴 돌면 구간 시작을 조금 흔들어 다시
            order = list(np.clip(starts + rng.uniform(-step / 2, step / 2), t0_local, t0_local + max(horizon - W, 0.0)))
            k = 0
        a = order[k]
        k += 1
        cand, free_ids, fixed_idx = _candidates(instance, net, sched, a, a + W)
        ok = _filter_fixed(instance, sched, cand, fixed_idx)
        cand = {key: v[ok] for key, v in cand.items()}
        left = time_limit - (time.time() - t0)
        if left < 1.0:
            break
        res = _solve_sub(instance, sched, cand, fixed_idx, min(sub_time, left), env, tau_max)
        moves += 1
        if res is None:
            empty += 1
            continue
        pick, val, info = res
        cur_val = sum(instance.task(x).priority for x in free_ids)
        if val > cur_val + 0.5:
            trial = sched.copy()
            for x in free_ids:
                trial.remove(x)
            okall = True
            for i in sorted(pick, key=lambda i: cand["start"][i]):
                task = instance.tasks[int(cand["task"][i])]
                w = task.windows[int(cand["window"][i])]
                ts = trial.feasible_starts(task, w)
                if not np.any(np.abs(ts - cand["start"][i]) <= 1e-6):
                    okall = False
                    break
                trial.insert(task, w, float(cand["start"][i]))
            if okall and trial.profit > sched.profit + EPS:
                sched = trial
                improved += 1
        hist["time"].append(time.time() - t0)
        hist["best"].append(sched.profit)
        hist["window"].append(a)
    env.dispose()
    sol = sched.solution()
    hist["empty_moves"] = empty  # 후보가 없어 풀지 않은 구간 수 (모두 비면 구간 위치가 잘못된 것)
    return FixOptResult(solution=sol, evaluation=evaluate(instance, sol), best_profit=sched.profit, initial_profit=init,
                        moves=moves, improved_moves=improved, runtime=time.time() - t0, history=hist)
