"""Gurobi 정확해법. 두 가지 정식화. 단계 2.

둘 다 촬영 기회 네트워크(Δt 격자) 위에서 푼다. 변수 y_v = 노드 v를 고르면 1.
공통 제약: 요청당 최대 한 번, 궤도당 전력과 저장 한도.

- conflict (충돌 쌍 모형): 함께 고를 수 없는 노드 쌍마다 y_u + y_v <= 1.
- clique (묶은 충돌 모형): 노드 u와 다른 시간창 B에 대해, u와 충돌하는 B의 노드 S를 묶어 y_u + sum_{v in S} y_v <= 1.
  B의 노드는 같은 요청이라 어차피 하나만 고를 수 있으므로 유효하고, 정수해 집합은 conflict와 같다.
  행 수가 3~4배 줄고 LP는 같거나 더 강하다. 희소 행렬로 한 번에 넣어 모형 구성이 빠르다 (E13).
- path (경로 모형): 연달아 찍는 쌍을 간선 변수로 둔다. 가까운 간선만 변수로 만들고,
  항상 가능한 먼 이동은 시간순 대기 간선 사슬로 대신한다.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .evaluate import Evaluation, evaluate
from .instance import Instance, Solution
from .network import Network, build_network


@dataclass
class MipResult:
    model: str
    solution: Solution
    evaluation: Evaluation
    objective: float  # 찾은 최선해의 값
    bound: float  # 상한
    gap: float
    status: str
    runtime: float  # Gurobi 풀이 시간 (초)
    build_time: float  # 모형 생성 시간 (초)
    n_vars: int
    n_constrs: int
    n_nodes: int
    dt: float
    threads: int


def _common(m, gp, net: Network):
    """노드 변수, 목적함수, 요청당 한 번, 궤도당 자원 제약."""
    inst = net.instance
    n = net.n_nodes
    y = m.addMVar(n, vtype=gp.GRB.BINARY, name="y")
    m.setObjective(net.profit @ y, gp.GRB.MAXIMIZE)

    by_task: dict[int, list[int]] = defaultdict(list)
    by_orbit: dict[int, list[int]] = defaultdict(list)
    for v in range(n):
        by_task[int(net.task[v])].append(v)
        by_orbit[int(net.orbit[v])].append(v)
    for nodes in by_task.values():
        m.addConstr(y[nodes].sum() <= 1)
    power = np.array([inst.tasks[int(i)].power for i in net.task])
    data = np.array([inst.tasks[int(i)].data for i in net.task])
    for nodes in by_orbit.values():
        if power[nodes].sum() > inst.power_per_orbit:
            m.addConstr(power[nodes] @ y[nodes] <= inst.power_per_orbit)
        if data[nodes].sum() > inst.storage_per_orbit:
            m.addConstr(data[nodes] @ y[nodes] <= inst.storage_per_orbit)
    return y


def _build_conflict(m, gp, net: Network):
    y = _common(m, gp, net)
    rows, cols = [], []
    for u in range(net.n_nodes):
        bad = net.conflicts(u)
        if bad.size:
            rows.append(np.full(bad.size, u, dtype=np.int32))
            cols.append(bad.astype(np.int32))
    if rows:
        m.addConstr(y[np.concatenate(rows)] + y[np.concatenate(cols)] <= 1)
    return y


def _build_path(m, gp, net: Network):
    if net.instance.initial_attitude is not None:
        raise NotImplementedError("path model assumes no initial attitude")
    y = _common(m, gp, net)
    n = net.n_nodes

    # 간선 목록: (나가는 곳, 들어가는 곳). 노드는 0..n-1, 대기 사슬의 k번째 칸은 n+k.
    # 사슬 칸 k는 "노드 k의 시작 시각까지 기다린 상태"이다. 칸 n은 종료.
    tails: list[int] = []
    heads: list[int] = []
    for u in range(n):
        near = net.near_successors(u)
        tails.extend([u] * near.size)
        heads.extend(near.tolist())
        _, far = net._split(u)
        tails.append(u)  # 촬영 뒤 대기 사슬로 들어간다 (far == n이면 곧바로 종료)
        heads.append(n + far)
    for k in range(n):
        tails.append(n + k)  # 사슬에서 노드 k를 시작한다
        heads.append(k)
        tails.append(n + k)  # 다음 칸까지 기다린다
        heads.append(n + k + 1)

    x = m.addMVar(len(tails), vtype=gp.GRB.BINARY, name="x")
    out_of: dict[int, list[int]] = defaultdict(list)
    into: dict[int, list[int]] = defaultdict(list)
    for e, (a, b) in enumerate(zip(tails, heads)):
        out_of[a].append(e)
        into[b].append(e)

    for v in range(n):
        m.addConstr(x[into[v]].sum() == y[v])
        m.addConstr(x[out_of[v]].sum() == y[v])
    # 사슬: 시작 칸에서 흐름 1이 나가고, 중간 칸은 들어온 만큼 나간다.
    m.addConstr(x[out_of[n]].sum() - (x[into[n]].sum() if into[n] else 0) == 1)
    for k in range(1, n):
        m.addConstr(x[out_of[n + k]].sum() == x[into[n + k]].sum())
    return y


def clique_rows(net: Network) -> tuple[np.ndarray, np.ndarray, int]:
    """묶은 충돌 제약의 (행 번호, 노드) 목록과 행 수. 행마다 계수는 모두 1, 우변은 1."""
    R, C = net.conflict_pairs()
    if R.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), 0
    # 시간창 번호를 (요청, 시간창) 쌍마다 하나로 만든다
    _, gid = np.unique(net.task.astype(np.int64) * (int(net.window.max()) + 1) + net.window, return_inverse=True)
    key = R.astype(np.int64) * (int(gid.max()) + 1) + gid[C]
    o = np.argsort(key, kind="stable")
    key, R, C = key[o], R[o], C[o]
    first = np.r_[True, key[1:] != key[:-1]]
    row_of_pair = np.cumsum(first) - 1
    n_rows = int(row_of_pair[-1]) + 1
    rows = np.concatenate([row_of_pair, np.arange(n_rows)])
    cols = np.concatenate([C, R[first]]).astype(np.int64)
    return rows, cols, n_rows


def _build_clique(m, gp, net: Network):
    import scipy.sparse as sp

    y = _common(m, gp, net)
    rows, cols, n_rows = clique_rows(net)
    if n_rows:
        A = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_rows, net.n_nodes))
        m.addMConstr(A, y, gp.GRB.LESS_EQUAL, np.ones(n_rows))
    return y


def snap_start(net: Network, solution: Solution) -> np.ndarray:
    """연속 시각의 해를 Δt 격자 노드로 옮긴다 (시간창 안에서 같거나 늦은 첫 노드). 겹치게 된 노드는 뒤의 것을 뺀다.

    결과는 conflict·clique 모형에서 가능해다 (요청당 한 번, 고른 집합이 줄기만 하므로 자원 한도도 지킨다).
    """
    idx = {t.id: i for i, t in enumerate(net.instance.tasks)}
    groups: dict[tuple[int, int], np.ndarray] = {}
    order = np.lexsort((net.start, net.window, net.task))
    keys = np.stack([net.task[order], net.window[order]], 1)
    cut = np.flatnonzero(np.r_[True, (keys[1:] != keys[:-1]).any(1), True])
    for a, b in zip(cut[:-1], cut[1:]):
        groups[(int(keys[a, 0]), int(keys[a, 1]))] = order[a:b]
    picked = []
    for ob in solution.observations:
        nodes = groups.get((idx[ob.task_id], ob.window))
        if nodes is None:
            continue
        j = int(np.searchsorted(net.start[nodes], ob.start - EPS_SNAP, side="left"))
        if j < nodes.size:
            picked.append(int(nodes[j]))
    banned: set[int] = set()
    kept = []
    for u in sorted(picked, key=lambda v: net.start[v]):
        if u in banned:
            continue
        kept.append(u)
        banned.update(net.conflicts(u).tolist())
    return np.array(kept, dtype=int)


EPS_SNAP = 1e-6


def snap_nearest(net: Network, solution: Solution) -> np.ndarray:
    """snap_start보다 덜 잃는 옮기기: 촬영마다 같은 시간창의 격자 노드를 원래 시각에 가까운 순서로 보며,
    이미 고른 노드와 충돌하지 않는 첫 노드를 고른다 (시작 시각 순서로). 결과는 conflict·clique 모형에서 가능해다.
    1초 시각을 쓰는 휴리스틱 해 (예: LR-DP)를 MIP 시작해로 줄 때 쓴다 (E19)."""
    idx = {t.id: i for i, t in enumerate(net.instance.tasks)}
    groups: dict[tuple[int, int], np.ndarray] = {}
    order = np.lexsort((net.start, net.window, net.task))
    keys = np.stack([net.task[order], net.window[order]], 1)
    cut = np.flatnonzero(np.r_[True, (keys[1:] != keys[:-1]).any(1), True])
    for a, b in zip(cut[:-1], cut[1:]):
        groups[(int(keys[a, 0]), int(keys[a, 1]))] = order[a:b]
    banned: set[int] = set()
    kept = []
    for ob in sorted(solution.observations, key=lambda o: o.start):
        nodes = groups.get((idx[ob.task_id], ob.window))
        if nodes is None:
            continue
        for u in nodes[np.argsort(np.abs(net.start[nodes] - ob.start), kind="stable")]:
            u = int(u)
            if u in banned:
                continue
            c = net.conflicts(u)
            # u보다 앞에 있는 노드와의 충돌은 conflicts(u)가 주지 않으므로, 고른 노드 쪽에서 본 금지 목록으로 확인한다
            kept.append(u)
            banned.update(c.tolist())
            break
    # 앞쪽 노드와의 충돌을 다시 확인해 겹친 뒤쪽 노드를 뺀다 (snap_start와 같은 방식)
    final, ban2 = [], set()
    for u in sorted(kept):  # 노드 번호 = 시작 시각 순서 (conflicts가 이 순서로 뒤쪽만 준다)
        if u in ban2:
            continue
        final.append(u)
        ban2.update(net.conflicts(u).tolist())
    # 빠진 촬영은 그 요청의 다른 격자 노드에 다시 넣어 본다 (이익 큰 요청부터, 궤도 전력 한도와 충돌을 지키며)
    inst = net.instance
    chosen = set(final)
    tasks_in = {int(net.task[u]) for u in final}
    power = {}
    for u in final:
        power[int(net.orbit[u])] = power.get(int(net.orbit[u]), 0.0) + inst.tasks[int(net.task[u])].power
    by_task = {}
    for (ti, _), nodes in groups.items():
        by_task.setdefault(ti, []).append(nodes)
    lost = sorted({idx[o.task_id] for o in solution.observations} - tasks_in, key=lambda t: -inst.tasks[t].priority)
    for ti in lost:
        for nodes in by_task.get(ti, []):
            done = False
            for u in nodes:
                u = int(u)
                o = int(net.orbit[u])
                if power.get(o, 0.0) + inst.tasks[ti].power > inst.power_per_orbit + 1e-9:
                    continue
                if any((v in chosen) for v in net.conflicts(u).tolist()) or u in ban2:
                    continue
                final.append(u)
                chosen.add(u)
                ban2.update(net.conflicts(u).tolist())
                power[o] = power.get(o, 0.0) + inst.tasks[ti].power
                done = True
                break
            if done:
                break
    return np.array(sorted(final), dtype=int)

_BUILDERS = {"conflict": _build_conflict, "path": _build_path, "clique": _build_clique}


def solve(
    instance: Instance,
    model: str = "conflict",
    *,
    dt: float = 10.0,
    time_limit: float = 3600.0,
    mip_gap: float = 1e-4,
    threads: int = 0,
    verbose: bool = False,
    network: Network | None = None,
    env=None,
    log_file: str | Path | None = None,
    trace: list | None = None,
    trace_every: float = 5.0,
    start: Solution | None = None,
    params: dict | None = None,
    snap: str = "next",
) -> MipResult:
    """log_file: Gurobi 로그를 이 파일에 덧붙인다 (폴더는 만들어 준다). verbose와 따로 동작한다.

    trace: 리스트를 주면 풀이 중 (시각 초, 현재 최선해, 상한)을 덧붙인다. 시각은 optimize 시작부터 (모형 구성 시간 제외).
        새 최선해가 나올 때마다, 그리고 분기 중에는 trace_every초마다 한 줄. 최선해가 없으면 None.
        "Gurobi가 T초 안에 얼마나 좋은 해를 내나"를 로그 파싱 없이 정확히 잰다 (E12).
    start: 시작해 (예: 탐욕). 격자 노드로 옮겨 MIP start로 준다 (snap_start). 옮기는 시간은 build_time에 들어간다.
    params: Gurobi 파라미터를 더 준다 (예: {"MIPFocus": 1}).
    """
    import gurobipy as gp

    net = network if network is not None else build_network(instance, dt)
    own_env = env is None
    if own_env:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 1 if verbose else 0)
        env.start()
    try:
        t0 = time.time()
        m = gp.Model(f"aeos_{model}", env=env)
        if log_file is not None:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            m.Params.OutputFlag = 1  # 0이면 로그 파일에도 안 쓴다
            m.Params.LogToConsole = 1 if verbose else 0
            m.Params.LogFile = str(log_file)
        y = _BUILDERS[model](m, gp, net)
        m.Params.TimeLimit = time_limit
        m.Params.MIPGap = mip_gap
        m.Params.Threads = threads
        for name, value in (params or {}).items():
            m.setParam(name, value)
        if start is not None:
            init = np.zeros(net.n_nodes)
            init[(snap_nearest if snap == "nearest" else snap_start)(net, start)] = 1.0
            y.Start = init
        m.update()
        build_time = time.time() - t0
        if trace is None:
            m.optimize()
        else:
            GRB = gp.GRB
            last = [-trace_every]

            def _cb(model, where):
                if where == GRB.Callback.MIPSOL:
                    t = model.cbGet(GRB.Callback.RUNTIME)
                    obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)
                    best = max(obj, model.cbGet(GRB.Callback.MIPSOL_OBJBST))
                    trace.append((t, best, model.cbGet(GRB.Callback.MIPSOL_OBJBND)))
                elif where == GRB.Callback.MIP:
                    t = model.cbGet(GRB.Callback.RUNTIME)
                    if t - last[0] >= trace_every:
                        last[0] = t
                        n_sol = model.cbGet(GRB.Callback.MIP_SOLCNT)
                        best = model.cbGet(GRB.Callback.MIP_OBJBST) if n_sol else None
                        trace.append((t, best, model.cbGet(GRB.Callback.MIP_OBJBND)))

            m.optimize(_cb)
            trace.append((float(m.Runtime), float(m.ObjVal) if m.SolCount else None, float(m.ObjBound)))

        chosen = np.flatnonzero(y.X > 0.5) if m.SolCount else np.zeros(0, dtype=int)
        solution = Solution([net.observation(int(v)) for v in chosen])
        status = {gp.GRB.OPTIMAL: "optimal", gp.GRB.TIME_LIMIT: "time_limit"}.get(m.Status, str(m.Status))
        return MipResult(
            model=model,
            solution=solution,
            evaluation=evaluate(instance, solution),
            objective=float(m.ObjVal) if m.SolCount else float("nan"),
            bound=float(m.ObjBound),
            gap=float(m.MIPGap) if m.SolCount else float("inf"),
            status=status,
            runtime=float(m.Runtime),
            build_time=build_time,
            n_vars=m.NumVars,
            n_constrs=m.NumConstrs,
            n_nodes=net.n_nodes,
            dt=net.dt,
            threads=int(m.Params.Threads),
        )
    finally:
        if own_env:
            env.dispose()
