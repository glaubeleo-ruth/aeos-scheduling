"""위성별 경로 DP가 정확한지 두 가지 기준과 비교한다. 작은 시험용 인스턴스만 쓴다.

- dfs: 모든 경로를 훑는다 (아주 작은 경우). 문제의 뜻을 확인한다.
- ref: 모든 선행 노드를 그대로 훑는 O(n^2 K) DP. 먼/가까운 분할과 상위 2개 관리를 확인한다.
"""
import numpy as np
import pytest

from aeos.instance import ORBIT_OFFSET, SATELLITE_OFFSET, Instance, Task, Window
from aeos.network import EPS, build_network
from aeos.path_dp import PathDP, orbit_capacity
from aeos.transition import transition_time


def make(n_tasks=6, n_orbits=3, n_sats=2, seed=0, power=2.0, agility="standard", long_windows=True):
    """궤도끼리 시간이 겹치고 (궤도 j는 j*120초부터), 위성이 둘이며, 긴 시간창이 있어 같은 요청을 다시 찍을 수 있다."""
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n_tasks):
        ws = []
        for s in range(n_sats):
            for j in range(n_orbits):
                if rng.random() < 0.3:
                    continue
                t0 = s * SATELLITE_OFFSET + j * 120 + float(rng.integers(0, 150))
                t1 = t0 + float(rng.integers(15, 80 if long_windows else 40))
                r0, r1 = rng.uniform(-40, 40, 2)
                p0, p1 = rng.uniform(-15, 15, 2)
                ws.append(Window(i, len(ws), s * ORBIT_OFFSET + j, t0, t1, np.array([t0, t1]), np.array([r0, r1]),
                                 np.array([p0, p1]), np.zeros(2)))
        if ws:
            tasks.append(Task(i, int(rng.integers(1, 10)), float(rng.integers(5, 12)), 1e-4, 1.0, tuple(ws)))
    return Instance("dp", tuple(tasks), 3 * SATELLITE_OFFSET, 1000.0, power, agility=agility)


def feasible(net, u, v):
    if net.start[v] <= net.start[u]:
        return False
    if net.orbit[u] == net.orbit[v] and net.task[u] == net.task[v]:
        return False
    dg = float(np.abs(net.att_start[v] - net.att_end[u]).sum())
    return net.end[u] + transition_time(dg, net.instance.agility) <= net.start[v] + EPS


def ref(net, w, K):
    """위성별 최적값의 합. f[v][c] = v에서 끝나고 v의 궤도 연속 구간에서 c번째 촬영인 경로의 최댓값."""
    n = net.n_nodes
    f = np.full((n, K + 1), -np.inf)
    for v in range(n):
        f[v, 1] = w[v]  # v에서 시작
        for u in range(v):
            if net.orbit[u] // ORBIT_OFFSET != net.orbit[v] // ORBIT_OFFSET or not feasible(net, u, v):
                continue
            if net.orbit[u] == net.orbit[v]:
                for c in range(2, K + 1):
                    f[v, c] = max(f[v, c], f[u, c - 1] + w[v])
            else:
                f[v, 1] = max(f[v, 1], f[u, 1:].max() + w[v])
    sats = net.orbit // ORBIT_OFFSET
    return sum(max(0.0, f[sats == s].max()) for s in np.unique(sats))


def dfs(net, w, K):
    sats = net.orbit // ORBIT_OFFSET
    total = 0.0
    for s in np.unique(sats):
        nodes = np.flatnonzero(sats == s)
        best = 0.0

        def go(last, run, val):
            nonlocal best
            best = max(best, val)
            for v in nodes:
                if feasible(net, last, v):
                    r = run + 1 if net.orbit[v] == net.orbit[last] else 1
                    if r <= K:
                        go(v, r, val + w[v])

        for v in nodes:
            go(v, 1, w[v])
        total += best
    return total


def check(net, dp, res, w):
    """돌려준 경로가 규칙을 지키고 값이 맞는지."""
    path = res.nodes
    assert w[path].sum() == pytest.approx(res.total)
    run = 0
    for i, v in enumerate(path):
        if i and net.orbit[v] // ORBIT_OFFSET == net.orbit[path[i - 1]] // ORBIT_OFFSET:
            assert feasible(net, path[i - 1], v)
            run = run + 1 if net.orbit[v] == net.orbit[path[i - 1]] else 1
        else:
            run = 1
        assert run <= dp.K


def weights(net, rng, trial):
    return net.profit.astype(float) if trial == 0 else net.profit - rng.uniform(0, 8, net.n_nodes)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("power", [1.0, 2.0, 3.0])
def test_matches_reference_dp(seed, power):
    net = build_network(make(seed=seed, power=power), dt=10)
    dp = PathDP(net)
    assert dp.K == int(power)
    rng = np.random.default_rng(seed)
    for trial in range(3):
        w = weights(net, rng, trial)
        res = dp.solve(w)
        assert res.total == pytest.approx(ref(net, w, dp.K)), (seed, power, trial)
        check(net, dp, res, w)


@pytest.mark.parametrize("seed", range(5))
def test_matches_dfs_on_tiny(seed):
    net = build_network(make(n_tasks=3, n_orbits=2, seed=seed, power=2.0, long_windows=False), dt=10)
    dp = PathDP(net)
    rng = np.random.default_rng(seed)
    for trial in range(2):
        w = weights(net, rng, trial)
        assert dp.solve(w).total == pytest.approx(dfs(net, w, dp.K)), (seed, trial)


@pytest.mark.parametrize("agility", ["high", "low"])
def test_other_agility_profiles(agility):
    net = build_network(make(seed=11, agility=agility, n_tasks=8), dt=10)
    dp = PathDP(net)
    w = net.profit.astype(float)
    res = dp.solve(w)
    assert res.total == pytest.approx(ref(net, w, dp.K))
    check(net, dp, res, w)


def test_no_back_to_back_repeat_within_an_orbit():
    net = build_network(make(seed=3, n_tasks=4, power=5.0), dt=10)
    res = PathDP(net).solve(net.profit.astype(float))
    for u, v in zip(res.nodes[:-1], res.nodes[1:]):
        assert not (net.orbit[u] == net.orbit[v] and net.task[u] == net.task[v])


def test_all_negative_weights_give_empty_path():
    net = build_network(make(seed=1), dt=10)
    res = PathDP(net).solve(-np.ones(net.n_nodes))
    assert res.total == 0 and res.nodes.size == 0


def test_capacity_needs_uniform_power():
    inst = make(seed=4)
    t0 = inst.tasks[0]
    tasks = (Task(t0.id, t0.priority, t0.duration, t0.data, 2.0, t0.windows),) + inst.tasks[1:]
    with pytest.raises(NotImplementedError):
        orbit_capacity(build_network(Instance("dp", tasks, inst.horizon, 1000.0, 3.0), dt=10))
