"""LR-DP: 상한이 격자 최적값 이상이고, 해가 가능하며, 기록이 맞는지. 작은 시험용 인스턴스만 쓴다."""
import numpy as np
import pytest

from aeos.lrdp import solve
from aeos.network import build_network
from test_path_dp import make


@pytest.fixture(scope="module", autouse=True)
def _compiled():
    """numba를 먼저 컴파일해 둔다. 새 머신에서는 첫 컴파일이 몇 초 걸려 시간 한도를 다 쓴다."""
    solve(make(seed=0, n_tasks=4), time_limit=0.1)
    solve(make(seed=0, n_tasks=4), time_limit=0.3, polish_share=0.2)  # 다듬기 (ALNS) 경로도 미리 컴파일


@pytest.mark.parametrize("seed", range(4))
def test_bound_and_feasibility(seed):
    pytest.importorskip("gurobipy")
    from aeos.mip import solve as mip_solve

    inst = make(seed=seed, n_tasks=10, power=2.0)
    net = build_network(inst, dt=10)
    exact = mip_solve(inst, "path", network=net)  # 같은 격자의 정확한 최적값 (평가기와 같은 연속 전환 규칙)
    assert exact.status == "optimal"
    r = solve(inst, time_limit=3.0, polish_share=0.2, network=net)
    assert r.evaluation.feasible, r.evaluation.violations[:3]
    assert r.evaluation.profit == pytest.approx(r.best_profit)
    assert r.upper_bound >= exact.objective - 1e-6
    assert r.iterations > 5


def test_history_is_monotone():
    inst = make(seed=5, n_tasks=10, power=2.0)
    r = solve(inst, time_limit=2.0, polish_share=0.3)
    up = [u for u in r.history["upper"] if u is not None]
    lo = r.history["lower"]
    assert all(a >= b - 1e-9 for a, b in zip(up, up[1:]))  # 상한은 줄기만
    assert all(b >= a - 1e-9 for a, b in zip(lo, lo[1:]))  # 하한은 늘기만
    assert np.all(np.diff(r.history["time"]) >= -1e-9)
    assert lo[-1] == pytest.approx(r.best_profit)


@pytest.mark.parametrize("average", [0.0, 0.1])
def test_average_rounding_is_feasible(average):
    """평균 반올림을 켜든 끄든 해가 가능하고 상한은 해보다 작지 않다."""
    inst = make(seed=3, n_tasks=12, power=2.0, n_sats=2)
    r = solve(inst, time_limit=2.0, average=average, warmup=2)
    assert r.evaluation.feasible, r.evaluation.violations[:3]
    assert r.evaluation.profit == pytest.approx(r.best_profit)
    assert r.upper_bound >= r.best_profit - 1e-6


def test_round_average_follows_xbar():
    """x̄가 한 경로에 몰려 있으면 반올림은 그 경로의 요청을 모두 넣는다."""
    from aeos.alns import _Index
    from aeos.path_dp import PathDP

    inst = make(seed=1, n_tasks=8, power=2.0)
    net = build_network(inst, dt=10)
    r = PathDP(net).solve(net.profit.astype(float))
    from aeos.lrdp import round_average

    xbar = np.zeros(net.n_nodes)
    xbar[r.nodes] = 1.0
    seen = {int(net.task[v]) for v in r.nodes}
    s = round_average(inst, net, xbar, _Index(inst))
    got = {i for i, t in enumerate(inst.tasks) if t.id in s.by_task}
    assert r.cap_violations > 0 or seen <= got
