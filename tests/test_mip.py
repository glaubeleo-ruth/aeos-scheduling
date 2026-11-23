"""Gurobi 모형 테스트. gurobipy가 없으면 건너뛴다 (Colab에서 실행)."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gurobipy")

from aeos.evaluate import evaluate
from aeos.greedy import greedy_schedule
from aeos.instance import Instance, Task, Window, load_eosbench
from aeos.mip import clique_rows, snap_start, solve
from aeos.network import build_network

CITIES = sorted((Path(__file__).resolve().parent.parent / "data" / "raw" / "output_re_s1").glob("*cities_*.json"))
need_cities = pytest.mark.skipif(len(CITIES) < 10, reason="EOS-Bench output_re_s1 not downloaded")


def window(task_id, start, end, roll, orbit=0, index=0):
    times = np.array([start, end], dtype=float)
    return Window(task_id, index, orbit, start, end, times, np.full(2, float(roll)), np.zeros(2), np.zeros(2))


def tiny(power=float("inf")):
    tasks = (
        Task(0, 3, 10, 1, 1, (window(0, 100, 200, -30),)),
        Task(1, 5, 10, 1, 1, (window(1, 100, 200, 30),)),
        Task(2, 2, 10, 1, 1, (window(2, 150, 260, 0), window(2, 5500, 5600, 0, orbit=1, index=1))),
    )
    return Instance("tiny", tasks, 10800, float("inf"), power)


def squeezed():
    """세 요청이 좁은 시간에 몰려 둘만 찍을 수 있다. A(-30)와 B(+30)는 40초, C(0)까지는 25초."""
    tasks = (
        Task(0, 3, 10, 1, 1, (window(0, 100, 130, -30),)),
        Task(1, 5, 10, 1, 1, (window(1, 100, 130, 30),)),
        Task(2, 4, 10, 1, 1, (window(2, 100, 150, 0),)),
    )
    return Instance("squeezed", tasks, 10800, float("inf"), float("inf"))


@pytest.mark.parametrize("model", ["conflict", "path", "clique"])
def test_tiny_all_three(model):
    r = solve(tiny(), model, dt=10)
    assert r.status == "optimal" and r.objective == pytest.approx(10)
    assert r.evaluation.feasible and r.evaluation.profit == pytest.approx(10)


@pytest.mark.parametrize("model", ["conflict", "path", "clique"])
def test_squeezed_picks_best_pair(model):
    # B(100~110) 다음 C는 135부터, 시간창 끝 150에 맞춰 140까지 시작 가능. A와 B는 함께 불가.
    r = solve(squeezed(), model, dt=10)
    assert r.objective == pytest.approx(9)  # B + C
    assert sorted(o.task_id for o in r.solution.observations) == [1, 2]
    assert r.evaluation.feasible


@pytest.mark.parametrize("model", ["conflict", "path", "clique"])
def test_power_limit(model):
    # 궤도 0에서 하나만 찍을 수 있다: B(5). C는 다음 궤도에서 찍는다.
    r = solve(tiny(power=1.5), model, dt=10)
    assert r.objective == pytest.approx(7)
    assert r.evaluation.feasible


@need_cities
def test_models_on_real_small_instance():
    inst = load_eosbench(CITIES[:2], end_h=12)
    net = build_network(inst, dt=10)
    c = solve(inst, "conflict", network=net, time_limit=120)
    p = solve(inst, "path", network=net, time_limit=120)
    for r in (c, p):
        assert r.status == "optimal"
        assert r.evaluation.feasible, r.evaluation.violations[:3]
        assert r.evaluation.profit == pytest.approx(r.objective)
    # 충돌 쌍 모형은 경로 모형보다 엄격하거나 같다.
    assert c.objective <= p.objective + 1e-6
    # 격자 위의 탐욕 해보다는 나쁠 수 없다 (탐욕을 같은 10초 격자로 제한할 수 없으므로 느슨하게 비교).
    assert p.objective >= 0.9 * greedy_schedule(inst, "ratio").profit
    assert p.n_vars > c.n_vars


def test_log_file_is_written(tmp_path):
    log = tmp_path / "logs" / "tiny.log"
    r = solve(tiny(), "conflict", dt=10.0, log_file=log)
    assert r.status == "optimal"
    text = log.read_text()
    assert "Optimal solution found" in text


def test_trace_records_incumbent_and_bound():
    trace = []
    r = solve(squeezed(), "conflict", dt=5.0, trace=trace)
    assert trace, "trace should have at least the final line"
    t, best, bound = trace[-1]
    assert t == pytest.approx(r.runtime) and best == pytest.approx(r.objective) and bound == pytest.approx(r.bound)
    assert all(b is None or b <= bd + 1e-6 for _, b, bd in trace)  # 최선해 <= 상한


def crowded(n=12, seed=0, power=float("inf")):
    """작은 시험용 인스턴스: 시간창이 겹치고 자세가 제각각인 요청 n개, 궤도 2개."""
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        ws = []
        for j, orbit in enumerate((0, 1)):
            s = orbit * 5000 + float(rng.integers(0, 200))
            ws.append(window(i, s, s + float(rng.integers(30, 90)), float(rng.uniform(-40, 40)), orbit=orbit, index=j))
        tasks.append(Task(i, int(rng.integers(1, 10)), 10, 1, 1, tuple(ws)))
    return Instance("crowded", tuple(tasks), 10800, float("inf"), power)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("power", [3.0, float("inf")])
def test_clique_equals_conflict(seed, power):
    inst = crowded(seed=seed, power=power)
    net = build_network(inst, dt=10)
    c = solve(inst, "conflict", network=net)
    q = solve(inst, "clique", network=net)
    assert c.status == q.status == "optimal"
    assert q.objective == pytest.approx(c.objective)
    assert q.evaluation.feasible
    assert q.n_constrs < c.n_constrs  # 묶어서 행이 준다


def test_clique_rows_cover_every_pair():
    net = build_network(crowded(seed=3), dt=10)
    rows, cols, n_rows = clique_rows(net)
    members = [set() for _ in range(n_rows)]
    for r, v in zip(rows, cols):
        members[r].add(int(v))
    pairs = {(u, int(v)) for u in range(net.n_nodes) for v in net.conflicts(u)}
    covered = {(min(a, b), max(a, b)) for m in members for a in m for b in m if a != b}
    assert pairs <= covered
    # 묶음 안의 쌍은 모두 충돌이거나 같은 요청이다 (같은 요청은 어차피 하나만 고른다)
    for a, b in covered:
        assert (a, b) in pairs or net.task[a] == net.task[b]


def test_conflict_pairs_matches_loop():
    net = build_network(crowded(seed=4), dt=10)
    R, C = net.conflict_pairs()
    assert sorted(zip(R.tolist(), C.tolist())) == sorted((u, int(v)) for u in range(net.n_nodes) for v in net.conflicts(u))


def test_warm_start_from_greedy():
    inst = crowded(seed=5, power=3.0)
    net = build_network(inst, dt=10)
    g = greedy_schedule(inst, "ratio")
    nodes = snap_start(net, g.solution())
    banned = {int(v) for u in nodes for v in net.conflicts(int(u))}
    assert not banned & set(nodes.tolist())
    assert len({int(net.task[u]) for u in nodes}) == len(nodes)
    r = solve(inst, "clique", network=net, start=g.solution(), params={"MIPFocus": 1})
    assert r.status == "optimal" and r.evaluation.feasible
