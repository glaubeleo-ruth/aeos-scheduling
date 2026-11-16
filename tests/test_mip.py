"""Gurobi 모형 테스트. gurobipy가 없으면 건너뛴다 (Colab에서 실행)."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gurobipy")

from aeos.evaluate import evaluate
from aeos.greedy import greedy_schedule
from aeos.instance import Instance, Task, Window, load_eosbench
from aeos.mip import solve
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


@pytest.mark.parametrize("model", ["conflict", "path"])
def test_tiny_all_three(model):
    r = solve(tiny(), model, dt=10)
    assert r.status == "optimal" and r.objective == pytest.approx(10)
    assert r.evaluation.feasible and r.evaluation.profit == pytest.approx(10)


@pytest.mark.parametrize("model", ["conflict", "path"])
def test_squeezed_picks_best_pair(model):
    # B(100~110) 다음 C는 135부터, 시간창 끝 150에 맞춰 140까지 시작 가능. A와 B는 함께 불가.
    r = solve(squeezed(), model, dt=10)
    assert r.objective == pytest.approx(9)  # B + C
    assert sorted(o.task_id for o in r.solution.observations) == [1, 2]
    assert r.evaluation.feasible


@pytest.mark.parametrize("model", ["conflict", "path"])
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
