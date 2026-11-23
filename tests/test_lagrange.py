"""라그랑주 분해 휴리스틱과 해에서 시작하는 ALNS. gurobipy가 없으면 건너뛴다."""
import numpy as np
import pytest

pytest.importorskip("gurobipy")

from aeos.alns import solve as alns_solve
from aeos.evaluate import evaluate
from aeos.greedy import greedy_schedule
from aeos.instance import Instance, Solution, Task, Window
from aeos.lagrange import solve
from aeos.schedule import from_solution
from test_core import trap, window


def shared():
    """X는 궤도 0과 1 모두에서 찍을 수 있다. 궤도마다 한 장만 (전력 1). 최적은 X(궤도 0) + Y(궤도 1) = 9.

    λ = 0이면 두 궤도 모두 X를 골라 L = 10이다. λ_X가 오르면 궤도 1이 Y로 바꿔 L이 9로 내려와야 한다.
    """
    tasks = (
        Task("X", priority=5, duration=10, data=1, power=1,
             windows=(window("X", 100, 200, 0, orbit=0, index=0), window("X", 6000, 6100, 0, orbit=1, index=1))),
        Task("Y", priority=4, duration=10, data=1, power=1, windows=(window("Y", 6000, 6100, 0, orbit=1),)),
    )
    return Instance("shared", tasks, 10800, float("inf"), 1.0)


def test_multiplier_removes_the_duplicate_and_closes_the_gap():
    r = solve(shared(), time_limit=5, dt=10, polish_share=0)
    assert r.evaluation.feasible, r.evaluation.violations
    assert r.best_profit == 9
    assert 9 - 1e-6 <= r.upper_bound < 10 - 1e-6  # λ가 움직여 λ = 0의 상한 10보다 낮아졌다
    assert r.history["upper"][0] == pytest.approx(10)


def test_bound_is_valid_and_solution_feasible_on_trap():
    r = solve(trap(), time_limit=5, dt=10, polish_share=0)
    assert r.evaluation.feasible, r.evaluation.violations
    assert r.best_profit == 13  # 궤도 MIP라서 탐욕의 함정(11)에 빠지지 않는다
    assert r.upper_bound >= 13 - 1e-6
    assert r.gap >= -1e-9


def test_polish_does_not_lose_the_lagrange_solution():
    r = solve(trap(), time_limit=4, dt=10, polish_share=0.5)
    assert r.best_profit >= r.lagrange_profit
    assert r.evaluation.feasible


def test_from_solution_round_trip_and_alns_start():
    inst = trap()
    s = greedy_schedule(inst, "priority")
    again = from_solution(inst, s.solution())
    assert again.profit == s.profit
    r = alns_solve(inst, time_limit=1, seed=0, initial=s.solution(), orbit_sweep_after=None, local_search=False)
    assert r.initial_profit == s.profit
    assert r.evaluation.feasible


def test_from_solution_rejects_infeasible():
    inst = trap()
    o = greedy_schedule(inst, "priority").solution().observations[0]
    with pytest.raises(ValueError):
        from_solution(inst, Solution([o, o.__class__(o.start + 1, "B", 0)]))
