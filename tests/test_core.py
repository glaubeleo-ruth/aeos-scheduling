"""전환 시간과 평가기 테스트. 손으로 검산할 수 있는 작은 예만 쓴다. 데이터와 Gurobi 없이 돈다."""
import numpy as np
import pytest

from aeos.evaluate import evaluate
from aeos.instance import Instance, Observation, Solution, Task, Window
from aeos.transition import delta_g, slew_time, transition_time


# ---------- 전환 시간 ----------

@pytest.mark.parametrize(
    "dg, expected",
    [
        (0.0, 11.66),
        (10.0, 11.66),
        (15.0, 5 + 15 / 1.5),
        (30.0, 25.0),
        (45.0, 10 + 45 / 2.0),
        (60.0, 40.0),
        (75.0, 16 + 75 / 2.5),
        (90.0, 52.0),
        (120.0, 22 + 120 / 3.0),
    ],
)
def test_transition_time_table(dg, expected):
    assert transition_time(dg) == pytest.approx(expected)


def test_transition_time_never_decreases():
    values = [transition_time(d) for d in np.linspace(0, 180, 1801)]
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:]))


def test_delta_g_sums_absolute_differences():
    assert delta_g((-30, 0, 0), (30, 0, 0)) == 60
    assert delta_g((10, -5, 2), (-10, 5, 0)) == 32
    assert slew_time((-30, 0, 0), (30, 0, 0)) == pytest.approx(40.0)


def test_agility_profiles():
    # Δg 60도: 고정 10초 + 60 / 속도
    assert transition_time(60.0, "high") == pytest.approx(10 + 60 / 4.0)
    assert transition_time(60.0, "low") == pytest.approx(10 + 60 / 1.0)
    assert transition_time(60.0, "limited") == pytest.approx(10 + 60 / 0.67)
    # 10도 이하는 프로필과 무관하게 같다.
    assert transition_time(5.0, "limited") == transition_time(5.0, "high") == 11.66
    with pytest.raises(ValueError):
        transition_time(20.0, "warp")


# ---------- 평가기: 손으로 만든 작은 인스턴스 ----------

def window(task_id, start, end, roll, orbit=0, index=0):
    times = np.array([start, end], dtype=float)
    return Window(
        task_id=task_id, index=index, orbit=orbit, start=start, end=end,
        times=times, roll=np.full(2, float(roll)),
        pitch=np.zeros(2), yaw=np.zeros(2),
    )


def tiny(storage=float("inf"), power=float("inf")):
    """요청 3개. A는 roll -30도, B는 +30도, C는 0도. 촬영 시간은 모두 10초."""
    tasks = (
        Task(0, priority=3, duration=10, data=1, power=1, windows=(window(0, 100, 200, -30),)),
        Task(1, priority=5, duration=10, data=1, power=1, windows=(window(1, 100, 200, 30),)),
        Task(2, priority=2, duration=10, data=1, power=1,
             windows=(window(2, 150, 260, 0), window(2, 5500, 5600, 0, orbit=1, index=1))),
    )
    return Instance("tiny", tasks, horizon=10800, storage_per_orbit=storage, power_per_orbit=power)


def test_empty_solution_is_feasible():
    ev = evaluate(tiny(), Solution())
    assert ev.feasible and ev.profit == 0 and ev.completion_rate == 0


def test_feasible_sequence():
    # A는 100~110. A(-30) -> B(+30)는 Δg 60도라 40초 필요. B는 150에 시작 가능.
    # B는 150~160. B(+30) -> C(0)는 Δg 30도라 25초 필요. C는 185에 시작 가능.
    sol = Solution([Observation(100, 0, 0), Observation(150, 1, 0), Observation(185, 2, 0)])
    ev = evaluate(tiny(), sol)
    assert ev.feasible, ev.violations
    assert ev.profit == 10
    assert ev.n_observed == 3
    assert ev.completion_rate == 1.0


def test_transition_too_short_is_caught():
    # B를 149에 시작하면 전환 시간이 1초 모자란다.
    sol = Solution([Observation(100, 0, 0), Observation(149, 1, 0)])
    ev = evaluate(tiny(), sol)
    assert not ev.feasible
    assert any("transition" in v for v in ev.violations)


def test_initial_transition_is_checked():
    tasks = (Task(0, 1, 10, 1, 1, (window(0, 0, 100, -30),)),)
    # 초기 자세가 없으면 첫 촬영은 바로 시작할 수 있다 (EOS-Bench와 같음).
    free = Instance("free", tasks, 100, 9, 9)
    assert evaluate(free, Solution([Observation(0, 0, 0)])).feasible
    # 초기 자세 (0,0,0)에서 roll -30도까지는 25초가 걸린다.
    nadir = Instance("nadir", tasks, 100, 9, 9, initial_attitude=(0.0, 0.0, 0.0))
    assert not evaluate(nadir, Solution([Observation(10, 0, 0)])).feasible
    assert evaluate(nadir, Solution([Observation(25, 0, 0)])).feasible


def test_outside_window_is_caught():
    for start in (95, 195):  # 너무 이르거나, 끝나기 전에 못 마침
        ev = evaluate(tiny(), Solution([Observation(start, 0, 0)]))
        assert any("outside window" in v for v in ev.violations)


def test_duplicate_task_is_caught():
    sol = Solution([Observation(150, 2, 0), Observation(5500, 2, 1)])
    ev = evaluate(tiny(), sol)
    assert any("more than once" in v for v in ev.violations)


def test_resource_limit_is_per_orbit():
    sol_same = Solution([Observation(100, 0, 0), Observation(150, 1, 0)])
    assert not evaluate(tiny(storage=1.5), sol_same).feasible
    assert not evaluate(tiny(power=1.5), sol_same).feasible
    # 궤도가 다르면 한도를 따로 센다.
    sol_split = Solution([Observation(100, 0, 0), Observation(5500, 2, 1)])
    assert evaluate(tiny(storage=1.5, power=1.5), sol_split).feasible


def test_unknown_task_and_window_are_caught():
    ev = evaluate(tiny(), Solution([Observation(100, 99, 0), Observation(150, 2, 7)]))
    assert len(ev.violations) == 2


def test_order_of_input_does_not_matter():
    a = Solution([Observation(100, 0, 0), Observation(150, 1, 0)])
    b = Solution([Observation(150, 1, 0), Observation(100, 0, 0)])
    assert evaluate(tiny(), a) == evaluate(tiny(), b)
