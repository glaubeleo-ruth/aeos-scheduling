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


# ---------- 네트워크, 일정표, 탐욕 해법: 작은 예 ----------

from aeos.greedy import KEYS, greedy_schedule
from aeos.network import build_network
from aeos.schedule import Schedule


def node(net, task_id, start):
    ids = [t.id for t in net.instance.tasks]
    hits = [u for u in range(net.n_nodes) if ids[net.task[u]] == task_id and net.start[u] == start]
    assert len(hits) == 1
    return hits[0]


def test_network_nodes_of_tiny():
    net = build_network(tiny(), dt=10)
    # A, B: (100 - 10) / 10 + 1 = 10개씩. C: 첫 시간창 11개, 둘째 시간창 10개.
    assert net.n_nodes == 41
    assert np.all(np.diff(net.start) >= 0)
    assert net.tau_max == pytest.approx(40.0)  # roll 범위 60도


def test_network_edges_of_tiny():
    net = build_network(tiny(), dt=10)
    a100 = node(net, 0, 100)
    assert net.has_edge(a100, node(net, 1, 150))  # 40초 필요, 딱 맞음
    assert not net.has_edge(a100, node(net, 1, 140))
    assert net.has_edge(a100, node(net, 2, 150))  # C까지는 25초, 시간창은 150부터
    assert net.has_edge(a100, node(net, 2, 5500))  # 다음 궤도는 항상 가능
    assert not net.has_edge(a100, node(net, 0, 150))  # 같은 요청
    # B는 150~190 (5개), C는 첫 시간창 150~250 (11개)와 둘째 시간창 (10개)
    succ = net.successors(a100)
    assert len(succ) == 26
    assert all(net.has_edge(a100, v) for v in succ)


def test_edge_stats_matches_brute_force():
    net = build_network(tiny(), dt=10)
    brute = sum(net.has_edge(u, v) for u in range(net.n_nodes) for v in range(net.n_nodes))
    stats = net.edge_stats()
    assert stats["edges"] == brute
    assert stats["near_edges"] + stats["far_edges"] == brute
    assert sum(len(net.successors(u)) for u in range(net.n_nodes)) == brute


def test_schedule_insert_and_remove():
    inst = tiny()
    a, b, c = inst.tasks
    s = Schedule(inst)
    assert s.earliest_start(b, b.windows[0]) == 100
    s.insert(b, b.windows[0], 100)
    assert s.earliest_start(a, a.windows[0]) == 150  # B(+30) 다음 A(-30)는 40초 뒤
    s.insert(a, a.windows[0], 150)
    assert s.earliest_start(c, c.windows[0]) == 185  # A(-30) 다음 C(0)는 25초 뒤
    assert s.earliest_start(b, b.windows[0]) is None  # 이미 넣은 요청
    s.remove(0)
    assert s.earliest_start(c, c.windows[0]) == 150  # B 다음 C는 135부터 가능, 시간창은 150부터
    assert s.profit == 5 and len(s) == 1
    assert evaluate(inst, s.solution()).feasible


def test_schedule_inserts_before_existing():
    inst = tiny()
    a, b, c = inst.tasks
    s = Schedule(inst)
    s.insert(c, c.windows[0], 250)
    # A는 C 앞에 들어간다. 뒤에 오는 C와의 전환 시간(25초)도 지켜야 한다.
    assert s.earliest_start(a, a.windows[0]) == 100
    s.insert(a, a.windows[0], 100)
    starts = s.feasible_starts(b, b.windows[0])
    assert starts.min() == 150 and starts.max() == 190  # A 뒤 40초, C 앞 25초
    assert evaluate(inst, s.solution()).feasible


def test_schedule_respects_resources():
    inst = tiny(power=1.5)
    a, b, c = inst.tasks
    s = Schedule(inst)
    s.insert(b, b.windows[0], 100)
    assert s.earliest_start(a, a.windows[0]) is None  # 같은 궤도의 전력 한도
    assert s.earliest_start(c, c.windows[0]) is None
    assert s.earliest_start(c, c.windows[1]) == 5500  # 다른 궤도


def test_greedy_on_tiny():
    for key in KEYS:
        s = greedy_schedule(tiny(), key)
        ev = evaluate(tiny(), s.solution())
        assert ev.feasible, (key, ev.violations)
        assert ev.profit == s.profit == 10  # 세 요청 모두 들어간다
    s = greedy_schedule(tiny(), "ratio")
    assert [(o.task_id, o.start) for o in s.obs] == [(1, 100), (0, 150), (2, 185)]


# ---------- ALNS: 작은 예 ----------

from aeos.alns import DESTROY, REPAIR, SA_CONFIG, AlnsConfig
from aeos.alns import solve as alns_solve


def crowded():
    """한 궤도에 요청 12개가 20초 간격으로 있다. 전력 한도 때문에 3개만 찍을 수 있다."""
    tasks = tuple(
        Task(i, priority=float(1 + (i * 5) % 12), duration=5, data=1, power=1,
             windows=(window(i, 100 + 40 * i, 160 + 40 * i, 0),))
        for i in range(12)
    )
    return Instance("crowded", tasks, 10800, float("inf"), 3.0)


def test_schedule_copy_is_independent():
    inst = tiny()
    s = Schedule(inst)
    s.insert(inst.tasks[1], inst.tasks[1].windows[0], 100)
    c = s.copy()
    c.remove(1)
    assert len(s) == 1 and len(c) == 0 and s.profit == 5 and c.profit == 0
    assert s.power[0] == 1 and c.power[0] == 0


def test_alns_keeps_feasibility_and_never_gets_worse():
    for seed in range(3):
        r = alns_solve(crowded(), time_limit=5, max_iters=200, seed=seed)
        assert r.evaluation.feasible, r.evaluation.violations
        assert r.evaluation.profit == pytest.approx(r.best_profit)
        assert r.best_profit >= r.initial_profit
        assert r.iterations == 200 == len(r.history["best"])
        assert all(b >= a for a, b in zip(r.history["best"], r.history["best"][1:]))


def test_alns_finds_the_three_best_in_crowded():
    # 이익은 1 + (5i mod 12)이라 1~12가 한 번씩 나온다. 가장 큰 셋은 12 + 11 + 10.
    r = alns_solve(crowded(), time_limit=5, max_iters=300, seed=0)
    assert r.best_profit == 33


def test_each_operator_pair_runs():
    for d in DESTROY:
        for rp in REPAIR:
            r = alns_solve(crowded(), time_limit=5, max_iters=30, seed=1, destroy=(d,), repair=(rp,))
            assert r.evaluation.feasible, (d, rp)


def test_sa_variant_and_reproducibility():
    a = alns_solve(crowded(), time_limit=5, max_iters=100, seed=7, **SA_CONFIG)
    b = alns_solve(crowded(), time_limit=5, max_iters=100, seed=7, **SA_CONFIG)
    assert a.evaluation.feasible
    assert a.history["candidate"] == b.history["candidate"]
    assert set(a.history["destroy"]) == {"random"} and set(a.history["repair"]) == {"greedy"}


def test_weights_are_recorded():
    r = alns_solve(crowded(), time_limit=5, max_iters=250, seed=0, segment=50)
    assert r.weights["iteration"] == [50, 100, 150, 200, 250]
    assert set(r.weights["destroy"][0]) == set(DESTROY)


# ---------- 궤도별 정확 수리 ----------

from aeos.alns import _Index, _orbit_best, _repair_orbit


def trap():
    """A(이익 10)를 넣으면 B, C(이익 6씩)가 시간이 안 맞는다. 우선순위 순 탐욕은 10, 최적은 B + C = 12.

    궤도 1에는 다른 요청 D가 있어 궤도를 하나만 고쳐도 되는지 본다.
    """
    tasks = (
        Task("A", priority=10, duration=30, data=1, power=1, windows=(window("A", 100, 140, 0),)),
        Task("B", priority=6, duration=10, data=1, power=1, windows=(window("B", 100, 120, 0),)),
        Task("C", priority=6, duration=10, data=1, power=1, windows=(window("C", 130, 150, 0),)),
        Task("D", priority=1, duration=10, data=1, power=1, windows=(window("D", 5000, 5100, 0, orbit=1),)),
    )
    return Instance("trap", tasks, 10800, float("inf"), 2.0)


def test_greedy_falls_into_the_trap():
    assert greedy_schedule(trap(), "priority").profit == 11


def test_orbit_best_finds_the_better_combination():
    inst = trap()
    s = Schedule(inst)
    best = _orbit_best(s, [(t, t.windows[0]) for t in inst.tasks[:3]], max_labels=100)
    assert best[0] == 12
    assert sorted(t.id for t, _, _ in best[1]) == ["B", "C"]


def test_repair_orbit_escapes_and_stays_feasible():
    inst = trap()
    s = greedy_schedule(inst, "priority")
    index = _Index(inst)
    cands = index.candidates(s, {0})
    _repair_orbit(s, cands, np.random.default_rng(0), index)
    ev = evaluate(inst, s.solution())
    assert ev.feasible, ev.violations
    assert s.profit == ev.profit == 13


def test_repair_orbit_respects_fixed_neighbours():
    # 궤도 0 바로 뒤에 다른 궤도의 촬영 E가 있으면 C가 끝난 뒤 E로 돌릴 시간이 모자라다
    inst = trap()
    e = Task("E", priority=50, duration=10, data=1, power=1, windows=(window("E", 151, 170, 60, orbit=2),))
    inst = Instance("trap+E", inst.tasks + (e,), 10800, float("inf"), 2.0)
    s = Schedule(inst)
    s.insert(e, e.windows[0], 151)
    best = _orbit_best(s, [(t, t.windows[0]) for t in inst.tasks[:3]], max_labels=100)
    assert "C" not in {t.id for t, _, _ in best[1]}
    for task, w, t in best[1]:
        s.insert(task, w, t)
    assert evaluate(inst, s.solution()).feasible


def test_alns_with_orbit_repair_beats_the_trap():
    r = alns_solve(trap(), time_limit=5, max_iters=20, seed=0, repair=("orbit",))
    assert r.evaluation.feasible and r.best_profit == 13


def test_orbit_best_handles_shots_of_other_orbits_in_between():
    # 다른 궤도의 촬영 F가 B와 C 사이(125~135초)에 고정되어 있으면 C는 못 넣는다
    inst = trap()
    f = Task("F", priority=50, duration=10, data=1, power=1, windows=(window("F", 125, 135, 0, orbit=3),))
    inst = Instance("trap+F", inst.tasks + (f,), 10800, float("inf"), 2.0)
    s = Schedule(inst)
    s.insert(f, f.windows[0], 125)
    best = _orbit_best(s, [(t, t.windows[0]) for t in inst.tasks[:3]], max_labels=100)
    assert [t.id for t, _, _ in best[1]] == ["B"]
    for task, w, t in best[1]:
        s.insert(task, w, t)
    assert evaluate(inst, s.solution()).feasible


def test_stall_triggers_orbit_sweep_and_escapes_the_trap():
    # 수리 연산자는 탐욕뿐이라 11에 갇힌다. 정체 5회 뒤 궤도 훑기가 13으로 끌어올린다
    r = alns_solve(trap(), time_limit=5, max_iters=30, seed=0, repair=("greedy",), local_search=False, init_key="priority", orbit_sweep_after=5)
    assert r.evaluation.feasible and r.best_profit == 13
    sw = r.history["sweeps"]
    assert sw["iteration"] and sw["after"][0] > sw["before"][0]


def test_sweep_can_be_turned_off():
    r = alns_solve(trap(), time_limit=5, max_iters=30, seed=0, repair=("greedy",), init_key="priority", orbit_sweep_after=None)
    assert r.history["sweeps"]["iteration"] == []


# ---------- 다중 위성 ----------

import json as _json

from aeos.instance import SATELLITE_OFFSET, load_eosbench_multi, local_time, satellite_of


def _scenario(tmp_path, power=(50.0, 50.0)):
    """위성 2대, 요청 2개. 요청 m1은 두 위성 모두에서, m2는 위성 1에서만 보인다."""
    def sat(i, p):
        return {"id": f"S{i}", "orbital_params": {}, "maneuverability_capability": {},
                "observation_capability": {"sensors": [{"sensor_id": f"S{i}_sensor", "data_rate_Mbps": 0.1,
                                                        "power_consumption_W": p}]},
                "satellite_specs": {"max_data_storage_GB": 1000.0, "max_power_W": 500.0}}

    def win(start, end, orbit):
        n = end - start + 1
        return {"start_time": f"2025-11-18T12:00:{start:02d}", "end_time": f"2025-11-18T12:00:{end:02d}",
                "orbit_number": orbit, "agile_data": {"roll_angles": [0.0] * n, "pitch_angles": [0.0] * n,
                                                      "yaw_angles": [0.0] * n}}

    raw = {
        "metadata": {"creation_time": "2025-11-18T12:00:00", "duration": 3600},
        "satellites": [sat(0, power[0]), sat(1, power[1])],
        "missions": [{"id": "m1", "priority": 5, "observation_requirement": {"duration_s": 5}},
                     {"id": "m2", "priority": 3, "observation_requirement": {"duration_s": 5}}],
        "observation_windows": [
            {"satellite_id": "S0", "mission_id": "m1", "time_windows": [win(10, 20, 1)]},
            {"satellite_id": "S1", "mission_id": "m1", "time_windows": [win(10, 20, 7)]},
            {"satellite_id": "S1", "mission_id": "m2", "time_windows": [win(12, 22, 7)]},
        ],
    }
    p = tmp_path / "Sats2_M2_test.json"
    p.write_text(_json.dumps(raw))
    return p


def test_multi_loader_merges_windows_per_task(tmp_path):
    inst = load_eosbench_multi(_scenario(tmp_path))
    m1, m2 = inst.task("m1"), inst.task("m2")
    assert [satellite_of(w) for w in m1.windows] == [0, 1] and [satellite_of(w) for w in m2.windows] == [1]
    w = m1.windows[1]
    assert w.start == 10 + SATELLITE_OFFSET and local_time(w, w.start) == 10
    assert len({w.orbit for t in inst.tasks for w in t.windows}) == 2  # 위성마다 궤도가 따로다
    assert inst.meta["satellites"] == ["S0", "S1"]


def test_multi_satellite_uses_both_satellites_and_each_task_once(tmp_path):
    # 위성 1 혼자서는 m1과 m2가 시간이 겹쳐 하나만 찍는다. 위성 둘이면 둘 다 찍는다
    inst = load_eosbench_multi(_scenario(tmp_path))
    s = greedy_schedule(inst, "priority")
    ev = evaluate(inst, s.solution())
    assert ev.feasible, ev.violations
    assert s.profit == 8 and len(s) == 2
    assert {satellite_of(inst.task(o.task_id).windows[o.window]) for o in s.obs} == {0, 1}
    one = load_eosbench_multi(_scenario(tmp_path), satellites=[1])
    assert greedy_schedule(one, "priority").profit == 5


def test_multi_loader_rejects_different_sensors(tmp_path):
    with pytest.raises(ValueError):
        load_eosbench_multi(_scenario(tmp_path, power=(50.0, 60.0)))
