"""실제 EOS-Bench 데이터(output_s1)로 로더와 평가기를 검사한다.

데이터가 data/raw/output_s1/에 없으면 건너뛴다. Colab에서 scripts/fetch_data.py로 받는다.
기대값은 2026-11-16에 output_s1을 직접 세어 확인한 숫자다.
"""
from pathlib import Path

import numpy as np
import pytest

from aeos.evaluate import evaluate
from aeos.instance import Observation, Solution, load_eosbench
from aeos.transition import slew_time

DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "output_s1"
DIST0 = DATA / "Sats1_M100_T7d_dist0.json"
DIST1 = DATA / "Sats1_M100_T7d_dist1.json"

pytestmark = pytest.mark.skipif(not DIST0.exists(), reason="EOS-Bench output_s1 not downloaded")


@pytest.fixture(scope="module")
def week():
    return load_eosbench(DIST0)


@pytest.mark.parametrize(
    "path, raw, short",
    [(DIST0, 963, 41), (DIST1, 715, 28)],
)
def test_counts_match_raw_file(path, raw, short):
    inst = load_eosbench(path, drop_unreachable=False)
    assert inst.n_tasks == 100
    assert inst.meta["windows_raw"] == raw
    assert inst.meta["windows_too_short"] == short
    assert inst.n_windows == raw - short
    assert inst.horizon == 7 * 86400


def test_satellite_and_resources(week):
    assert week.meta["satellite"] == "ALOS-2_39766"
    assert week.storage_per_orbit == 1000.0
    assert week.power_per_orbit == 500.0
    for t in week.tasks:
        assert t.power == 50.0  # 궤도당 최대 10번 촬영
        assert t.data == pytest.approx(0.1 * t.duration / 8192)
        assert 1 <= t.priority <= 10
        assert 5 <= t.duration <= 15


def test_windows_are_consistent(week):
    for t in week.tasks:
        assert [w.index for w in t.windows] == list(range(len(t.windows)))
        for w in t.windows:
            assert w.task_id == t.id
            assert 0 <= w.start < w.end <= week.horizon
            assert w.end - w.start >= t.duration
            # 각도는 1초 간격이고 시간창 길이만큼 있다.
            assert len(w.times) == len(w.roll) == len(w.pitch) == len(w.yaw)
            assert len(w.times) in (w.end - w.start, w.end - w.start + 1)
            assert w.times[0] == w.start
            for arr in (w.roll, w.pitch, w.yaw):
                assert np.all(np.isfinite(arr))
            assert w.attitude(w.start) == (w.roll[0], w.pitch[0], w.yaw[0])


def test_attitude_changes_within_window(week):
    """같은 목표라도 촬영 시각에 따라 자세가 달라진다 (이 문제의 핵심 가정)."""
    long_windows = [w for t in week.tasks for w in t.windows if w.end - w.start >= 120]
    assert long_windows
    moved = [abs(w.pitch[-1] - w.pitch[0]) + abs(w.roll[-1] - w.roll[0]) + abs(w.yaw[-1] - w.yaw[0])
             for w in long_windows]
    assert np.median(moved) > 10.0


def test_horizon_filter(week):
    half_day = load_eosbench(DIST0, end_h=12)
    day = load_eosbench(DIST0, end_h=24)
    assert 0 < half_day.n_windows <= day.n_windows <= week.n_windows
    assert half_day.horizon == 12 * 3600
    assert all(w.end <= 12 * 3600 for t in half_day.tasks for w in t.windows)
    assert all(t.windows for t in half_day.tasks)  # 시간창 없는 요청은 빠진다
    late = load_eosbench(DIST0, start_h=24, end_h=48)
    assert all(24 * 3600 <= w.start and w.end <= 48 * 3600 for t in late.tasks for w in t.windows)


def test_every_single_observation_is_feasible(week):
    for t in week.tasks:
        for w in t.windows:
            for start in (w.start, w.end - t.duration):
                ev = evaluate(week, Solution([Observation(start, t.id, w.index)]))
                assert ev.feasible, ev.violations
                assert ev.profit == t.priority


def test_evaluator_on_real_pairs(week):
    """시간순으로 이어지는 실제 시간창 두 개로 전환 시간 검사를 확인한다."""
    wins = sorted(((w, t) for t in week.tasks for w in t.windows), key=lambda x: x[0].start)
    checked = 0
    for (w1, t1), (w2, t2) in zip(wins, wins[1:]):
        if t1.id == t2.id:
            continue
        s1 = w1.start
        e1 = s1 + t1.duration
        need = slew_time(w1.attitude(e1), w2.attitude(w2.end - t2.duration), week.agility)
        s2 = w2.end - t2.duration
        ev = evaluate(week, Solution([Observation(s1, t1.id, w1.index), Observation(s2, t2.id, w2.index)]))
        assert ev.feasible == (e1 + need <= s2 + 1e-6)
        checked += 1
    assert checked > 100


# ---------- 네트워크와 탐욕 해법 ----------

from aeos.greedy import KEYS, greedy_schedule
from aeos.network import build_network


@pytest.fixture(scope="module")
def day():
    return load_eosbench(DIST0, end_h=24)


@pytest.mark.parametrize("end_h, dt, nodes", [(12, 10, 854), (24, 10, 1615), (None, 10, 12163), (24, 5, 3164)])
def test_network_node_counts(end_h, dt, nodes):
    assert build_network(load_eosbench(DIST0, end_h=end_h), dt=dt).n_nodes == nodes


def pair_feasible(inst, net, u, v):
    return evaluate(inst, Solution([net.observation(u), net.observation(v)])).feasible


def test_edges_agree_with_evaluator(day):
    net = build_network(day, dt=10)
    rng = np.random.default_rng(0)
    checked_yes = checked_no = 0
    for u in rng.choice(net.n_nodes, size=150, replace=False):
        lo, far = net._split(int(u))
        near = set(net.near_successors(int(u)).tolist())
        for v in range(lo, far):
            if net.task[v] == net.task[u]:
                continue
            ok = pair_feasible(day, net, int(u), v)
            assert ok == (v in near)
            checked_yes += ok
            checked_no += not ok
        # 먼 후속 노드는 계산 없이 가능하다고 본다. 평가기로 확인한다.
        rest = [v for v in range(far, net.n_nodes) if net.task[v] != net.task[u]]
        for v in rng.choice(rest, size=min(5, len(rest)), replace=False) if rest else []:
            assert pair_feasible(day, net, int(u), int(v))
    assert checked_yes > 20 and checked_no > 20


def test_edge_stats_are_consistent(day):
    net = build_network(day, dt=10)
    stats = net.edge_stats()
    assert stats["nodes"] == 1615
    assert stats["edges"] == sum(len(net.successors(u)) for u in range(net.n_nodes))
    assert stats["near_edges"] <= stats["near_pairs_checked"]
    assert stats["far_edges"] > stats["near_edges"]


@pytest.mark.parametrize("path", [DIST0, DIST1])
@pytest.mark.parametrize("key", list(KEYS))
def test_greedy_is_feasible_on_real_data(path, key):
    inst = load_eosbench(path)
    s = greedy_schedule(inst, key)
    ev = evaluate(inst, s.solution())
    assert ev.feasible, ev.violations[:3]
    assert ev.profit == pytest.approx(s.profit)
    assert ev.n_observed == len(s) > 50
    assert max(s.power.values()) <= inst.power_per_orbit


# ---------- 여러 인스턴스 합치기 (output_re_s1의 도시 인스턴스) ----------

CITY_DIR = DATA.parent / "output_re_s1"
CITIES = sorted(CITY_DIR.glob("Sats1_M100_T7.0d_cities_*.json"))
need_cities = pytest.mark.skipif(len(CITIES) < 10, reason="EOS-Bench output_re_s1 not downloaded")


@need_cities
def test_merge_keeps_every_task_and_window():
    parts = [load_eosbench(p, drop_unreachable=False) for p in CITIES[:3]]
    merged = load_eosbench(CITIES[:3], drop_unreachable=False)
    assert merged.n_tasks == 300 == sum(p.n_tasks for p in parts)
    assert merged.n_windows == sum(p.n_windows for p in parts)
    assert merged.meta["windows_raw"] == sum(p.meta["windows_raw"] for p in parts)
    assert sum(t.priority for t in merged.tasks) == sum(t.priority for p in parts for t in p.tasks)
    # id에 파일 꼬리표가 붙고, 시간창 내용은 그대로다.
    first = parts[0].tasks[0]
    same = merged.task(f"cities_01:{first.id}")
    assert [(w.start, w.end, w.orbit) for w in same.windows] == [(w.start, w.end, w.orbit) for w in first.windows]
    assert np.array_equal(same.windows[0].pitch, first.windows[0].pitch)


@need_cities
def test_merge_all_cities_and_solve_greedily():
    inst = load_eosbench(CITIES, end_h=24)
    assert inst.meta["missions_total"] == 1000
    assert len({t.id for t in inst.tasks}) == inst.n_tasks
    s = greedy_schedule(inst, "ratio")
    ev = evaluate(inst, s.solution())
    assert ev.feasible, ev.violations[:3]
    assert ev.n_observed < inst.n_tasks  # 요청이 많아지면 전부 찍을 수 없다
    assert max(s.power.values()) <= inst.power_per_orbit


@need_cities
def test_merge_rejects_different_satellite_settings(tmp_path):
    import json

    raw = json.loads(CITIES[0].read_text())
    raw["satellites"][0]["satellite_specs"]["max_power_W"] = 999.0
    other = tmp_path / "Sats1_M100_T7.0d_cities_99.json"
    other.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="specs"):
        load_eosbench([CITIES[0], other])


# ---------- ALNS ----------

from aeos.alns import solve as alns_solve


@need_cities
def test_alns_on_real_instance():
    inst = load_eosbench(CITIES, end_h=12)
    r = alns_solve(inst, time_limit=8, seed=0)
    assert r.evaluation.feasible, r.evaluation.violations[:3]
    assert r.evaluation.profit == pytest.approx(r.best_profit)
    assert r.best_profit >= r.initial_profit
    assert r.best_profit <= 710  # 1초 격자의 최적값 (Gurobi로 확인)
    assert r.iterations > 20
