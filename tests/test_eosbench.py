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
