"""가능해를 유지하면서 촬영을 넣고 빼는 일정표. 탐욕 해법과 ALNS가 함께 쓴다.

촬영 시각은 1초 격자에서 고른다. EOS-Bench의 자세 각도가 1초 간격으로 주어지기 때문이다.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict

import numpy as np

from .instance import Instance, Observation, Solution, Task, Window
from .transition import transition_time_array

EPS = 1e-6


class Schedule:
    def __init__(self, instance: Instance):
        self.instance = instance
        self.obs: list[Observation] = []  # 시작 시각 오름차순
        self._starts: list[float] = []
        self._ends: list[float] = []
        self._att_start: list[np.ndarray] = []
        self._att_end: list[np.ndarray] = []
        self._orbits: list[int] = []
        self.by_task: dict = {}
        self.power: dict[int, float] = defaultdict(float)
        self.data: dict[int, float] = defaultdict(float)
        self.profit = 0.0

    def copy(self) -> "Schedule":
        other = Schedule(self.instance)
        other.obs = list(self.obs)
        other._starts = list(self._starts)
        other._ends = list(self._ends)
        other._att_start = list(self._att_start)
        other._att_end = list(self._att_end)
        other._orbits = list(self._orbits)
        other.by_task = dict(self.by_task)
        other.power = defaultdict(float, self.power)
        other.data = defaultdict(float, self.data)
        other.profit = self.profit
        return other

    def orbit_of(self, task_id) -> int:
        return self._orbits[self.obs.index(self.by_task[task_id])]

    def __len__(self) -> int:
        return len(self.obs)

    def solution(self) -> Solution:
        return Solution(list(self.obs))

    def fits_resources(self, task: Task, w: Window) -> bool:
        inst = self.instance
        return (
            self.power[w.orbit] + task.power <= inst.power_per_orbit + EPS
            and self.data[w.orbit] + task.data <= inst.storage_per_orbit + EPS
        )

    def feasible_starts(self, task: Task, w: Window) -> np.ndarray:
        """시간창 w 안에서 지금 일정에 끼워 넣을 수 있는 시작 시각들 (오름차순)."""
        if task.id in self.by_task or not self.fits_resources(task, w):
            return np.zeros(0)
        d = task.duration
        last = w.end - d
        if last < w.start - EPS:
            return np.zeros(0)
        ts = np.unique(np.concatenate(([w.start], np.arange(math.ceil(w.start), math.floor(last + EPS) + 1.0))))
        ts = ts[ts <= last + EPS]
        a0 = np.column_stack([np.interp(ts, w.times, a) for a in (w.roll, w.pitch, w.yaw)])
        a1 = np.column_stack([np.interp(ts + d, w.times, a) for a in (w.roll, w.pitch, w.yaw)])
        ag = self.instance.agility

        idx = np.searchsorted(self._starts, ts, side="right")  # 각 후보보다 먼저 시작한 촬영 수
        ok = np.ones(len(ts), dtype=bool)
        for k in np.unique(idx):
            m = idx == k
            if k > 0:
                need = transition_time_array(np.abs(a0[m] - self._att_end[k - 1]).sum(axis=1), ag)
                ok[m] &= self._ends[k - 1] + need <= ts[m] + EPS
            elif self.instance.initial_attitude is not None:
                init = np.asarray(self.instance.initial_attitude)
                ok[m] &= transition_time_array(np.abs(a0[m] - init).sum(axis=1), ag) <= ts[m] + EPS
            if k < len(self.obs):
                need = transition_time_array(np.abs(self._att_start[k] - a1[m]).sum(axis=1), ag)
                ok[m] &= ts[m] + d + need <= self._starts[k] + EPS
        return ts[ok]

    def earliest_start(self, task: Task, w: Window) -> float | None:
        ts = self.feasible_starts(task, w)
        return float(ts[0]) if ts.size else None

    def insert(self, task: Task, w: Window, start: float) -> None:
        k = bisect.bisect_right(self._starts, start)
        end = start + task.duration
        self.obs.insert(k, Observation(start, task.id, w.index))
        self._starts.insert(k, start)
        self._ends.insert(k, end)
        self._att_start.insert(k, np.asarray(w.attitude(start)))
        self._att_end.insert(k, np.asarray(w.attitude(end)))
        self._orbits.insert(k, w.orbit)
        self.by_task[task.id] = self.obs[k]
        self.power[w.orbit] += task.power
        self.data[w.orbit] += task.data
        self.profit += task.priority

    def remove(self, task_id) -> None:
        o = self.by_task.pop(task_id)
        k = self.obs.index(o)
        task = self.instance.task(task_id)
        orbit = self._orbits[k]
        for lst in (self.obs, self._starts, self._ends, self._att_start, self._att_end, self._orbits):
            del lst[k]
        self.power[orbit] -= task.power
        self.data[orbit] -= task.data
        self.profit -= task.priority

    def try_insert(self, task: Task) -> bool:
        """시간순으로 첫 번째 가능한 시간창의 가장 이른 시각에 넣는다."""
        for w in task.windows:
            t = self.earliest_start(task, w)
            if t is not None:
                self.insert(task, w, t)
                return True
        return False


def from_solution(instance: Instance, solution: Solution) -> Schedule:
    """가능해 solution을 일정표로 옮긴다. 넣을 수 없는 촬영이 있으면 ValueError."""
    sched = Schedule(instance)
    for o in sorted(solution.observations, key=lambda o: o.start):
        task = instance.task(o.task_id)
        w = task.windows[o.window]
        if not np.any(np.abs(sched.feasible_starts(task, w) - o.start) <= EPS):
            raise ValueError(f"observation of {o.task_id} at {o.start} is not feasible")
        sched.insert(task, w, o.start)
    return sched
