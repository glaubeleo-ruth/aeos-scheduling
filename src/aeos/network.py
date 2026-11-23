"""촬영 기회 네트워크. 단계 1.

노드 = (요청, 시간창, 시작 시각). 시작 시각은 시간창 안에서 dt 간격.
간선 u -> v = u를 끝내고 자세를 바꿔도 v의 시작에 늦지 않는 쌍 (서로 다른 요청).

간선은 두 종류로 나뉜다.
- 가까운 간선: 시간 간격이 tau_max보다 짧아 전환 시간을 실제로 계산해야 하는 쌍.
- 먼 간선: 시간 간격이 tau_max 이상이라 자세와 무관하게 항상 가능한 쌍.
먼 간선은 수가 매우 많으므로 저장하지 않고 개수만 센다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instance import Instance, Observation
from .transition import transition_time, transition_time_array

EPS = 1e-6


@dataclass
class Network:
    instance: Instance
    dt: float
    task: np.ndarray  # 노드별 요청 번호 (instance.tasks의 인덱스)
    window: np.ndarray  # 노드별 시간창 번호
    start: np.ndarray  # 촬영 시작 시각. 오름차순으로 정렬되어 있다
    end: np.ndarray  # 촬영 종료 시각
    att_start: np.ndarray  # (N, 3) 시작 시각의 자세 (roll, pitch, yaw)
    att_end: np.ndarray  # (N, 3) 종료 시각의 자세
    orbit: np.ndarray
    profit: np.ndarray
    tau_max: float  # 이 인스턴스에서 나올 수 있는 전환 시간의 상한

    @property
    def n_nodes(self) -> int:
        return len(self.start)

    def observation(self, u: int) -> Observation:
        t = self.instance.tasks[int(self.task[u])]
        return Observation(float(self.start[u]), t.id, int(self.window[u]))

    def _split(self, u: int) -> tuple[int, int]:
        """u의 후속 후보 범위: [lo, far)는 계산이 필요한 구간, [far, N)은 항상 가능한 구간."""
        lo = int(np.searchsorted(self.start, self.end[u] - EPS, side="left"))
        far = int(np.searchsorted(self.start, self.end[u] + self.tau_max - EPS, side="left"))
        return lo, far

    def near_successors(self, u: int) -> np.ndarray:
        """전환 시간을 계산해서 가능하다고 확인된 가까운 후속 노드."""
        lo, far = self._split(u)
        cand = np.arange(lo, far)
        if cand.size == 0:
            return cand
        dg = np.abs(self.att_start[cand] - self.att_end[u]).sum(axis=1)
        need = transition_time_array(dg, self.instance.agility)
        ok = (self.end[u] + need <= self.start[cand] + EPS) & (self.task[cand] != self.task[u])
        return cand[ok]

    def successors(self, u: int) -> np.ndarray:
        """u 다음에 올 수 있는 모든 노드."""
        _, far = self._split(u)
        rest = np.arange(far, self.n_nodes)
        return np.concatenate([self.near_successors(u), rest[self.task[rest] != self.task[u]]])

    def has_edge(self, u: int, v: int) -> bool:
        if self.task[u] == self.task[v] or self.start[v] < self.end[u] - EPS:
            return False
        dg = float(np.abs(self.att_start[v] - self.att_end[u]).sum())
        return self.end[u] + transition_time(dg, self.instance.agility) <= self.start[v] + EPS

    def conflicts(self, u: int) -> np.ndarray:
        """u보다 뒤(정렬 순서)에 있으면서 u와 함께 고를 수 없는 다른 요청의 노드.

        겹치는 촬영과, 전환 시간이 모자란 가까운 쌍이 모두 들어간다.
        """
        _, far = self._split(u)
        cand = np.arange(u + 1, far)
        if cand.size == 0:
            return cand
        dg = np.abs(self.att_start[cand] - self.att_end[u]).sum(axis=1)
        need = transition_time_array(dg, self.instance.agility)
        ok = self.end[u] + need <= self.start[cand] + EPS
        return cand[~ok & (self.task[cand] != self.task[u])]

    def conflict_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """모든 충돌 쌍 (u, v), u < v. conflicts(u)를 모든 u에 대해 모은 것과 같은 집합이다.

        u마다 도는 대신 간격 k = v - u마다 모든 u를 한꺼번에 계산한다. 반복 수는 가장 긴 후보 구간의 길이다.
        """
        n = self.n_nodes
        far = np.searchsorted(self.start, self.end + self.tau_max - EPS, side="left")
        length = far - np.arange(n) - 1
        order = np.argsort(-length, kind="stable")  # 후보 구간이 긴 노드부터
        sorted_len = length[order]
        rows, cols = [], []
        k_max = int(sorted_len[0]) if n else 0
        for k in range(1, k_max + 1):
            u = order[: int(np.searchsorted(-sorted_len, -k, side="right"))]  # 구간 길이가 k 이상인 노드
            v = u + k
            dg = np.abs(self.att_start[v] - self.att_end[u]).sum(axis=1)
            need = transition_time_array(dg, self.instance.agility)
            bad = (self.end[u] + need > self.start[v] + EPS) & (self.task[v] != self.task[u])
            if bad.any():
                rows.append(u[bad].astype(np.int32))
                cols.append(v[bad].astype(np.int32))
        if not rows:
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        return np.concatenate(rows), np.concatenate(cols)

    def count_shortcut_violations(self) -> dict:
        """u -> v -> w가 차례로 가능한데 u와 w는 직접 충돌하는 경우를 센다.

        이런 경우가 있으면 충돌 쌍 모형은 경로 모형이 허용하는 해를 버린다.
        """
        triples = violations = 0
        for u in range(self.n_nodes):
            bad = self.conflicts(u)
            if bad.size == 0:
                continue
            bad_set = set(bad.tolist())
            for v in self.near_successors(u):
                for w in self.near_successors(int(v)):
                    if self.task[w] == self.task[u]:
                        continue
                    triples += 1
                    if int(w) in bad_set:
                        violations += 1
        return {"triples_checked": triples, "violations": violations}

    def edge_stats(self) -> dict:
        """간선 수를 센다. 간선 자체는 저장하지 않는다."""
        n = self.n_nodes
        by_task = [np.flatnonzero(self.task == i) for i in range(self.instance.n_tasks)]
        near_pairs = near_edges = far_edges = 0
        for u in range(n):
            lo, far = self._split(u)
            near_pairs += far - lo
            near_edges += self.near_successors(u).size
            same = by_task[int(self.task[u])]
            far_edges += (n - far) - (same.size - int(np.searchsorted(same, far, side="left")))
        return {
            "nodes": n,
            "edges": near_edges + far_edges,
            "near_pairs_checked": near_pairs,
            "near_edges": near_edges,
            "far_edges": far_edges,
            "tau_max": self.tau_max,
        }


def build_network(instance: Instance, dt: float = 10.0) -> Network:
    cols: dict[str, list] = {k: [] for k in ("task", "window", "start", "end", "a0", "a1", "orbit", "profit")}
    for i, t in enumerate(instance.tasks):
        for w in t.windows:
            k = int(np.floor((w.end - w.start - t.duration) / dt + EPS)) + 1
            starts = w.start + dt * np.arange(k)
            ends = starts + t.duration
            cols["task"].append(np.full(k, i))
            cols["window"].append(np.full(k, w.index))
            cols["start"].append(starts)
            cols["end"].append(ends)
            cols["a0"].append(np.column_stack([np.interp(starts, w.times, a) for a in (w.roll, w.pitch, w.yaw)]))
            cols["a1"].append(np.column_stack([np.interp(ends, w.times, a) for a in (w.roll, w.pitch, w.yaw)]))
            cols["orbit"].append(np.full(k, w.orbit))
            cols["profit"].append(np.full(k, t.priority))

    if not cols["start"]:
        empty = np.zeros(0)
        return Network(instance, dt, empty.astype(int), empty.astype(int), empty, empty,
                       np.zeros((0, 3)), np.zeros((0, 3)), empty.astype(int), empty, 0.0)

    start = np.concatenate(cols["start"])
    order = np.argsort(start, kind="stable")
    a0 = np.vstack(cols["a0"])[order]
    a1 = np.vstack(cols["a1"])[order]
    # 자세 차이의 상한: 축마다 (최댓값 - 최솟값)을 더한 것
    both = np.vstack([a0, a1])
    dg_bound = float((both.max(axis=0) - both.min(axis=0)).sum())
    tau_max = max(transition_time(0.0, instance.agility), transition_time(dg_bound, instance.agility))

    return Network(
        instance=instance,
        dt=dt,
        task=np.concatenate(cols["task"])[order].astype(int),
        window=np.concatenate(cols["window"])[order].astype(int),
        start=start[order],
        end=np.concatenate(cols["end"])[order],
        att_start=a0,
        att_end=a1,
        orbit=np.concatenate(cols["orbit"])[order].astype(int),
        profit=np.concatenate(cols["profit"])[order],
        tau_max=tau_max,
    )
