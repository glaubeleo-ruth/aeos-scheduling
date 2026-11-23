"""위성별 경로 동적계획법 (DP). 라그랑주 분해 (LR-DP)의 부분 문제 풀이기.

위성마다 시간축 하나 위에서 다음을 정확히 푼다.

    최대화  sum_{v in 경로} w_v
    조건    경로는 시작 시각 순서, 연속한 두 노드 u -> v는 end_u + tau(u, v) <= start_v (평가기와 같은 규칙),
            같은 궤도 안에서 같은 요청을 연달아 찍지 않는다 (network.has_edge와 같음),
            궤도 라벨이 같은 촬영이 연달아 이어지는 구간마다 촬영 수 <= K (궤도당 촬영 한도).

w_v는 노드마다 주는 가중치다 (예: 이익 - 요청 가격 lambda).

원래 문제에 비해 푼 것 (모두 완화라서, 가격의 합 + 이 DP의 값이 원래 문제 (같은 Δt 격자)의 상한이 된다):
- 요청은 한 번만: 라그랑주 분해에서 가격으로 옮긴다. 다른 궤도에 있는 같은 요청, 같은 궤도에서 다른 촬영을 사이에 둔 같은 요청은 막지 않는다.
- 궤도당 한도의 세기: EOS-Bench의 궤도 경계에서는 두 궤도의 시간창이 시간상 겹친다 (24h S16에서 이웃한 궤도 쌍의
  절반, 최대 409초). 경로가 궤도 a -> b -> a로 되돌아오면 a의 개수를 처음부터 다시 센다. 궤도 순서가 되돌아가지 않는 경로에서는
  정확하다. 결과의 cap_violations에 실제로 한도를 넘은 궤도 수를 적는다.

계산:
- 노드는 네트워크 순서 (시작 시각 순) 그대로 쓴다. 위성마다 시간축이 SATELLITE_OFFSET만큼 떨어져 있어 위성별로 연속된 구간이다.
- 상태 f[v, k] = v에서 끝나고 v의 궤도에서 k+1번째 촬영인 경로의 최댓값.
  같은 궤도에서 오면 k-1 -> k, 다른 궤도에서 오거나 v에서 시작하면 k = 0.
- 먼 선행 노드 (end_u + tau_max <= start_v)는 항상 가능하다. 종료 시각 순으로 지나가며
  (궤도, k)마다 요청이 다른 상위 2개, 위성마다 궤도가 다른 상위 2개만 들고 있다 (같은 요청 / 같은 궤도를 빼고 고르기 위해).
- 가까운 선행 노드는 전환 시간을 실제로 계산한다. 가능한 것만 한 번 구해 CSR로 저장하고 반복마다 다시 쓴다.
- 위성끼리는 독립이라 numba prange로 병렬로 푼다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .instance import ORBIT_OFFSET
from .network import EPS, Network
from .transition import AGILITY_PROFILES

NEG = -1e300


def orbit_capacity(net: Network) -> int:
    """궤도당 촬영 한도 K. 촬영마다 전력이 같고 저장 용량이 한도가 되지 않을 때만 정확하다."""
    inst = net.instance
    used = np.unique(net.task)
    if used.size == 0:
        return 0
    power = np.array([inst.tasks[int(i)].power for i in used])
    data = np.array([inst.tasks[int(i)].data for i in used])
    if not np.allclose(power, power[0]):
        raise NotImplementedError("path DP needs the same power per shot for every task")
    k = int(np.floor(inst.power_per_orbit / power[0] + 1e-9)) if power[0] > 0 else 10 ** 9
    k = min(k, int(np.unique(net.orbit, return_counts=True)[1].max()))
    if k * data.max() > inst.storage_per_orbit:
        raise NotImplementedError("path DP assumes the storage limit never binds")
    if k > 200:
        raise ValueError(f"orbit capacity {k} is too large for the DP (power limit off?)")
    return k


@njit(cache=True)
def _tau(dg, v1, v2, v3, v4):
    if dg <= 10.0:
        return 11.66
    if dg <= 30.0:
        return 5.0 + dg / v1
    if dg <= 60.0:
        return 10.0 + dg / v2
    if dg <= 90.0:
        return 16.0 + dg / v3
    return 22.0 + dg / v4


@njit(parallel=True, cache=True)
def _near_edges(seg_ptr, start, end, a0, a1, task, orb, tau_max, tau_min, max_dur, speeds, count_only, ptr, idx):
    """노드 v마다 가까운 선행 노드 u를 센다 / 채운다: 먼 노드가 아니고, 전환이 가능하고, (같은 궤도의 같은 요청)이 아닌 것."""
    v1, v2, v3, v4 = speeds[0], speeds[1], speeds[2], speeds[3]
    for s in prange(seg_ptr.size - 1):
        lo, hi = seg_ptr[s], seg_ptr[s + 1]
        md = max_dur[s]
        for v in range(lo, hi):
            c = 0
            sv = start[v]
            u = v - 1
            while u >= lo and start[u] > sv - tau_max - md - EPS:
                eu = end[u]
                if eu + tau_max > sv + EPS and eu + tau_min <= sv + EPS and not (orb[u] == orb[v] and task[u] == task[v]):
                    dg = abs(a0[v, 0] - a1[u, 0]) + abs(a0[v, 1] - a1[u, 1]) + abs(a0[v, 2] - a1[u, 2])
                    if eu + _tau(dg, v1, v2, v3, v4) <= sv + EPS:
                        if not count_only:
                            idx[ptr[v] + c] = u
                        c += 1
                u -= 1
            if count_only:
                ptr[v + 1] = c


@njit(parallel=True, cache=True)
def _dp(seg_ptr, start, end, end_order, task, orb, ptr, idx, w, K, tau_max, n_orb,
        f, back, best_any, best_k, seg_val, seg_node):
    for s in prange(seg_ptr.size - 1):
        lo, hi = seg_ptr[s], seg_ptr[s + 1]
        # 궤도 o, 개수 k마다 먼 선행 노드 중 요청이 다른 상위 2개 (값, 노드, 요청)
        ov1 = np.full((n_orb, K), NEG)
        oa1 = np.full((n_orb, K), -1, dtype=np.int64)
        ot1 = np.full((n_orb, K), -1, dtype=np.int64)
        ov2 = np.full((n_orb, K), NEG)
        oa2 = np.full((n_orb, K), -1, dtype=np.int64)
        # 먼 선행 노드 중 best_any가 큰, 궤도가 다른 상위 2개
        g1, ga1, go1, g2, ga2 = NEG, -1, -1, NEG, -1
        p = lo
        bv, bn = 0.0, -1
        for v in range(lo, hi):
            th = start[v] - tau_max + EPS
            while p < hi and end[end_order[p]] <= th:
                u = end_order[p]
                o, t = orb[u], task[u]
                for k in range(K):
                    val = f[u, k]
                    if val > ov1[o, k]:
                        if t != ot1[o, k]:
                            ov2[o, k], oa2[o, k] = ov1[o, k], oa1[o, k]
                        ov1[o, k], oa1[o, k], ot1[o, k] = val, u, t
                    elif t != ot1[o, k] and val > ov2[o, k]:
                        ov2[o, k], oa2[o, k] = val, u
                val = best_any[u]
                if val > g1:
                    if o != go1:
                        g2, ga2 = g1, ga1
                    g1, ga1, go1 = val, u, o
                elif o != go1 and val > g2:
                    g2, ga2 = val, u
                p += 1
            o, t = orb[v], task[v]
            # k = 0: v에서 시작하거나, 다른 궤도의 촬영 다음
            base, arg = 0.0, -1
            if go1 != o:
                if g1 > base:
                    base, arg = g1, ga1
            elif g2 > base:
                base, arg = g2, ga2
            # k >= 1: 같은 궤도, 다른 요청의 먼 선행 노드
            for k in range(1, K):
                if ot1[o, k - 1] != t:
                    f[v, k], back[v, k] = ov1[o, k - 1], oa1[o, k - 1]
                else:
                    f[v, k], back[v, k] = ov2[o, k - 1], oa2[o, k - 1]
            for j in range(ptr[v], ptr[v + 1]):
                u = idx[j]
                if orb[u] != o:
                    if best_any[u] > base:
                        base, arg = best_any[u], u
                else:  # 같은 궤도 (같은 요청은 CSR에서 이미 뺐다)
                    for k in range(1, K):
                        if f[u, k - 1] > f[v, k]:
                            f[v, k], back[v, k] = f[u, k - 1], u
            f[v, 0], back[v, 0] = base + w[v], arg
            bk, bval = 0, f[v, 0]
            for k in range(1, K):
                if back[v, k] >= 0:
                    f[v, k] += w[v]
                    if f[v, k] > bval:
                        bk, bval = k, f[v, k]
                else:
                    f[v, k] = NEG
            best_any[v], best_k[v] = bval, bk
            if bval > bv + 1e-12:
                bv, bn = bval, v
        seg_val[s], seg_node[s] = bv, bn


@dataclass
class DPResult:
    values: np.ndarray  # 위성별 최적값 (빈 경로면 0)
    nodes: np.ndarray  # 고른 노드 (네트워크 번호), 시간순
    cap_violations: int  # 궤도 개수를 다시 센 탓에 실제로 궤도당 한도를 넘은 궤도 수

    @property
    def total(self) -> float:
        return float(self.values.sum())


class PathDP:
    """한 네트워크에 대해 가까운 간선을 미리 구해 두고, 가중치만 바꿔 가며 여러 번 푼다."""

    def __init__(self, net: Network, capacity: int | None = None):
        self.net = net
        self.K = orbit_capacity(net) if capacity is None else int(capacity)
        n = net.n_nodes
        if n and np.any(np.diff(net.start) < 0):
            raise ValueError("network nodes must be sorted by start time")
        self.orbit_ids, orb = np.unique(net.orbit, return_inverse=True)
        self.orb = orb.astype(np.int64)
        self.task = net.task.astype(np.int64)
        sat = net.orbit // ORBIT_OFFSET
        if n and np.any(np.diff(sat) < 0):
            raise ValueError("satellites must occupy separate, increasing stretches of the time axis")
        self.sat_ids, counts = np.unique(sat, return_counts=True)
        self.seg_ptr = np.zeros(self.sat_ids.size + 1, dtype=np.int64)
        np.cumsum(counts, out=self.seg_ptr[1:])
        self.start = np.ascontiguousarray(net.start, dtype=np.float64)
        self.end = np.ascontiguousarray(net.end, dtype=np.float64)
        a0 = np.ascontiguousarray(net.att_start, dtype=np.float64)
        a1 = np.ascontiguousarray(net.att_end, dtype=np.float64)
        dur = self.end - self.start
        self.max_dur = np.array([dur[a:b].max() for a, b in zip(self.seg_ptr[:-1], self.seg_ptr[1:])])
        seg = np.repeat(np.arange(self.sat_ids.size), counts)
        self.end_order = np.lexsort((self.end, seg)).astype(np.int64)  # 위성 안에서 종료 시각 순
        speeds = np.array(AGILITY_PROFILES[net.instance.agility], dtype=np.float64)
        self.tau_max = float(net.tau_max)
        tau_min = min(11.66, 5.0 + 10.0 / speeds[0]) - 1e-9  # 전환 시간의 최솟값 (high 프로필은 11.66초보다 짧다)
        ptr = np.zeros(n + 1, dtype=np.int64)
        args = (self.seg_ptr, self.start, self.end, a0, a1, self.task, self.orb, self.tau_max, tau_min, self.max_dur,
                speeds)
        _near_edges(*args, True, ptr, np.zeros(0, dtype=np.int32))
        np.cumsum(ptr, out=ptr)
        idx = np.zeros(int(ptr[-1]), dtype=np.int32)
        _near_edges(*args, False, ptr, idx)
        self.ptr, self.idx = ptr, idx
        kk = max(self.K, 1)
        self._f = np.empty((n, kk), dtype=np.float64)
        self._back = np.empty((n, kk), dtype=np.int64)
        self._best_any = np.empty(n, dtype=np.float64)
        self._best_k = np.empty(n, dtype=np.int64)

    @property
    def n_near_edges(self) -> int:
        return int(self.idx.size)

    def solve(self, weights: np.ndarray) -> DPResult:
        """weights: 네트워크 노드 번호 순의 가중치."""
        n_seg = self.sat_ids.size
        if self.K == 0 or self.net.n_nodes == 0:
            return DPResult(np.zeros(n_seg), np.zeros(0, dtype=int), 0)
        w = np.ascontiguousarray(weights, dtype=np.float64)
        seg_val = np.zeros(n_seg)
        seg_node = np.full(n_seg, -1, dtype=np.int64)
        _dp(self.seg_ptr, self.start, self.end, self.end_order, self.task, self.orb, self.ptr, self.idx, w, self.K,
            self.tau_max, self.orbit_ids.size, self._f, self._back, self._best_any, self._best_k, seg_val, seg_node)
        nodes = []
        for v in seg_node[seg_node >= 0]:
            v, k, path = int(v), int(self._best_k[v]), []
            while v >= 0:
                path.append(v)
                u = int(self._back[v, k])
                if k > 0:
                    k -= 1
                elif u >= 0:
                    k = int(self._best_k[u])
                v = u
            nodes.extend(reversed(path))
        nodes = np.array(nodes, dtype=np.int64)
        per_orbit = np.bincount(self.orb[nodes], minlength=self.orbit_ids.size) if nodes.size else np.zeros(1)
        return DPResult(seg_val, nodes, int((per_orbit > self.K).sum()))
