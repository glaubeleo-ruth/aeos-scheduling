"""E20 보폭 분기 진단. 저장소 루트에서 python experiments/run_e20.py [--first-step] [--out 출력 파일].

출력 파일을 주지 않으면 results/E20/pilot.jsonl (--first-step이면 first_step.jsonl)에 쓴다.
예전처럼 출력 파일을 위치 인자로 주어도 된다.

확대 진단 (experiment.md의 "E20 · 확대 진단 설계"): 144~168시로 잘라 낸 데이터를 AEOS_DATA로 고른다.
    AEOS_DATA=data/processed/e20_144_168 python experiments/run_e20.py --expand fixed    # → results/E20/expand_fixed.jsonl
    AEOS_DATA=data/processed/e20_144_168 python experiments/run_e20.py --expand update   # → results/E20/expand_update.jsonl
끊기면 같은 명령을 다시 돌리면 끝난 줄은 건너뛴다. --starts로 구간을, --calls로 호출 수를 줄여 짧게 확인할 수 있다."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

from run_e18 import load  # AEOS_CITIES=fixed를 먼저 정하므로 run_e12보다 먼저 가져온다
from run_e12 import stats

import numba
import numpy as np

from aeos.alns import _Index
from aeos.evaluate import evaluate
from aeos.greedy import greedy_schedule
from aeos.instance import Solution
from aeos.lrdp import primal, round_average
from aeos.mip import snap_start
from aeos.network import build_network
from aeos.path_dp import PathDP
from aeos.schedule import EPS

SCALES = (0.5, 1.0, 2.0)
CHECKPOINTS = (1, 5, 15, 30)
# 확대 진단
EXPAND_STARTS = (144, 150, 156, 162)
EXPAND_CHECKPOINTS = (1, 5, 15, 30, 60)
EXPAND_RECORD = (4, 15, 30, 100, 600)
EXPAND_RULES = (("fixed", 0.5), ("fixed", 1.0), ("fixed", 2.0), ("first", 0.5))
# 갱신 목표: lrdp.solve 기본값과 같은 가능해 주기
AVERAGE, WARMUP, PRIMAL_EVERY = 0.1, 6, 3


@dataclass(frozen=True)
class State:
    prices: np.ndarray
    direction: np.ndarray
    gradient: np.ndarray
    value: float
    upper: float
    theta: float
    stall: int
    calls: int = 1
    target: float = 0.0  # Polyak 목표 (10초 격자에서 검증한 가능해 이익)
    xbar: np.ndarray | None = None  # 갱신 목표에서만: DP 해 평균
    rounds: int = 0
    best_1s: float = 0.0  # 갱신 목표에서만: 원래 시각 (1초) 가능해 이익의 최댓값


class DualPilot:
    """검증된 격자 목표를 사용하는 LR-DP 가격 갱신.

    update=False: 목표를 격자로 옮긴 탐욕해로 고정한다 (파일럿).
    update=True: lrdp.solve처럼 1번째와 3의 배수 호출에서 가능해를 만들고 (6번째부터 DP 해 평균의 반올림,
    순서를 번갈아), 10초 격자로 옮겨 평가기로 검증한 이익이 목표보다 크면 목표로 쓴다.
    """

    def __init__(self, instance, deflect: float, update: bool = False):
        net = build_network(instance, 10.0)
        self.instance, self.net, self.update = instance, net, update
        self.index = _Index(instance) if update else None
        self.dp = PathDP(net)
        self.profit = net.profit.astype(float)
        self.task_count = instance.n_tasks
        self.indices = np.stack((net.task, self.dp.orb + self.task_count))
        self.capacity = np.r_[np.ones(self.task_count), np.full(self.dp.orbit_ids.size, self.dp.K)]
        self.deflect = deflect
        greedy = greedy_schedule(instance, "ratio")
        self.greedy_1s = greedy.profit
        self.target = self.grid_profit(greedy)  # 시작 목표
        if self.target is None:
            raise ValueError("격자로 옮긴 탐욕해가 가능하지 않다")

    def grid_profit(self, schedule):
        """원래 시각의 해를 10초 격자로 옮겨 평가기로 검증한 이익. 가능하지 않으면 None."""
        nodes = snap_start(self.net, schedule.solution())
        evaluation = evaluate(self.instance, Solution([self.net.observation(int(node)) for node in nodes]))
        return evaluation.profit if evaluation.feasible else None

    def measure(self, prices, direction, prev: State | None = None):
        route = self.dp.solve(self.profit - prices[self.indices[0]] - prices[self.indices[1]])
        value = float(self.capacity @ prices + route.total)
        if prev is None:
            upper, theta, stall, calls = float("inf"), 1.0, 0, 1
            target, xbar, rounds, best_1s = self.target, None, 0, self.greedy_1s
            if self.update:
                xbar = np.zeros(self.net.n_nodes)
        else:
            upper, theta, stall, calls = prev.upper, prev.theta, prev.stall, prev.calls + 1
            target, xbar, rounds, best_1s = prev.target, prev.xbar, prev.rounds, prev.best_1s
        if self.update:
            xbar = xbar * (1.0 - AVERAGE)  # 새 배열: 분기한 상태끼리 공유하지 않는다
            xbar[route.nodes] += AVERAGE
            if calls == 1 or calls % PRIMAL_EVERY == 0:
                if calls >= WARMUP:
                    candidate = round_average(self.instance, self.net, xbar, self.index, by_profit=bool(rounds % 2))
                    rounds += 1
                else:
                    candidate = primal(self.instance, self.net, route.nodes, self.index)
                best_1s = max(best_1s, candidate.profit)
                grid = self.grid_profit(candidate)
                if grid is not None and grid > target + EPS:
                    target = grid
        if value < target - EPS:
            raise ValueError(f"격자 상한 {value} < 가능해 {target}")
        counts = np.bincount(self.indices[:, route.nodes].ravel(), minlength=prices.size)
        gradient = self.capacity - counts
        gradient[(prices <= 0) & (gradient > 0)] = 0
        if value < upper - EPS:
            upper, stall = value, 0
        else:
            stall += 1
            if stall >= 5:
                theta, stall = theta / 2, 0
        return State(prices, direction, gradient, value, upper, theta, stall, calls, target, xbar, rounds, best_1s)

    def advance(self, state: State, scale: float) -> State:
        if not state.gradient.any() or state.upper - state.target <= EPS:
            return state
        direction = state.gradient + self.deflect * state.direction
        norm = direction @ direction
        if norm <= 0:
            return state
        step = scale * state.theta * (state.value - state.target) / norm
        prices = np.maximum(0, state.prices - step * direction)
        return self.measure(prices, direction, state)


def probe(pilot: DualPilot, state: State):
    immediate = {}
    immediate_value = {}
    future = {}
    for first in SCALES:
        child = pilot.advance(state, first)
        immediate[first] = child.upper
        immediate_value[first] = child.value
        ends = []
        for second in SCALES:
            grandchild = pilot.advance(child, second)
            ends.extend(pilot.advance(grandchild, third).upper for third in SCALES)
        future[first] = min(ends)
    best_now = min(immediate.values())
    best_myopic = min(future[a] for a in SCALES if immediate[a] <= best_now + EPS)
    return dict(immediate=immediate, immediate_value=immediate_value, three_step=future,
                opportunity=best_myopic - min(future.values()), upper=state.upper, target=state.target)


def run_pilot(out: Path):
    with out.open("w") as stream:
        for start in (6, 30):
            instance = load(6, start, sats="S7")
            for deflect in (0.5, 0.9):
                pilot = DualPilot(instance, deflect)
                zero = np.zeros_like(pilot.capacity)
                initial = pilot.measure(zero, zero)
                for scale in SCALES:
                    state = initial
                    probes = {}
                    bounds = {}
                    for iteration in range(1, 601):
                        if scale == 1 and iteration in CHECKPOINTS:
                            probes[iteration] = probe(pilot, state)
                        if iteration in (100, 600):
                            bounds[iteration] = state.upper
                        if iteration < 600:
                            state = pilot.advance(state, scale)
                    row = dict(start_h=start, hours=6, deflect=deflect, scale=scale,
                               initial=initial.upper, grid_target=pilot.target,
                               bounds=bounds, probes=probes)
                    print(json.dumps(row), file=stream, flush=True)
                    print(start, deflect, scale, bounds, flush=True)


def run_first_step(out: Path):
    """첫 보폭만 바꾼 뒤 공통 갱신으로 돌아간다."""
    with out.open("w") as stream:
        for start in (6, 30):
            instance = load(6, start, sats="S7")
            for deflect in (0.5, 0.9):
                pilot = DualPilot(instance, deflect)
                zero = np.zeros_like(pilot.capacity)
                initial = pilot.measure(zero, zero)
                for first in (0.5, 1.0):
                    state = initial
                    bounds = {}
                    for call in range(2, 101):
                        state = pilot.advance(state, first if call == 2 else 1.0)
                        if call in (4, 15, 30, 100):
                            bounds[call] = state.upper
                    row = dict(start_h=start, deflect=deflect, first=first, bounds=bounds)
                    print(json.dumps(row), file=stream, flush=True)
                    print(row, flush=True)


def run_expand(out: Path, mode: str, starts=EXPAND_STARTS, calls: int = 600):
    """확대 진단: 구간 4개 × 굴절 2개 × 규칙 4개. 배율 1 궤적에서 분기 진단을 함께 한다."""
    done = set()
    if out.exists():
        done = {(r["start_h"], r["deflect"], r["rule"], r["scale"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    record = tuple(c for c in EXPAND_RECORD if c <= calls)
    with out.open("a") as stream:
        for start in starts:
            instance = None
            for deflect in (0.5, 0.9):
                todo = [(rule, scale) for rule, scale in EXPAND_RULES if (start, deflect, rule, scale) not in done]
                if not todo:
                    continue
                if instance is None:
                    instance = load(6, start, sats="S7")
                pilot = DualPilot(instance, deflect, update=mode == "update")
                zero = np.zeros_like(pilot.capacity)
                initial = pilot.measure(zero, zero)
                for rule, scale in todo:
                    t0 = time.time()
                    state = initial
                    probes, bounds, targets, best_1s = {}, {}, {}, {}
                    for call in range(1, calls + 1):
                        if rule == "fixed" and scale == 1 and call in EXPAND_CHECKPOINTS:
                            probes[call] = probe(pilot, state)
                        if call in record:
                            bounds[call], targets[call], best_1s[call] = state.upper, state.target, state.best_1s
                        if call < calls:
                            state = pilot.advance(state, scale if rule == "fixed" or call == 1 else 1.0)
                    row = dict(start_h=start, hours=6, sats="S7", target_mode=mode, deflect=deflect, rule=rule, scale=scale,
                               **stats(instance), initial=initial.upper, start_target=pilot.target,
                               greedy_1s=pilot.greedy_1s, bounds=bounds, targets=targets, best_1s=best_1s,
                               dp_calls=state.calls, probes=probes, wall_s=round(time.time() - t0, 1))
                    print(json.dumps(row), file=stream, flush=True)
                    print(start, deflect, rule, scale, bounds, f"{row['wall_s']}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-step", action="store_true")
    parser.add_argument("--expand", choices=("fixed", "update"), help="확대 진단 (목표: 고정 또는 갱신)")
    parser.add_argument("--starts", type=int, nargs="+", default=list(EXPAND_STARTS), help="--expand 구간 시작 시각")
    parser.add_argument("--calls", type=int, default=600, help="--expand 규칙마다 DP 호출 수 (짧은 확인용)")
    parser.add_argument("--out", type=Path, help="결과 jsonl 경로 (기본: results/E20/pilot.jsonl 또는 first_step.jsonl)")
    parser.add_argument("output", nargs="?", type=Path, help=argparse.SUPPRESS)  # 예전 호출 방식 (위치 인자)
    args = parser.parse_args()
    if args.out and args.output and args.out != args.output:
        parser.error("--out과 위치 인자로 서로 다른 출력 파일을 주었다")
    if args.expand and args.first_step:
        parser.error("--expand와 --first-step은 함께 쓸 수 없다")
    numba.set_num_threads(1)
    name = f"expand_{args.expand}.jsonl" if args.expand else "first_step.jsonl" if args.first_step else "pilot.jsonl"
    out = args.out or args.output or Path(__file__).resolve().parent / "results" / "E20" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.expand:
        run_expand(out, args.expand, args.starts, args.calls)
    else:
        (run_first_step if args.first_step else run_pilot)(out)


if __name__ == "__main__":
    main()
