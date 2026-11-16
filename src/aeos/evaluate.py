"""해의 가능성 검사와 목적값 계산. 모든 해법이 이 함수 하나로 평가받는다. 단계 1.

검사하는 제약 (docs/01_problem_definition.md):
1. 요청당 최대 한 번
2. 촬영이 시간창 안에 들어감
3. 연속한 두 촬영 사이에 자세 전환 시간이 확보됨
   (초기 자세가 주어지면 첫 촬영도 검사)
4. 궤도당 저장 용량과 전력 한도
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .instance import Instance, Solution
from .transition import slew_time

EPS = 1e-6


@dataclass
class Evaluation:
    feasible: bool
    profit: float  # TP: 촬영한 요청의 우선순위 합
    n_observed: int
    completion_rate: float  # TCR
    violations: list[str] = field(default_factory=list)


def evaluate(instance: Instance, solution: Solution) -> Evaluation:
    violations: list[str] = []
    obs = solution.sorted()

    seen: set[int] = set()
    data_by_orbit: dict[int, float] = defaultdict(float)
    power_by_orbit: dict[int, float] = defaultdict(float)
    profit = 0.0

    prev_end = 0.0
    prev_att = instance.initial_attitude
    prev_label = "start"

    for o in obs:
        label = f"task {o.task_id}@{o.start:g}"
        try:
            task = instance.task(o.task_id)
        except KeyError:
            violations.append(f"{label}: unknown task")
            continue
        if not 0 <= o.window < len(task.windows):
            violations.append(f"{label}: unknown window {o.window}")
            continue
        w = task.windows[o.window]
        end = o.start + task.duration

        if o.task_id in seen:
            violations.append(f"{label}: task observed more than once")
        seen.add(o.task_id)

        if o.start < w.start - EPS or end > w.end + EPS:
            violations.append(
                f"{label}: outside window [{w.start:g}, {w.end:g}] (ends {end:g})"
            )

        att = w.attitude(o.start)
        need = 0.0 if prev_att is None else slew_time(prev_att, att, instance.agility)
        if prev_end + need > o.start + EPS:
            violations.append(
                f"{label}: transition from {prev_label} needs {need:.2f}s, "
                f"only {o.start - prev_end:.2f}s available"
            )

        data_by_orbit[w.orbit] += task.data
        power_by_orbit[w.orbit] += task.power
        profit += task.priority

        prev_end = end
        prev_att = w.attitude(end)
        prev_label = label

    for orbit, used in sorted(data_by_orbit.items()):
        if used > instance.storage_per_orbit + EPS:
            violations.append(
                f"orbit {orbit}: storage {used:g} > {instance.storage_per_orbit:g}"
            )
    for orbit, used in sorted(power_by_orbit.items()):
        if used > instance.power_per_orbit + EPS:
            violations.append(
                f"orbit {orbit}: power {used:g} > {instance.power_per_orbit:g}"
            )

    n = len(seen)
    return Evaluation(
        feasible=not violations,
        profit=profit,
        n_observed=n,
        completion_rate=n / instance.n_tasks if instance.n_tasks else 0.0,
        violations=violations,
    )
