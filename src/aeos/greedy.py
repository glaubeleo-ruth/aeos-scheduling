"""탐욕 기준 해법. 정렬 기준에 따라 요청을 하나씩 넣고, 자리가 없으면 건너뛴다. 단계 2."""
from __future__ import annotations

from .instance import Instance, Solution, Task
from .schedule import Schedule

# 값이 작은 요청부터 넣는다.
KEYS = {
    "ratio": lambda t: (-t.priority / t.duration, t.id),  # 촬영 시간 대비 이익이 큰 순
    "priority": lambda t: (-t.priority, t.duration, t.id),  # 이익이 큰 순
    "deadline": lambda t: (t.windows[-1].end, -t.priority, t.id),  # 마지막 기회가 빨리 끝나는 순
    "scarce": lambda t: (len(t.windows), -t.priority, t.id),  # 시간창이 적은 순
}


def greedy_schedule(instance: Instance, key: str = "ratio") -> Schedule:
    order: list[Task] = sorted((t for t in instance.tasks if t.windows), key=KEYS[key])
    schedule = Schedule(instance)
    for task in order:
        schedule.try_insert(task)
    return schedule


def solve(instance: Instance, key: str = "ratio") -> Solution:
    return greedy_schedule(instance, key).solution()
