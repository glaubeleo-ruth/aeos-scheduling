"""자료 구조(Window, Task, Instance, Observation, Solution)와 EOS-Bench 로더. 단계 0.

시간 단위는 초(시나리오 시작 시각 기준), 각도 단위는 도(degree).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

Attitude = tuple[float, float, float]  # (roll, pitch, yaw)


@dataclass(frozen=True)
class Window:
    """요청 하나를 볼 수 있는 시간창 하나. 자세 각도는 times 격자 위의 값."""

    task_id: int | str
    index: int  # 같은 요청 안에서의 시간창 번호
    orbit: int
    start: float
    end: float
    times: np.ndarray = field(repr=False, compare=False)
    roll: np.ndarray = field(repr=False, compare=False)
    pitch: np.ndarray = field(repr=False, compare=False)
    yaw: np.ndarray = field(repr=False, compare=False)

    def attitude(self, t: float) -> Attitude:
        """시각 t에 목표를 보기 위한 자세. 격자 사이는 선형 보간."""
        return (
            float(np.interp(t, self.times, self.roll)),
            float(np.interp(t, self.times, self.pitch)),
            float(np.interp(t, self.times, self.yaw)),
        )


@dataclass(frozen=True)
class Task:
    id: int | str
    priority: float
    duration: float  # 필요 촬영 시간
    data: float  # 한 번 촬영의 데이터량 (GB)
    power: float  # 한 번 촬영의 전력 소모
    windows: tuple[Window, ...]


@dataclass(frozen=True)
class Instance:
    name: str
    tasks: tuple[Task, ...]
    horizon: float  # 계획 기간 길이
    storage_per_orbit: float  # S
    power_per_orbit: float  # P
    agility: str = "standard"
    # 첫 촬영 전 자세. None이면 첫 촬영에는 전환 시간을 요구하지 않는다 (EOS-Bench와 같음).
    initial_attitude: Attitude | None = None
    meta: dict = field(default_factory=dict, compare=False)

    def task(self, task_id: int | str) -> Task:
        return self._by_id[task_id]

    @property
    def _by_id(self) -> dict[int | str, Task]:
        cache = self.__dict__.get("_cache")
        if cache is None:
            cache = {t.id: t for t in self.tasks}
            object.__setattr__(self, "_cache", cache)
        return cache

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_windows(self) -> int:
        return sum(len(t.windows) for t in self.tasks)


@dataclass(frozen=True, order=True)
class Observation:
    """촬영 하나: 요청 task_id를 시간창 window에서 시각 start에 시작."""

    start: float
    task_id: int | str
    window: int


@dataclass
class Solution:
    observations: list[Observation] = field(default_factory=list)

    def sorted(self) -> list[Observation]:
        return sorted(self.observations)

    def task_ids(self) -> set[int | str]:
        return {o.task_id for o in self.observations}


# ---------- EOS-Bench 로더 ----------

def _parse_time(text: str) -> datetime:
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def load_eosbench(
    path: str | Path,
    *,
    start_h: float = 0.0,
    end_h: float | None = None,
    agility: str = "standard",
    satellite: int = 0,
    drop_unreachable: bool = True,
) -> Instance:
    """EOS-Bench 시나리오 JSON에서 위성 한 대의 인스턴스를 만든다.

    start_h, end_h: 계획 기간 (시나리오 시작 후 시간). 이 구간에 완전히 들어가는 시간창만 쓴다.
    필요 촬영 시간보다 짧은 시간창은 쓸 수 없으므로 버린다.
    drop_unreachable: 쓸 수 있는 시간창이 하나도 없는 요청을 뺀다.

    자원 계산은 EOS-Bench의 constraint_model.py를 따른다.
    - 데이터량(GB) = data_rate_Mbps * 촬영 시간 / (8 * 1024)
    - 전력: 촬영 한 번에 power_consumption_W, 궤도당 합이 max_power_W 이하
    """
    path = Path(path)
    raw = json.loads(path.read_text())

    t0 = _parse_time(raw["metadata"]["creation_time"])
    total = float(raw["metadata"]["duration"])
    lo = start_h * 3600.0
    hi = total if end_h is None else min(total, end_h * 3600.0)

    sat = raw["satellites"][satellite]
    sat_id = sat["id"]
    sensor = sat["observation_capability"]["sensors"][0]
    specs = sat["satellite_specs"]

    windows_by_mission: dict[str, list[dict]] = {}
    for entry in raw["observation_windows"]:
        if entry["satellite_id"] == sat_id:
            windows_by_mission.setdefault(entry["mission_id"], []).extend(entry["time_windows"])

    tasks: list[Task] = []
    n_raw = n_short = n_outside = 0
    for m in raw["missions"]:
        duration = float(m["observation_requirement"]["duration_s"])
        windows: list[Window] = []
        for w in windows_by_mission.get(m["id"], []):
            n_raw += 1
            start = (_parse_time(w["start_time"]) - t0).total_seconds()
            end = (_parse_time(w["end_time"]) - t0).total_seconds()
            if start < lo or end > hi:
                n_outside += 1
                continue
            if end - start < duration:
                n_short += 1
                continue
            angles = w["agile_data"]
            pitch = np.asarray(angles["pitch_angles"], dtype=float)
            windows.append(
                Window(
                    task_id=m["id"],
                    index=len(windows),
                    orbit=int(w["orbit_number"]),
                    start=start,
                    end=end,
                    times=start + np.arange(len(pitch), dtype=float),  # 1초 간격
                    roll=np.asarray(angles["roll_angles"], dtype=float),
                    pitch=pitch,
                    yaw=np.asarray(angles["yaw_angles"], dtype=float),
                )
            )
        if windows or not drop_unreachable:
            tasks.append(
                Task(
                    id=m["id"],
                    priority=float(m["priority"]),
                    duration=duration,
                    data=float(sensor["data_rate_Mbps"]) * duration / (8.0 * 1024.0),
                    power=float(sensor["power_consumption_W"]),
                    windows=tuple(windows),
                )
            )

    return Instance(
        name=f"{path.stem}_{start_h:g}h-{hi / 3600:g}h",
        tasks=tuple(tasks),
        horizon=hi - lo,
        storage_per_orbit=float(specs["max_data_storage_GB"]),
        power_per_orbit=float(specs["max_power_W"]),
        agility=agility,
        meta={
            "source": path.name,
            "scenario_id": raw.get("scenario_id"),
            "satellite": sat_id,
            "start_s": lo,
            "end_s": hi,
            "missions_total": len(raw["missions"]),
            "windows_raw": n_raw,
            "windows_outside_horizon": n_outside,
            "windows_too_short": n_short,
        },
    )
