"""자료 구조(Window, Task, Instance, Observation, Solution)와 EOS-Bench 로더. 단계 0.

시간 단위는 초(시나리오 시작 시각 기준), 각도 단위는 도(degree).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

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


def _satellite_config(raw: dict, satellite: int) -> dict:
    """인스턴스를 합칠 때 같아야 하는 설정."""
    sat = raw["satellites"][satellite]
    return {
        "id": sat["id"],
        "orbit": sat["orbital_params"],
        "maneuverability": sat["maneuverability_capability"],
        "sensors": sat["observation_capability"]["sensors"],
        "specs": sat["satellite_specs"],
        "start": raw["metadata"]["creation_time"],
        "duration": raw["metadata"]["duration"],
    }


def load_eosbench(
    path: str | Path | Sequence[str | Path],
    *,
    start_h: float = 0.0,
    end_h: float | None = None,
    agility: str = "standard",
    satellite: int = 0,
    drop_unreachable: bool = True,
    _raws: Sequence[dict] | None = None,
) -> Instance:
    """EOS-Bench 시나리오 JSON에서 위성 한 대의 인스턴스를 만든다.

    path: 파일 하나 또는 여러 개. 여러 개면 요청을 합쳐 하나의 인스턴스로 만든다.
        합치려면 위성, 궤도, 센서, 자원 한도, 시작 시각이 모두 같아야 한다 (다르면 ValueError).
        이때 요청 id는 "파일 꼬리표:원래 id"가 된다.
    start_h, end_h: 계획 기간 (시나리오 시작 후 시간). 이 구간에 완전히 들어가는 시간창만 쓴다.
    필요 촬영 시간보다 짧은 시간창은 쓸 수 없으므로 버린다.
    drop_unreachable: 쓸 수 있는 시간창이 하나도 없는 요청을 뺀다.

    자원 계산은 EOS-Bench의 constraint_model.py를 따른다.
    - 데이터량(GB) = data_rate_Mbps * 촬영 시간 / (8 * 1024)
    - 전력: 촬영 한 번에 power_consumption_W, 궤도당 합이 max_power_W 이하
    """
    paths = [Path(path)] if isinstance(path, (str, Path)) else [Path(p) for p in path]
    if not paths:
        raise ValueError("no files given")
    raws = list(_raws) if _raws is not None else [json.loads(p.read_text()) for p in paths]
    merged = len(paths) > 1

    config = _satellite_config(raws[0], satellite)
    for p, r in zip(paths[1:], raws[1:]):
        other = _satellite_config(r, satellite)
        if other != config:
            keys = [k for k in config if config[k] != other[k]]
            raise ValueError(f"{p.name} cannot be merged with {paths[0].name}: different {keys}")

    raw = raws[0]
    t0 = _parse_time(raw["metadata"]["creation_time"])
    total = float(raw["metadata"]["duration"])
    lo = start_h * 3600.0
    hi = total if end_h is None else min(total, end_h * 3600.0)
    for p, r in zip(paths, raws):  # scripts/slice_data.py로 잘라 낸 파일: 남긴 구간 밖을 요청하면 시간창이 빠진다
        cut = (r["metadata"].get("extra") or {}).get("sliced_s")
        if cut and (lo < cut[0] or hi > cut[1]):
            raise ValueError(f"{p.name} keeps only {cut[0] / 3600:g}h-{cut[1] / 3600:g}h, "
                             f"but {lo / 3600:g}h-{hi / 3600:g}h was requested")

    sat = raw["satellites"][satellite]
    sat_id = sat["id"]
    sensor = sat["observation_capability"]["sensors"][0]
    specs = sat["satellite_specs"]

    tasks: list[Task] = []
    n_missions = n_raw = n_short = n_outside = 0
    for p, r in zip(paths, raws):
        tag = "_".join(p.stem.split("_")[3:]) or p.stem
        windows_by_mission: dict[str, list[dict]] = {}
        for entry in r["observation_windows"]:
            if entry["satellite_id"] == sat_id:
                windows_by_mission.setdefault(entry["mission_id"], []).extend(entry["time_windows"])
        for m in r["missions"]:
            n_missions += 1
            task_id = f"{tag}:{m['id']}" if merged else m["id"]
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
                        task_id=task_id,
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
                        id=task_id,
                        priority=float(m["priority"]),
                        duration=duration,
                        data=float(sensor["data_rate_Mbps"]) * duration / (8.0 * 1024.0),
                        power=float(sensor["power_consumption_W"]),
                        windows=tuple(windows),
                    )
                )

    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("duplicate mission ids")
    stem = paths[0].stem if not merged else f"{paths[0].stem.rsplit('_', 1)[0]}_x{len(paths)}"
    return Instance(
        name=f"{stem}_{start_h:g}h-{hi / 3600:g}h",
        tasks=tuple(tasks),
        horizon=hi - lo,
        storage_per_orbit=float(specs["max_data_storage_GB"]),
        power_per_orbit=float(specs["max_power_W"]),
        agility=agility,
        meta={
            "sources": [p.name for p in paths],
            "satellite": sat_id,
            "start_s": lo,
            "end_s": hi,
            "missions_total": n_missions,
            "windows_raw": n_raw,
            "windows_outside_horizon": n_outside,
            "windows_too_short": n_short,
        },
    )


# ---------- 다중 위성 ----------

SATELLITE_OFFSET = 10_000_000.0  # 위성마다 시간축을 이만큼 (초) 떼어 놓는다. 계획 기간(최대 7일 = 604,800초)보다 훨씬 길다
ORBIT_OFFSET = 100_000  # 위성 s의 궤도 번호 = s * ORBIT_OFFSET + 원래 궤도 번호


def load_eosbench_multi(
    path: str | Path | Sequence[str | Path],
    *,
    satellites: Sequence[int] | None = None,
    start_h: float = 0.0,
    end_h: float | None = None,
    agility: str = "standard",
) -> Instance:
    """EOS-Bench 다중 위성 시나리오에서, 여러 위성을 한 인스턴스로 합친다.

    위성 s의 시간창은 시간축에서 s * SATELLITE_OFFSET초 뒤로, 궤도 번호는 s * ORBIT_OFFSET 뒤로 옮긴다.
    위성끼리는 시간이 멀리 떨어져 서로 전환 시간 제약을 주지 않고, 궤도별 자원 한도도 위성마다 따로 걸린다.
    요청 하나의 시간창은 모든 위성의 것을 합친다. 그래서 "요청은 많아야 한 번 촬영"이 그대로 지켜지고,
    일정표, 평가기, 탐욕, ALNS, MIP를 고치지 않고 쓸 수 있다. 위성 배정은 시간창 선택으로 정해진다.

    위성들의 센서(전력·데이터량)와 자원 한도가 같아야 한다 (다르면 ValueError).
    satellite_of(window)와 local_time(window, t)로 원래 위성과 시각을 되찾는다.
    """
    paths = [Path(path)] if isinstance(path, (str, Path)) else [Path(p) for p in path]
    raws = [json.loads(p.read_text()) for p in paths]  # 한 번만 읽는다 (위성 20대 묶음은 파일 하나가 1.7GB)
    sats = list(range(len(raws[0]["satellites"]))) if satellites is None else list(satellites)
    path = paths[0] if len(paths) == 1 else paths  # 여러 파일이면 load_eosbench가 요청을 합친다
    singles = [load_eosbench(path, start_h=start_h, end_h=end_h, agility=agility, satellite=s, drop_unreachable=False,
                             _raws=raws)
               for s in sats]
    del raws
    base = singles[0]
    for inst in singles[1:]:
        for a, b in zip(base.tasks, inst.tasks):
            if (a.id, a.priority, a.duration, a.data, a.power) != (b.id, b.priority, b.duration, b.data, b.power):
                raise ValueError(f"satellites differ for task {a.id}: sensors or missions do not match")
        if (inst.storage_per_orbit, inst.power_per_orbit) != (base.storage_per_orbit, base.power_per_orbit):
            raise ValueError("satellites have different resource limits")

    tasks = []
    for parts in zip(*(inst.tasks for inst in singles)):
        windows = []
        for s, task in zip(sats, parts):
            off = s * SATELLITE_OFFSET
            for w in task.windows:
                windows.append(Window(
                    task_id=w.task_id, index=len(windows), orbit=s * ORBIT_OFFSET + w.orbit,
                    start=w.start + off, end=w.end + off, times=w.times + off,
                    roll=w.roll, pitch=w.pitch, yaw=w.yaw,
                ))
        if windows:
            tasks.append(Task(id=parts[0].id, priority=parts[0].priority, duration=parts[0].duration,
                              data=parts[0].data, power=parts[0].power, windows=tuple(windows)))
    return Instance(
        name=f"{base.name.rsplit('_', 1)[0]}_sats{''.join(map(str, sats))}_{start_h:g}h-{base.meta['end_s'] / 3600:g}h",
        tasks=tuple(tasks),
        horizon=base.horizon,
        storage_per_orbit=base.storage_per_orbit,
        power_per_orbit=base.power_per_orbit,
        agility=agility,
        meta={
            "sources": [p.name for p in paths],
            "satellites": [inst.meta["satellite"] for inst in singles],
            "satellite_index": sats,
            "start_s": base.meta["start_s"],
            "end_s": base.meta["end_s"],
            "missions_total": base.meta["missions_total"],
        },
    )


def satellite_of(window: Window) -> int:
    """다중 위성 인스턴스의 시간창이 속한 위성 번호 (원래 시나리오의 번호)."""
    return window.orbit // ORBIT_OFFSET


def local_time(window: Window, t: float) -> float:
    """다중 위성 인스턴스의 시각 t를 그 위성의 원래 시각(시나리오 시작 후 초)으로 되돌린다."""
    return t - satellite_of(window) * SATELLITE_OFFSET
