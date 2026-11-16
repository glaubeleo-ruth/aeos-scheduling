"""자세 차이 Δg와 전환 시간 τ 계산. EOS-Bench의 transition_utils.py와 같은 식. 단계 1."""
from __future__ import annotations

from .instance import Attitude

# 프로필 이름 -> 구간별 회전 속도 (도/초): Δg가 10~30, 30~60, 60~90, 90 초과일 때
AGILITY_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "high": (3.00, 4.00, 5.00, 6.00),
    "standard": (1.50, 2.00, 2.50, 3.00),
    "low": (0.75, 1.00, 1.25, 1.50),
    "limited": (0.50, 0.67, 0.83, 1.00),
}
_BASE = (5.0, 10.0, 16.0, 22.0)  # 구간별 고정 시간 (초)
_UPPER = (30.0, 60.0, 90.0, float("inf"))
_SMALL = 11.66  # Δg <= 10도일 때의 고정 시간 (초)


def delta_g(a: Attitude, b: Attitude) -> float:
    """두 자세 사이의 각도 변화량 (도): |Δroll| + |Δpitch| + |Δyaw|."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def transition_time(dg: float, agility: str = "standard") -> float:
    """각도 변화량 dg(도)를 돌리는 데 걸리는 시간(초)."""
    try:
        speeds = AGILITY_PROFILES[agility]
    except KeyError:
        raise ValueError(f"unknown agility profile: {agility}") from None
    if dg < 0:
        raise ValueError("dg must be non-negative")
    if dg <= 10.0:
        return _SMALL
    for upper, base, speed in zip(_UPPER, _BASE, speeds):
        if dg <= upper:
            return base + dg / speed
    raise AssertionError("unreachable")


def slew_time(a: Attitude, b: Attitude, agility: str = "standard") -> float:
    """자세 a에서 자세 b로 바꾸는 데 걸리는 시간(초)."""
    return transition_time(delta_g(a, b), agility)


def transition_time_array(dg, agility: str = "standard"):
    """transition_time의 배열 버전. dg는 numpy 배열."""
    import numpy as np

    try:
        v1, v2, v3, v4 = AGILITY_PROFILES[agility]
    except KeyError:
        raise ValueError(f"unknown agility profile: {agility}") from None
    dg = np.asarray(dg, dtype=float)
    return np.where(
        dg <= 10.0, _SMALL,
        np.where(dg <= 30.0, _BASE[0] + dg / v1,
                 np.where(dg <= 60.0, _BASE[1] + dg / v2,
                          np.where(dg <= 90.0, _BASE[2] + dg / v3, _BASE[3] + dg / v4))),
    )
