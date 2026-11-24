"""위성 위치 계산 (그림용). EOS-Bench가 시간창을 만들 때 쓴 방식과 같게 한다.

EOS-Bench (utils/visibility.py, draw/orekit_to_czml.py)는 Orekit의 KeplerianPropagator로 궤도를 돌린다.
궤도 요소는 EME2000 관성 좌표계의 평균 근점 이각 기준이고, 지구 고정 좌표 (ITRF)로 바꿔 위도·경도를 얻는다.
여기서는 같은 이체 문제 (섭동 없음)를 직접 풀고, 좌표 변환은 astropy (GCRS → ITRS)로 한다.
EME2000과 GCRS의 차이 (약 0.02초각)는 그림에서 무시할 만하다.

이 모듈은 보고서 그림에만 쓴다. 해법과 평가기는 EOS-Bench의 시간창을 그대로 쓰고 위성 위치를 계산하지 않는다.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

MU = 3.986004418e14  # WGS84 (m^3/s^2), Orekit Constants.WGS84_EARTH_MU
R_EARTH = 6378137.0


def kepler_eci(el: dict, epoch: datetime, times: np.ndarray) -> np.ndarray:
    """궤도 요소 el (EOS-Bench orbital_params)로 epoch 기준 times초 뒤의 관성 좌표 (m), 모양 (n, 3)."""
    a = el["semi_major_axis_km"] * 1e3
    e = el["eccentricity"]
    i = np.radians(el["inclination_deg"])
    w = np.radians(el["argument_of_perigee_deg"])
    raan = np.radians(el["right_ascension_of_ascending_node_deg"])
    m0 = np.radians(el["mean_anomaly_deg"])
    n = np.sqrt(MU / a**3)
    m = m0 + n * np.asarray(times, dtype=float)
    ecc = m.copy()
    for _ in range(12):  # 케플러 방정식 (이심률이 작아 몇 번이면 수렴)
        ecc = ecc - (ecc - e * np.sin(ecc) - m) / (1 - e * np.cos(ecc))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(ecc / 2), np.sqrt(1 - e) * np.cos(ecc / 2))
    r = a * (1 - e * np.cos(ecc))
    xp, yp = r * np.cos(nu), r * np.sin(nu)
    cw, sw, cr, sr, ci, si = np.cos(w), np.sin(w), np.cos(raan), np.sin(raan), np.cos(i), np.sin(i)
    x = (cr * cw - sr * sw * ci) * xp + (-cr * sw - sr * cw * ci) * yp
    y = (sr * cw + cr * sw * ci) * xp + (-sr * sw + cr * cw * ci) * yp
    z = (sw * si) * xp + (cw * si) * yp
    return np.column_stack([x, y, z])


def eci_to_ecef(xyz: np.ndarray, utc: list[datetime]) -> np.ndarray:
    """관성 좌표 (GCRS로 봄)를 지구 고정 좌표 (ITRS)로."""
    from astropy import units as u
    from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
    from astropy.time import Time

    t = Time(utc, scale="utc")
    g = GCRS(CartesianRepresentation(xyz[:, 0] * u.m, xyz[:, 1] * u.m, xyz[:, 2] * u.m), obstime=t)
    it = g.transform_to(ITRS(obstime=t))
    c = it.cartesian
    return np.column_stack([c.x.to_value(u.m), c.y.to_value(u.m), c.z.to_value(u.m)])


def ecef_to_latlon(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """구면 근사의 위도, 경도 (도)와 고도 (m). 그림용."""
    r = np.linalg.norm(xyz, axis=1)
    lat = np.degrees(np.arcsin(xyz[:, 2] / r))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return lat, lon, r - R_EARTH


def latlon_to_ecef(lat, lon, r=R_EARTH) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)]) \
        if np.ndim(lat) else np.array([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)])


def satellite_track(sat: dict, start: datetime, seconds: np.ndarray) -> np.ndarray:
    """위성 sat (EOS-Bench satellites 항목)의 start + seconds 시각 지구 고정 좌표 (m)."""
    el = sat["orbital_params"]
    epoch = datetime.strptime(el["epoch"], "%d %b %Y %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    t_abs = [start.timestamp() + float(s) for s in seconds]
    dt = np.array(t_abs) - epoch.timestamp()
    eci = kepler_eci(el, epoch, dt)
    utc = [datetime.fromtimestamp(x, tz=timezone.utc) for x in t_abs]
    return eci_to_ecef(eci, utc)


def off_nadir_deg(sat_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
    """위성에서 바로 아래 방향과 목표 방향 사이의 각 (도)."""
    nadir = -sat_xyz / np.linalg.norm(sat_xyz, axis=-1, keepdims=True)
    los = target_xyz - sat_xyz
    los = los / np.linalg.norm(los, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((nadir * los).sum(-1), -1, 1)))


def eci_to_ecef_matrices(start: datetime, seconds: np.ndarray) -> np.ndarray:
    """start + seconds 시각마다 관성 → 지구 고정 회전 행렬, 모양 (n, 3, 3). 여러 위성에 같이 쓴다."""
    utc = [datetime.fromtimestamp(start.timestamp() + float(s), tz=timezone.utc) for s in seconds]
    basis = np.eye(3) * 7e6
    cols = [eci_to_ecef(np.repeat(basis[k][None, :], len(seconds), 0), utc) / 7e6 for k in range(3)]
    return np.stack(cols, axis=2)


def track_with_matrices(sat: dict, start: datetime, seconds: np.ndarray, mats: np.ndarray,
                        dm_deg: float = 0.0) -> np.ndarray:
    """eci_to_ecef_matrices로 미리 구한 회전을 써서 위성 위치 (지구 고정, m)를 구한다. dm_deg는 평균 근점 이각 보정."""
    el = dict(sat["orbital_params"])
    el["mean_anomaly_deg"] = el["mean_anomaly_deg"] + dm_deg
    epoch = datetime.strptime(el["epoch"], "%d %b %Y %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    dt = start.timestamp() + np.asarray(seconds, dtype=float) - epoch.timestamp()
    return np.einsum("nij,nj->ni", mats, kepler_eci(el, epoch, dt))


def fit_phase(sat: dict, start: datetime, windows: list[tuple[float, float, float]], step_deg: float = 0.25):
    """시간창 (가운데 시각 [초], 목표 위도, 경도) 목록에 맞는 평균 근점 이각 보정값을 찾는다.

    EOS-Bench 파일의 궤도 요소 가운데 평균 근점 이각은 파일의 시간창과 맞지 않는다 (위성 위치가 궤도 위에서 어긋남).
    궤도면과 주기는 맞으므로, 시간창 가운데 시각에 목표가 위성에서 고도각 5° 위로 보이는 비율이 가장 큰 위상을 고른다.
    돌려주는 값: (보정 [도], 맞는 비율, 고도각 중앙값)
    """
    ts = np.array([w[0] for w in windows])
    tgt = np.array([latlon_to_ecef(w[1], w[2]) for w in windows])
    up = tgt / np.linalg.norm(tgt, axis=1, keepdims=True)
    mats = eci_to_ecef_matrices(start, ts)
    best = None
    for dm in np.arange(0.0, 360.0, step_deg):
        x = track_with_matrices(sat, start, ts, mats, dm)
        d = x - tgt
        el = np.degrees(np.arcsin((d * up).sum(1) / np.linalg.norm(d, axis=1)))
        score = (float(np.mean(el > 5)), float(np.median(el)))
        if best is None or score > best[0]:
            best = (score, float(dm))
    return best[1], best[0][0], best[0][1]
