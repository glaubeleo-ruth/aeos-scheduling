"""EOS-Bench의 시간창 계산을 numpy로 다시 구현해, 도시 요청 파일의 시간창을 파일에 적힌 궤도 요소로 다시 만든다.

배경 (2026-11-24 확인): EOS-Bench는 궤도 요소의 epoch 문자열 ("18 Nov 2025 12:00:00.000")을 해석하지 못하면
파일을 만든 시각 (datetime.now())을 epoch로 쓴다 (utils/visibility.py의 _parse_epoch 마지막 줄).
분포 요청 파일 (dist0, dist1)의 시간창은 적힌 epoch와 맞지만, 도시 요청 파일은 파일마다 다른 시각을 epoch로 써서
같은 위성이 궤도 위의 다른 위치에 있다 (cities_01은 약 45.01일 뒤). 이 스크립트는 적힌 epoch로 도시 파일의 시간창을 다시 계산한다.

EOS-Bench의 계산 (utils/visibility.py, Orekit):
- KeplerianPropagator (이체 문제), EME2000 관성 좌표계, 평균 근점 이각
- 목표: WGS84 타원체 위의 점. 고도각 > 5°를 60초 간격으로 훑어 후보 구간을 찾고, 그 앞뒤 1초를 더해 1초 간격으로 다시 본다
- 자세: TargetPointing (위성 +Z가 목표를, +Y가 (목표-위성) × 위성 속도 방향). 관성 좌표계에 대한 ZYX 오일러 각 (yaw, pitch, roll)
- 1초 표본에서 고도각 > 5°이고 |yaw|, |pitch|, |roll| ≤ 45°이면 볼 수 있음. 볼 수 있는 표본이 이어진 구간이 시간창
  (끝 시각은 처음으로 볼 수 없는 표본의 시각)
- 궤도 번호 = floor((시간창 시작 - 시나리오 시작) / 케플러 주기) + 1

사용 (저장소 루트에서):
    python scripts/regen_windows.py validate                # dist0 파일의 시간창을 다시 만들어 원본과 비교
    python scripts/regen_windows.py regen --end-h 144       # 도시 파일 10개를 data/processed/output_re_s20_fixed/에 쓴다

E20 확대 진단 (144~168시만, 앞뒤 1시간을 더 계산해 구간 경계에서 잘린 시간창을 만들지 않는다):
    python scripts/regen_windows.py validate --file data/processed/e20_144_168/output_s20/Sats20_M1000_T7d_dist0.json \
        --start-h 144 --end-h 168 --pad-h 1
    python scripts/regen_windows.py regen --start-h 144 --end-h 168 --pad-h 1 \
        --dst data/processed/e20_144_168/output_re_s20_fixed
--pad-h를 주면 [start-h, end-h] 안에 완전히 들어가는 시간창만 남긴다 (slice_data.py와 같은 규칙). 기본값 (0)은 예전과 같다.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import orbit  # noqa: E402

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
START = datetime(2025, 11, 18, 12, 0, 0, tzinfo=timezone.utc)
MIN_ELEV = 5.0
MAX_ANG = 45.0
COARSE = 60.0


def geodetic_to_ecef(lat, lon, alt=0.0):
    lat, lon = np.radians(lat), np.radians(lon)
    e2 = WGS84_F * (2 - WGS84_F)
    n = WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    x = (n + alt) * np.cos(lat) * np.cos(lon)
    y = (n + alt) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - e2) + alt) * np.sin(lat)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return np.array([x, y, z]), up


class SatTrack:
    """위성 하나의 1초 간격 관성 위치·속도와 지구 고정 위치. 회전 행렬은 위성끼리 공유한다."""

    def __init__(self, sat: dict, mats: np.ndarray, seconds: np.ndarray):
        el = sat["orbital_params"]
        epoch = START  # 파일에 적힌 epoch (모두 2025-11-18 12:00:00 UTC)
        dt = seconds - (epoch - START).total_seconds()
        self.r_eci = orbit.kepler_eci(el, epoch, dt)
        h = 0.5
        self.v_eci = (orbit.kepler_eci(el, epoch, dt + h) - orbit.kepler_eci(el, epoch, dt - h)) / (2 * h)
        self.r_ecef = np.einsum("nij,nj->ni", mats, self.r_eci)
        a = el["semi_major_axis_km"] * 1e3
        self.period = 2 * np.pi * np.sqrt(a**3 / orbit.MU)


def euler_zyx(los: np.ndarray, normal: np.ndarray):
    """관성 좌표계 → 위성 좌표계 회전 (행 = 위성 X, Y, Z 축)의 ZYX 각 (yaw, pitch, roll), 도."""
    z = los / np.linalg.norm(los, axis=1, keepdims=True)
    y = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    x = np.cross(y, z)
    # M = [x; y; z] (관성 벡터를 위성 좌표로). Hipparchus ZYX, FRAME_TRANSFORM: M = Rx(roll) Ry(pitch) Rz(yaw) (수동 회전)
    m00, m01, m02 = x[:, 0], x[:, 1], x[:, 2]
    m12, m22 = y[:, 2], z[:, 2]
    yaw = np.degrees(np.arctan2(m01, m00))
    pitch = np.degrees(-np.arcsin(np.clip(m02, -1, 1)))
    roll = np.degrees(np.arctan2(m12, m22))
    return yaw, pitch, roll


def windows_for(track: SatTrack, mats_t: np.ndarray, target_ecef: np.ndarray, up: np.ndarray, seconds: np.ndarray):
    """한 위성-목표 쌍의 시간창 목록: (시작 초, 끝 초, yaw, pitch, roll 배열)."""
    n = len(seconds)
    # 1) 60초 간격 고도각
    ci = np.arange(0, n, int(COARSE))
    d = track.r_ecef[ci] - target_ecef
    el = np.degrees(np.arcsin((d @ up) / np.linalg.norm(d, axis=1)))
    geo = el > MIN_ELEV
    out = []
    k = 0
    while k < len(ci):
        if not geo[k]:
            k += 1
            continue
        k0 = k
        while k < len(ci) and geo[k]:
            k += 1
        g_start = ci[k0]
        g_end = ci[k] if k < len(ci) else n - 1
        lo, hi = max(0, g_start - 1), min(n - 1, g_end + 1)
        idx = np.arange(lo, hi + 1)
        dd = track.r_ecef[idx] - target_ecef
        elf = np.degrees(np.arcsin((dd @ up) / np.linalg.norm(dd, axis=1)))
        # 관성 좌표계의 목표 위치와 속도 (지구 자전): 지구 고정 → 관성은 회전 행렬의 전치
        t_eci = np.einsum("nji,j->ni", mats_t[idx], target_ecef)
        delta = t_eci - track.r_eci[idx]
        normal = np.cross(delta, track.v_eci[idx])
        yaw, pitch, roll = euler_zyx(delta, normal)
        vis = (elf > MIN_ELEV) & (np.abs(yaw) <= MAX_ANG) & (np.abs(pitch) <= MAX_ANG) & (np.abs(roll) <= MAX_ANG)
        j = 0
        while j < len(idx):
            if not vis[j]:
                j += 1
                continue
            j0 = j
            while j < len(idx) and vis[j]:
                j += 1
            s0 = seconds[idx[j0]]
            s1 = seconds[idx[j]] if j < len(idx) else seconds[idx[-1]]
            out.append((float(s0), float(s1), yaw[j0:j], pitch[j0:j], roll[j0:j]))
    return out


def setup(end_h: float, start_h: float = 0.0, pad_h: float = 0.0):
    """1초 간격 시각. 60초 간격 훑기가 전체 계산과 같은 분에 놓이도록 시작을 60초의 배수로 둔다."""
    lo = max(0.0, (start_h - pad_h) * 3600)
    assert lo % COARSE == 0
    seconds = np.arange(lo, (end_h + pad_h) * 3600 + 1, 1.0)
    mats = orbit.eci_to_ecef_matrices(START, seconds)
    return seconds, mats


def iso(s: float) -> str:
    return (START + timedelta(seconds=s)).isoformat()


def inside(args, s0: float, s1: float) -> bool:
    return s0 >= args.start_h * 3600 and s1 <= args.end_h * 3600


def cmd_validate(args):
    path = args.file or ROOT / "data" / "processed" / "output_s20" / "Sats20_M1000_T7d_dist0.json"
    raw = json.loads(path.read_text())
    seconds, mats = setup(args.end_h, args.start_h, args.pad_h)
    lo, hi = args.start_h * 3600, args.end_h * 3600
    sats = {s["id"]: s for s in raw["satellites"]}
    loc = {m["id"]: m["target_location"] for m in raw["missions"]}
    rng = np.random.default_rng(0)
    pick = rng.choice(len(raw["observation_windows"]), size=min(args.pairs, len(raw["observation_windows"])), replace=False)
    tracks = {}
    n_orig = n_new = n_match = 0
    dstart, dend, dang = [], [], []
    for i in pick:
        ow = raw["observation_windows"][int(i)]
        sid = ow["satellite_id"]
        if sid not in tracks:
            tracks[sid] = SatTrack(sats[sid], mats, seconds)
        tgt, up = geodetic_to_ecef(loc[ow["mission_id"]]["latitude"], loc[ow["mission_id"]]["longitude"],
                                   loc[ow["mission_id"]].get("altitude_km", 0.0) * 1e3)
        new = windows_for(tracks[sid], mats, tgt, up, seconds)
        sec = lambda text: (datetime.fromisoformat(text) - START).total_seconds()  # noqa: E731
        orig = [tw for tw in ow["time_windows"]
                if sec(tw["start_time"]) >= lo + 60 * (lo > 0) and sec(tw["end_time"]) <= hi - 60]
        n_orig += len(orig)
        n_new += len([w for w in new if w[0] >= lo + 60 * (lo > 0) and w[1] <= hi - 60])
        for tw in orig:
            s0 = (datetime.fromisoformat(tw["start_time"]) - START).total_seconds()
            s1 = (datetime.fromisoformat(tw["end_time"]) - START).total_seconds()
            best = min(new, key=lambda w: abs(w[0] - s0), default=None)
            if best is None or abs(best[0] - s0) > 120:
                continue
            n_match += 1
            dstart.append(best[0] - s0)
            dend.append(best[1] - s1)
            ad = tw["agile_data"]
            m = min(len(ad["roll_angles"]), len(best[4]))
            off = int(round(s0 - best[0]))
            if 0 <= off < len(best[4]):
                m = min(len(ad["roll_angles"]), len(best[4]) - off)
                for key, arr in (("yaw_angles", best[2]), ("pitch_angles", best[3]), ("roll_angles", best[4])):
                    dang.append(np.abs(np.array(ad[key][:m]) - arr[off:off + m]).max())
    dstart, dend, dang = map(np.array, (dstart, dend, dang))
    print(f"pairs {args.pairs}: original windows {n_orig}, regenerated {n_new}, matched {n_match}")
    print(f"start diff (s): exact {np.mean(dstart == 0):.3f}, |d|<=1 {np.mean(np.abs(dstart) <= 1):.3f}, max {np.abs(dstart).max():.0f}")
    print(f"end diff (s): exact {np.mean(dend == 0):.3f}, |d|<=1 {np.mean(np.abs(dend) <= 1):.3f}, max {np.abs(dend).max():.0f}")
    print(f"max angle diff per window-axis (deg): median {np.median(dang):.3f}, 95% {np.percentile(dang, 95):.3f}, max {dang.max():.3f}")


def cmd_regen(args):
    src = args.src
    dst = args.dst
    dst.mkdir(parents=True, exist_ok=True)
    seconds, mats = setup(args.end_h, args.start_h, args.pad_h)
    for path in sorted(src.glob("Sats20_M100_T7d_cities_*.json")):
        raw = json.loads(path.read_text())
        # 원본에서 시간창이 하나도 없는 위성 (DEIMOS-1, DEIMOS-2, GOKTURK-1A, SMOS)은 원본처럼 비워 둔다.
        # 이유는 확인하지 못했지만 (사양과 궤도는 다른 위성과 비슷함), 위성 구성을 원본과 같게 두기 위함이다.
        active = {ow["satellite_id"] for ow in raw["observation_windows"] if ow["time_windows"]}
        tracks = {s["id"]: SatTrack(s, mats, seconds) for s in raw["satellites"] if s["id"] in active}
        new_ows = []
        n_w = 0
        for m in raw["missions"]:
            loc = m["target_location"]
            tgt, up = geodetic_to_ecef(loc["latitude"], loc["longitude"], loc.get("altitude_km", 0.0) * 1e3)
            for sid, tr in tracks.items():
                ws = windows_for(tr, mats, tgt, up, seconds)
                if args.pad_h > 0:
                    ws = [w for w in ws if inside(args, w[0], w[1])]
                if not ws:
                    continue
                tws = []
                for s0, s1, yaw, pitch, roll in ws:
                    tws.append(dict(
                        start_time=iso(s0), end_time=iso(s1), orbit_number=int(s0 // tr.period) + 1,
                        agile_data=dict(pitch_angles=pitch.tolist(), yaw_angles=yaw.tolist(), roll_angles=roll.tolist()),
                        non_agile_data=dict(pitch_angle=float(pitch[len(pitch) // 2]), yaw_angle=float(yaw[len(yaw) // 2]),
                                            roll_angle=float(roll[len(roll) // 2]))))
                n_w += len(tws)
                sensor = next(s for s in raw["satellites"] if s["id"] == sid)["observation_capability"]["sensors"][0]
                new_ows.append(dict(satellite_id=sid, sensor_id=sensor["sensor_id"], mission_id=m["id"], time_windows=tws))
        raw["observation_windows"] = new_ows
        raw["metadata"].setdefault("extra", {})["regenerated"] = (
            "windows recomputed with the stated epoch by scripts/regen_windows.py (EOS-Bench epoch parse fallback fix)")
        raw["metadata"]["extra"]["sliced_s"] = [args.start_h * 3600, args.end_h * 3600]
        (dst / path.name).write_text(json.dumps(raw))
        print(f"{path.name}: {n_w} windows")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--end-h", type=float, default=24.0)
    v.add_argument("--pairs", type=int, default=300)
    v.add_argument("--file", type=Path, help="원본 시간창이 든 분포 파일 (기본 data/processed/output_s20의 dist0)")
    g = sub.add_parser("regen")
    g.add_argument("--end-h", type=float, default=48.0)
    g.add_argument("--src", type=Path, default=ROOT / "data" / "processed" / "output_re_s20", help="요청·위성을 읽을 도시 파일 폴더")
    g.add_argument("--dst", type=Path, default=ROOT / "data" / "processed" / "output_re_s20_fixed")
    for sp in (v, g):
        sp.add_argument("--start-h", type=float, default=0.0)
        sp.add_argument("--pad-h", type=float, default=0.0, help="앞뒤로 더 계산할 시간. 주면 [start-h, end-h] 안의 시간창만 남긴다")
    args = ap.parse_args()
    {"validate": cmd_validate, "regen": cmd_regen}[args.cmd](args)


if __name__ == "__main__":
    main()
