"""지도 위 촬영 경로 그림: 위성 3대가 6시간 동안 무엇을 어떤 순서로 찍는지.

사용 (저장소 루트에서):
    python experiments/fig_map.py --time-limit 30
결과: reports/figures/map_route.png

선은 같은 궤도 한 바퀴 안에서 연달아 찍은 요청을 촬영 순서대로 잇는다 (해의 경로 그대로).
위성 지상궤적은 그리지 않는다: 궤도 요소로 근사해 보니 목표와 1000km 넘게 어긋나 믿을 수 없었다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aeos.alns import solve as alns_solve  # noqa: E402
from aeos.instance import load_eosbench_multi, local_time, satellite_of  # noqa: E402

DATA = ROOT / "data" / "raw" / "output_s3"
FILES = ["Sats3_M200_T7d_dist0.json", "Sats3_M200_T7d_dist1.json"]
OUT = ROOT / "reports" / "figures"
RE = 6371.0
COLORS = ["#2563eb", "#e11d48", "#059669"]


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * RE * np.arcsin(np.sqrt(a))


GAP = 600.0  # 연달아 찍은 두 촬영이 이보다 (초) 멀면 다른 구간으로 보고 선을 끊는다


def segments(lst):
    """(시각, 요청, 궤도) 목록을 같은 궤도이면서 GAP초 안에 이어지는 구간들로 나눈다."""
    out = []
    for item in lst:
        if out and item[2] == out[-1][-1][2] and item[0] - out[-1][-1][0] <= GAP:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def split_dateline(lat, lon):
    jump = np.flatnonzero(np.abs(np.diff(lon)) > 180) + 1
    return zip(np.split(lat, jump), np.split(lon, jump))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=float, default=6.0)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False

    inst = load_eosbench_multi([DATA / f for f in FILES], satellites=[0, 1, 2], end_h=args.horizon)
    res = alns_solve(inst, time_limit=args.time_limit, seed=args.seed)
    print(f"{inst.name}: tasks={inst.n_tasks} profit={res.best_profit:.0f} shots={len(res.solution.observations)}")

    raws = [json.loads((DATA / f).read_text()) for f in FILES]
    coord = {}
    for f, r in zip(FILES, raws):
        tag = "_".join(Path(f).stem.split("_")[3:])
        for m in r["missions"]:
            coord[f"{tag}:{m['id']}"] = (m["target_location"]["latitude"], m["target_location"]["longitude"])
    t0 = datetime.fromisoformat(raws[0]["metadata"]["creation_time"]).replace(tzinfo=timezone.utc)
    sats = raws[0]["satellites"]

    shots = {0: [], 1: [], 2: []}  # 위성별 (현지 시각, 요청)
    for o in res.solution.observations:
        w = inst.task(o.task_id).windows[o.window]
        shots[satellite_of(w)].append((local_time(w, o.start), o.task_id, w.orbit))
    for s in shots:
        shots[s].sort()

    chosen = {tid for lst in shots.values() for _, tid, _ in lst}
    prio = {t.id: t.priority for t in inst.tasks}

    fig = plt.figure(figsize=(17, 6.6))
    ax = fig.add_axes([0.02, 0.08, 0.62, 0.84], projection=ccrs.PlateCarree())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#f1f1ee")
    ax.add_feature(cfeature.OCEAN, facecolor="#e8eef5")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#9a9a9a")
    lat_all = np.array([coord[t.id][0] for t in inst.tasks if t.id not in chosen])
    lon_all = np.array([coord[t.id][1] for t in inst.tasks if t.id not in chosen])
    ax.scatter(lon_all, lat_all, s=10, c="#a3a3a3", marker="x", linewidths=0.8, zorder=3,
               transform=ccrs.PlateCarree(), label=f"못 찍은 요청 ({len(lon_all)})")
    for s, lst in shots.items():
        n_orbits = len({orb for _, _, orb in lst})
        for i, seg in enumerate(segments(lst)):
            tids = [tid for _, tid, _ in seg]
            for (la, lo) in split_dateline(np.array([coord[x][0] for x in tids]), np.array([coord[x][1] for x in tids])):
                ax.plot(lo, la, color=COLORS[s], lw=1.1, alpha=0.7, transform=ccrs.PlateCarree(),
                        label=f"위성 {s + 1} ({sats[s]['id'].split('_')[0]}) 촬영 경로 ({n_orbits}바퀴)"
                        if i == 0 else None)
                i = 1
        pts = np.array([coord[tid] for _, tid, _ in lst])
        ax.scatter(pts[:, 1], pts[:, 0], s=[8 + 6 * prio[tid] for _, tid, _ in lst], color=COLORS[s],
                   edgecolor="white", linewidth=0.5, zorder=4, transform=ccrs.PlateCarree(),
                   label=f"위성 {s + 1}이 찍은 요청 ({len(lst)})")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.92, ncol=2)
    ax.set_title(f"위성 3대, 계획 기간 {args.horizon:g}시간: 요청 {inst.n_tasks}건 중 {len(chosen)}건 촬영 "
                 f"(중요도 합 {res.best_profit:.0f})", fontsize=13, loc="left")

    # 오른쪽: 촬영이 가장 많은 위성 1 궤도 한 바퀴를 확대해 촬영 순서를 번호와 화살표로
    seq = max(segments(shots[0]), key=len)
    orb = seq[0][2]
    seq = [(t, tid) for t, tid, _ in seq]
    pts = np.array([coord[tid] for _, tid in seq])
    pad = 4
    ext = [pts[:, 1].min() - pad, pts[:, 1].max() + pad, pts[:, 0].min() - pad, pts[:, 0].max() + pad]
    ax2 = fig.add_axes([0.66, 0.08, 0.32, 0.84], projection=ccrs.PlateCarree())
    ax2.set_extent(ext, crs=ccrs.PlateCarree())
    ax2.add_feature(cfeature.LAND, facecolor="#f1f1ee")
    ax2.add_feature(cfeature.OCEAN, facecolor="#e8eef5")
    ax2.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#9a9a9a")
    ax2.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#bdbdbd")
    inside = [t for t in inst.tasks if t.id not in chosen and ext[0] <= coord[t.id][1] <= ext[1]
              and ext[2] <= coord[t.id][0] <= ext[3]]
    if inside:
        ax2.scatter([coord[t.id][1] for t in inside], [coord[t.id][0] for t in inside], s=14, c="#a3a3a3",
                    marker="x", transform=ccrs.PlateCarree(), label="못 찍은 요청")
    for k in range(len(seq) - 1):
        ax2.annotate("", xy=(pts[k + 1, 1], pts[k + 1, 0]), xytext=(pts[k, 1], pts[k, 0]),
                     arrowprops=dict(arrowstyle="-|>", color="#1e293b", lw=1.0, shrinkA=7, shrinkB=7),
                     transform=ccrs.PlateCarree())
    ax2.scatter(pts[:, 1], pts[:, 0], s=[30 + 12 * prio[tid] for _, tid in seq], color=COLORS[0],
                edgecolor="white", zorder=4, transform=ccrs.PlateCarree(), label="촬영 (크기 = 중요도)")
    for k, ((t, tid), (pla, plo)) in enumerate(zip(seq, pts), 1):
        ax2.text(plo + 0.35, pla, f"{k}", fontsize=10, weight="bold", color="#1e293b", transform=ccrs.PlateCarree())
    ax2.legend(loc="lower left", fontsize=9, framealpha=0.92)
    m0, m1 = (seq[0][0] // 60, seq[-1][0] // 60)
    ax2.set_title(f"확대: 위성 1, 궤도 {orb} 한 구간에서 찍은 {len(seq)}장의 순서\n"
                  f"(시작 후 {m0:.0f}~{m1:.0f}분. 선 = 연달아 찍은 순서)", fontsize=12, loc="left")

    fig.text(0.02, 0.03, "자료: EOS-Bench output_s3 (dist0+dist1, 요청 400건). 해: ALNS "
             f"{args.time_limit:g}초. 선 = 같은 궤도에서 10분 안에 연달아 찍은 촬영을 순서대로 이은 경로.", fontsize=9, color="#555")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "map_route.png"
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
